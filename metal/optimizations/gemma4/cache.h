#pragma once
#include <mlx/mlx.h>
#include <optional>
#include <stdexcept>
#include <utility>
#include <unordered_map>
#include <string>
#include <vector>

namespace gemma4 {
namespace mx = mlx::core;
using mx::array;
using Arrays = std::vector<array>;
constexpr int kWindow = 1024, kLimit = 262144, kLayers = 60;
constexpr bool local(int layer) { return layer % 6 != 5; }

// All KV arrays have layout [1, kv heads, positions, head dimension].
inline array span(const array &x, int start, int end) {
  if (start == 0 && end == x.shape(2))
    return x;
  return mx::slice(x, {0, 0, start, 0}, {1, x.shape(1), end, x.shape(3)});
}

inline array write(const array &storage, const array &update, int at) {
  return mx::slice_update(storage, update, {0, 0, at, 0},
                          {1, storage.shape(1), at + update.shape(2), storage.shape(3)});
}

// A full layer grows in chunks. A sliding layer uses a 1024-entry ring for
// individual steps. For multiple queries we retain the previous 1023 entries
// in order, plus the WHOLE speculative block. Dropping a rejected suffix
// cannot evict a key needed by the next query.
struct Plane {
  std::optional<array> data;
  // Only for global attention. A prefix is a borrowed view of complete
  // 512-row partitions. All mutation and rollback use suffix coordinates.
  std::optional<array> prefix;
  // One scale per sealed token and global KV head. Never associated
  // with an open reservation, a speculative row or a local window.
  std::optional<array> gains;

  const array &all_codes() const { return prefix.value(); }
  const array &all_gains() const { return gains.value(); }
  int origin() const { return prefix ? prefix->shape(2) : 0; }

  void split_history() {
    if (!data || used < 512 || prefix)
      return;
    int cut = used / 512 * 512;
    prefix = span(*data, 0, cut);
    if (cut == used)
      data.reset();
    else
      data = span(*data, cut, used);
    used -= cut;
  }

  int used = 0;
  int cursor = 0;

  array append(const array &fresh, bool sliding, int past, int reserve, bool linear) {
    int n = fresh.shape(2);
    auto allocate = [&](int count) {
      return mx::zeros({1, fresh.shape(1), count, fresh.shape(3)}, mx::bfloat16);
    };
    if (!sliding) {
      past -= origin();
      if (past != used)
        throw std::runtime_error("Incorrect global KV suffix length");
      reserve = std::max(0, reserve - origin());
      if (prefix) {
        // A large initial reservation belongs to the parent. Grow the
        // fork locally, with modest slack for the next verification.
        int rounded = ((past + n + 2047) / 2048) * 2048;
        reserve = std::min(kLimit - origin(), std::max(rounded, std::min(reserve, 4096)));
      }
      if (!data || past + n > data->shape(2)) {
        int size = std::max(reserve, ((past + n + 255) / 256) * 256);
        data = past ? mx::concatenate({span(*data, 0, past), allocate(size - past)}, 2) : allocate(size);
      }
      data = write(*data, fresh, past);
      // A streamed cold chunk or an aligned fork can fill its new
      // allocation exactly. MLX slice_update then returns the transposed RHS,
      // with positions striding over all heads. Page readers require a
      // dense head dimension per position. Normalize only the new slab.
      if (!past && n == data->shape(2))
        data = mx::contiguous(*data);
      used = past + n;
      return span(*data, 0, used);
    }
    if (linear) {
      // Keep a chronological tail with room for more small blocks. This
      // removes a full-window concatenation from most speculative steps.
      // "used" includes expired rows that are still in the allocation.
      int prior = std::min(kWindow - 1, used);
      if (!data || used + n > data->shape(2)) {
        int needed = prior + n;
        int capacity = n <= 16 ? ((needed + 255) / 256) * 256 : needed;
        // Exactly 1023 prior tokens and a single append otherwise leave no
        // room for the following step and compact on every token.
        if (prior == kWindow - 1 && n == 1)
          capacity = kWindow + 256;
        Arrays parts;
        if (prior)
          parts.push_back(span(*data, used - prior, used));
        parts.push_back(fresh);
        if (needed < capacity)
          parts.push_back(allocate(capacity - needed));
        data = parts.size() == 1 ? fresh : mx::concatenate(parts, 2);
        used = needed;
      } else {
        data = write(*data, fresh, used);
        used += n;
      }
      cursor = used;
      return span(*data, used - prior - n, used);
    }

    if (n > 1) {
      if (!past) {
        data = fresh;
      } else {
        array old = span(*data, 0, used);
        if (cursor < used)
          old = mx::concatenate({span(old, cursor, used), span(old, 0, cursor)}, 2);
        old = span(old, std::max(0, used - kWindow + 1), used);
        data = mx::concatenate({old, fresh}, 2);
      }
      cursor = used = data->shape(2);
      return *data;
    }

    // Compact after a prompt or a speculative block. A rejected suffix may
    // still exist in storage and must never be read.
    if (used > kWindow || (data && data->shape(2) > kWindow)) {
      data = mx::contiguous(span(*data, std::max(0, used - kWindow), used));
      cursor = used = data->shape(2);
    }
    if (!data || (used == data->shape(2) && used < kWindow)) {
      int extra = std::min(256, kWindow - used);
      data = used ? mx::concatenate({*data, allocate(extra)}, 2) : allocate(extra);
    }
    if (cursor == kWindow)
      cursor = 0;
    data = write(*data, fresh, cursor++);
    used = std::min(used + 1, kWindow);
    return span(*data, 0, used);
  }

  void discard(int count, bool sliding) {
    used -= count;
    if (sliding)
      cursor = used;
  }
};

#if G4_TURBO
array compact_path(const array &, int, int, const std::vector<int> &);
array copy_window(const array &, int, int);
#endif

struct Cache {
  explicit Cache(int reserve) : reserve(reserve), pages(kLayers * 2) {
    if (reserve < 0 || reserve > kLimit)
      throw std::invalid_argument("Bad global KV reservation");
  }
  int reserve, offset = 0, last_block = 0;
  std::vector<Plane> pages;
  std::optional<bool> linear;
  std::vector<int> parents;
  int sealed_kind = 0;
  bool forked = false, segmented = false;
  Cache fork() const {
    Cache copy(*this);
    copy.forked = true;
    return copy;
  }

  // Called after validating the entire batch. A canceled or invalid
  // continuation cannot change any page in the registered snapshot.
  void split_history() {
    if (forked && offset >= 512) {
      for (int i = 0; i < kLayers; ++i) {
        if (local(i))
          continue;
        pages[2 * i].split_history();
        pages[2 * i + 1].split_history();
      }
      segmented = true;
    }
    forked = false;
  }

  void accept(int kept) {
    if (!parents.empty() || kept <= 0 || kept > last_block)
      throw std::invalid_argument("Accept the anchor and a valid prefix of the last block");
    int dropped = last_block - kept;
    if (dropped) {
      if (sealed_kind && dropped >= pages[10].used)
        throw std::logic_error("A rollback cannot enter the sealed prefix");
      for (int i = 0; i < int(pages.size()); ++i)
        if (pages[i].data)
          pages[i].discard(dropped, local(i / 2));
      offset -= dropped;
    }
    last_block = 0;
  }

#if G4_TURBO
  // Rows of a verification tree are temporary siblings, not a sequence.
  // Commit exactly one validated root-to-leaf path, preserving the same
  // logical ordering in local and full layers. A linear prefix is free.
  void select(const std::vector<int> &path) {
    if (parents.empty() || path.empty() || path[0] != 0)
      throw std::invalid_argument("Expected a path starting at the pending token");
    bool prefix = true;
    for (size_t i = 1; i < path.size(); ++i) {
      if (path[i] <= path[i - 1] || path[i] >= last_block || parents[path[i]] != path[i - 1])
        throw std::invalid_argument("Invalid verification path");
      prefix &= path[i] == int(i);
    }
    if (!prefix) {
      size_t first = 1;
      while (path[first] == int(first))
        ++first;
      Arrays selected;
      for (auto &page : pages) {
        if (!page.data)
          continue;
        page.data = compact_path(*page.data, page.used - last_block, first, path);
        selected.push_back(*page.data);
      }
      mx::eval(selected);
    }
    parents.clear();
    accept(int(path.size()));
  }

  // A completed prompt has no outstanding rollback. Do not retain the
  // thousands of expired rows needed only by earlier queries in the chunk.
  // The assistant can still request the whole last local window.
  Arrays window_snapshot() {
    if (!offset || !parents.empty() || !linear.value_or(false))
      throw std::invalid_argument("Expected a completed prompt with linear local KV");
    int keep = std::min(offset, kWindow);
    for (int i = 0; i < int(pages.size()); ++i) {
      if (!local(i / 2))
        continue;
      const auto &plane = pages[i];
      if (!plane.data || plane.used < keep || plane.cursor != plane.used ||
          plane.used > plane.data->shape(2))
        throw std::runtime_error("Invalid local window at prompt completion");
    }
    Arrays saved;
    for (int i = 0; i < int(pages.size()); ++i) {
      if (!local(i / 2))
        continue;
      auto &plane = pages[i];
      if (plane.data->shape(2) == keep)
        continue;
      plane.data = copy_window(*plane.data, plane.used - keep, keep);
      plane.used = plane.cursor = keep;
      saved.push_back(*plane.data);
    }
    last_block = 0;
    return saved;
  }
#endif

  size_t prefix_bytes() const {
    size_t total = 0;
    for (auto &p : pages) {
      if (p.prefix)
        total += p.prefix->nbytes();
      if (p.gains)
        total += p.gains->nbytes();
    }
    return total;
  }

  size_t bytes() const {
    size_t total = prefix_bytes();
    for (auto &p : pages)
      if (p.data)
        total += p.data->nbytes();
    return total;
  }
};

#if G4_TURBO
// Slow diagnostic only. Return a count, never expose writable aliases of
// private buffers. Compare logical chronology across different page layouts.
inline size_t check_same_kv(const Cache &a, const Cache &b) {
  auto validate = [](const Cache &c) {
    if (c.offset <= 0 || !c.linear.value_or(false) || !c.parents.empty())
      throw std::invalid_argument("Compare resolved, linear two-plane caches");
  };
  validate(a);
  validate(b);
  if (a.sealed_kind != b.sealed_kind)
    throw std::invalid_argument("Different sealed layouts");
  if (a.offset != b.offset)
    throw std::invalid_argument("Different KV lengths");
  size_t elements = 0;
  Arrays checks;
  for (int i = 0; i < 2 * kLayers; ++i) {
    bool sliding = local(i / 2);
    int n = sliding ? std::min(kWindow, a.offset) : a.offset;
    auto live = [&](const Plane &page) {
      if (page.used < 0 || (page.used && (!page.data || page.used > page.data->shape(2))))
        throw std::logic_error("Invalid KV storage extent");
      if (sliding) {
        if (page.cursor != page.used || page.used < n || page.origin())
          throw std::logic_error("Incomplete local window");
        return span(*page.data, page.used - n, page.used);
      }
      if (page.origin() + page.used != n)
        throw std::logic_error("Incomplete full history");
      Arrays parts;
      if (page.prefix && !a.sealed_kind)
        parts.push_back(*page.prefix);
      if (page.used)
        parts.push_back(span(*page.data, 0, page.used));
      return parts.size() == 1 ? parts.front() : mx::concatenate(parts, 2);
    };
    int sealed = 0;
    if (a.sealed_kind && !sliding) {
      const auto &p = a.pages.at(i);
      const auto &q = b.pages.at(i);
      if (!p.prefix || !q.prefix || p.origin() != q.origin() ||
          p.gains.has_value() != q.gains.has_value() || p.prefix->dtype() != q.prefix->dtype() ||
          p.prefix->shape(3) != q.prefix->shape(3))
        throw std::logic_error("Nonmatching byte layouts");
      sealed = p.origin();
      if (p.gains) {
        auto x = p.all_gains(), y = q.all_gains();
        checks.push_back(
            mx::logical_and(mx::all(mx::isfinite(x)),
                            mx::array_equal(mx::view(x, mx::uint32), mx::view(y, mx::uint32))));
        checks.push_back(mx::array_equal(p.all_codes(), q.all_codes()));
      } else {
        checks.push_back(mx::logical_and(
            mx::all(mx::isfinite(*p.prefix)),
            mx::array_equal(mx::view(*p.prefix, mx::uint16), mx::view(*q.prefix, mx::uint16))));
      }
      elements += p.prefix->size();
    }
    auto x = live(a.pages.at(i));
    auto y = live(b.pages.at(i));
    if (x.dtype() != mx::bfloat16 || y.dtype() != mx::bfloat16 || x.shape() != y.shape() ||
        x.shape() != mx::Shape{1, sliding ? 16 : 4, n - sealed, sliding ? 256 : 512})
      throw std::logic_error("Invalid unquantized KV geometry");
    elements += x.size();
    checks.push_back(mx::logical_and(mx::all(mx::isfinite(x)),
                                     mx::array_equal(mx::view(x, mx::uint16), mx::view(y, mx::uint16))));
    if (i % 12 == 11) {
      mx::eval(checks);
      for (auto &test : checks)
        if (!test.item<bool>())
          throw std::runtime_error("Non-finite or different committed KV");
      checks.clear();
    }
  }
  return elements;
}
#endif

// Charge the session pool for live MLX allocations once, even if views of those
// buffers occur in multiple saved snapshots. No addresses leave the process.
inline std::unordered_map<std::string, size_t> cache_storage(const std::vector<Cache *> &states) {
  std::unordered_map<const void *, std::pair<size_t, int>> buffers;
  std::unordered_map<std::string, size_t> result;
  Arrays arrays;
  for (auto *c : states) {
    if (!c)
      throw std::invalid_argument("Expected target caches");
    for (auto &p : c->pages) {
      if (p.prefix)
        arrays.push_back(*p.prefix);
      if (p.gains)
        arrays.push_back(*p.gains);
      if (p.data)
        arrays.push_back(*p.data);
    }
  }
  if (!arrays.empty())
    mx::eval(arrays);
  size_t logical = 0, allocated = 0;
  for (auto *c : states) {
    for (size_t i = 0; i < c->pages.size(); ++i) {
      auto &p = c->pages[i];
      if (!p.data && !p.prefix)
        continue;
      int count = local(i / 2) ? std::min(kWindow, c->offset) : c->offset;
      logical += size_t(count) * (local(i / 2) ? 8192 : 4096);
    }
    allocated += c->bytes();
  }
  for (const auto &x : arrays) {
    auto &item = buffers[x.buffer().ptr()];
    item.first = x.buffer_size();
    item.second++;
    result["references"] += item.first;
  }
  for (auto &[_, item] : buffers) {
    result["unique"] += item.first;
    if (item.second > 1)
      result["shared"] += item.first;
  }
  result["logical"] = logical;
  result["views"] = allocated;
  result["buffers"] = buffers.size();
  return result;
}
} // namespace gemma4
