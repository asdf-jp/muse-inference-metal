#pragma once
#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>
#include <stdexcept>

// CPU only. Private to one target generation. No references into the
// caller's list or other requests. Bucket collisions are resolved with
// both IDs before counting a hit.
namespace gemma4 {
class ConfirmedSuffix {
  static constexpr int size = 262144, mask = 65535;
  std::vector<int> last, words, previous;

  static int bucket(int a, int b) {
    uint32_t x = uint32_t(a) * 2654435761u + uint32_t(b) * 161803399u;
    return int((x ^ (x >> 16)) & mask);
  }
  static void check(const std::vector<int> &added) {
    for (int t : added)
      if (t < 0 || t >= size)
        throw std::invalid_argument("Invalid suffix ID");
  }

public:
  explicit ConfirmedSuffix(const std::vector<int> &initial) : last(mask + 1, -1) { extend(initial); }
  void extend(const std::vector<int> &added) {
    if (added.size() > size - words.size())
      throw std::invalid_argument("Suffix exceeds context");
    check(added);
    size_t end = words.size() + added.size();
    if (std::min(words.capacity(), previous.capacity()) < end) {
      size_t space = std::min(size_t(size), end + 2048);
      words.reserve(space);
      previous.reserve(space);
    }
    for (int t : added) {
      int i = int(words.size()), prev = -1;
      if (i) {
        auto &top = last[bucket(words.back(), t)];
        prev = top;
        top = i;
      }
      words.push_back(t);
      previous.push_back(prev);
    }
  }

  std::pair<int, std::vector<std::vector<int>>> recent(const std::vector<int> &path) const {
    if (path.size() > 16)
      throw std::invalid_argument("Expected a short speculative path");
    check(path);
    const int n = int(words.size()), past = std::min(n, 18), m = past + int(path.size());
    if (m < 2)
      return {1, {}};
    auto at = [&](int i) { return i < past ? words[n - past + i] : path[i - past]; };
    const int a = at(m - 2), b = at(m - 1);
    int seen = 0, best = 1, kept = 0;
    int starts[16], lengths[16];
    for (int i = last[bucket(a, b)]; i >= 1 && seen < 16; i = previous[i]) {
      if (words[i - 1] != a || words[i] != b)
        continue;
      ++seen;
      if (i + 1 == n)
        continue;
      int length = 2;
      while (length < m && length <= i && at(m - length - 1) == words[i - length])
        ++length;
      best = std::max(best, length);
      starts[kept] = i + 1;
      lengths[kept++] = length;
    }
    std::vector<std::vector<int>> result;
    for (int i = 0; i < kept; ++i) {
      if (lengths[i] + 1 < best)
        continue;
      auto from = words.begin() + starts[i];
      result.emplace_back(from, from + std::min(8, n - starts[i]));
    }
    return {best, std::move(result)};
  }
};
} // namespace gemma4
