#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/unordered_map.h>
#include <nanobind/stl/vector.h>
#include <mlx/mlx.h>
#include <mlx/config.h>
#include <mlx/backend/metal/metal.h>

#include <nanobind/stl/map.h>
#include <nanobind/stl/optional.h>
#include <unordered_set>
#include "cache.h"
#include "sample.h"
#if G4_TURBO
#include "dispatch.h"
#include "lean_tree.h"
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/pair.h>
#endif

namespace gemma4 {
namespace nb = nanobind;
namespace mx = mlx::core;
using mx::array;
using Arrays = std::vector<array>;

array frequencies() {
  auto exp = mx::arange(0, 128, 2, mx::float32) / array(512.f);
  return mx::concatenate({mx::power(array(1.e6f), exp), mx::full({192}, array(INFINITY))});
}

array rotate(const array &q, int offset, const array &freqs) {
  if (offset < 0 || offset + q.shape(-2) > 262144)
    throw std::invalid_argument("RoPE position outside the model context");
  if (q.shape(-1) == 512)
    return mx::fast::rope(q, 512, false, std::nullopt, 1.f, offset, freqs);
  if (q.shape(-1) == 256)
    return mx::fast::rope(q, 256, false, 10000.f, 1.f, offset);
  throw std::invalid_argument("Unsupported head size");
}

constexpr int kHidden = 5376, kWords = 262144;
using Weights = std::unordered_map<std::string, array>;
using Bits = std::unordered_map<std::string, int>;

#if G4_TURBO
// Engine creation has no consumer before the constructor returns.
// Batch only the validation barriers, retaining every exact comparison
// and its message. Array handles in checks retain their source operands
// until evaluation, even if the layer replaces the corresponding view.
struct LayoutChecks {
  Arrays ready, flight;
  std::vector<const char *> reasons, previous;
  void wait() {
    if (flight.empty())
      return;
    mx::eval(flight);
    for (size_t i = 0; i < flight.size(); ++i)
      if (!flight[i].item<bool>())
        throw std::runtime_error(previous.at(i));
    flight.clear();
    previous.clear();
  }
  void issue(bool overlap) {
    if (ready.empty())
      throw std::logic_error("Empty layer layout check");
    if (overlap)
      mx::async_eval(ready);
    wait();
    flight.swap(ready);
    previous.swap(reasons);
    if (!overlap)
      wait();
  }
};

inline void require_layout(LayoutChecks *pending, array check, const char *reason) {
  if (!pending) {
    if (!check.item<bool>())
      throw std::runtime_error(reason);
    return;
  }
  pending->ready.push_back(std::move(check));
  pending->reasons.push_back(reason);
}
#endif

struct Linear {
  array w, s, b;
  int bits;
#if G4_TURBO
  Arrays verifier, prompt;
  bool constant_panel = false, long_grid = false, append_grid = false;
  bool released = false, paired = false, gate_live = false, byte_rhs = false;
  PromptLayout layout = PromptLayout::None;
  bool uniform_down = false, prompt_pair = false, short_division = false;
  int joined_source = -1, verifier_groups = 0;
  // The prompt code layout was already reversed and checked against all
  // source words at setup. Release the persistent original code plane, not
  // its scale or bias. Recreate only the matrices actually used by a stock
  // QMM operation, inside the measured graph.
  size_t release_source() {
    if (layout == PromptLayout::None || released)
      return 0;
    auto bytes = w.nbytes();
    w = prompt.at(0);
    released = true;
    return bytes;
  }

  // Two projections can share one interleaved, invertible code plane.
  // A BF16 input outside the staged or narrow ranges still needs the
  // exact original arrays. Undo the permutation once for both halves.
  Arrays split_source() const {
    if (joined_source < 0 || !released || bits != 4 || w.shape(0) != 2 * s.shape(0))
      throw std::logic_error("Not an interleaved source");
    int n = s.shape(0);
    auto raw = arrange_prompt(w, true, true);
    auto halves = mx::split(mx::reshape(raw, {n / 16, 2, 16, -1}), 2, 1);
    for (auto &part : halves)
      part = mx::contiguous(mx::reshape(part, {n, -1}));
    return halves;
  }

  array stock_codes() const {
    if (!released)
      return w;
    if (joined_source >= 0)
      return split_source().at(joined_source);
    auto raw = arrange_prompt(w, bits == 4, true);
    if (bits != 4)
      raw = widen_codes(raw, bits, 8, true);
    return raw;
  }

  // One lossless register-fragment permutation. Metadata remains BF16.
  // W5/W6 use a reversible byte view for prompt matrix products.
  bool prepare_prompt(LayoutChecks *pending) {
    if (bits < 4 || bits > 6)
      throw std::invalid_argument("Unsupported prompt layout");
    int n = w.shape(0), groups = s.shape(1);
    bool nibble = bits == 4;
    auto codes = nibble ? w : widen_codes(w, bits, 8);
    auto packed = arrange_prompt(codes, nibble, false);
    auto restored = arrange_prompt(packed, nibble, true);
    if (!nibble)
      restored = widen_codes(restored, bits, 8, true);
    auto reorder = [&](const array &x, bool inverse) {
      mx::Shape a{n / 64, inverse ? groups : 64, inverse ? 64 : groups};
      mx::Shape b = inverse ? s.shape() : mx::Shape{groups, n};
      return mx::contiguous(mx::reshape(mx::transpose(mx::reshape(x, a), {0, 2, 1}), b));
    };
    auto gains = reorder(s, false);
    auto original = reorder(gains, true);
    auto check =
        mx::logical_and(mx::array_equal(restored, w),
                        mx::array_equal(mx::view(original, mx::uint16), mx::view(s, mx::uint16)));
    require_layout(pending, check, "Prompt projection packing mismatch");
    prompt = {packed, gains};
    // A 32 x 32 block reuses each decoded code for both 16-row
    // products. The same activation order works for Q/K/V and Gate/Up.
    const bool rows_first = n == 8192 || (!nibble && n == 16384);
    layout = nibble ? (rows_first ? PromptLayout::W4RowsFirst : PromptLayout::W4)
                    : (rows_first ? PromptLayout::BytesRowsFirst : PromptLayout::Bytes);
    return true;
  }

  bool reads(const array &x) const {
    int m = x.shape(0);
    return layout != PromptLayout::None && m >= 17 && m <= 4096 &&
           (mx::config::get("MLX_ENABLE_INT8_QMM", 0) || mx::config::get("GEMMA4_CUSTOM_A8", 0));
  }

  array project_staged(const Arrays &staged, int m) const {
    auto order = layout;
    Panel panel = Panel::Default;
    if (m == 2560 && prompt_pair) {
      order = PromptLayout::W4RowsFirst;
      panel = Panel::Interleaved;
    }
    if (constant_panel && m == 2560)
      panel = uniform_down ? Panel::FixedW4Down : Panel::FixedFFN;
    if (short_division && m >= 17 && m <= 96)
      panel = m <= 64 ? Panel::Split4 : Panel::Split2;
    else if ((append_grid && m >= 97 && m <= 512) || (long_grid && m > 512 && m < 1024))
      panel = Panel::Interleaved;
    auto out = prompt_projection(staged, prompt.at(0), prompt.at(1), b, s, order, prompt_pair, panel);
    if (out.shape(0) == m)
      return out;
    if (m > out.shape(0) || m + 16 <= out.shape(0))
      throw std::runtime_error("Incompatible live activation rows");
    return mx::slice(out, {0, 0}, {m, out.shape(1)});
  }

  void prepare_verifier(int groups, bool reuse, bool compact_rhs, LayoutChecks *pending) {
    int n = w.shape(0), rows = n, blocks = w.shape(1) / (4 * bits);
    if (!blocks || w.shape(1) % (4 * bits) || rows % 32 || bits < 4 || bits > 6)
      throw std::invalid_argument("Unexpected affine verifier layout");
    if (compact_rhs && (!reuse || groups != 4 || prompt.size() != 2 || (bits != 5 && bits != 6) ||
                        prompt[0].shape() != mx::Shape{n, s.shape(1) * 16} || n % 64))
      throw std::invalid_argument("Expected an unsigned mixed-width prompt layout");
    if (compact_rhs || (reuse && bits == 4)) {
      auto borrow = [&](const Linear &source) {
        if (source.layout == PromptLayout::None)
          throw std::invalid_argument("Prepare the prompt layout first");
        auto meta = mx::stack({source.s, source.b}, -1);
        auto packed =
            mx::contiguous(mx::transpose(mx::reshape(meta, {n / 64, 64, -1, 2}), {0, 2, 1, 3}));
        auto restored = mx::reshape(mx::transpose(packed, {0, 2, 1, 3}), meta.shape());
        require_layout(pending,
                       mx::array_equal(mx::view(restored, mx::uint16), mx::view(meta, mx::uint16)),
                       "Prompt metadata did not round-trip");
        verifier.push_back(source.prompt.at(0));
        verifier.push_back(packed);
      };
      borrow(*this);
      byte_rhs = true;
      if (compact_rhs) {
        // The prompt plane has already round-tripped to the MLX weights.
        // Keep a second compact panel without building the 128-wide one.
        auto &wide = verifier[0];
        auto compact = mixed_tiles(wide, bits, false);
        require_layout(pending, mx::array_equal(wide, mixed_tiles(compact, bits, true)),
                       "Mixed verifier byte transfer did not round-trip");
        wide = std::move(compact);
      }
      verifier_groups = groups;
      return;
    }
    auto tile32 = [&](const array &a, bool undo) {
      mx::Shape shape{rows / 32, undo ? blocks : 32, undo ? 32 : blocks, -1};
      return mx::contiguous(mx::reshape(mx::transpose(mx::reshape(a, shape), {0, 2, 1, 3}), a.shape()));
    };
    auto metadata = mx::stack({s, b}, -1);
    verifier = {tile32(w, false), tile32(metadata, false)};
    // With byte packing a lane obtains four complete low nibbles
    // from each word. Keep the high bits lossless in the same tile.
    if (bits != 4)
      verifier[0] = convert_bytes(verifier[0], bits, false);
    auto fields = mx::split(tile32(verifier[1], true), 2, 2);
    Arrays checks;
    auto verify = [&](array Linear::*field, const array &restored) {
      auto same = [&](const array &a, const array &b) {
        if (a.dtype() == mx::uint32)
          return mx::array_equal(a, b);
        return mx::array_equal(mx::view(a, mx::uint16), mx::view(b, mx::uint16));
      };
      checks.push_back(same(this->*field, restored));
    };
    auto codes = bits == 4 ? verifier[0] : convert_bytes(verifier[0], bits, true);
    verify(&Linear::w, tile32(codes, true));
    verify(&Linear::s, mx::squeeze(fields[0], 2));
    verify(&Linear::b, mx::squeeze(fields[1], 2));
    if (!pending)
      mx::eval(checks);
    for (auto &check : checks)
      require_layout(pending, check, "Verifier packing mismatch");
    verifier_groups = groups;
  }

  bool eligible(const array &x) const {
    return verifier_groups &&
           x.shape(0) >= (layout != PromptLayout::None || paired || released ? 1 : 8) &&
           x.shape(0) <= 16;
  }
  array ten(const array &x) const {
    if (gate_live && (x.shape(0) == 8 || x.shape(0) == 12))
      return fixed_gate(x, verifier);
    if (byte_rhs)
      return byte_projection(x, verifier, bits, paired, verifier_groups);
    return verify_rows(x, verifier.at(0), verifier.at(1), bits, verifier_groups);
  }

  Arrays stage_input(const array &x) const {
    if (x.shape(0) >= 1024 && x.shape(0) <= 4096 && x.shape(0) % 16 == 0)
      return first_mean(x);
    if (x.shape(0) >= 128 && x.shape(0) <= 4096)
      return stage_extension(x);
    return stage_prompt(x);
  }
#endif
  explicit Linear(const Weights &weights, const Bits &widths, const std::string &name)
      : w(weights.at(name + ".weight")), s(weights.at(name + ".scales")),
        b(weights.at(name + ".biases")), bits(widths.at(name)) {}

  array operator()(const array &x) const {
#if G4_TURBO
    if (!paired && eligible(x))
      return ten(x);
    if (reads(x))
      return project_staged(stage_input(x), x.shape(0));
    if (released)
      return mx::quantized_matmul(x, stock_codes(), s, b, true, 64, bits);
#endif
    return mx::quantized_matmul(x, w, s, b, true, 64, bits);
  }
  array lookup(const array &ids, bool scaled = true) const {
    auto rows = mx::dequantize(mx::take(w, ids, 0), mx::take(s, ids, 0), mx::take(b, ids, 0), 64, bits);
    return scaled ? rows * array(std::sqrt(float(kHidden)), mx::bfloat16) : rows;
  }
};

array norm(const array &x, const array &scale) { return mx::fast::rms_norm(x, scale, 1.e-6f); }

array geglu(const array &gate, const array &up) {
  static auto apply = mx::compile(
      [](const Arrays &inputs) -> Arrays {
        auto x = inputs[0];
        auto inner = x + array(.044715f, x.dtype()) * mx::power(x, array(3, x.dtype()));
        auto factor = array(1, x.dtype()) + mx::tanh(array(.7978845608f, x.dtype()) * inner);
        return {array(.5f, x.dtype()) * x * factor * inputs[1]};
      },
      true);
  return apply({gate, up})[0];
}

array cap(const array &logits) {
  static auto apply = mx::compile(
      [](const Arrays &inputs) -> Arrays {
        array bound(30.f, inputs[0].dtype());
        return {mx::tanh(inputs[0] / bound) * bound};
      },
      true);
  return apply({logits})[0];
}

// The public profiles share one native module. The unaccelerated build
// is only for checking identical shapes. Teacher rows are used solely
// when deriving a draft in an offline process.
struct Policy {
  bool optimized, accelerated, reach, turbo;
  explicit Policy(const std::string &name)
      : optimized(name != "baseline"),
        accelerated(name == "standard" || name == "teacher" || name == "turbo"),
        reach(name == "teacher" || name == "turbo"), turbo(name == "turbo") {
#if G4_TURBO
    if (name != "check" && !accelerated)
#else
    if (name != "baseline")
#endif
      throw std::invalid_argument("Invalid profile for this native module");
  }
};
struct Lane {
  Cache *cache;
  int first, size;
  std::optional<array> window, positions;
  std::vector<int> branch;
  Lane(Cache *cache, int first, int n, const Policy &policy) : cache(cache), first(first), size(n) {
    int visible = std::min(kWindow - 1, cache->offset);
    if (!policy.optimized && n > 1 && visible + n > kWindow) {
      auto key = mx::arange(visible + n);
      auto query = mx::expand_dims(mx::arange(visible, visible + n), 1);
      window = mx::logical_and(mx::greater_equal(query, key), mx::less(query, key + array(kWindow)));
    }
  }

  void use_tree(const std::vector<int> &parents) {
    if (parents.empty() || int(parents.size()) != size || size > 16 || parents[0] != -1)
      throw std::invalid_argument("Invalid verification tree root or length");
    std::vector<int> offsets;
    for (int i = 0; i < size; ++i) {
      int parent = parents[i];
      if (i && (parent < 0 || parent >= i))
        throw std::invalid_argument("Tree parents must precede children");
      int depth = i ? (branch[parent] >> 16) + 1 : 0;
      int mask = (1 << i) | (i ? branch[parent] & 65535 : 0);
      branch.push_back((depth << 16) | mask);
      offsets.push_back(cache->offset + depth);
    }
    positions = array(offsets.begin(), {size}, mx::int32);
  }

  array heads(const array &input, int count, int dim) const {
    auto rows =
        input.shape(0) == size ? input : mx::slice(input, {first, 0}, {first + size, input.shape(1)});
    return mx::reshape(rows, {1, size, count, dim});
  }
};

#if G4_TURBO
// One unsealed cross-attention over an exact prefix and a private suffix.
// One or two Q rows use the learned K scale directly.
inline array combine_attention(const std::vector<Arrays> &planes, const array *scale) {
  if (planes.size() != 1 || !scale)
    throw std::invalid_argument("Expected one draft context");
  const auto &p = planes[0];
  bool split = p.size() == 5;
  return paged_attention(p[0], p[1], p[2], split ? p[3] : p[1], split ? p[4] : p[2], split, {}, true,
                         D512::Plain, scale);
}
// A cold read is encoded once, before the stable and the open chat
// states fork. Only complete historical partitions can become immutable.
// Keep the pending marker and at least one committed row in the live part.
inline Arrays seal_global(Cache &cache, int recent, int pending, const Arrays &norms) {
  if (norms.size() != kLayers / 6 || recent != 512 || pending < 0 || pending > cache.offset ||
      !cache.parents.empty() || !cache.linear.value_or(false))
    throw std::invalid_argument("Invalid shared KV boundary");
  int cut = (cache.offset - pending - recent) / 512 * 512;
  if (cut < 512 || cache.sealed_kind || cache.segmented)
    return {};
  for (int j = 10; j < 2 * kLayers; ++j)
    if (!local(j / 2)) {
      const auto &plane = cache.pages[j];
      if (plane.prefix || plane.gains || !plane.data || plane.used != cache.offset ||
          plane.data->shape(2) < plane.used || !global_plane(*plane.data, mx::bfloat16))
        throw std::logic_error("Incomplete global history");
    }
  Arrays ready;
  for (int i = 5; i < kLayers; i += 6) {
    auto &key = cache.pages[2 * i];
    auto &value = cache.pages[2 * i + 1];
    auto packed = both_store(span(*key.data, 0, cut), span(*value.data, 0, cut), norms.at(i / 6));
    for (int j = 0; j < 2; ++j) {
      auto &plane = cache.pages[2 * i + j];
      plane.prefix = packed[j];
      plane.gains = packed[j + 2];
      plane.data = mx::contiguous(span(*plane.data, cut, plane.used));
      plane.used -= cut;
      ready.push_back(*plane.data);
    }
    ready.insert(ready.end(), packed.begin(), packed.end());
  }
  cache.segmented = true;
  cache.sealed_kind = 8;
  return ready;
}

#endif

struct Layer {
  int index;
  bool sliding;
  Linear q, o, gate, up, down;
  Linear k;
  std::optional<Linear> v;
  array q_norm, k_norm, input, post, pre_ff, post_ff, scalar;

  Layer(const Weights &w, const Bits &bits, int i, std::string prefix)
      : index(i), sliding(local(i)), q(w, bits, prefix + "self_attn.q_proj"),
        o(w, bits, prefix + "self_attn.o_proj"), gate(w, bits, prefix + "mlp.gate_proj"),
        up(w, bits, prefix + "mlp.up_proj"), down(w, bits, prefix + "mlp.down_proj"),
        k(w, bits, prefix + "self_attn.k_proj"), q_norm(w.at(prefix + "self_attn.q_norm.weight")),
        k_norm(w.at(prefix + "self_attn.k_norm.weight")), input(w.at(prefix + "input_layernorm.weight")),
        post(w.at(prefix + "post_attention_layernorm.weight")),
        pre_ff(w.at(prefix + "pre_feedforward_layernorm.weight")),
        post_ff(w.at(prefix + "post_feedforward_layernorm.weight")),
        scalar(w.at(prefix + "layer_scalar")) {
    if (sliding)
      v.emplace(w, bits, prefix + "self_attn.v_proj");
  }

#if G4_TURBO
  // This projection is only visible to long-read staging. The original
  // matrices and the separate tree/short-suffix policies remain intact.
  std::optional<Linear> prompt_gate;
  void prepare_gate(LayoutChecks *pending) {
    int n = gate.w.shape(0);
    auto interleave = [&](const array &a, const array &b) {
      if (a.shape() != b.shape() || n % 64 || a.shape(0) != n)
        throw std::invalid_argument("Gate and Up shapes must agree");
      auto out = mx::contiguous(
          mx::stack({mx::reshape(a, {n / 16, 16, -1}), mx::reshape(b, {n / 16, 16, -1})}, 1));
      auto pieces = mx::split(out, 2, 1);
      auto verify = [&](const array &mat, const array &view) {
        auto checked = mx::reshape(view, mat.shape());
        return mx::array_equal(mx::view(mat, mx::uint32), mx::view(checked, mx::uint32));
      };
      require_layout(pending, mx::logical_and(verify(a, pieces[0]), verify(b, pieces[1])),
                     "Gate/Up interleave is not reversible");
      return mx::reshape(out, {2 * n, -1});
    };
    prompt_gate.emplace(gate);
    Linear &packed = prompt_gate.value();
    packed.prompt_pair = true;
    packed.w = interleave(gate.w, up.w);
    packed.s = interleave(gate.s, up.s);
    packed.b = interleave(gate.b, up.b);
    packed.prepare_prompt(pending);
    packed.prepare_verifier(8, true, false, pending);
    gate.verifier = std::move(packed.verifier);
    gate.verifier_groups = 8;
    gate.byte_rhs = true;
    gate.paired = true;
    packed.w = packed.prompt[0];
    if (!pending)
      mx::eval(packed.s, packed.b, packed.prompt.back());
  }

  // All three projections must consume the same staged representation.
  bool stages_heads(const array &h) const {
    return q.reads(h) && k.reads(h) && (!sliding || (v && v->reads(h)));
  }

  // A private intermediate prefill lane has no observable last-layer
  // outputs. Its keys and values, including the newest row, are live.
  // Evaluate both writes before allowing the next chunk to reuse storage.
  Arrays final_cache(const array &x, const Lane &lane, const array &freqs, const Policy &policy,
                     const std::optional<array> &prepared, const Arrays &staged_heads) const {
    if (sliding || index != kLayers - 1 || lane.positions || lane.first || lane.size != x.shape(0))
      throw std::logic_error("Expected one causal final global layer");
    auto projection = [&]() -> array {
      if (!staged_heads.empty())
        return k.project_staged(staged_heads, lane.size);
      auto h = prepared ? *prepared : norm(x, input);
      if (stages_heads(h))
        return k.project_staged(q.stage_input(h), lane.size);
      return k(h);
    }();
    auto &cache = *lane.cache;
    auto head = lane.heads(projection, 4, 512);
    auto value = mx::transpose(mx::fast::rms_norm(head, std::nullopt, 1.e-6f), {0, 2, 1, 3});
    auto key = rotate(mx::transpose(norm(head, k_norm), {0, 2, 1, 3}), cache.offset, freqs);
    value =
        cache.pages[2 * index + 1].append(value, false, cache.offset, cache.reserve, policy.accelerated);
    key = cache.pages[2 * index].append(key, false, cache.offset, cache.reserve, policy.accelerated);
    return {key, value};
  }

  Arrays prompt_heads(const Arrays &staged, int rows) const {
    auto key = k.project_staged(staged, rows);
    return {q.project_staged(staged, rows), key, sliding ? v->project_staged(staged, rows) : key};
  }
#endif

  Arrays projections(const array &h) const {

#if G4_TURBO
    if (stages_heads(h))
      return prompt_heads(q.stage_input(h), h.shape(0));
#endif
    auto key = k(h);
    return {q(h), key, sliding ? (*v)(h) : key};
  }

#if G4_TURBO
  bool place_heads(Arrays &data, const Lane &lane, const array &freqs,
                   const std::vector<int> &positions) const {
    auto &cache = *lane.cache;
    auto &kp = cache.pages[2 * index];
    auto &vp = cache.pages[2 * index + 1];
    int offset = kp.used;
    if (offset != vp.used || kp.origin() != vp.origin() ||
        (!sliding && cache.offset != kp.origin() + offset))
      throw std::runtime_error("Inconsistent KV state at head placement");
    if (!kp.data || !vp.data || kp.data->shape() != vp.data->shape() ||
        offset + lane.size > kp.data->shape(2))
      return false;
    auto out = store_heads(data[0], data[1], data[2], q_norm, k_norm, freqs, positions, sliding,
                           *kp.data, *vp.data, offset);
    kp.data = out[1];
    vp.data = out[2];
    kp.used = vp.used = offset + lane.size;
    if (sliding)
      kp.cursor = vp.cursor = kp.used;
    int first = sliding ? std::max(0, offset - (kWindow - 1)) : 0;
    data = {out[0], span(out[1], first, kp.used), span(out[2], first, vp.used)};
    return true;
  }
#endif

  array attend(const Lane &lane, const array &queries, const array &keys, const array &values,
               const array &freqs, const Policy &policy, bool normalized, bool installed = false,
               int closing = 0) const {
    auto &cache = *lane.cache;
    int head = sliding ? 256 : 512, kv = sliding ? 16 : 4;
    auto prep = [&](const array &x) {
      if (lane.positions) {
        auto flat = mx::reshape(x, {lane.size, x.shape(2), 1, head});
        auto rotated =
            sliding ? mx::fast::rope(flat, head, false, 10000.f, 1.f, *lane.positions)
                    : mx::fast::rope(flat, head, false, std::nullopt, 1.f, *lane.positions, freqs);
        return mx::transpose(mx::reshape(rotated, x.shape()), {0, 2, 1, 3});
      }
      return rotate(mx::transpose(x, {0, 2, 1, 3}), cache.offset, freqs);
    };
    auto qh = lane.heads(queries, 32, head);
    auto query = normalized ? mx::transpose(qh, {0, 2, 1, 3}) : prep(norm(qh, q_norm));
    auto value = values;
    if (!installed) {
      auto vh = lane.heads(values, kv, head);
      value =
          mx::transpose(normalized ? vh : mx::fast::rms_norm(vh, std::nullopt, 1.e-6f), {0, 2, 1, 3});
      value = cache.pages[2 * index + 1].append(value, sliding, cache.offset, cache.reserve,
                                                policy.accelerated);
    }
#if G4_TURBO
    int step = sliding ? (lane.branch.empty() ? 256 : 128) : 512;
    bool grouped = policy.accelerated && lane.size <= 16;
#endif
    auto key = keys;
    if (!installed) {
      auto kh = lane.heads(keys, kv, head);
      key = normalized ? mx::transpose(kh, {0, 2, 1, 3}) : prep(norm(kh, k_norm));
      key = cache.pages[2 * index].append(key, sliding, cache.offset, cache.reserve, policy.accelerated);
    }
#if G4_TURBO
    // Joint registration needs at most the last 17 outputs. All K/V,
    // positions and phase choices retain their full-block coordinates.
    // The causal D512 kernels anchor the last query to the last key.
    auto tail_queries = [&]() {
      if (!closing)
        return query;
      int skip = (lane.size - 17) / 32 * 32;
      return mx::contiguous(mx::slice(query, {0, 0, skip, 0}, {1, 32, lane.size, 512}));
    };
    if (sliding && lane.branch.empty() && lane.size >= 34 && lane.size <= 4096 && policy.accelerated &&
        key.shape(2) == lane.size + std::min(kWindow - 1, cache.offset)) {
      // Read the exact chronological range already prepared by the cache.
      // The immutable source and its BF16 tail are never overwritten.
      auto result = window_read(query, key, value, lane.size < 1024 ? 2 : 4, true);
      return result;
    }
    if (!sliding && cache.sealed_kind) {
      auto &k = cache.pages[2 * index];
      auto &v = cache.pages[2 * index + 1];
      if (grouped) {
        auto reader = policy.turbo ? Reader::Turbo : policy.reach ? Reader::Teacher : Reader::Target;
        if (!k.gains || !v.gains)
          throw std::logic_error("Missing sealed KV scales");
        return stored_attention(query, key, value, *k.prefix, *v.prefix, *k.gains, *v.gains, lane.branch,
                                reader);
      }

      if (lane.size < 1024) {
        // Direct reads from shared INT8 KV for short appended history.

        // At normal conversation lengths choose the number of partitions
        // by the live query count. Otherwise use a short or direct append.
        int m = lane.size, cut = k.prefix->shape(2);
        auto tile = ((m >= 33 && m <= 112) || (m >= 161 && m <= 256)) ? D512::Append16 : D512::Append32;
        int pieces = 1;
        if (cut >= 12288 && cut <= 40960) {
          tile = policy.turbo ? D512::TurboAppend128 : D512::Append128;
          int blocks = (m + 15) / 16;
          pieces = blocks <= 4 ? 8 : blocks <= 8 ? 4 : 2;
          if (blocks % 5 == 0 && blocks <= 20)
            pieces = 1;
          if (blocks <= 3)
            pieces = blocks == 2 ? 7 : 3;
        } else if (cut >= 8192 && m <= 80) {
          tile = D512::SplitAppend;
          pieces = m <= 32 ? 4 : m <= 64 ? 16 : 2;
        }
        auto tail = tail_queries();
        auto result = dual_attention(tail, key, value, *k.prefix, *v.prefix, *k.gains, *v.gains, tile,
                                     true, pieces, lane.size - tail.shape(2));
        return result;
      }

      // For an extension of 1024 or more queries, restore only the
      // compressed region and retain independent current K and V planes.
      auto restored = both_restore(k.all_codes(), v.all_codes(), k.all_gains(), v.all_gains());
      auto pk = restored[0], pv = restored[1];
      auto result = paged_attention(query, key, value, pk, pv, true, {}, false, D512::Restored);
      return result;
    }
    if (!sliding && grouped && !lane.branch.empty()) {
      auto &pk = cache.pages[2 * index].prefix;
      auto &pv = cache.pages[2 * index + 1].prefix;
      auto result = paged_attention(query, key, value, pk ? *pk : key, pv ? *pv : value, pk.has_value(),
                                    lane.branch, false, D512::Plain);
      return result;
    }
    if (!sliding && policy.accelerated) {
      auto &pk = cache.pages[2 * index].prefix;
      auto &pv = cache.pages[2 * index + 1].prefix;
      if (pk || lane.size > 16) {
        auto tile = D512::Plain;
        if (lane.size > 16) {
          // Always compute full-range attention for long prompt blocks.
          tile = lane.size < 1024
                     ? D512::ShortPrompt
                     : (index == 5 || index == 11 || index == 29 || index == 59 ? D512::ProtectedLead
                                                                                : D512::LongPrompt);
          if (closing)
            query = tail_queries();
        }
        auto result = paged_attention(query, key, value, pk ? *pk : key, pv ? *pv : value,
                                      pk.has_value(), lane.branch, false, tile);
        return result;
      }
    }
    if (grouped) {
      auto result = grouped_kernel(query, key, value, step, lane.branch, policy.turbo);
      return result;
    }
#endif
    bool masked = sliding && lane.window.has_value();
    // Unoptimized control or tails outside the tiled window reader.
    auto output = mx::fast::scaled_dot_product_attention(
        query, key, value, 1.f, sliding && policy.optimized && lane.size > 1 ? kWindow : -1,
        masked ? "array" : (lane.size == 1 ? "" : "causal"), masked ? lane.window : std::nullopt,
        std::nullopt, false);
    return mx::reshape(mx::transpose(output, {0, 2, 1, 3}), {lane.size, 32 * head});
  }

  array forward(const array &x, const std::vector<Lane> &lanes, const array &freqs, const Policy &policy,
                const std::vector<int> &positions, std::optional<array> &prepared, const array &next,
                const Layer *upcoming, Arrays &staged_heads, int closing = 0) const {
    // With staged heads the BF16 residual x stays live for the skip
    // connection. Never project that residual in place of a norm.
    auto h = staged_heads.empty() ? (prepared ? *prepared : norm(x, input)) : x;
    Arrays qkv;
    bool normalized = false, installed = false;
#if G4_TURBO
    if (!staged_heads.empty()) {
      qkv = prompt_heads(staged_heads, x.shape(0));
      staged_heads.clear();
    } else
#endif
    {
      qkv = projections(h);
    }
#if G4_TURBO
    // A long chronological stripe can use the same pairwise norm,
    // but wants the absolute start instead of one position per node.
    // Leave joins, short appends and protected global Q alone.
    if (policy.turbo && !normalized && lanes.size() == 1 && x.shape(0) >= 512 && x.shape(0) <= 4096 &&
        positions.empty() && !lanes.front().positions && lanes.front().branch.empty()) {
      qkv = sequence_heads(qkv, q_norm, k_norm, freqs, lanes.front().cache->offset, sliding);
      normalized = true;
    }
    if (!normalized && !positions.empty()) {
      if (policy.accelerated && lanes.size() == 1 && !lanes.front().branch.empty())
        installed = place_heads(qkv, lanes.front(), freqs, positions);
      if (!installed)
        qkv = prepare_heads(qkv[0], qkv[1], qkv[2], q_norm, k_norm, freqs, positions, sliding);
      normalized = true;
    }
#endif
    Arrays outputs;
#if G4_TURBO
    bool tree = !lanes[0].branch.empty();
#endif
    for (auto &lane : lanes)
      outputs.push_back(
          attend(lane, qkv[0], qkv[1], qkv[2], freqs, policy, normalized, installed, closing));
    auto base = x;
#if G4_TURBO
    if (closing && outputs.front().shape(0) < x.shape(0)) {

      // Keep a 64-row boundary before the last 161 rows when the
      // earlier last-layer queries have no remaining consumers.
      auto &attention = outputs.front();
      int keep = x.shape(0);
      if (keep >= 225)
        keep -= (keep - 161) / 64 * 64;
      if (keep > attention.shape(0)) {
        auto unused = mx::zeros({keep - attention.shape(0), attention.shape(1)}, attention.dtype());
        attention = mx::concatenate({unused, attention}, 0);
      }
      if (keep < x.shape(0))
        base = mx::slice(x, {x.shape(0) - keep, 0}, {x.shape(0), kHidden});
    }
#endif
    h = o(outputs.size() == 1 ? outputs.front() : mx::concatenate(outputs, 0));
    auto residual = base;
#if G4_TURBO
    const int residual_tile = policy.accelerated && tree && base.shape(0) <= 16 ? 12 : 0;
    const int m = base.shape(0);
    const bool can_stage = policy.optimized && m >= 1024 && m <= 4096 && m % 16 == 0;
    Arrays ffn_input;
    if (policy.accelerated && can_stage && prompt_gate && prompt_gate->reads(h)) {
      auto fields = handoff(base, h, post, pre_ff, array(1.f, mx::bfloat16));
      residual = fields[0];
      ffn_input = {fields[1], fields[2], fields[3]};
    } else if (policy.optimized) {
      auto pair = pivot(base, h, post, pre_ff, array(1.f, mx::bfloat16), residual_tile);
      residual = pair[0];
      h = pair[1];
    } else
#endif
    {
      residual = base + norm(h, post);
      h = norm(residual, pre_ff);
    }
#if G4_TURBO
    if (gate.paired && gate.eligible(h)) {
      h = gate.ten(h);
    } else if (prompt_gate && prompt_gate->reads(h)) {
      auto staged = ffn_input.empty() ? gate.stage_input(h) : std::move(ffn_input);
      int rows = h.shape(0);
      h = prompt_gate->project_staged(staged, rows);
    } else
#endif
    {
#if G4_TURBO
      auto inputs = [&]() -> Arrays {
        if (gate.joined_source >= 0) {
          auto halves = gate.split_source();
          return {mx::quantized_matmul(h, halves[0], gate.s, gate.b, true, 64, 4),
                  mx::quantized_matmul(h, halves[1], up.s, up.b, true, 64, 4)};
        }
        return {gate(h), up(h)};
      }();
      auto g = inputs[0], u = inputs[1];
#else
      auto g = gate(h), u = up(h);
#endif
#if G4_TURBO
      if (policy.optimized)
        h = activation(g, u);
      else
#endif
        h = geglu(g, u);
    }
    h = down(h);
#if G4_TURBO

    if (policy.accelerated && can_stage && upcoming && upcoming->stages_heads(h)) {
      auto fields = handoff(residual, h, post_ff, next, scalar);
      prepared.reset();
      staged_heads = {fields[1], fields[2], fields[3]};
      return fields[0];
    }
    if (policy.optimized && index + 1 < kLayers) {
      auto pair = pivot(residual, h, post_ff, next, scalar, residual_tile);
      prepared = pair[1];
      return pair[0];
    }
#endif
    auto result = (residual + norm(h, post_ff)) * scalar;
    return result;
  }
};

struct Engine {
  Policy policy;
  Linear embedding;
  array final_norm, freqs;
  std::vector<Layer> layers;

  Engine(const Weights &w, const Bits &bits, const std::string &profile)
      : policy(profile), embedding(w, bits, "embed_tokens"), final_norm(w.at("norm.weight")),
        freqs(frequencies()) {
    for (int i = 0; i < kLayers; ++i)
      layers.emplace_back(w, bits, i, "layers." + std::to_string(i) + ".");
    mx::eval(freqs);
#if G4_TURBO
    if (!policy.accelerated)
      return;
    for (auto &layer : layers)
      if (!layer.sliding)
        check_uniform(layer.k_norm);
    LayoutChecks batch;
    auto pending = policy.turbo ? &batch : nullptr;
    const bool uniform_down =
        policy.turbo && std::all_of(layers.begin(), layers.end(),
                                    [](const auto &layer) { return layer.down.bits == 4; });
    for (auto &layer : layers) {
      if (layer.gate.bits != 4 || layer.up.bits != 4)
        throw std::invalid_argument("Expected paired W4 Gate/Up");
      for (auto *matrix : {&layer.gate, &layer.up, &layer.down, &layer.q, &layer.o, &layer.k,
                           layer.v ? &*layer.v : nullptr}) {
        if (!matrix)
          continue;
        matrix->long_grid = policy.turbo;
        matrix->append_grid = matrix == &layer.gate || matrix == &layer.up || matrix == &layer.down;
        matrix->short_division = matrix == &layer.down || matrix == &layer.o;
        if (matrix != &layer.gate && matrix != &layer.up)
          matrix->prepare_prompt(pending);
      }
      layer.prepare_gate(pending);
      auto project = [&](Linear &x) {
        x.prepare_verifier(4, true, policy.turbo && x.bits != 4, pending);
      };
      project(layer.down);
      project(layer.o);
      project(layer.q);
      project(layer.k);
      if (layer.v)
        project(*layer.v);
      if (policy.turbo) {
        if (!layer.prompt_gate || layer.prompt_gate->layout != PromptLayout::W4 ||
            (layer.down.layout != PromptLayout::W4 && layer.down.layout != PromptLayout::Bytes))
          throw std::invalid_argument("Unexpected fixed prompt tiles");
        layer.prompt_gate->constant_panel = layer.down.constant_panel = true;
        if (uniform_down)
          layer.down.uniform_down = true;
        layer.gate.gate_live = true;
      }
      // Release the original codes only after constructing both reversible layouts.
      auto codes = layer.prompt_gate.value().prompt.at(0);
      if (!layer.gate.paired || codes.nbytes() != 2 * layer.gate.w.nbytes())
        throw std::runtime_error("Unverified interleaved source");
      layer.gate.w = layer.up.w = codes;
      layer.gate.joined_source = 0;
      layer.up.joined_source = 1;
      layer.gate.released = layer.up.released = true;
      for (auto *matrix : {&layer.down, &layer.q, &layer.o, &layer.k, layer.v ? &*layer.v : nullptr})
        if (matrix)
          matrix->release_source();
      if (pending)
        pending->issue(true);
    }
    if (pending)
      pending->wait();
    embedding.prepare_verifier(8, false, false, nullptr);
#endif
  }

  // The four-layer assistant uses only the last local and full KV pairs
  // of the confirmed target prefix. Never export reserved or rejected rows.
  Arrays assistant_kv(const Cache &cache) { return context(cache, false); }

  Arrays context(const Cache &cache, bool direct) {
    if (!cache.offset || (cache.sealed_kind && (cache.sealed_kind != (policy.accelerated ? 8 : 0))))
      throw std::invalid_argument("Assistant needs a compatible nonempty target cache");
    auto recent = [&](int layer, int plane) {
      auto &page = cache.pages[2 * layer + plane];
      if (!page.data)
        throw std::invalid_argument("Missing KV plane");
      auto x = span(*page.data, 0, page.used);
      if (local(layer)) {
        if (page.cursor < page.used)
          x = mx::concatenate({span(x, page.cursor, page.used), span(x, 0, page.cursor)}, 2);
        return span(x, std::max(0, page.used - kWindow), page.used);
      }
      return x;
    };
    auto v = recent(59, 1);
    auto k = recent(59, 0);
    auto &pk = cache.pages[118].prefix;
    auto &pv = cache.pages[119].prefix;
    if (pk) {
      if (direct) {
        Arrays result{recent(58, 0), recent(58, 1)};
        result.insert(result.end(), {k, v, *pk, *pv});
        if (cache.sealed_kind) {
          result.push_back(cache.pages[118].gains.value());
          result.push_back(cache.pages[119].gains.value());
        }
        return result;
      }
      // Offline calibration needs the chronological views for its loss.
      Arrays restored{*pk, *pv};
#if G4_TURBO
      if (cache.sealed_kind)
        restored =
            both_restore(*pk, *pv, cache.pages[118].gains.value(), cache.pages[119].gains.value());
#endif
      k = mx::concatenate({restored[0], k}, 2);
      v = mx::concatenate({restored[1], v}, 2);
    }
    return {recent(58, 0), recent(58, 1), k, v};
  }

  // Flatten only the linear operations. Each attention uses one lane's own
  // absolute offset, local mask and history, including ragged verification.
  Arrays forward(std::vector<Cache *> caches, const std::vector<std::vector<int>> &tokens,
                 const std::string &head, const std::vector<int> &taps) {
    return run(caches, tokens, head, taps, {});
  }

  Arrays tree(Cache &cache, const std::vector<int> &tokens, const std::vector<int> &parents,
              const std::vector<int> &taps) {
    if (parents.empty() || !policy.accelerated)
      throw std::invalid_argument("Tree verification requires grouped attention");
    return run({&cache}, {tokens}, "all", taps, {parents});
  }

  Arrays run(const std::vector<Cache *> &caches, const std::vector<std::vector<int>> &tokens,
             const std::string &head, const std::vector<int> &taps,
             const std::vector<std::vector<int>> &trees, bool cache_only = false, int closing = 0) {
    if (tokens.empty() || tokens.size() != caches.size() ||
        (head != "last" && head != "all" && head != "none"))
      throw std::invalid_argument("Expected a nonempty batch and a valid output selection");
    if (cache_only && (tokens.size() != 1 || tokens[0].size() <= 32 || head != "none" || !taps.empty() ||
                       !trees.empty()))
      throw std::invalid_argument("Expected a private intermediate prefill block");
    if (closing && (closing != 3 || cache_only || tokens.size() != 1 || tokens[0].size() < 49 ||
                    tokens[0].size() > 4096 || head != "none" || taps != std::vector<int>{kLayers} ||
                    !trees.empty()))
      throw std::invalid_argument("Expected a joint closing block");
    std::unordered_set<Cache *> unique;
    std::vector<Lane> lanes;
    std::vector<int> ids, last;
    for (size_t i = 0; i < tokens.size(); ++i) {
      auto cache = caches[i];
      if (!cache || !unique.insert(cache).second || tokens[i].empty() ||
          tokens[i].size() > size_t(kLimit - cache->offset))
        throw std::invalid_argument("Invalid, shared or overflowing conversation");
      if (cache->sealed_kind && (cache->sealed_kind != (policy.accelerated ? 8 : 0)))
        throw std::invalid_argument("Wrong sealed KV policy");
      if ((cache->segmented && !policy.accelerated))
        throw std::invalid_argument("Cannot change split KV layout mid-conversation");
      if (!cache->parents.empty())
        throw std::invalid_argument("Unresolved verification tree");
      if (cache->linear && *cache->linear != policy.accelerated)
        throw std::invalid_argument("Cannot change local KV layout mid-conversation");
      for (int id : tokens[i])
        if (id < 0 || id >= kWords)
          throw std::invalid_argument("Invalid token ID");
      lanes.emplace_back(cache, ids.size(), tokens[i].size(), policy);
      if (i < trees.size())
        lanes.back().use_tree(trees[i]);
      ids.insert(ids.end(), tokens[i].begin(), tokens[i].end());
      last.push_back(ids.size() - 1);
    }
    int previous = -1;
    for (int tap : taps) {
      if (tap <= previous || tap > kLayers)
        throw std::invalid_argument("Invalid taps");
      previous = tap;
    }
    for (auto c : caches) {
      if (policy.accelerated)
        c->split_history();
      c->linear = policy.accelerated;
    }
    array h = embedding.lookup(array(ids.begin(), {int(ids.size())}, mx::int32));
    // Rows may belong to different histories or siblings in a tree.
    // Derive coordinates once, then use those same positions at every layer.
    std::vector<int> positions;
    if (policy.accelerated && ids.size() <= 16u) {
      for (auto &lane : lanes)
        for (int i = 0; i < lane.size; ++i)
          positions.push_back(lane.cache->offset + (lane.branch.empty() ? i : lane.branch[i] >> 16));
    }
    Arrays features;
    std::optional<array> prepared;
    Arrays staged_heads;
    for (const auto &layer : layers) {
#if G4_TURBO
      if (cache_only && layer.index == kLayers - 1) {
        auto writes = layer.final_cache(h, lanes[0], freqs, policy, prepared, staged_heads);
        auto &cache = *lanes[0].cache;
        cache.last_block = lanes[0].size;
        cache.offset += cache.last_block;
        return writes;
      }
#endif
      auto upcoming = layer.index + 1 < kLayers ? &layers[layer.index + 1] : nullptr;
      const auto &next = upcoming ? upcoming->input : final_norm;
      h = layer.forward(h, lanes, freqs, policy, positions, prepared, next, upcoming, staged_heads,
                        upcoming ? 0 : closing);
#if G4_TURBO
      // Start a prefix on the same MLX stream while constructing later
      // layers. This does not submit another request or an unverified ID.
      int level = layer.index + 1;
      bool submit = trees.empty() ? (level < kLayers && level % (ids.size() < 1024 ? 3 : 6) == 0)
                                  : (level == 3 && ids.size() <= 16);
      if (policy.accelerated && caches.size() == 1 && submit) {
        if (!staged_heads.empty())
          mx::async_eval(h, staged_heads[0], staged_heads[1], staged_heads[2]);
        else if (prepared)
          mx::async_eval(h, *prepared);
        else
          mx::async_eval(h);
      }
#endif
      if (features.size() < taps.size() && layer.index == taps[features.size()])
        features.push_back(h);
    }
    for (size_t i = 0; i < lanes.size(); ++i) {
      auto &lane = lanes[i];
      if (i < trees.size())
        lane.cache->parents = trees[i];
      lane.cache->last_block = lane.size;
      lane.cache->offset += lane.size;
    }
    // Tap 60 is the final normalized hidden state for the Google assistant.
    bool normalized = !taps.empty() && taps.back() == kLayers;
    if (normalized) {
      h = norm(h, final_norm);
      if (closing)
        return {mx::slice(h, {h.shape(0) - 17, 0}, {h.shape(0), kHidden})};
      features.push_back(h);
    }
    if (head == "last" && last.size() != ids.size())
      h = mx::take(h, array(last.begin(), {int(last.size())}, mx::int32), 0);
    // Return the last hidden state to force evaluation on intermediate chunks.
    if (head != "none") {
      h = cap(embedding(normalized ? h : norm(h, final_norm)));
    }
    Arrays result{h};
    if (!features.empty())
      result.push_back(features.size() == 1 ? features[0] : mx::concatenate(features, 1));
    return result;
  }
};

#if G4_TURBO
#include "assistant_core.h"
#endif

NB_MODULE(_gemma4, m) {
#if G4_TURBO
  m.def("initialize", &initialize);
  m.def("bridge", &bridge);
  m.def("activation", &activation);
  m.def("pages",
        [](const array &q, const array &k, const array &v, const array &pk, const array &pv,
           bool split) { return paged_attention(q, k, v, pk, pv, split, {}, true, D512::Plain); });
  m.def("rank_draft", &rank_draft<6>);
  m.def("rank_subset", &rank_subset);
  m.def("draw_rows", &draw_rows);
  m.def("shortlist_probabilities", &shortlist_probabilities);
  nb::class_<ConfirmedSuffix>(m, "ConfirmedSuffix")
      .def(nb::init<const std::vector<int> &>())
      .def("extend", &ConfirmedSuffix::extend);
  nb::class_<PathBudget>(m, "PathBudget")
      .def(nb::init<const std::vector<double> &, const std::vector<double> &,
                    const std::vector<double> &, const std::vector<double> &, double>());
  nb::class_<LeanTree>(m, "LeanTree")
      .def("plan", &LeanTree::plan)
      .def(nb::init<int, const std::vector<double> &, double, const std::vector<double> &>())
      .def("expand", &LeanTree::expand)
      .def("finish", &LeanTree::finish);
#endif
  m.attr("turbo") = bool(G4_TURBO);
  m.def("rope", [](const array &q, int offset) { return rotate(q, offset, frequencies()); });
  m.def("geglu", &geglu);
  m.def("softcap", &cap);
  m.def("draw", &draw);
  nb::class_<Cache>(m, "Cache")
      .def(nb::init<int>())
      .def_ro("offset", &Cache::offset)
      .def_ro("reserve", &Cache::reserve)
      .def_ro("sealed_kind", &Cache::sealed_kind)
      .def_prop_ro("sealed_rows",
                   [](const Cache &c) { return c.sealed_kind ? c.pages.at(10).origin() : 0; })
      .def("fork", &Cache::fork)
      .def_prop_ro("prefix_bytes", &Cache::prefix_bytes)
#if G4_TURBO
      .def("window_snapshot", &Cache::window_snapshot)
      .def("select", &Cache::select)
#endif
      .def("accept", &Cache::accept)
      .def_prop_ro("bytes", &Cache::bytes);
  m.def("cache_storage", &cache_storage);
#if G4_TURBO
  // Keep the GIL. Only exact builtin lists/tuples are safe for borrowed access
  // throughout the scan. A mismatching suffix still needs range checks.
  m.def("_scan_chat", [](nb::handle opened, nb::handle closed) -> Py_ssize_t {
    auto checked = [](PyObject *obj) {
      if (!PyList_CheckExact(obj) && !PyTuple_CheckExact(obj))
        throw std::invalid_argument("Expected an ID list or tuple");
      return PySequence_Fast_GET_SIZE(obj);
    };
    auto token = [](PyObject *obj) -> long {
      if (!PyLong_CheckExact(obj))
        throw std::invalid_argument("Bad token ID");
      int overflow = 0;
      auto x = PyLong_AsLongAndOverflow(obj, &overflow);
      if (overflow || x < 0 || x >= kWords)
        throw std::invalid_argument("Bad token ID");
      return x;
    };
    const auto n = checked(opened.ptr());
    const auto m = checked(closed.ptr());
    Py_ssize_t match = 0;
    for (Py_ssize_t i = 0; i < n; ++i) {
      const long x = token(PySequence_Fast_GET_ITEM(opened.ptr(), i));
      if (i == match && i < m) {
        auto y = PySequence_Fast_GET_ITEM(closed.ptr(), i);
        if (y == PySequence_Fast_GET_ITEM(opened.ptr(), i) || token(y) == x)
          ++match;
      }
    }
    return match;
  });
  m.def("_check_same_kv", &check_same_kv);
  m.def("_resume_tail", &resume_tail);
  nb::class_<AssistantCore>(m, "AssistantCore")
      .def(nb::init<Arrays, std::vector<Arrays>, bool, bool>())
      .def("_propose", &AssistantCore::propose)
      .def("step", &AssistantCore::step);
#endif
  nb::class_<Engine>(m, "Engine")
      .def(nb::init<const Weights &, const Bits &, const std::string &>())
#if G4_TURBO
      .def("combine_cross",
           [](const Engine &e, const std::vector<Arrays> &planes) {
             if (planes.empty() || planes.size() > 128)
               throw std::invalid_argument("Expected cross attention query lanes");
             for (auto &p : planes) {
               if ((p.size() != 3 && p.size() != 5) || p[0].ndim() != 4 ||
                   (p[0].shape(2) != 1 &&
                    !(e.policy.accelerated && planes.size() == 1 && p[0].shape(2) == 2)) ||
                   p[0].shape(3) != 512)
                 throw std::invalid_argument("Expected one D512 query per assistant");
             }
             return combine_attention(planes, &e.layers.back().k_norm);
           })
      .def("seal_global",
           [](const Engine &e, Cache &c, int recent, int pending) {
             Arrays norms;
             if (e.policy.accelerated)
               for (auto &layer : e.layers)
                 if (!layer.sliding)
                   norms.push_back(layer.k_norm);
             return seal_global(c, recent, pending, norms);
           })
      .def("_closing",
           [](Engine &e, Cache &cache, const std::vector<int> &tokens, int mode) {
             if (mode != 3)
               throw std::invalid_argument("Expected a closing mode");
             return e.run({&cache}, {tokens}, "none", {kLayers}, {}, false, mode);
           })
      .def("_interior",
           [](Engine &e, Cache &cache, const std::vector<int> &tokens) {
             return e.run({&cache}, {tokens}, "none", {}, {}, true);
           })
#endif
      .def("forward", &Engine::forward)
      .def("tree", &Engine::tree)
      .def("assistant_kv", &Engine::assistant_kv)
      .def("paged_kv", [](Engine &e, const Cache &c) { return e.context(c, true); })
      .def("embed", [](Engine &e, const array &ids) { return e.embedding.lookup(ids); })
      .def("project", [](Engine &e, const array &x) { return cap(e.embedding(x)); });
}
} // namespace gemma4
