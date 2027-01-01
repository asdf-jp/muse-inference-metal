#pragma once
#include "cache.h"
#include <mlx/allocator.h>
#include <mlx/primitives.h>
#include <mlx/backend/metal/metal.h>
#include <string>

// Use the very same hardware qualification as Glimmer without applying its
// ExecuTorch patches or changing either Glimmer build.
// The included Glimmer fragments open the namespace, function and lambda.
// clang-format off
#include "../glimmer/common/hardware.inc"
#include "../glimmer/common/qualify.inc"
    return p;
  }();
  return result;
}
} // namespace ox
// clang-format on

namespace gemma4 {
inline MTL::Library *library = nullptr;

inline void initialize(const std::string &file) {
  if (!ox::profile().enabled)
    throw std::runtime_error("Gemma Metal kernels require an 80-core Apple M5 Ultra with NAX");
  if (!file.ends_with(".metallib"))
    throw std::invalid_argument("Pass an explicit .metallib path");
  auto &device = mx::metal::device(mx::Device::gpu);
  library = device.get_library("gemma4", file);
}

// Each invocation is part of the MLX graph. MLX tracks read/write dependencies
// and retains the inputs until the current command buffer has finished.
struct Dispatch : mx::Primitive {
  std::string entry;
  MTL::Size grid, group;
  std::vector<int> parameters;
  Dispatch(std::string entry, MTL::Size grid, size_t threads, std::vector<int> params)
      : Primitive(mx::default_stream(mx::Device::gpu)), entry(std::move(entry)), grid(grid),
        group(threads, 1, 1), parameters(std::move(params)) {}

  const char *name() const override { return entry.c_str(); }
  void eval_cpu(const Arrays &, Arrays &) override {
    throw std::runtime_error("Metal kernel requested on CPU");
  }
  void eval_gpu(const Arrays &in, Arrays &out) override {
    if (!library)
      throw std::runtime_error("Gemma Metal library is not initialized");
    auto &d = mx::metal::device(device());
    auto &enc = mx::metal::get_command_encoder(stream());
    bool stream8 = entry.starts_with("g4_page_stream_");
    auto name = stream8 ? entry.substr(0, entry.rfind('_')) : entry;
    auto kernel = d.get_kernel(name, library);
    if (group.width > kernel->maxTotalThreadsPerThreadgroup())
      throw std::runtime_error("Metal threadgroup exceeds pipeline limit");
    enc.set_compute_pipeline_state(kernel);
    int index = 0;
    for (auto &a : in)
      enc.set_input_array(a, index++);
    for (auto &output : out) {
      output.set_data(mx::allocator::malloc(output.nbytes()));
      enc.set_output_array(output, index++);
    }
    if (entry == "g4_both_store") {
      std::vector<int> dims{in[0].shape(2)};
      for (int i = 0; i < 2; ++i) {
        const auto &x = in[i];
        if (x.strides(3) != 1 || x.strides(2) != 512 || x.strides(1) <= 0 || x.strides(1) > INT32_MAX ||
            x.strides(1) % 4 || x.offset() % 8)
          throw std::invalid_argument("Expected contiguous shared D512 rows");
        dims.push_back(int(x.strides(1) / 4));
      }
      enc.set_vector_bytes(dims, dims.size(), index);
    } else if (entry == "g4_stream_plain") {
      const auto &x = in[0];
      if (x.strides(3) != 1 || x.strides(2) % 4 || x.strides(1) % 4 || x.strides(2) <= 0 ||
          x.strides(1) <= 0 || x.strides(1) > INT32_MAX || x.strides(2) > INT32_MAX || x.offset() % 8)
        throw std::invalid_argument("Expected aligned D512 query or key rows");
      std::vector<int> strides{x.shape(2), int(x.strides(1) / 4), int(x.strides(2) / 4)};
      enc.set_vector_bytes(strides, strides.size(), index);
    } else if (entry == "g4_copy_window" || entry == "g4_resume_tail") {
      const auto &a = in[0];
      if (a.strides(3) != 1 || a.offset() % 16 || a.strides(1) % 8 || a.strides(2) % 8 ||
          a.strides(1) <= 0 || a.strides(2) <= 0)
        throw std::invalid_argument("Expected aligned local window vectors");
      auto args = parameters;
      args.push_back(int(a.strides(1) / 8));
      args.push_back(int(a.strides(2) / 8));
      enc.set_vector_bytes(args, args.size(), index);
    } else if (entry.starts_with("g4_page_")) {
      auto args = parameters;
      if (entry.starts_with("g4_page_twin_") && in[5].offset() % 8)
        throw std::invalid_argument("Unaligned BF16 scale vectors");
      const bool lead = entry == "g4_page_lead128";
      if (lead && (in.size() != 5 || args.size() != 29 || args[26] || in[4].dtype() != mx::float32 ||
                   !in[4].flags().row_contiguous || in[4].shape() != mx::Shape{args[1], 32, 514} ||
                   in[4].offset() % 16))
        throw std::invalid_argument("Invalid D512 suffix statistics");
      for (int i = 0; i < (lead ? 3 : 5); ++i) {
        auto &a = in[i];
        if (a.strides(3) != 1 || a.strides(1) % 4 || a.strides(2) % 4 || a.strides(1) <= 0 ||
            a.strides(2) <= 0 || a.offset() % 8 ||
            (i >= 1 &&
             a.strides(2) !=
                 ((stream8 || entry.starts_with("g4_page_dual_")) && i == 3 ? a.shape(3) : 512)))
          throw std::invalid_argument("Expected dense BF16 global cache rows");
        if (i < 3) {
          args[4 + 2 * i] = int(a.strides(1));
          args[5 + 2 * i] = int(a.strides(2));
        } else
          args[24 + i] = int(a.strides(1));
      }
      int recent = 0;
      if (stream8 && args.size() == 31) {
        recent = args[30];
        args.resize(29);
      }
      enc.set_vector_bytes(args, args.size(), index);
      if (stream8) {
        // Two disjoint output ranges, same logical grid and merge order.
        size_t blocks = args[26] / args[2];
        MTL::Size history(blocks, grid.height, grid.depth);
        enc.dispatch_threadgroups(history, group);
        std::string live_name =
            entry.ends_with("_cross") ? "g4_page_bytes_0_cross" : "g4_page_bytes_0_tree";
        if (recent)
          live_name = "g4_recent_" + std::to_string(recent);
        auto live = d.get_kernel(live_name, library);
        enc.set_compute_pipeline_state(live);
        int slot = 0;
        for (int j = 0; j < 7; ++j)
          enc.set_input_array(in[j], slot++);
        for (auto &x : out)
          enc.set_output_array(x, slot++);
        enc.set_vector_bytes(args, args.size(), slot);
        int slices = recent ? (args[1] + 1) / 2 : (args[1] + 3) / 4;
        enc.dispatch_threadgroups(MTL::Size(grid.width - blocks, grid.height, slices),
                                  MTL::Size(256, 1, 1));
        return;
      }
    } else if (entry.starts_with("g4_early_query_")) {
      // Transposes and sliced views receive their strides at evaluation.
      // Q is a threadgroup buffer laid out [rows,2,256].
      auto args = parameters;
      for (int i = 1; i <= 2; ++i) {
        const auto &a = in[i];
        if (a.strides(3) != 1 || a.strides(1) % 4 || a.strides(2) % 4 || a.strides(1) <= 0 ||
            a.strides(2) <= 0 || a.offset() % 8 || a.strides(1) > INT32_MAX || a.strides(2) > INT32_MAX)
          throw std::invalid_argument("Unaligned local draft KV");
        args.push_back(int(a.strides(1)));
        args.push_back(int(a.strides(2)));
      }
      args.resize(26, 0);
      enc.set_vector_bytes(args, args.size(), index);
    } else if (entry.starts_with("g4_attention_")) {
      auto args = parameters;
      bool tree = entry.starts_with("g4_attention_tree");
      if (tree)
        args.resize(4);
      for (size_t i = 0; i < 3; ++i) {
        auto &a = in[i];
        if (a.strides(3) != 1 || a.strides(1) % 4 || a.strides(2) % 4 || a.strides(1) < 0 ||
            a.strides(2) < 0 || a.offset() % 8)
          throw std::invalid_argument("Invalid attention strides");
        args.push_back(a.strides(1));
        args.push_back(a.strides(2));
      }
      if (tree)
        args.insert(args.end(), parameters.begin() + 4, parameters.end());
      args.resize(26, 0);
      enc.set_vector_bytes(args, args.size(), index);
    } else if (!parameters.empty()) {
      enc.set_vector_bytes(parameters, parameters.size(), index);
    }
    enc.dispatch_threadgroups(grid, group);
  }
};

inline Arrays dispatch(const std::string &name, const Arrays &in, std::vector<mx::Shape> shapes,
                       std::vector<mx::Dtype> types, MTL::Size grid, size_t threads,
                       std::vector<int> params = {}) {
  return array::make_arrays(std::move(shapes), types,
                            std::make_shared<Dispatch>(name, grid, threads, std::move(params)), in);
}

inline array widen_codes(const array &w, int raw, int wide, bool inverse = false) {
  int src = inverse ? wide : raw, dst = inverse ? raw : wide;
  if ((raw != 5 && raw != 6) || wide != 8 || w.ndim() != 2 || w.dtype() != mx::uint32 || !w.size() ||
      w.shape(1) % src || w.size() / src > 100000000)
    throw std::invalid_argument("Invalid unsigned affine expansion");
  int count = w.size() / src;
  return dispatch("g4_widen_" + std::to_string(src) + std::to_string(dst), {mx::contiguous(w)},
                  {{w.shape(0), w.shape(1) / src * dst}}, {mx::uint32},
                  MTL::Size((count + 127) / 128, 1, 1), 128, {count})[0];
}

inline array copy_window(const array &x, int start, int count) {
  if (x.ndim() != 4 || x.shape(0) != 1 || x.shape(1) != 16 || x.shape(3) != 256 ||
      x.dtype() != mx::bfloat16 || start < 0 || count < 1 || count > kWindow ||
      start + count > x.shape(2))
    throw std::invalid_argument("Invalid local window copy");
  return dispatch("g4_copy_window", {x}, {{1, 16, count, 256}}, {mx::bfloat16},
                  MTL::Size((count + 3) / 4, 16, 1), 128, {start, count})[0];
}

// Fork-local scratch, prepared before draft or first verification.
// Do not narrow or relocate the shared prefix. Consume the entire
// remaining causal prompt block on the private branch only.
inline Arrays resume_tail(Cache &c, int window, int suffix) {
  if (!c.forked || c.sealed_kind != 8 || c.offset < kWindow || !c.parents.empty() ||
      !c.linear.value_or(false) || (!window && !suffix) || window < 0 || window > 1024 || suffix < 0 ||
      suffix > 2048)
    throw std::invalid_argument("Expected a sealed fork with an open continuation");
  Arrays copies;
  std::vector<int> sizes;
  for (int i = 0; i < 2 * kLayers; ++i) {
    bool sliding = local(i / 2);
    auto &page = c.pages[i];
    int slack = sliding ? window : suffix;
    if (!slack)
      continue;
    int keep = sliding ? kWindow : page.used;
    int heads = sliding ? 16 : 4;
    int d = sliding ? 256 : 512;
    int n = sliding ? keep + slack : std::min(kLimit - page.origin(), ((keep + slack + 63) / 64) * 64);
    if (keep < 1 || page.used < keep || !page.data ||
        (sliding ? page.cursor != page.used : page.origin() + page.used != c.offset) || n < keep ||
        n > kLimit)
      throw std::logic_error("Unexpected continuation size");
    const auto &x = *page.data;
    if (x.ndim() != 4 || x.shape(0) != 1 || x.shape(1) != heads || x.shape(2) < page.used ||
        x.shape(2) > kLimit || x.shape(3) != d || x.dtype() != mx::bfloat16)
      throw std::logic_error("Unexpected continuation storage");
    copies.push_back(dispatch("g4_resume_tail", {x}, {{1, heads, n, d}}, {mx::bfloat16},
                              MTL::Size((n * (d / 8) + 127) / 128, heads, 1), 128,
                              {page.used - keep, keep, n, d / 8})[0]);
    sizes.push_back(keep);
  }
  size_t index = 0;
  c.last_block = 0;
  for (int i = 0; i < 2 * kLayers; ++i) {
    bool sliding = local(i / 2);
    if (!(sliding ? window : suffix))
      continue;
    auto &page = c.pages[i];
    page.data = copies[index];
    page.used = sizes[index++];
    if (sliding)
      page.cursor = page.used;
  }
  return copies;
}

// Round to the activation tile only. Each call receives the live count.
inline Arrays stage_prompt(const array &x) {
  if (x.ndim() != 2 || x.dtype() != mx::bfloat16 || !x.size() || x.shape(1) % 64 || x.shape(0) > 4096 ||
      x.shape(1) > 21504)
    throw std::invalid_argument("Expected a BF16 activation strip");
  int m = (x.shape(0) + 15) & -16, groups = x.shape(1) / 64;
  return dispatch("g4_prompt_reorder", {mx::contiguous(x)},
                  {{m, x.shape(1)}, {m, groups}, {2, m, groups}}, {mx::int8, mx::float32, mx::bfloat16},
                  MTL::Size((m * groups + 3) / 4, 1, 1), 128,
                  {m * groups, groups, x.shape(0) * groups, 0});
}

inline Arrays first_mean(const array &x) {
  if (x.ndim() != 2 || x.dtype() != mx::bfloat16 || !x.size() || x.shape(0) % 16 || x.shape(0) > 4096 ||
      x.shape(1) % 64 || x.shape(1) > 21504)
    throw std::invalid_argument("Expected an aligned BF16 rectangle");
  int m = x.shape(0), groups = x.shape(1) / 64;
  int threads = m * groups * 4;
  return dispatch("g4_first_mean_5", {mx::contiguous(x)}, {{m, x.shape(1)}, {m, groups}, {1, m, groups}},
                  {mx::int8, mx::float32, mx::bfloat16}, MTL::Size((threads + 127) / 128, 1, 1), 128,
                  {m, groups, 0, 0});
}

inline Arrays stage_extension(const array &x) {
  if (x.ndim() != 2 || x.dtype() != mx::bfloat16 || !x.size() || x.shape(0) > 4096 || x.shape(1) % 64 ||
      x.shape(1) > 21504)
    throw std::invalid_argument("Invalid short paired activation input");
  int m = (x.shape(0) + 15) & -16, groups = x.shape(1) / 64, threads = m * groups * 4;

  return dispatch(x.shape(0) % 16 ? "g4_pair_stage_tail" : "g4_pair_stage_rows", {mx::contiguous(x)},
                  {{m, x.shape(1)}, {m, groups}, {2, m, groups}}, {mx::int8, mx::float32, mx::bfloat16},
                  MTL::Size((threads + 127) / 128, 1, 1), 128,
                  {m, groups, x.shape(0) % 16 ? x.shape(0) : 0, 0});
}

inline array arrange_prompt(const array &packed, bool nibble, bool inverse) {
  const int divisor = nibble ? 8 : 16;
  if (packed.ndim() != 2 || packed.dtype() != mx::uint32 || !packed.size() || packed.shape(0) % 64 ||
      packed.shape(1) % divisor || packed.shape(0) > 262144 || packed.shape(1) > 336 * divisor)
    throw std::invalid_argument("Expected an aligned prompt weight");
  int groups = packed.shape(1) / divisor;
  return dispatch("g4_prompt_pack_" + std::to_string(nibble) + std::to_string(inverse),
                  {mx::contiguous(packed)}, {packed.shape()}, {mx::uint32},
                  MTL::Size((packed.shape(0) / 64) * groups * 2, 1, 1), 128, {groups})[0];
}

inline array mixed_tiles(const array &packed, int bits, bool inverse) {
  if ((bits != 5 && bits != 6) || packed.ndim() != 2 || packed.dtype() != mx::uint32 ||
      packed.shape(0) < 64 || packed.shape(0) > 262144 || packed.shape(0) % 64 || packed.shape(1) < 1 ||
      packed.shape(1) > 5376 || packed.shape(1) % (inverse ? 2 * bits : 16))
    throw std::invalid_argument("Expected 64x64 tiles of 5- or 6-bit codes");
  int n = packed.shape(0), k = packed.shape(1) / (inverse ? bits : 8) * 32;
  if (int64_t(n) * k > 2147483647 || k > 21504)
    throw std::invalid_argument("Invalid mixed dimensions");
  auto name = "g4_mixed_tile_" + std::to_string(bits) + std::to_string(inverse);
  return dispatch(name, {mx::contiguous(packed)}, {{n, k / 32 * (inverse ? 8 : bits)}}, {mx::uint32},
                  MTL::Size(n / 64 * (k / 64), 1, 1), 64, {})[0];
}

inline array byte_projection(const array &x, const Arrays &data, int bits, bool pair, int groups) {
  if (data.size() != 2 || bits < 4 || bits > 6 || (pair && bits != 4) || x.ndim() != 2 ||
      x.shape(0) < 1 || x.shape(0) > 16 || x.dtype() != mx::bfloat16 || x.shape(1) < 64 ||
      x.shape(1) % 64 || x.shape(1) > 21504 || groups != (pair ? 8 : 4) || data[0].ndim() != 2)
    throw std::invalid_argument("Expected a narrow BF16 by packed INT8 projection");
  int n = data[0].shape(0), m = x.shape(0), k = x.shape(1);
  if (n < 64 || n > 43008 || n % (pair ? 128 : 64) || data[0].shape(1) != k / 32 * bits ||
      data[0].dtype() != mx::uint32 || data[1].shape() != mx::Shape{n / 64, k / 64, 64, 2} ||
      data[1].dtype() != mx::bfloat16)
    throw std::invalid_argument("Invalid byte-operand layout");
  auto codes = mx::contiguous(data[0]), params = mx::contiguous(data[1]);
  auto name = "g4_rhs_0" + std::to_string(bits) + std::to_string(pair) + std::to_string(groups);
  int out = n / (pair ? 2 : 1);
  return dispatch(name, {mx::contiguous(x), codes, params}, {{m, out}}, {mx::bfloat16},
                  MTL::Size(n / 32, 1, 1), 32 * groups, {out, k / 64, m, 0})[0];
}

// Numeric values in the layout enums are the Metal host-name suffixes.
// Keep the shader ABI local to the dispatcher. The model chooses layouts
// by live dimensions and precision, without exposing kernel numbers.
enum class PromptLayout { None, Bytes = 107, BytesRowsFirst = 108, W4 = 111, W4RowsFirst = 112 };
enum class Panel { Default, Interleaved, Split2, Split4, FixedFFN, FixedW4Down };

// Gate/Up share a panel and return the GeGLU result. All prompt paths
// retain the scale and offset correction of every affine group.
inline array prompt_projection(const Arrays &x, const array &w, const array &weights, const array &b,
                               const array &s, PromptLayout layout, bool paired, Panel panel) {
  if (x.size() != 3 || x[0].ndim() != 2 || w.ndim() != 2 || layout == PromptLayout::None)
    throw std::invalid_argument("Invalid prompt tile");
  auto suffix = std::to_string(static_cast<int>(layout));
  bool rows_first = layout == PromptLayout::W4RowsFirst || layout == PromptLayout::BytesRowsFirst;
  int m = x[0].shape(0), k = x[0].shape(1), n = w.shape(0), groups = k / 64;
  bool nibble = layout == PromptLayout::W4 || layout == PromptLayout::W4RowsFirst;
  if (m < 16 || m % 16 || m > 4096 || n <= 0 || n % 64 || n > 43008 || k <= 0 || k % 64 || k > 21504 ||
      int64_t(n) * k > 2147483647 || int64_t(m) * n > 2147483647 || x[0].dtype() != mx::int8 ||
      x[1].shape() != mx::Shape{m, groups} || x[1].dtype() != mx::float32 ||
      (x[2].shape() != mx::Shape{2, m, groups} && x[2].shape() != mx::Shape{1, m, groups}) ||
      x[2].dtype() != mx::bfloat16 || w.shape(1) != k / (nibble ? 8 : 4) || w.dtype() != mx::uint32 ||
      weights.shape() != mx::Shape{groups, n} || weights.dtype() != mx::bfloat16 ||
      b.shape() != mx::Shape{n, groups} || s.shape() != b.shape() || b.dtype() != mx::bfloat16 ||
      s.dtype() != mx::bfloat16 || (paired && (k != 5376 || n != 43008 || !nibble)))
    throw std::invalid_argument("Invalid MPP prompt projection geometry");
  Arrays inputs{x[0], x[1], x[2], w, weights, b, s};
  for (auto &a : inputs)
    a = mx::contiguous(a);
  int xcount = n / 64, ycount = (m + 63) / 64;
  if (rows_first)
    std::swap(xcount, ycount);
  if (panel == Panel::FixedFFN || panel == Panel::FixedW4Down) {
    const bool fixed_down = panel == Panel::FixedW4Down;
    if (m != 2560 || (paired ? layout != PromptLayout::W4RowsFirst || fixed_down
                             : k != 21504 || n != 5376 || rows_first || (fixed_down && !nibble)))
      throw std::invalid_argument("Expected a complete 2560-row FFN prompt panel");
    auto label = "g4_fixed_ffn_" + suffix + (fixed_down ? "_4" : "_3");
    return dispatch(label, inputs, {{m, paired ? n / 2 : n}}, {mx::bfloat16},
                    MTL::Size(xcount, ycount, 1), 128, {m, n, k, paired ? 8 : groups})[0];
  }
  if (panel == Panel::Split2 || panel == Panel::Split4) {
    const int pieces = panel == Panel::Split2 ? 2 : 4;
    if (groups % 4 || groups < 4 * pieces || m > 96 || paired || rows_first)
      throw std::invalid_argument("Unexpected short append projection");
    ycount *= pieces;
    auto parts = dispatch("g4_prompt_divide_" + suffix, inputs, {{pieces, m, n}}, {mx::float32},
                          MTL::Size(xcount, ycount, 1), 128, {m, n, k, pieces});
    int count = m * n / 4;
    return dispatch("g4_read_combine", parts, {{m, n}}, {mx::bfloat16},
                    MTL::Size((count + 255) / 256, 1, 1), 256, {count, count, pieces, 0})[0];
  }
  std::string label = paired ? "g4_prompt_pair_" : "g4_prompt_";
  const bool interleaved = panel == Panel::Interleaved;
  if (interleaved)
    label += "flow1_";
  return dispatch(label + suffix, inputs, {{m, paired ? n / 2 : n}}, {mx::bfloat16},
                  MTL::Size(xcount, ycount, 1), 128, {m, n, k, interleaved ? 8 : groups})[0];
}

template <int ranks> inline Arrays rank_draft(const array &logits) {
  if (logits.ndim() != 2 || logits.shape(1) != 262144 || logits.shape(0) < 1 || logits.shape(0) > 128 ||
      logits.dtype() != mx::bfloat16)
    throw std::invalid_argument("Expected 1..128 full BF16 draft vocabulary rows");
  int n = logits.shape(0);
  std::string suffix = ranks == 16 ? "_16" : "";
  auto groups = dispatch("g4_rank_blocks" + suffix, {mx::contiguous(logits)}, {{n, 512, ranks}},
                         {mx::uint32}, MTL::Size(512, n, 1), 32);
  return dispatch("g4_rank_merge" + suffix, groups, {{n, ranks}, {n, ranks}}, {mx::int32, mx::float32},
                  MTL::Size(n, 1, 1), 512);
}

// The compact vocabulary is sorted by original ID. Use the same order
// statistics and BF16 tie handling as for a complete draft vocabulary.
inline Arrays rank_subset(const array &logits, bool wide) {
  if (logits.ndim() != 2 || logits.shape(0) < 1 || logits.shape(0) > 128 ||
      logits.dtype() != mx::bfloat16 || logits.shape(1) != 32768)
    throw std::invalid_argument("Invalid Assistant shortlist logits");
  int n = logits.shape(0), blocks = logits.shape(1) / 512, ranks = wide ? 16 : 6;
  auto parts = dispatch(wide ? "g4_rank_blocks_16" : "g4_rank_blocks", {mx::contiguous(logits)},
                        {{n, blocks, ranks}}, {mx::uint32}, MTL::Size(n * blocks, 1, 1), 32);
  return dispatch("g4_rank_subset_" + std::to_string(blocks) + "_" + std::to_string(ranks), parts,
                  {{n, ranks}, {n, ranks}}, {mx::int32, mx::float32}, MTL::Size(n, 1, 1), blocks);
}

inline array draft_pair(const array &x, const array &w, const array &s, const array &b) {
  if (x.ndim() != 2 || w.ndim() != 2 || s.ndim() != 2 || b.shape() != s.shape() ||
      x.dtype() != mx::bfloat16 || w.dtype() != mx::uint32 || s.dtype() != mx::bfloat16 ||
      b.dtype() != mx::bfloat16)
    throw std::invalid_argument("Expected a packed Assistant projection");
  int m = x.shape(0), n = w.shape(0), k = x.shape(1);
  if (m != 2 || n < 32 || n % 32 || n > 262144 || k < 512 || k % 512 || k > 16384 ||
      int64_t(n) * k > 2147483647 || w.shape(1) != k / 8 || s.shape(0) != n || s.shape(1) != k / 64)
    throw std::invalid_argument("Invalid packed Assistant shape");
  Arrays in = {mx::contiguous(x), mx::contiguous(w), mx::contiguous(s), mx::contiguous(b)};
  return dispatch("g4_draft_affine_420", in, {{m, n}}, {mx::bfloat16}, MTL::Size(n / 32, 1, 1), 256,
                  {n, k})[0];
}

// One lane owns a feature vector for every moved row of one head. Use
// MLX donation only on exclusive dense buffers. A fork or a retained view
// instead gets its own allocation and reads from the original strides.
struct Compact : mx::Primitive {
  std::vector<int> params;
  explicit Compact(std::vector<int> p)
      : Primitive(mx::default_stream(mx::Device::gpu)), params(std::move(p)) {}
  const char *name() const override { return "g4_compact"; }
  void eval_cpu(const Arrays &, Arrays &) override {
    throw std::runtime_error("Commit requires the Metal stream");
  }
  void eval_gpu(const Arrays &inputs, Arrays &outputs) override {
    const auto &x = inputs[0];
    auto &y = outputs[0];
    bool unique = x.is_donatable() && x.flags().row_contiguous && x.data_size() == x.size();
    if (unique)
      y.copy_shared_buffer(x);
    else
      y.set_data(mx::allocator::malloc(y.nbytes()));
    auto &device = mx::metal::device(mx::Device::gpu);
    auto &enc = mx::metal::get_command_encoder(stream());
    auto kernel = device.get_kernel(unique ? "g4_compact" : "g4_copy_path", library);
    enc.set_compute_pipeline_state(kernel);
    int idx = 0;
    if (!unique)
      enc.set_input_array(x, idx++);
    enc.set_output_array(y, idx++);
    auto args = params;
    for (int j : {1, 2}) {
      if (x.strides(j) < 0 || x.strides(j) % 4 || x.strides(3) != 1 || x.offset() % 8)
        throw std::invalid_argument("Invalid path commit strides");
      args.push_back(x.strides(j) / 4);
    }
    enc.set_vector_bytes(args, args.size(), idx);
    enc.dispatch_threadgroups(MTL::Size(x.shape(1), unique ? 1 : x.shape(2), 1),
                              MTL::Size(x.shape(3) / 4, 1, 1));
  }
};

inline array compact_path(const array &x, int start, int first, const std::vector<int> &path) {
  if (x.ndim() != 4 || x.dtype() != mx::bfloat16 || x.shape(0) != 1 ||
      (x.shape(3) != 512 && x.shape(3) != 256) || start < 0 || first <= 0 || first >= int(path.size()) ||
      path.size() > 16 || path.back() + start >= x.shape(2))
    throw std::invalid_argument("Invalid KV path size");
  std::vector<int> p{start, first, int(path.size()), x.shape(2), x.shape(3) / 4};
  p.insert(p.end(), path.begin(), path.end());
  p.resize(21);
  return array(x.shape(), x.dtype(), std::make_shared<Compact>(std::move(p)), {x});
}

// Split the high bits only at model load time. An independent reverse
// pass reconstructs every source word, including cross-word values.

inline array convert_bytes(const array &w, int bits, bool reverse) {
  if (w.ndim() != 2 || w.dtype() != mx::uint32 || !w.shape(0) || w.shape(0) % 32 ||
      (bits != 5 && bits != 6) || !w.shape(1) || w.shape(1) % (4 * bits))
    throw std::invalid_argument("Expected tiled verifier rows");
  return dispatch("g4_byte_ten_" + std::to_string(bits) + std::to_string(reverse), {mx::contiguous(w)},
                  {w.shape()}, {mx::uint32},
                  MTL::Size(w.shape(0) / 32 * (w.shape(1) / (4 * bits)), 1, 1), 128)[0];
}

inline array verify_rows(const array &x, const array &w, const array &meta, int bits, int groups) {
  if (x.ndim() != 2 || x.shape(0) < 1 || x.shape(0) > 16 || x.dtype() != mx::bfloat16 || w.ndim() != 2 ||
      w.dtype() != mx::uint32 || !w.shape(0) || w.shape(0) % 32 ||
      (bits == 4   ? groups != 8
       : bits == 5 ? groups != 4 && groups != 8
                   : bits != 6 || groups != 4) ||
      x.shape(1) <= 0 || x.shape(1) % 128 || w.shape(1) != x.shape(1) / 32 * bits ||
      meta.shape() != mx::Shape{w.shape(0), x.shape(1) / 64, 2} || meta.dtype() != mx::bfloat16)
    throw std::invalid_argument("Incompatible verifier dimensions or affine tile");
  int n = w.shape(0);
  auto name =
      bits == 4 ? "g4_rows_048" : "g4_narrow_0" + std::to_string(bits) + std::to_string(groups) + "4";
  return dispatch(name, {mx::contiguous(x), mx::contiguous(w), mx::contiguous(meta)}, {{x.shape(0), n}},
                  {mx::bfloat16}, MTL::Size(n / 32, 1, 1), groups * 32,
                  {n, x.shape(1) / 128, x.shape(0)})[0];
}
inline Arrays pivot(const array &x, const array &y, const array &post, const array &pre,
                    const array &scale, int mode) {
  if (x.ndim() != 2 || x.shape(1) != 5376 || x.shape() != y.shape() || post.size() != 5376 ||
      pre.size() != 5376 || scale.size() != 1)
    throw std::invalid_argument("Bad Gemma residual block");
  Arrays in{x, y, post, pre, scale};
  for (auto &a : in)
    if (a.dtype() != mx::bfloat16)
      throw std::invalid_argument("Expected BF16");
  for (auto &a : in)
    a = mx::contiguous(a);

  return dispatch(mode ? "g4_pivot_12" : "g4_bridge", in, {x.shape(), x.shape()}, {x.dtype(), x.dtype()},
                  MTL::Size(x.shape(0), 1, 1), 1024);
}

inline array fixed_gate(const array &x, const Arrays &data) {
  constexpr int n = 43008, k = 5376, out = n / 2;
  if (x.ndim() != 2 || (x.shape(0) != 8 && x.shape(0) != 12) || x.shape(1) != k ||
      x.dtype() != mx::bfloat16 || data.size() != 2 || data[0].shape() != mx::Shape{n, k / 8} ||
      data[0].dtype() != mx::uint32 || data[1].shape() != mx::Shape{n / 64, k / 64, 64, 2} ||
      data[1].dtype() != mx::bfloat16)
    throw std::invalid_argument("Invalid 64-wide FFN layout");
  int m = x.shape(0);
  auto codes = mx::contiguous(data[0]), params = mx::contiguous(data[1]);
  return dispatch("g4_width_43_" + std::to_string(m) + "_1", {mx::contiguous(x), codes, params},
                  {{m, out}}, {mx::bfloat16}, MTL::Size(n / 32, 1, 1), 256, {out, k / 64, m, 0})[0];
}

inline Arrays bridge(const array &x, const array &y, const array &post, const array &pre,
                     const array &scale) {
  return pivot(x, y, post, pre, scale, 0);
}

inline Arrays handoff(const array &x, const array &y, const array &post, const array &pre,
                      const array &scale) {
  if (x.ndim() != 2 || x.shape(1) != 5376 || x.shape(0) % 16 || !x.size() || x.shape(0) > 4096 ||
      x.shape() != y.shape() || post.size() != 5376 || pre.size() != 5376 || scale.size() != 1)
    throw std::invalid_argument("Expected 16-row residual strips of width 5376");
  Arrays in{x, y, post, pre, scale};
  for (auto &a : in) {
    if (a.dtype() != mx::bfloat16)
      throw std::invalid_argument("RMS requires BF16");
    a = mx::contiguous(a);
  }

  int m = x.shape(0);
  return dispatch("g4_handoff_202", in, {x.shape(), x.shape(), {m, 84}, {1, m, 84}},
                  {mx::bfloat16, mx::int8, mx::float32, mx::bfloat16}, MTL::Size(m, 1, 1), 512);
}
inline array activation(const array &g, const array &u) {
  if (g.shape() != u.shape() || g.dtype() != mx::bfloat16 || u.dtype() != g.dtype() || g.ndim() != 2 ||
      g.shape(1) != 21504)
    throw std::invalid_argument("Bad GeGLU inputs");
  return dispatch("g4_geglu", {mx::contiguous(g), mx::contiguous(u)}, {g.shape()}, {g.dtype()},
                  MTL::Size(g.size() / 1024, 1, 1), 256)[0];
}

inline Arrays head_inputs(const array &q, const array &k, const array &v, const array &qw,
                          const array &kw, const array &freqs, const std::vector<int> &positions,
                          bool sliding) {
  if (positions.empty() || positions.size() > 32)
    throw std::invalid_argument("Expected 1 to 32 explicit head positions");
  for (int pos : positions)
    if (pos < 0 || pos >= kLimit)
      throw std::invalid_argument("Invalid absolute RoPE position");
  int m = positions.size(), d = sliding ? 256 : 512, heads = sliding ? 16 : 4;
  if (q.shape() != mx::Shape{m, 32 * d} || k.shape() != mx::Shape{m, heads * d} ||
      v.shape() != k.shape() || qw.shape() != mx::Shape{d} || kw.shape() != qw.shape() ||
      freqs.shape() != mx::Shape{256} || freqs.dtype() != mx::float32)
    throw std::invalid_argument("Unexpected head or frequency shape");
  // Global K and V have one shared projection. Only the local V is separate.
  Arrays inputs{q, k, sliding ? v : k, qw, kw};
  for (auto &a : inputs) {
    if (a.dtype() != mx::bfloat16)
      throw std::invalid_argument("Expected BF16 head data");
    a = mx::contiguous(a);
  }
  inputs.push_back(mx::contiguous(freqs));
  return inputs;
}

inline Arrays sequence_heads(const Arrays &src, const array &qw, const array &kw, const array &freqs,
                             int start, bool local) {

  const int d = local ? 256 : 512, kv = (local ? 16 : 4) * d, n = local ? 64 : 36;
  if (src.size() != 3 || src.front().ndim() != 2 || qw.shape() != mx::Shape{d} ||
      kw.shape() != qw.shape() || freqs.dtype() != mx::float32 || freqs.shape() != mx::Shape{256})
    throw std::invalid_argument("Expected chronological heads");
  int m = src.front().shape(0);
  if (m < 1 || m > 4096 || start < 0 || start > kLimit - m || src.front().shape(1) != 32 * d ||
      src[1].shape() != mx::Shape{m, kv} || src[2].shape() != src[1].shape())
    throw std::invalid_argument("Expected up to 4096 chronological head rows");
  Arrays inputs{src[0], src[1], src[local ? 2 : 1], qw, kw};
  for (auto &a : inputs) {
    if (a.dtype() != mx::bfloat16)
      throw std::invalid_argument("Expected BF16 chronological projections and gains");
    a = mx::contiguous(a);
  }
  inputs.push_back(mx::contiguous(freqs));
  return dispatch("g4_sequence_heads_" + std::to_string(d) + "_0", inputs,
                  {{m, 32 * d}, {m, kv}, {m, kv}}, {mx::bfloat16, mx::bfloat16, mx::bfloat16},
                  MTL::Size(n, m, 1), d / 8, {start});
}

inline Arrays prepare_heads(const array &q, const array &k, const array &v, const array &qw,
                            const array &kw, const array &freqs, const std::vector<int> &positions,
                            bool sliding) {
  auto inputs = head_inputs(q, k, v, qw, kw, freqs, positions, sliding);
  int m = positions.size(), d = sliding ? 256 : 512;
  return dispatch("g4_heads_" + std::to_string(d), inputs, {q.shape(), k.shape(), k.shape()},
                  {q.dtype(), k.dtype(), k.dtype()}, MTL::Size(sliding ? 64 : 36, m, 1), d / 8,
                  positions);
}

// A multi-output primitive gives each sibling a separate input list.
// Testing is_donatable there makes every cache look shared. Acquire a
// private backing allocation for each plane before creating siblings.
// Only StoreHeads consumes this internal scratch array. No CSE, retained
// aliases, traced arrays, or bindings may expose it as another result.
struct HeadStorage : mx::Primitive {
  explicit HeadStorage() : Primitive(mx::default_stream(mx::Device::gpu)) {}
  const char *name() const override { return "g4_head_storage"; }
  void eval_cpu(const Arrays &, Arrays &) override {
    throw std::runtime_error("Head storage needs Metal");
  }
  void eval_gpu(const Arrays &inputs, Arrays &outputs) override {
    const auto &src = inputs[0];
    auto &dst = outputs[0];
    if (!src.flags().row_contiguous || src.offset() % 16)
      throw std::invalid_argument("Expected dense aligned KV storage");
    if (src.is_donatable() && src.data_size() == src.size() && !src.offset()) {
      dst.copy_shared_buffer(src);
      return;
    }
    dst.set_data(mx::allocator::malloc(dst.nbytes()));
    int vectors = dst.size() / 8;
    std::vector<int> info{vectors, vectors, 0, 0};
    auto &device = mx::metal::device(mx::Device::gpu);
    auto &enc = mx::metal::get_command_encoder(stream());
    enc.set_compute_pipeline_state(device.get_kernel("g4_preserve_kv", library));
    enc.set_input_array(src, 0);
    enc.set_output_array(dst, 1);
    enc.set_vector_bytes(info, info.size(), 2);
    enc.dispatch_threadgroups(MTL::Size((vectors + 255) / 256, 1, 1), MTL::Size(256, 1, 1));
  }
};

struct StoreHeads : mx::Primitive {
  std::vector<int> args;
  explicit StoreHeads(std::vector<int> p)
      : Primitive(mx::default_stream(mx::Device::gpu)), args(std::move(p)) {}
  const char *name() const override { return "g4_store_heads"; }
  void eval_cpu(const Arrays &, Arrays &) override {
    throw std::runtime_error("Head storage needs Metal");
  }
  void eval_gpu(const Arrays &in, Arrays &out) override {
    auto &device = mx::metal::device(mx::Device::gpu);
    auto &enc = mx::metal::get_command_encoder(stream());
    int rows = in[0].shape(0), d = in[6].shape(3);
    out[0].set_data(mx::allocator::malloc(out[0].nbytes()));
    out[1].copy_shared_buffer(in[6]);
    out[2].copy_shared_buffer(in[7]);
    std::string entry = "g4_store_heads_";
    auto kernel = device.get_kernel(entry + std::to_string(d), library);
    enc.set_compute_pipeline_state(kernel);
    for (int i = 0; i < 6; ++i)
      enc.set_input_array(in[i], i);
    for (int i = 0; i < 3; ++i)
      enc.set_output_array(out[i], i + 6);
    enc.set_vector_bytes(args, args.size(), 9);
    enc.dispatch_threadgroups(MTL::Size(d == 256 ? 64 : 36, rows, 1), MTL::Size(d / 8, 1, 1));
  }
};

inline Arrays place_projection(Arrays inputs, const std::vector<int> &positions, bool sliding,
                               const array &keys, const array &values, int at) {
  int d = sliding ? 256 : 512, n = sliding ? 16 : 4;
  if (keys.ndim() != 4 || keys.shape(0) != 1 || keys.shape(1) != n || keys.shape(3) != d ||
      keys.shape(2) > kLimit || at < 0 || at > keys.shape(2) - int(positions.size()) ||
      keys.shape() != values.shape() || keys.dtype() != mx::bfloat16 || values.dtype() != keys.dtype())
    throw std::invalid_argument("Incompatible head destination");
  // Keep the only references to the two scratch buffers in this
  // primitive. Even aliased input planes must be acquired separately.
  auto claim = [&](const array &x) {
    if (x.is_tracer())
      throw std::invalid_argument("KV placement cannot be traced");
    inputs.emplace_back(x.shape(), x.dtype(), std::make_shared<HeadStorage>(),
                        Arrays{mx::contiguous(x)});
  };
  claim(keys);
  claim(values);
  auto args = positions;
  args.resize(32, 0);
  args.push_back(keys.shape(2));
  args.push_back(at);
  return array::make_arrays({{int(positions.size()), 32 * d}, keys.shape(), values.shape()},
                            {mx::bfloat16, keys.dtype(), values.dtype()},
                            std::make_shared<StoreHeads>(std::move(args)), inputs);
}

inline Arrays store_heads(const array &q, const array &k, const array &v, const array &qw,
                          const array &kw, const array &freqs, const std::vector<int> &positions,
                          bool sliding, const array &keys, const array &values, int at) {
  return place_projection(head_inputs(q, k, v, qw, kw, freqs, positions, sliding), positions, sliding,
                          keys, values, at);
}

// Causal rows with no tiled prefix, or the local tree with its full
// ancestor bitsets. A short prefix may not fill the nine 128-key blocks.
inline array grouped_kernel(const array &q, const array &k, const array &v, int step,
                            const std::vector<int> &branch, bool keys_first) {
  if (q.ndim() != 4 || k.ndim() != 4 || v.shape() != k.shape() || q.dtype() != mx::bfloat16 ||
      k.dtype() != q.dtype() || v.dtype() != q.dtype())
    throw std::invalid_argument("Expected BF16 Gemma QKV");
  int rows = q.shape(2), d = q.shape(3), length = k.shape(2);
  int heads = d == 512 ? 4 : 16, fan = 32 / heads;
  bool tree = !branch.empty();
  if (q.shape(0) != 1 || q.shape(1) != 32 || (d != 512 && d != 256) || k.shape(0) != 1 ||
      k.shape(1) != heads || k.shape(3) != d || rows < 1 || rows > 16 || length < rows ||
      length > kLimit || (d == 256 && length > kWindow + rows - 1) ||
      (tree && (d != 256 || int(branch.size()) != rows)) || step != (tree ? 128 : d))
    throw std::invalid_argument("Unsupported grouped attention geometry");
  int parts = (length + step - 1) / step;
  std::string suffix = std::to_string(d);
  std::vector<int> params{length, rows, step, parts};
  params.insert(params.end(), branch.begin(), branch.end());
  bool half = tree && rows > 8;
  std::string name = "g4_attention_" + suffix;
  if (tree) {
    name = half ? "g4_attention_tree_256_27" : "g4_attention_tree_256_13";
    if (keys_first && half && length == 1023 + rows)
      name = "g4_attention_tree_keys_first_64";
  }
  auto partials = dispatch(name, {q, k, v}, {{parts, rows * 32, d}, {parts, rows * 32, 2}},
                           {half ? mx::float16 : mx::float32, mx::float32},
                           MTL::Size(parts, heads, tree ? 1 : (rows * fan + 15) / 16),
                           tree ? (half ? 256 : 128) : d / 4, params);
  params.resize(26, 0);
  return dispatch(half ? "g4_merge_window_half" : "g4_merge_" + suffix, partials, {{rows, 32 * d}},
                  {mx::bfloat16}, MTL::Size(rows * 32, 1, 1), d / 4, params)[0];
}

inline bool global_plane(const array &a, mx::Dtype dtype) {
  return a.ndim() == 4 && a.shape(0) == 1 && a.shape(1) == 4 && a.shape(2) > 0 && a.shape(2) <= kLimit &&
         a.shape(3) == 512 && a.dtype() == dtype;
}

inline void check_bytes(const array &x, const array &scale) {
  if (!global_plane(x, mx::int8) || x.shape(2) % 512 || !x.flags().row_contiguous || x.offset() % 16 ||
      scale.shape() != mx::Shape{4, x.shape(2)} || scale.dtype() != mx::float32 ||
      !scale.flags().row_contiguous || scale.offset() % 16)
    throw std::invalid_argument("Invalid sealed KV geometry or pitches");
}

inline void check_uniform(const array &w) {
  if (w.shape() != mx::Shape{512} || w.dtype() != mx::bfloat16 ||
      !mx::all(mx::logical_and(mx::equal(w, mx::slice(w, {0}, {1})),
                               mx::logical_and(mx::greater(w, array(0.f)), mx::isfinite(w))))
           .item<bool>())
    throw std::invalid_argument("Shared INT8 history requires a uniform positive full K norm");
}

inline Arrays both_store(const array &k, const array &v, const array &weight) {
  if (!global_plane(k, mx::bfloat16) || k.shape() != v.shape() || k.dtype() != v.dtype() ||
      k.shape(2) % 512 || weight.dtype() != mx::bfloat16 || weight.shape() != mx::Shape{512})
    throw std::invalid_argument("Expected a pair of global planes and a checked scalar K norm");
  int n = k.shape(2);
  return dispatch("g4_both_store", {k, v, mx::contiguous(weight)},
                  {{1, 4, n, 128}, v.shape(), {4, n}, {4, n}},
                  {mx::int8, mx::int8, mx::float32, mx::float32}, MTL::Size(n, 1, 1), 128);
}

inline void check_both(const array &k, const array &v, const array &ks, const array &vs) {
  check_bytes(v, vs);
  if (k.shape() != mx::Shape{1, 4, v.shape(2), 128} || k.dtype() != mx::int8 ||
      !k.flags().row_contiguous || k.offset() % 16 || ks.shape() != vs.shape() ||
      ks.dtype() != mx::float32 || !ks.flags().row_contiguous || ks.offset() % 16)
    throw std::invalid_argument("Incompatible shared K/V operands");
}

inline Arrays both_restore(const array &k, const array &v, const array &ks, const array &vs) {
  check_both(k, v, ks, vs);
  int n = k.shape(2);
  return dispatch("g4_both_restore", {k, v, ks, vs}, {v.shape(), v.shape()},
                  {mx::bfloat16, mx::bfloat16}, MTL::Size(n, 1, 1), 128, {n});
}

// Shared INT8 prefix followed by the original BF16 suffix. The two
// dispatches write disjoint partials ordered by the original key positions.
// The sealed prefix has a single storage format. Select the reader
// independently of the marker and merge policy for the BF16 suffix.
enum class Reader { Target, Teacher, Turbo, Assistant, TurboAssistant };

inline array stored_attention(const array &q, const array &k, const array &v, const array &pk,
                              const array &pv, const array &ks, const array &vs,
                              const std::vector<int> &path, Reader reader) {
  const bool cross = reader == Reader::Assistant || reader == Reader::TurboAssistant;
  check_both(pk, pv, ks, vs);
  if (q.ndim() != 4 || q.shape(0) != 1 || q.shape(1) != 32 || q.shape(3) != 512 ||
      q.dtype() != mx::bfloat16 || q.shape(2) < 1 || q.shape(2) > 16 || !global_plane(k, mx::bfloat16) ||
      k.shape() != v.shape() || v.dtype() != mx::bfloat16)
    throw std::invalid_argument("Invalid stored attention geometry");
  int cut = pk.shape(2), step = 256;
  int length = cut + k.shape(2), rows = q.shape(2), parts = (length + step - 1) / step;
  if (cut % 512 || length > kLimit || (!cross && k.shape(2) < rows) ||
      (!path.empty() && (int(path.size()) != rows || cross)))
    throw std::invalid_argument("Invalid sealed prefix split or tree");
  std::vector<int> args{length, rows, step, parts};
  args.resize(29);
  for (int i = 0; i < rows; ++i)
    args[10 + i] = path.empty() ? (i << 16) | ((1 << (i + 1)) - 1) : path[i];
  args[26] = cut;
  // These are names in four8.msl (compact) and block128.msl. Two or
  // four adjacent queries share the same keys in each 256-position strip.
  bool compact = true;
  int width = rows <= 2 ? 2 : 4;
  const char *strip = width == 2 ? "36" : "26";
  const char *merge = cross ? "g4_join_window_8" : "g4_join_window_4";
  int threads = 128;
  if (reader == Reader::TurboAssistant) {
    if (rows > 3)
      throw std::invalid_argument("Expected one to three draft queries");
    compact = false;
    strip = width == 2 ? "156" : "251";
    merge = "g4_finish_tree_1";
  } else if (!cross && rows > 2 && !path.empty()) {
    compact = false;
    width = (rows + 1) % 4 >= 2 ? 2 : 4;
    strip = width == 2                  ? "156"
            : reader == Reader::Target  ? "157"
            : reader == Reader::Teacher ? "251"
                                        : "279";
    if (reader != Reader::Target) {
      merge = "g4_finish_tree_4";
      threads = 64;
      // Up to 128 groups, assign four strips to the live suffix.
      int groups = 4 * ((rows + 1) / 2) * ((k.shape(2) + 255) / 256);
      if (groups <= 128) {
        args.resize(31);
        args[30] = 4;
      }
    }
  }
  auto encoded = dispatch("g4_stream_plain", {q}, {q.shape(), {32, rows}}, {mx::int8, mx::float32},
                          MTL::Size(rows * 8, 1, 1), 128);
  Arrays sources{q, k, v, pk, pv, ks, vs, encoded[0], encoded[1]};
  auto name = std::string("g4_page_stream_") + strip + (cross ? "_cross" : "_tree");
  auto work = dispatch(name, sources, {{parts, rows * 32, 512}, {parts, rows * 32, 2}},
                       {mx::float16, mx::float32}, MTL::Size(parts, 4, (rows + width - 1) / width),
                       width * (compact ? 64 : 128), args);
  args.resize(26);
  return dispatch(merge, work, {{rows, 16384}}, {mx::bfloat16}, MTL::Size(rows * 32, 1, 1), threads,
                  args)[0];
}

inline array window_read(const array &q, const array &k, const array &v, int tile, bool rotate) {
  auto valid = [](const array &x, int heads) {
    return x.ndim() == 4 && x.shape(0) == 1 && x.shape(1) == heads && x.shape(2) > 0 &&
           x.shape(3) == 256 && x.dtype() == mx::bfloat16;
  };
  if (!valid(q, 32) || !valid(k, 16) || !valid(v, 16) || k.shape() != v.shape() ||
      k.shape(2) < q.shape(2) || k.shape(2) - q.shape(2) > 1023 || q.shape(2) > 4096 ||
      (tile != 2 && tile != 4))
    throw std::invalid_argument("Invalid sliding-window query");
  int length = k.shape(2), rows = q.shape(2), m = (rows + 15) & -16, n = (length + 31) & -32;
  auto operands = dispatch("g4_attention_window_stage", {q, k, v},
                           {{1, 32, m, 256}, {1, 16, n, 256}, {1, 16, n, 256}, {32, m}, {16, n}},
                           {mx::int8, mx::int8, mx::bfloat16, mx::float32, mx::float32},
                           MTL::Size(4 * m + 2 * n, 1, 1), 128, {length, rows, int(rotate), 0});

  int groups = tile == 2 ? 4 : 2;
  return dispatch("g4_win256_" + std::to_string(tile), operands, {{rows, 8192}}, {mx::bfloat16},
                  MTL::Size(m / 16, 16, 1), 64 * groups, {length, rows})[0];
}

// Host-name suffixes for D512 kernels. Plain and Restored operate on
// two BF16 spans. Append kernels read INT8 history directly.
enum class D512 {
  Plain,
  Restored = 74,
  Append32 = 127,
  Append16 = 165,
  ShortPrompt = 201,
  SplitAppend = 221,
  LongPrompt = 372,
  ProtectedLead = 383,
  Append128 = 430,
  TurboAppend128 = 450,
};

// The initial read stages Q, K and V from BF16. The shorter append
// stages only the private suffix and directly consumes a shared history.
inline array dual_attention(const array &q, const array &k, const array &v, const array &pk,
                            const array &pv, const array &ks, const array &vs, D512 tile, bool split,
                            int pieces = 1, int omitted = 0) {
  bool prompt = tile == D512::ShortPrompt || tile == D512::LongPrompt || tile == D512::ProtectedLead;
  bool relay = tile == D512::Append128 || tile == D512::TurboAppend128;
  bool intervals = relay || tile == D512::SplitAppend;
  if (!prompt)
    check_both(pk, pv, ks, vs);
  if ((!prompt && ((!intervals && tile != D512::Append16 && tile != D512::Append32) || !split)) ||
      q.ndim() != 4 || q.shape(0) != 1 || q.shape(1) != 32 || q.shape(3) != 512 || q.shape(2) < 17 ||
      q.shape(2) > 4096 || q.dtype() != mx::bfloat16 || !global_plane(k, mx::bfloat16) ||
      k.shape() != v.shape() || v.dtype() != mx::bfloat16 ||
      (prompt && (!global_plane(pk, mx::bfloat16) || pk.shape() != pv.shape())) ||
      pk.dtype() != pv.dtype() || k.shape(2) < q.shape(2))
    throw std::invalid_argument("Invalid INT8 D512 tile geometry");
  int cut = split ? pk.shape(2) : 0;
  int rows = q.shape(2), length = k.shape(2) + cut;
  if (cut % 512 || length > kLimit)
    throw std::invalid_argument("Invalid INT8 boundary");
  int from = prompt ? 0 : cut;
  int m = (rows + 31) & -32, n = (length - from + 31) & -32;
  mx::Shape shape{1, 4, n, 512};
  bool logarithms = tile == D512::LongPrompt || tile == D512::ProtectedLead;
  std::vector<int> args{length - from, rows, logarithms ? 515 : prompt ? 512 : 1, (length + 511) / 512};
  args.resize(29);
  args[26] = cut - from;
  auto a = dispatch("g4_page_stage8", {q, k, v, prompt ? pk : k, prompt ? pv : v},
                    {{1, 32, m, 512}, shape, shape, {32, m}, {4, n}, {4, logarithms ? n * 2 : n}},
                    {mx::int8, mx::int8, mx::int8, mx::float32, mx::float32, mx::float32},
                    MTL::Size(8 * m + 2 * n, 1, 1), 128, args);
  args[0] = length;
  args[26] = from;
  if (prompt) {
    if (tile == D512::ProtectedLead) {
      // Accumulate the first 128 keys separately at four sensitive layers.
      auto rest = dispatch("g4_pair512_383", a, {{rows, 32, 514}}, {mx::float32},
                           MTL::Size((rows + 15) / 16, 16, 1), 512, {length, rows})[0];
      const auto &start_key = cut ? pk : k;
      const auto &start_value = cut ? pv : v;
      return dispatch("g4_page_lead128", {q, start_key, start_value, start_key, rest}, {{rows, 16384}},
                      {mx::bfloat16}, MTL::Size((rows + 31) / 32, 32, 1), 256, args)[0];
    }
    return dispatch("g4_pair512_" + std::to_string(static_cast<int>(tile)), a, {{rows, 16384}},
                    {mx::bfloat16}, MTL::Size((rows + 15) / 16, tile == D512::ShortPrompt ? 32 : 16, 1),
                    tile == D512::ShortPrompt ? 256 : 512, {length, rows})[0];
  }
  Arrays sources{a[0], a[1], a[2], pk, pv, a[3], a[4], a[5], ks, vs};
  if (intervals) {
    if (pieces < 1 || pieces > 16 || cut < pieces * (relay ? 128 : 32) || pieces * rows > 4096)
      throw std::invalid_argument("Invalid short D512 history partitions");
    args[3] = pieces;
    if (omitted < 0 || omitted > length - rows - cut)
      throw std::invalid_argument("Invalid closing query offset");
    args[10] = omitted;
    auto partials = dispatch(
        "g4_page_dual_" + std::to_string(static_cast<int>(tile)), sources, {{rows, 32, pieces, 516}},
        {mx::float32}, MTL::Size((rows + 15) / 16, relay ? 16 : 32, pieces), relay ? 512 : 128, args);
    return dispatch("g4_combine_append", partials, {{rows, 16384}}, {mx::bfloat16},
                    MTL::Size(rows * 32, 1, 1), 128, {pieces})[0];
  }
  int slices = tile == D512::Append16 ? 1 : 2, width = 16 * slices;
  return dispatch("g4_page_dual_" + std::to_string(static_cast<int>(tile)), sources, {{rows, 16384}},
                  {mx::bfloat16}, MTL::Size((rows + width - 1) / width, 32, 1), 128 * slices, args)[0];
}

// Two BF16 regions. The prefix boundary is a multiple of 512.
// Separate workspaces ensure a tree can only read its actual ancestors.
inline array paged_attention(const array &q, const array &k, const array &v, const array &pk,
                             const array &pv, bool has_prefix, const std::vector<int> &branch,
                             bool cross, D512 tile, const array *scale = nullptr) {
  if (q.ndim() != 4 || q.shape(0) != 1 || q.shape(1) != 32 || q.shape(2) < 1 || q.shape(2) > 4096 ||
      q.shape(3) != 512 || q.dtype() != mx::bfloat16 || !global_plane(k, mx::bfloat16) ||
      k.shape() != v.shape() || !global_plane(pk, mx::bfloat16) || pk.shape() != pv.shape() ||
      v.dtype() != mx::bfloat16 || pv.dtype() != mx::bfloat16)
    throw std::invalid_argument("Invalid paged global attention tensors");
  int rows = q.shape(2), cut = has_prefix ? pk.shape(2) : 0;
  int length = k.shape(2) + cut, step = 512, parts = (length + step - 1) / step;
  bool tree = !branch.empty();
  if (cut % 512 || length > kLimit || (!cross && k.shape(2) < rows) || (cross && (rows > 16 || tree)) ||
      (tree && (rows > 16 || int(branch.size()) != rows)))
    throw std::invalid_argument("Invalid paged global attention geometry");
  std::vector<int> args{length, rows, step, parts};
  args.resize(10);
  args.insert(args.end(), branch.begin(), branch.end());
  args.resize(29);
  args[26] = cut;
  Arrays inputs{q, k, v, pk, pv};
  if (rows > 16) {
    if (tile != D512::Restored)
      return dual_attention(q, k, v, pk, pv, k, v, tile, has_prefix);
    // A large extension consumes the restored shared prefix directly.
    int m = (rows + 31) & -32, n = (length + 127) & -128;
    auto qk =
        dispatch("g4_page_prepare_47", inputs, {{1, 32, m, 512}, {1, 4, n, 512}, {32, m}, {4, n}},
                 {mx::int8, mx::int8, mx::float32, mx::float32}, MTL::Size(8 * m + n, 1, 1), 128, args);
    mx::Shape shape{1, 4, n, 512};
    auto packed = dispatch("g4_page_interleave", {qk[0], qk[1], v, pk, pv}, {shape, shape},
                           {mx::int8, mx::bfloat16}, MTL::Size(n / 32, 4, 4), 128, args);
    return dispatch("g4_page_read_74", {qk[0], packed[0], packed[1], pk, pv, qk[2], qk[3]},
                    {{rows, 16384}}, {mx::bfloat16}, MTL::Size((rows + 31) / 32, 32, 1), 256, args)[0];
  }
  if (scale) {
    if (!cross || rows > 2 || scale->dtype() != mx::bfloat16 || scale->ndim() != 1 ||
        scale->size() != 512)
      throw std::invalid_argument("Invalid draft cross attention or BF16 scale");
    for (int i = 0; i < rows; ++i)
      args[10 + i] = (i << 16) | ((1 << (i + 1)) - 1);
    inputs.push_back(mx::contiguous(*scale));
  }
  auto name = scale   ? "g4_page_twin_11"
              : cross ? "g4_page_cross_7"
              : tree  ? "g4_page_tree_51"
                      : "g4_page_line";
  auto merge = cross ? "g4_join_full_8" : tree ? "g4_join_window_4" : "g4_merge_512";
  int span = cross || tree ? 4 : 2;
  auto work = dispatch(name, inputs, {{parts, rows * 32, 512}, {parts, rows * 32, 2}},
                       {tree ? mx::float16 : mx::float32, mx::float32},
                       MTL::Size(parts, 4, (rows + span - 1) / span), span * 64, args);
  args.resize(26);
  return dispatch(merge, work, {{rows, 16384}}, {mx::bfloat16}, MTL::Size(rows * 32, 1, 1), 128,
                  args)[0];
}

} // namespace gemma4
