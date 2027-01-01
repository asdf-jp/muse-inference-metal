// Gemma 4 31B local, full and Assistant cross attention.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MPPTensorOpsMatMul2d.h>
using namespace metal;
using namespace mpp::tensor_ops;

#define UNROLL _Pragma("clang loop unroll(full)")

using B = vec<bfloat, 8>;

using F = vec<float, 8>;

struct Attention {
  int length, rows, step, parts;
  int qh, qt, kh, kt, vh, vt;
  int branch[16];
};

template <bool full = false> inline B read_pair(device const bfloat *p, int r, int stride, int end) {
  bfloat4 a = full || r < end ? *reinterpret_cast<device const bfloat4 *>(p + r * stride) : bfloat4(0);
  bfloat4 b =
      full || r + 8 < end ? *reinterpret_cast<device const bfloat4 *>(p + (r + 8) * stride) : bfloat4(0);
  return B(a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w);
}

// The M5 lane layout and MMA shape are shared with the Glimmer Turbo.
// Each lane owns two rows, four columns of each 16-wide fragment.
template <bool trans> inline void product(B x, B y0, B y1, thread F &dst0, thread F &dst1) {
  constexpr auto shape =
      matmul2d_descriptor(16, 32, 16, false, trans, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape, execution_simdgroup> mm;
  auto a = mm.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto b = mm.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  using A = remove_addrspace_t<decltype(a)>;
  using W = remove_addrspace_t<decltype(b)>;
  auto d = mm.template get_destination_cooperative_tensor<A, W, float>();
  UNROLL
  for (ushort j = 0; j < 8; ++j) {
    a[j] = x[j];
    b[j] = y0[j];
    b[j + 8] = y1[j];
    d[j] = dst0[j];
    d[j + 8] = dst1[j];
  }
  mm.run(a, b, d);
  UNROLL
  for (ushort j = 0; j < 8; ++j) {
    dst0[j] = d[j];
    dst1[j] = d[j + 8];
  }
}

// A 16x32 by 32x32 PV or QK. Consecutive K panels of the right operand
// are passed in one cooperative tensor, with the same FP32 accumulators.
template <bool trans = false> inline void product32(B x, B y, B a, B b, B c, B e, thread F &p, thread F &q) {
  constexpr auto spec =
      matmul2d_descriptor(16, 32, 32, false, trans, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<spec, execution_simdgroup> mm;
  auto l = mm.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto r = mm.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  using L = remove_addrspace_t<decltype(l)>;
  using R = remove_addrspace_t<decltype(r)>;
  auto z = mm.template get_destination_cooperative_tensor<L, R, float>();
  UNROLL
  for (int j = 0; j < 8; ++j) {
    l[j] = x[j];
    l[j + 8] = y[j];
    r[j] = a[j];
    r[j + 8] = b[j];
    r[j + 16] = c[j];
    r[j + 24] = e[j];
    z[j] = p[j];
    z[j + 8] = q[j];
  }
  mm.run(l, r, z);
  UNROLL
  for (int j = 0; j < 8; ++j) {
    p[j] = z[j];
    q[j] = z[j + 8];
  }
}

inline float row_peak(float a) {
  a = max(a, simd_shuffle_xor(a, 1));
  return max(a, simd_shuffle_xor(a, 8));
}

inline float row_sum(float a) {
  a += simd_shuffle_xor(a, 1);
  return a + simd_shuffle_xor(a, 8);
}

// Split the 64 rotary pairs evenly across the four SIMD groups. Each group
// owns 16 channels, their partners at +256, and 96 nonrotating channels.
// Order Q, K and V identically and scatter the output back to natural order.
template <bool derive> inline int channel(int group, int col, int f) {
  if constexpr (!derive)
    return group * 128 + col + f * 16;
  if (f < 2)
    return group * 16 + col + f * 256;
  return 64 + (group / 2) * 256 + (group % 2) * 96 + col + (f - 2) * 16;
}

// Load both partners of two rows. V is the unweighted normalized projection.
// Round the scale multiplication in BF16 before the proportional rotation.
inline void paired_keys(device const bfloat *v, device const float *meta, int feature, int start, int end,
                        int stride, thread B &left, thread B &right) {
  float4 sa = *reinterpret_cast<device const float4 *>(meta + feature);
  float4 sb = *reinterpret_cast<device const float4 *>(meta + feature + 256);
  float4 rate = *reinterpret_cast<device const float4 *>(meta + feature + 512);
  UNROLL
  for (int t = 0; t < 2; ++t) {
    int pos = start + 8 * t;
    float4 a(0), b(0);
    if (pos < end) {
      auto data = v + pos * stride + feature;
      a = float4(bfloat4(sa * float4(*reinterpret_cast<device const bfloat4 *>(data))));
      b = float4(bfloat4(sb * float4(*reinterpret_cast<device const bfloat4 *>(data + 256))));
    }
    float4 angle = float(pos) * rate;
    float4 sine = fast::sin(angle), cosine = fast::cos(angle);
    bfloat4 x = bfloat4(fma(a, cosine, -b * sine));
    bfloat4 y = bfloat4(fma(a, sine, b * cosine));
    UNROLL
    for (int j = 0; j < 4; ++j) {
      left[t * 4 + j] = x[j];
      right[t * 4 + j] = y[j];
    }
  }
}

template <bool derive, bool full>
inline B plain_keys(device const bfloat *data, device const float *meta, int feature, int row, int stride,
                    int end) {
  B x = read_pair<full>(data + feature, row, stride, end);
  if constexpr (derive) {
    float4 w = *reinterpret_cast<device const float4 *>(meta + feature);
    UNROLL
    for (int j = 0; j < 8; ++j)
      x[j] = bfloat(float(x[j]) * w[j % 4]);
  }
  return x;
}

// A frozen prefix can store whole 32-key tiles in the same BF16 layout
// as the two cooperative input fragments. No scale or rounding is applied.
inline B frozen_pair(device const bfloat *head, int base, int f, int t, int lane) {
  return as_type<B>(
      *reinterpret_cast<device const uint4 *>(head + base * 512 + f * 512 + t * 256 + lane * 8));
}

template <int D, bool derive, bool tree, bool full, bool pipeline = false, int groups = D / 128,
          bool cross = false, bool frozen = false, typename Partial = float>
inline void grouped_block(device const bfloat *q, device const bfloat *k, device const bfloat *v,
                          device Partial *partial, device float2 *stats, constant Attention &p, uint3 tile,
                          uint simd, uint lane, threadgroup float4 (*shared)[4][32], int origin = 0,
                          int key_pitch = 0, int value_pitch = 0) {
  static_assert(!frozen || (full && D == 512 && !derive));
  static_assert(groups == 2 || groups == 4 || groups == 8);
  constexpr int fine = D / (16 * groups);
  constexpr int channels = D / groups;
  constexpr int fan = D == 512 ? 8 : 2;
  constexpr float empty = -1.e30f;
  const int kc = int(tile.x) * p.step - origin;
  const int head = tile.y;
  const int col = (lane & 1) * 4 + (lane & 8);
  const int row = ((lane >> 1) & 3) + ((lane >> 2) & 4);
  const int feature = (derive ? channel<true>(simd, col, 0) : simd * channels + col);
  const int qhead = head * fan + row % fan;
  const int first = (16 * int(tile.z) + row) / fan;
  const int pos[2] = {first, first + 8 / fan};
  const int limit = full ? kc + p.step : min(kc + p.step, p.length - origin);
  const int anchor = p.length - origin - (cross ? 0 : p.rows);
  const int qbase = qhead * p.qh;
  device const float *meta = reinterpret_cast<device const float *>(k);
  v += head * (value_pitch ? value_pitch : p.vh);
  if constexpr (derive)
    k = v;
  else
    k += head * (key_pitch ? key_pitch : p.kh);
  B input[fine];
  F value[fine];
  UNROLL
  for (int f = 0; f < fine; ++f) {
    value[f] = F(0);
    UNROLL
    for (int r = 0; r < 2; ++r) {
      const int source =
          qbase + min(pos[r], p.rows - 1) * p.qt + (derive ? channel<true>(simd, col, f) : feature + f * 16);
      auto z = *reinterpret_cast<device const bfloat4 *>(q + source);
      UNROLL
      for (int j = 0; j < 4; ++j)
        input[f][r * 4 + j] = z[j];
    }
  }
  float2 peak(empty), mass(0.f);
  for (int base = kc; base < limit; base += 32) {
    auto scratch = shared + (pipeline ? groups * ((base / 32) & 1) : 0);
    F scores[2] = {F(0), F(0)};
    if constexpr (derive) {
      B al, bl, ah, bh;
      paired_keys(v, meta, feature, base + row, limit, p.vt, al, bl);
      paired_keys(v, meta, feature, base + row + 16, limit, p.vt, ah, bh);
      product<true>(input[0], al, ah, scores[0], scores[1]);
      product<true>(input[1], bl, bh, scores[0], scores[1]);
    }
    UNROLL
    for (int f = derive ? 2 : 0; f < fine; ++f) {
      int ch = (derive ? channel<true>(simd, col, f) : feature + f * 16);
      B low = frozen ? frozen_pair(k, base, int(simd) * fine + f, 0, lane)
                     : plain_keys<derive, full>(k, meta, ch, base + row, p.kt, limit);
      B high = frozen ? frozen_pair(k, base, int(simd) * fine + f, 1, lane)
                      : plain_keys<derive, full>(k, meta, ch, base + row + 16, p.kt, limit);
      product<true>(input[f], low, high, scores[0], scores[1]);
    }

    // Join every feature slice BEFORE the one row-wise softmax.
    UNROLL
    for (int i = 0; i < 4; ++i) {
      int j = (i % 2) * 4;
      scratch[simd][i][lane] =
          float4(scores[i / 2][j], scores[i / 2][j + 1], scores[i / 2][j + 2], scores[i / 2][j + 3]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    UNROLL
    for (int i = 0; i < 4; ++i) {
      float4 sum = scratch[0][i][lane] + scratch[1][i][lane];
      if constexpr (groups >= 4)
        sum += scratch[2][i][lane] + scratch[3][i][lane];
      if constexpr (groups == 8) {
        float4 more = scratch[4][i][lane] + scratch[5][i][lane];
        more += scratch[6][i][lane] + scratch[7][i][lane];
        sum += more;
      }
      UNROLL
      for (int j = 0; j < 4; ++j)
        scores[i / 2][(i % 2) * 4 + j] = sum[j] * 1.44269504089f;
    }
    if constexpr (!pipeline)
      threadgroup_barrier(mem_flags::mem_threadgroup);

    B prob[2];
    float2 rescale;
    UNROLL
    for (int r = 0; r < 2; ++r) {
      const int end = min(anchor + pos[r] + 1, limit);
      int ancestry = tree ? p.branch[min(pos[r], p.rows - 1)] : 0;
      int depth = tree ? ancestry >> 16 : pos[r];
      const int start = D == 256 ? anchor + depth + 1 - 1024 : 0;
      float best = peak[r];
      UNROLL
      for (int t = 0; t < 2; ++t) {
        UNROLL
        for (int j = 0; j < 4; ++j) {
          if constexpr (!full) {
            int key = base + col + t * 16 + j;
            bool valid = key < end && key >= start;
            if constexpr (tree) {
              if (valid && key >= anchor)
                valid = (ancestry & (1 << (key - anchor))) != 0;
            }
            if (!valid)
              scores[t][4 * r + j] = empty;
          }
          best = max(best, scores[t][4 * r + j]);
        }
      }
      best = row_peak(best);
      rescale[r] = fast::exp2(peak[r] - best);
      peak[r] = best;
      float sum = 0.f;
      UNROLL
      for (int t = 0; t < 2; ++t) {
        UNROLL
        for (int j = 0; j < 4; ++j) {
          float s = scores[t][4 * r + j];
          float a = (!full && s == empty) ? 0.f : fast::exp2(s - best);
          sum += a;
          prob[t][4 * r + j] = bfloat(a);
        }
      }
      mass[r] = mass[r] * rescale[r] + sum;
    }
    UNROLL
    for (int f = 0; f < fine; f += 2) {
      UNROLL
      for (int j = 0; j < 8; ++j) {
        value[f][j] *= rescale[j / 4];
        value[f + 1][j] *= rescale[j / 4];
      }
      UNROLL
      for (int t = 0; t < 2; ++t) {
        int r = base + 16 * t + row;
        auto a = frozen ? frozen_pair(v, base, int(simd) * fine + f, t, lane)
                        : read_pair<full>(v + (derive ? channel<true>(simd, col, f) : feature + f * 16), r,
                                          p.vt, limit);
        auto b =
            frozen ? frozen_pair(v, base, int(simd) * fine + f + 1, t, lane)
                   : read_pair<full>(v + (derive ? channel<true>(simd, col, f + 1) : feature + (f + 1) * 16),
                                     r, p.vt, limit);
        product<false>(prob[t], a, b, value[f], value[f + 1]);
      }
    }
  }
  UNROLL
  for (int r = 0; r < 2; ++r) {
    float sum = row_sum(mass[r]);
    if (pos[r] >= p.rows)
      continue;
    int out = (int(tile.x) * p.rows + pos[r]) * 32 + qhead;
    if (feature == 0)
      stats[out] = float2(peak[r], sum);
    UNROLL
    for (int f = 0; f < fine; ++f) {
      int j = 4 * r;
      using Store = vec<Partial, 4>;
      *reinterpret_cast<device Store *>(partial + out * D +
                                        (derive ? channel<true>(simd, col, f) : feature + f * 16)) =
          Store(float4(value[f][j], value[f][j + 1], value[f][j + 2], value[f][j + 3]));
    }
  }
}

template <int D, bool derive, bool tree, int mode = 0>
kernel void grouped_attention(device const bfloat *q [[buffer(0)]], device const bfloat *k [[buffer(1)]],
                              device const bfloat *v [[buffer(2)]], device float *partial [[buffer(3)]],
                              device float2 *stats [[buffer(4)]], constant Attention &p [[buffer(5)]],
                              uint3 gid [[threadgroup_position_in_grid]],
                              uint simd [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
  // 4 uses two alternating reduction areas. 5 and 6 use 64 channels
  // per SIMD group, with one and two reduction areas respectively.
  constexpr bool pipeline = mode == 4 || mode == 6 || mode == 11 || mode == 13;
  constexpr int groups = mode == 5 || mode == 6 || mode == 14 ? 8 : mode == 12 || mode == 13 ? 4 : D / 128;
  threadgroup float4 shared[groups * (pipeline ? 2 : 1)][4][32];
  // Optionally run neighboring query groups over the same K/V partition.
  uint3 tile = (mode == 2 || mode == 3) ? gid.zyx : gid;
  if constexpr (mode >= 10) {
    // A tree of M rows reaches depth at most M-1. For every query, the
    // valid window starts no later than length-1024. A partition touching
    // either the expiry boundary or any speculative key needs full masking.
    static_assert(D == 256 && tree && !derive);
    const int start = int(tile.x) * p.step;
    if (start >= p.length - 1024 && start + p.step <= p.length - p.rows) {
      grouped_block<D, false, false, true, pipeline, groups>(q, k, v, partial, stats, p, tile, simd, lane,
                                                             shared);
      return;
    }
  } else if constexpr (mode == 1 || mode == 3 || mode >= 4) {
    // Uniform across the group, with no change to the order of the merge.
    // Only entire partitions strictly before the pending ID bypass masking.
    static_assert(D == 512 && (tree || mode == 8) && !derive);
    if ((int(tile.x) + 1) * p.step <= p.length - (mode == 8 ? 0 : p.rows)) {
      grouped_block<D, false, false, true, pipeline, groups>(q, k, v, partial, stats, p, tile, simd, lane,
                                                             shared);
      return;
    }
  }
  grouped_block<D, derive, tree, false, pipeline, groups, mode == 8>(q, k, v, partial, stats, p, tile, simd,
                                                                     lane, shared);
}

template [[host_name("g4_attention_256")]] kernel void
grouped_attention<256, false, false>(device const bfloat *, device const bfloat *, device const bfloat *,
                                     device float *, device float2 *, constant Attention &, uint3, uint,
                                     uint);
template [[host_name("g4_attention_512")]] kernel void
grouped_attention<512, false, false>(device const bfloat *, device const bfloat *, device const bfloat *,
                                     device float *, device float2 *, constant Attention &, uint3, uint,
                                     uint);
template [[host_name("g4_attention_tree_256_13")]] kernel void
grouped_attention<256, false, true, 13>(device const bfloat *, device const bfloat *, device const bfloat *,
                                        device float *, device float2 *, constant Attention &, uint3, uint,
                                        uint);

template <int D, typename T = float4>
kernel void merge_attention(device const T *partial [[buffer(0)]], device const float2 *stats [[buffer(1)]],
                            device bfloat4 *out [[buffer(2)]], constant Attention &p [[buffer(3)]],
                            uint row [[threadgroup_position_in_grid]],
                            uint channel [[thread_position_in_threadgroup]]) {
  float top = -1.e30f, sum = 0.f;
  float4 value(0.f);
  for (int b = 0; b < p.parts; ++b) {
    int i = b * p.rows * 32 + int(row);
    float2 state = stats[i];
    float next = max(top, state.x);
    float keep = fast::exp2(top - next);
    float add = fast::exp2(state.x - next);
    sum = keep * sum + add * state.y;
    value = keep * value + add * float4(partial[i * (D / 4) + channel]);
    top = next;
  }
  out[row * (D / 4) + channel] = bfloat4(value / sum);
}

template [[host_name("g4_merge_256")]] kernel void merge_attention<256>(device const float4 *,
                                                                        device const float2 *,
                                                                        device bfloat4 *,
                                                                        constant Attention &, uint, uint);
template [[host_name("g4_merge_512")]] kernel void merge_attention<512>(device const float4 *,
                                                                        device const float2 *,
                                                                        device bfloat4 *,
                                                                        constant Attention &, uint, uint);
template [[host_name("g4_merge_window_half")]] kernel void
merge_attention<256, half4>(device const half4 *, device const float2 *, device bfloat4 *,
                            constant Attention &, uint, uint);

// Four pending positions x eight heads. Retain either the baseline
// D128 reduction or the alternate D64 reduction across every partition.
template <int groups, bool frozen = false, bool cross = false>
inline void grouped_four(device const bfloat *q, device const bfloat *k, device const bfloat *v,
                         device float *partial, device float2 *stats, constant Attention &p, uint3 tile,
                         uint simd, uint lane, threadgroup float4 (*stores)[4][32], int origin, int kh,
                         int vh) {
  if ((int(tile.x) + 1) * p.step > p.length - (cross ? 0 : p.rows) || int(tile.z) * 4 + 2 >= p.rows) {
    uint3 small = uint3(tile.xy, tile.z * 2);
    if ((int(tile.x) + 1) * p.step <= p.length - (cross ? 0 : p.rows)) {
      grouped_block<512, false, false, true, false, groups, false, frozen>(
          q, k, v, partial, stats, p, small, simd, lane, stores, origin, kh, vh);
      return;
    }
    grouped_block<512, false, !cross, false, false, groups, cross>(q, k, v, partial, stats, p, small, simd,
                                                                   lane, stores, origin, kh, vh);
    if (int(tile.z) * 4 + 2 < p.rows) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      small.z += 1;
      grouped_block<512, false, !cross, false, false, groups, cross>(q, k, v, partial, stats, p, small, simd,
                                                                     lane, stores, origin, kh, vh);
    }
    return;
  }
  constexpr int C = 512 / groups, FINE = C / 16;
  const int col = (lane & 1) * 4 + (lane & 8);
  const int row = ((lane >> 1) & 3) + ((lane >> 2) & 4);
  const int ch = int(simd) * C + col;
  const int head = tile.y;
  const int qhead = head * 8 + row;
  const int fst = int(tile.z) * 4;
  const int kc = int(tile.x) * p.step - origin;
  const int limit = kc + p.step;
  const float empty = -1.e30f;
  const device bfloat *kvk = k + head * kh + ch;
  const device bfloat *kvv = v + head * vh + ch;
  B input[2][FINE];
  F acc[2][FINE];
  float2 peak[2] = {float2(empty), float2(empty)};
  float2 mass[2] = {float2(0), float2(0)};
  UNROLL
  for (int u = 0; u < 2; ++u) {
    UNROLL
    for (int f = 0; f < FINE; ++f) {
      acc[u][f] = F(0);
      UNROLL
      for (int r = 0; r < 2; ++r) {
        int pos = min(fst + 2 * u + r, p.rows - 1);
        const device bfloat *src = q + qhead * p.qh + pos * p.qt + ch + 16 * f;
        auto z = *reinterpret_cast<const device bfloat4 *>(src);
        UNROLL
        for (int j = 0; j < 4; ++j)
          input[u][f][4 * r + j] = z[j];
      }
    }
  }

  for (int base = kc; base < limit; base += 32) {
    F scores[2][2] = {{F(0), F(0)}, {F(0), F(0)}};
    UNROLL
    for (int f = 0; f < FINE; ++f) {
      B low = frozen ? frozen_pair(kvk - ch, base, int(simd) * FINE + f, 0, lane)
                     : read_pair<true>(kvk + 16 * f, base + row, p.kt, limit);
      B high = frozen ? frozen_pair(kvk - ch, base, int(simd) * FINE + f, 1, lane)
                      : read_pair<true>(kvk + 16 * f, base + row + 16, p.kt, limit);
      UNROLL
      for (int u = 0; u < 2; ++u)
        product<true>(input[u][f], low, high, scores[u][0], scores[u][1]);
    }
    UNROLL
    for (int u = 0; u < 2; ++u) {
      UNROLL
      for (int i = 0; i < 4; ++i) {
        int j = (i % 2) * 4;
        F z = scores[u][i / 2];
        stores[2 * simd + u][i][lane] = float4(z[j], z[j + 1], z[j + 2], z[j + 3]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    UNROLL
    for (int u = 0; u < 2; ++u) {
      UNROLL
      for (int i = 0; i < 4; ++i) {
        float4 z = stores[0 + u][i][lane] + stores[2 + u][i][lane];
        z += stores[4 + u][i][lane] + stores[6 + u][i][lane];
        if constexpr (groups == 8) {
          float4 other = stores[8 + u][i][lane] + stores[10 + u][i][lane];
          other += stores[12 + u][i][lane] + stores[14 + u][i][lane];
          z += other;
        }
        UNROLL
        for (int j = 0; j < 4; ++j)
          scores[u][i / 2][4 * (i % 2) + j] = z[j] * 1.44269504089f;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    B prob[2][2];
    float2 rescale[2];
    UNROLL
    for (int u = 0; u < 2; ++u) {
      UNROLL
      for (int r = 0; r < 2; ++r) {
        float best = peak[u][r];
        UNROLL
        for (int t = 0; t < 2; ++t) {
          UNROLL
          for (int j = 0; j < 4; ++j) {
            best = max(best, scores[u][t][4 * r + j]);
          }
        }
        best = row_peak(best);
        rescale[u][r] = fast::exp2(peak[u][r] - best);
        peak[u][r] = best;
        float sum = 0;
        UNROLL
        for (int t = 0; t < 2; ++t) {
          UNROLL
          for (int j = 0; j < 4; ++j) {
            float s = scores[u][t][4 * r + j];
            float a = fast::exp2(s - best);
            prob[u][t][4 * r + j] = bfloat(a);
            sum += a;
          }
        }
        mass[u][r] = mass[u][r] * rescale[u][r] + sum;
      }
    }
    UNROLL
    for (int f = 0; f < FINE; f += 2) {
      UNROLL
      for (int u = 0; u < 2; ++u) {
        UNROLL
        for (int j = 0; j < 8; ++j) {
          acc[u][f][j] *= rescale[u][j / 4];
          acc[u][f + 1][j] *= rescale[u][j / 4];
        }
      }
      UNROLL
      for (int t = 0; t < 2; ++t) {
        int r = base + 16 * t + row;
        auto a = frozen ? frozen_pair(kvv - ch, base, int(simd) * FINE + f, t, lane)
                        : read_pair<true>(kvv + 16 * f, r, p.vt, limit);
        auto b = frozen ? frozen_pair(kvv - ch, base, int(simd) * FINE + f + 1, t, lane)
                        : read_pair<true>(kvv + 16 * (f + 1), r, p.vt, limit);
        UNROLL
        for (int u = 0; u < 2; ++u)
          product<false>(prob[u][t], a, b, acc[u][f], acc[u][f + 1]);
      }
    }
  }
  UNROLL
  for (int u = 0; u < 2; ++u) {
    UNROLL
    for (int r = 0; r < 2; ++r) {
      float sum = row_sum(mass[u][r]);
      int pos = fst + u * 2 + r;
      if (pos >= p.rows)
        continue;
      int out = (int(tile.x) * p.rows + pos) * 32 + qhead;
      if (ch == 0)
        stats[out] = float2(peak[u][r], sum);
      UNROLL
      for (int f = 0; f < FINE; ++f) {
        int j = r * 4;
        F z = acc[u][f];
        *reinterpret_cast<device float4 *>(partial + out * 512 + ch + 16 * f) =
            float4(z[j], z[j + 1], z[j + 2], z[j + 3]);
      }
    }
  }
}

#include "combine.msl"

#include "score_int.msl"

#include "kv8.msl"

#include "reduce.msl"

#include "window_step.msl"

#include "keys_first.msl"

#include "pages.msl"

#include "kv8_pages.msl"

#include "late_tree.msl"

#include "causal.msl"

#include "dense.msl"

#include "stage_attention.msl"

#include "mixed.msl"

#include "pv8.msl"

#include "stream8.msl"

#include "both8.msl"

#include "four8.msl"

#include "block128.msl"

#include "window_read.msl"

#include "draft_window.msl"

#include "byte_read.msl"

#include "two_panels.msl"

#include "relay128.msl"

#include "append128.msl"

#include "twins.msl"
