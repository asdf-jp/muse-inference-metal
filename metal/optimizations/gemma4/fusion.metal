// Gemma 4 31B projections, norms, draft and KV writes.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MPPTensorOpsMatMul2d.h>
using namespace metal;
using namespace mpp::tensor_ops;

inline float squared(float s, bfloat4 v) {
  for (ushort i = 0; i < 4; ++i)
    s += float(v[i]) * float(v[i]);
  return s;
}

inline float inverse(float partial, threadgroup float *scratch, uint lane, uint sg) {
  float subtotal = simd_sum(partial);
  if (lane == 0)
    scratch[sg] = subtotal;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float sum = simd_sum(scratch[lane]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return precise::rsqrt(sum / 5376.f + 1.e-6f);
}

// Match the BF16 rounding sites and two-level reduction of MLX 0.33's
// looped RMSNorm. Only the first 320 threads own a second vector.
kernel void g4_bridge(device const bfloat4 *skip [[buffer(0)]], device const bfloat4 *projected [[buffer(1)]],
                      device const bfloat4 *post [[buffer(2)]], device const bfloat4 *pre [[buffer(3)]],
                      device const bfloat *scalar [[buffer(4)]], device bfloat4 *residual [[buffer(5)]],
                      device bfloat4 *next [[buffer(6)]], uint row [[threadgroup_position_in_grid]],
                      uint t [[thread_position_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float sums[32];
  uint base = row * 1344 + t;
  bfloat4 x = projected[base];
  bfloat4 y = t < 320 ? projected[base + 1024] : bfloat4(0);
  float r = inverse(squared(squared(0.f, x), y), sums, lane, sg);
  bfloat4 delta = bfloat4(float4(post[t]) * float4(bfloat4(float4(x) * r)));
  bfloat4 sum = bfloat4(float4(skip[base]) + float4(delta));
  x = bfloat4(float4(sum) * float(scalar[0]));
  residual[base] = x;
  if (t < 320) {
    delta = bfloat4(float4(post[t + 1024]) * float4(bfloat4(float4(y) * r)));
    sum = bfloat4(float4(skip[base + 1024]) + float4(delta));
    y = bfloat4(float4(sum) * float(scalar[0]));
    residual[base + 1024] = y;
  }
  float s = inverse(squared(squared(0.f, x), y), sums, lane, sg);
  next[base] = pre[t] * bfloat4(float4(x) * s);
  if (t < 320)
    next[base + 1024] = pre[t + 1024] * bfloat4(float4(y) * s);
}

inline bfloat4 activate(bfloat4 x, bfloat4 y) {
  // BF16-rounded cubic, then the tanh approximation, never SiLU.
  bfloat4 cubic = bfloat4(float4(x) * float4(x) * float4(x));
  bfloat4 term = bfloat4(float(bfloat(.044715f)) * float4(cubic));
  bfloat4 t = bfloat4(float(bfloat(.7978845608f)) * float4(bfloat4(float4(x) + float4(term))));
  return (bfloat(.5f) * x) * (bfloat(1.f) + bfloat4(precise::tanh(float4(t)))) * y;
}

kernel void g4_geglu(device const bfloat4 *gate [[buffer(0)]], device const bfloat4 *up [[buffer(1)]],
                     device bfloat4 *result [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  result[i] = activate(gate[i], up[i]);
}

// A complete head fits one or two SIMD groups. A thread owns four
// rotate-half pairs. Keep the same groups of 128 columns as the unfused
// RMS reduction. The 512-wide K and V share their input and first norm.
template <uint D, bool store = false, bool combined = false, bool sequence = false>
kernel void
prepare_heads(device const bfloat4 *q [[buffer(0)]], device const bfloat4 *k [[buffer(1)]],
              device const bfloat4 *v [[buffer(2)]], device const bfloat4 *qweight [[buffer(3)]],
              device const bfloat4 *kweight [[buffer(4)]], device const float4 *freqs [[buffer(5)]],
              device bfloat4 *qo [[buffer(6)]], device bfloat4 *ko [[buffer(7)]],
              device bfloat4 *vo [[buffer(8)]], constant int *positions [[buffer(9)]],
              uint2 head_row [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
              uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint kv = D == 256 ? 16 : 4;
  constexpr uint half_vectors = D / 8;
  bool query = head_row.x < 32;
  bool value = head_row.x >= 32 + kv;
  uint head = query ? head_row.x : (head_row.x - 32) % kv;
  uint index = (head_row.y * (query ? 32 : kv) + head) * (D / 4) + t;
  uint dest = index;
  // The packed projection is one row of 64 local heads (Q,K,V) or
  // 36 global heads (Q, K=V). Keep independent output planes.

  // RoPE always uses the logical position along the selected ancestry.
  // A new KV row occupies its own physical slot until selection.
  if constexpr (store) {
    if (!query)
      dest = (head * uint(positions[32]) + uint(positions[33]) + head_row.y) * (D / 4) + t;
  }
  device const bfloat4 *input = query ? q : (value ? v : k);
  bfloat4 lo = input[index], hi = input[index + half_vectors];
  float a = simd_sum(squared(0.f, lo));
  float b = simd_sum(squared(0.f, hi));
  threadgroup float scratch[4];
  float total;
  if constexpr (D == 512) {
    if (lane == 0) {
      scratch[sg] = a;
      scratch[sg + 2] = b;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    total = simd_sum(lane < 4 ? scratch[lane] : 0.f);
  } else {
    total = a + b;
  }
  float inv = precise::rsqrt(total / float(D) + 1.e-6f);
  lo = bfloat4(float4(lo) * inv);
  hi = bfloat4(float4(hi) * inv);
  if (value || (D == 512 && !query)) {
    vo[dest] = lo;
    vo[dest + half_vectors] = hi;
    if (value)
      return;
  }
  device const bfloat4 *weight = query ? qweight : kweight;
  float4 x = float4(lo * weight[t]);
  float4 y = float4(hi * weight[t + half_vectors]);
  float4 frequency;
  if constexpr (D == 512) {
    // Infinite periods leave the last 192 pairs unchanged.
    frequency = 1.f / freqs[t];
  } else {
    constexpr float log_base = 13.287712379549449f; // log2(10000)
    float4 column = float(4 * t) + float4(0.f, 1.f, 2.f, 3.f);
    frequency = exp2(column * (-log_base / 128.f));
  }
  int position = sequence ? positions[0] + int(head_row.y) : positions[head_row.y];
  float4 angle = float(position) * frequency;
  float4 c = fast::cos(angle), s = fast::sin(angle);
  device bfloat4 *output = query ? qo : ko;
  output[dest] = bfloat4(x * c - y * s);
  output[dest + half_vectors] = bfloat4(x * s + y * c);
}

template [[host_name("g4_heads_256")]] kernel void
prepare_heads<256>(device const bfloat4 *, device const bfloat4 *, device const bfloat4 *,
                   device const bfloat4 *, device const bfloat4 *, device const float4 *, device bfloat4 *,
                   device bfloat4 *, device bfloat4 *, constant int *, uint2, uint, uint, uint);
template [[host_name("g4_heads_512")]] kernel void
prepare_heads<512>(device const bfloat4 *, device const bfloat4 *, device const bfloat4 *,
                   device const bfloat4 *, device const bfloat4 *, device const float4 *, device bfloat4 *,
                   device bfloat4 *, device bfloat4 *, constant int *, uint2, uint, uint, uint);
template [[host_name("g4_sequence_heads_256_0")]] kernel void
prepare_heads<256, false, false, true>(device const bfloat4 *, device const bfloat4 *, device const bfloat4 *,
                                       device const bfloat4 *, device const bfloat4 *, device const float4 *,
                                       device bfloat4 *, device bfloat4 *, device bfloat4 *, constant int *,
                                       uint2, uint, uint, uint);
template [[host_name("g4_sequence_heads_512_0")]] kernel void
prepare_heads<512, false, false, true>(device const bfloat4 *, device const bfloat4 *, device const bfloat4 *,
                                       device const bfloat4 *, device const bfloat4 *, device const float4 *,
                                       device bfloat4 *, device bfloat4 *, device bfloat4 *, constant int *,
                                       uint2, uint, uint, uint);
template [[host_name("g4_store_heads_256")]] kernel void
prepare_heads<256, true>(device const bfloat4 *, device const bfloat4 *, device const bfloat4 *,
                         device const bfloat4 *, device const bfloat4 *, device const float4 *,
                         device bfloat4 *, device bfloat4 *, device bfloat4 *, constant int *, uint2, uint,
                         uint, uint);
template [[host_name("g4_store_heads_512")]] kernel void
prepare_heads<512, true>(device const bfloat4 *, device const bfloat4 *, device const bfloat4 *,
                         device const bfloat4 *, device const bfloat4 *, device const float4 *,
                         device bfloat4 *, device bfloat4 *, device bfloat4 *, constant int *, uint2, uint,
                         uint, uint);

// An unowned buffer may belong to a parent or to an in-flight draft.
// Copy the untouched vectors only, into an independent child allocation.
kernel void g4_preserve_kv(device const uint4 *src [[buffer(0)]], device uint4 *dst [[buffer(1)]],
                           constant uint4 &info [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  if (i >= info.x)
    return;
  uint p = i % info.y;
  if (p < info.z || p >= info.w)
    dst[i] = src[i];
}

#define EXPAND _Pragma("clang loop unroll(full)")

// Put the first four complete groups of four codes into byte lanes.
// Only the last four need extra bits. Pack their lower bits beside the
// first four, and their upper bits in one or two coalesced words.
// The transform preserves 4, 5 and 6 bits per code, including edge codes.
template <int width, bool inverse>
kernel void byte_groups(device const uint *x [[buffer(0)]], device uint *y [[buffer(1)]],
                        uint tile [[threadgroup_position_in_grid]],
                        uint t [[thread_position_in_threadgroup]]) {
  constexpr int rem = width - 4, rest = 8 - width, extra = 2 * rem;
  int src = int(tile) * 128 * width;
  int raw = src + int(t) * width;
  int plane = int(t) / 32;
  int lane = int(t) % 32;
  // Invert the MMA lane mapping for this natural row-and-part pair.
  int j = lane >> 2;
  int index = plane * 32 + (j & 3) * 2 + (j & 4) * 4 + (lane & 1) + (lane & 2) * 4;
  int word = src + 4 * index;
  int offset = src + 512 + index * rem;
  uint base[width] = {}, pieces[4] = {}, high[rem ? rem : 1] = {};
  if constexpr (inverse) {
    EXPAND
    for (int q = 0; q < 4; ++q)
      pieces[q] = x[word + q];
    if constexpr (rem)
      for (int q = 0; q < rem; ++q)
        high[q] = x[offset + q];
  } else {
    EXPAND
    for (int q = 0; q < width; ++q)
      base[q] = x[raw + q];
  }
  EXPAND
  for (int n = 0; n < 32; ++n) {
    int g = n / 4, f = g % 4, a = f * extra;
    int at = n * width, u = at / 32, bit = at % 32;
    int shift = (n % 4) * 8 + (g >= 4 ? width : 0);
    int r = (n % 4) * 8 + a % 8;
    if constexpr (inverse) {
      uint val = (pieces[f] >> shift) & ((1u << (g >= 4 ? rest : width)) - 1u);
      if constexpr (rem) {
        if (g >= 4)
          val |= ((high[a / 8] >> r) & ((1u << extra) - 1u)) << rest;
      }
      base[u] |= val << bit;
      if (bit + width > 32)
        base[u + 1] |= val >> (32 - bit);
    } else {
      uint val = base[u] >> bit;
      if (bit + width > 32)
        val |= base[u + 1] << (32 - bit);
      val &= (1u << width) - 1u;
      pieces[f] |= (val & ((1u << (g >= 4 ? rest : width)) - 1u)) << shift;
      if constexpr (rem) {
        if (g >= 4)
          high[a / 8] |= (val >> rest) << r;
      }
    }
  }
  if constexpr (inverse) {
    EXPAND
    for (int q = 0; q < width; ++q)
      y[raw + q] = base[q];
  } else {
    EXPAND
    for (int q = 0; q < 4; ++q)
      y[word + q] = pieces[q];
    if constexpr (rem)
      for (int q = 0; q < rem; ++q)
        y[offset + q] = high[q];
  }
}

template [[host_name("g4_byte_ten_50")]] kernel void byte_groups<5, 0>(device const uint *, device uint *,
                                                                       uint, uint);
template [[host_name("g4_byte_ten_51")]] kernel void byte_groups<5, 1>(device const uint *, device uint *,
                                                                       uint, uint);
template [[host_name("g4_byte_ten_60")]] kernel void byte_groups<6, 0>(device const uint *, device uint *,
                                                                       uint, uint);
template [[host_name("g4_byte_ten_61")]] kernel void byte_groups<6, 1>(device const uint *, device uint *,
                                                                       uint, uint);

// One 10-row verifier block. Each 128-feature tile is stored as four
// adjacent sets of eight output rows. The paired layout alternates 16
// gate rows with 16 up rows so one accumulator produces both operands.
template <int groups, int width_bits, int unpack>
kernel void verify_ten(device const bfloat4 *x [[buffer(0)]], device const uint4 *codes [[buffer(1)]],
                       device const bfloat2 *params [[buffer(2)]], device bfloat4 *out [[buffer(3)]],
                       constant int *dims [[buffer(4)]], uint slot [[threadgroup_position_in_grid]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {

  constexpr auto desc =
      matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> mm;

  using Operand = bfloat;
  auto a = mm.template get_left_input_cooperative_tensor<Operand, Operand, float>();
  auto b = mm.template get_right_input_cooperative_tensor<Operand, Operand, float>();
  using Left = remove_addrspace_t<decltype(a)>;
  using Right = remove_addrspace_t<decltype(b)>;
  auto acc = mm.template get_destination_cooperative_tensor<Left, Right, float>();
  auto tail = mm.template get_destination_cooperative_tensor<Left, Right, float>();
  EXPAND
  for (ushort j = 0; j < 16; ++j) {
    acc[j] = 0.f;
  }
  const int width = dims[0], tiles = dims[1];
  const int rows = (dims[2]);
  constexpr int span = 16 * 4;
  const int row = ((lane >> 1) & 3) + ((lane >> 2) & 4);
  const int part = (lane & 1) + ((lane >> 2) & 2);
  int block = slot, stripe = sg, spacing = groups;

  int step = 1;
  int origin = ((block / step) * tiles * step + block % step);

  for (int tile = stripe; tile < tiles; tile += spacing) {
    uint4 bits[4];
    uint hi_bits[4][2];
    float2 affine[4];
    EXPAND
    for (int i = 0; i < 4; ++i) {
      int o = row + i * 8;
      int ix = ((origin + tile * step) * 32 + o);
      if constexpr (unpack >= 4) {
        int offset = (origin + tile * step) * 32 * width_bits;
        int item = i * 32 + int(lane);
        bits[i] = (codes[offset + item]);

        if constexpr (width_bits > 4) {
          auto strip = reinterpret_cast<device const uint *>(codes + offset + 128);
          EXPAND
          for (int w = 0; w < width_bits - 4; ++w) {
            int delta = item * (width_bits - 4) + w;
            hi_bits[i][w] = (strip[delta]);
          }
        }
      } else if constexpr (width_bits == 4) {
        bits[i] = codes[ix * 4 + part];
      } else {
        int offset = (origin + tile * step) * 32 * width_bits;
        int item = o * 4 + part;
        bits[i] = codes[offset + item];
        auto strip = reinterpret_cast<device const uint *>(codes + offset + 128);
        EXPAND
        for (ushort j = 0; j < width_bits - 4; ++j)
          hi_bits[i][j] = strip[item * (width_bits - 4) + j];
      }
      affine[i] = float2(params[ix * 2 + part / 2]);
      if constexpr (unpack >= 3)
        affine[i].y -= 128.f * affine[i].x;
    }
    int start = (min(row, rows - 1) * tiles + tile) * 32 + part * 8;
    EXPAND
    for (ushort f = 0; f < 8; ++f) {
      bfloat4 lo = x[start + f];
      bfloat4 hi = row + 8 < rows ? x[start + 8 * tiles * 32 + f] : bfloat4(0);
      EXPAND
      for (ushort j = 0; j < 4; ++j) {
        {
          int p = 0;
          a[p + j] = lo[j];
          a[p + j + 4] = hi[j];
        }
      }
      EXPAND
      for (ushort i = 0; i < 4; ++i) {
        ushort4 u;
        if constexpr (unpack >= 4) {
          constexpr int extra = 2 * (width_bits - 4);
          uint z = bits[i][f % 4];
          if (f < 4)
            z &= 0x01010101u * ((1u << width_bits) - 1u);
          else {
            z = (z >> width_bits) & (0x01010101u * ((1u << (8 - width_bits)) - 1u));
            if constexpr (extra) {
              int start = (f % 4) * extra;
              uint h = hi_bits[i][start / 8] >> (start % 8);
              z |= (h & (0x01010101u * ((1u << extra) - 1u))) << (8 - width_bits);
            }
          }
          u = ushort4(as_type<uchar4>(z));
        } else {
          ushort word = ushort(bits[i][f / 2] >> (16 * (f % 2)));
          u = (ushort4(word) >> ushort4(0, 4, 8, 12)) & 15;
        }

        {
          float4 z;
          if constexpr (unpack >= 3)
            z = float4(as_type<bfloat4>(ushort4(0x4300u) | u));
          else {
            z = float4(u);
          }
          bfloat4 w = bfloat4(fma(z, float4(affine[i].x), float4(affine[i].y)));
          EXPAND
          for (ushort j = 0; j < 4; ++j)
            b[(0) + i * 4 + j] = w[j];
        }
      }
      mm.run(a, b, acc);
    }
  }
  {
    threadgroup float4 sums[groups][2][span];
    EXPAND
    for (int half_tile = 0; half_tile < 2; ++half_tile) {
      EXPAND
      for (int side = 0; side < 2; ++side) {
        int i = 8 * half_tile + 4 * side;
        int r = row + side * 8;

        if (r < rows) {
          sums[sg][half_tile][r * 4 + part] = float4(acc[i], acc[i + 1], acc[i + 2], acc[i + 3]);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    constexpr int passes = 1;
    EXPAND
    for (int pass = 0; pass < passes; ++pass) {
      int tid = (pass * groups + int(sg)) * 32 + int(lane);
      {
        if (tid >= span * 2 || tid % span >= rows * 4)
          continue;
        float4 y = sums[0][tid / span][tid % span];
        EXPAND
        for (int i = 1; i < groups; ++i)
          y += sums[i][tid / span][tid % span];
        out[((tid % span) / 4) * (width / 4) + 8 * block + 4 * (tid / span) + tid % 4] = bfloat4(y);
      }
    }
  }
}

template [[host_name("g4_narrow_0544")]] kernel void
verify_ten<4, 5, 4>(device const bfloat4 *, device const uint4 *, device const bfloat2 *, device bfloat4 *,
                    constant int *, uint, uint, uint);
template [[host_name("g4_narrow_0584")]] kernel void
verify_ten<8, 5, 4>(device const bfloat4 *, device const uint4 *, device const bfloat2 *, device bfloat4 *,
                    constant int *, uint, uint, uint);
template [[host_name("g4_narrow_0644")]] kernel void
verify_ten<4, 6, 4>(device const bfloat4 *, device const uint4 *, device const bfloat2 *, device bfloat4 *,
                    constant int *, uint, uint, uint);
template [[host_name("g4_rows_048")]] kernel void
verify_ten<8, 4, 0>(device const bfloat4 *, device const uint4 *, device const bfloat2 *, device bfloat4 *,
                    constant int *, uint, uint, uint);

struct CommitPath {
  int start, first, count, capacity, vectors;
  int rows[16];
  int head_stride, row_stride;
};

// The validated path indices strictly increase and are >= the destination
// row. Ascending writes therefore cannot invalidate a subsequent source.
kernel void g4_compact(device ushort4 *kv [[buffer(0)]], constant CommitPath &p [[buffer(1)]],
                       uint head [[threadgroup_position_in_grid]],
                       uint col [[thread_position_in_threadgroup]]) {
  int base = (head * p.capacity + p.start) * p.vectors + col;
  for (int i = p.first; i < p.count; ++i)
    kv[base + i * p.vectors] = kv[base + p.rows[i] * p.vectors];
}

kernel void g4_copy_path(device const ushort4 *source [[buffer(0)]], device ushort4 *output [[buffer(1)]],
                         constant CommitPath &p [[buffer(2)]], uint2 block [[threadgroup_position_in_grid]],
                         uint2 t [[thread_position_in_threadgroup]]) {
  int col = t.x, head = block.x, pos = block.y;
  int dst = (head * p.capacity + pos) * p.vectors + col;
  int i = pos - p.start;
  if (i >= p.first && i < p.count)
    pos = p.start + p.rows[i];
  output[dst] = source[head * p.head_stride + pos * p.row_stride + col];
}

// Two-stage deterministic ranking for the draft only. A block covers 512
// vocabulary IDs. Upper bits encode the BF16 score, lower bits break ties
// by ID. Nonfinite scores outrank all finite entries and are reported.
template <int ranks>
kernel void rank_blocks(device const ushort *logits [[buffer(0)]], device uint *picks [[buffer(1)]],
                        uint2 grid [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]]) {
  uint block = grid.y * 512 + grid.x;
  uint keys[16];
  EXPAND
  for (uint i = 0; i < 16; ++i) {
    uint j = i * 32 + lane;
    uint x = logits[block * 512 + j];
    if ((x & 0x7fff) == 0)
      x = 0;
    uint key = (x & 0x7f80) == 0x7f80 ? 0xffff : (x & 0x8000 ? 0xffff - x : x ^ 0x8000);
    keys[i] = (key << 16) | (511 - j);
  }
  for (uint r = 0; r < ranks; ++r) {
    uint winner = 0;
    EXPAND
    for (uint i = 0; i < 16; ++i)
      winner = max(winner, keys[i]);
    winner = simd_max(winner);
    if (lane == 0)
      picks[block * ranks + r] = winner;
    EXPAND
    for (uint i = 0; i < 16; ++i)
      if (keys[i] == winner)
        keys[i] = 0;
  }
}

template [[host_name("g4_rank_blocks")]] kernel void rank_blocks<6>(device const ushort *, device uint *,
                                                                    uint2, uint);
template [[host_name("g4_rank_blocks_16")]] kernel void rank_blocks<16>(device const ushort *, device uint *,
                                                                        uint2, uint);

template <int ranks, int blocks>
kernel void rank_merge(device const uint *picks [[buffer(0)]], device int *ids [[buffer(1)]],
                       device float *scores [[buffer(2)]], uint row [[threadgroup_position_in_grid]],
                       uint t [[thread_position_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
  threadgroup uint leaders[ranks][16];
  uint index = (row * blocks + t) * ranks;
  for (uint r = 0; r < ranks; ++r) {
    uint pick = picks[index];
    uint rank = (pick & 0xffff0000) | (511 - t);
    uint best = simd_max(rank);
    if (lane == 0)
      leaders[r][sg] = best;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint winner = simd_max(leaders[r][lane % (blocks / 32)]);
    if (rank == winner) {
      ids[row * ranks + r] = int(t * 512 + 511 - (pick & 511));
      uint key = pick >> 16;
      uint raw = key & 0x8000 ? key ^ 0x8000 : 0xffff - key;
      scores[row * ranks + r] = key == 0xffff ? INFINITY : as_type<float>(raw << 16);
      ++index;
    }
  }
}

template [[host_name("g4_rank_merge")]] kernel void
rank_merge<6, 512>(device const uint *, device int *, device float *, uint, uint, uint, uint);
template [[host_name("g4_rank_subset_64_16")]] kernel void
rank_merge<16, 64>(device const uint *, device int *, device float *, uint, uint, uint, uint);
template [[host_name("g4_rank_subset_64_6")]] kernel void
rank_merge<6, 64>(device const uint *, device int *, device float *, uint, uint, uint, uint);

// Lossless zero-extension of each unsigned affine code. No new scales,
// no rounding and no extra compression. Also instantiate the inverse.
template <int src, int dst>
kernel void widen_codes(device const uint *w [[buffer(0)]], device uint *y [[buffer(1)]],
                        constant int &count [[buffer(2)]], uint t [[thread_position_in_grid]]) {
  if (int(t) >= count)
    return;
  uint words[src] = {}, output[dst] = {};
  EXPAND
  for (int j = 0; j < src; ++j)
    words[j] = w[t * src + j];
  EXPAND
  for (int j = 0; j < 32; ++j) {
    int i = j * src / 32, sa = j * src % 32;
    int o = j * dst / 32, sb = j * dst % 32;
    uint u = words[i] >> sa;
    if (sa + src > 32)
      u |= words[i + 1] << (32 - sa);
    u &= (1u << min(src, dst)) - 1;
    output[o] |= u << sb;
    if (sb + dst > 32)
      output[o + 1] |= u >> (32 - sb);
  }
  EXPAND
  for (int j = 0; j < dst; ++j)
    y[t * dst + j] = output[j];
}

template [[host_name("g4_widen_58")]] kernel void widen_codes<5, 8>(device const uint *, device uint *,
                                                                    constant int &, uint);
template [[host_name("g4_widen_68")]] kernel void widen_codes<6, 8>(device const uint *, device uint *,
                                                                    constant int &, uint);
template [[host_name("g4_widen_85")]] kernel void widen_codes<8, 5>(device const uint *, device uint *,
                                                                    constant int &, uint);
template [[host_name("g4_widen_86")]] kernel void widen_codes<8, 6>(device const uint *, device uint *,
                                                                    constant int &, uint);

// Collapse only expired positions. Accept both the transposed first prompt
// and later head-major storage, with one aligned 512-byte row per SIMD.
kernel void g4_copy_window(device const uint4 *input [[buffer(0)]], device uint4 *output [[buffer(1)]],
                           constant int4 &args [[buffer(2)]], uint2 block [[threadgroup_position_in_grid]],
                           uint group [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
  int t = int(block.x) * 4 + group;
  if (t >= args.y)
    return;
  int h = block.y;
  output[(h * args.y + t) * 32 + lane] = input[h * args.z + (t + args.x) * args.w + lane];
}

// Copy a private continuation's live rows into head-major storage.
// Include the oldest local row until the Assistant finishes its first
// cross attention. Padding is never part of the logical timeline.
kernel void g4_resume_tail(device const uint4 *input [[buffer(0)]], device uint4 *output [[buffer(1)]],
                           constant int *args [[buffer(2)]], uint2 id [[thread_position_in_grid]]) {
  int t = int(id.x) / args[3], z = int(id.x) % args[3];
  if (t >= args[2])
    return;
  int src = int(id.y) * args[4] + (t + args[0]) * args[5] + z;
  output[int(id.y) * args[2] * args[3] + int(id.x)] = t < args[1] ? input[src] : uint4(0);
}

#include "draft_query.msl"

#include "draft_vector.msl"

#include "read.msl"

#include "bitpanels.msl"

#include "rectangle.msl"

#include "pair_stage.msl"

#include "first_mean.msl"

#include "shared.msl"

#include "pivot.msl"

#include "handoff.msl"

#include "assistant_select.msl"

#include "draft_width.msl"
