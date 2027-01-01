#pragma once
#include "cache.h"
#include <algorithm>
#include <bit>
#include <cmath>
#if G4_TURBO && defined(__aarch64__)
#include <arm_neon.h>
#endif
#include <cstdint>
#include <vector>
#if G4_TURBO
#include <dispatch/dispatch.h>
#include <exception>
#endif

namespace gemma4 {

// Ordering of BF16 scores, including a single bin for both signed zeros.
inline uint16_t order_key(uint16_t bits) {
  if ((bits & 0x7fff) == 0)
    return 0x8000;
  return bits & 0x8000 ? uint16_t(~bits) : bits ^ 0x8000;
}

inline uint16_t raw_key(uint16_t key) { return key & 0x8000 ? key ^ 0x8000 : uint16_t(~key); }

inline double score(uint16_t key) {
  uint16_t bits = raw_key(key);
  return std::bit_cast<float>(uint32_t(bits) << 16);
}

inline void check_uniform(double u) {
  if (!(0 <= u && u < 1))
    throw std::invalid_argument("Expected uniform in [0, 1)");
}

// A histogram gives the same order as a full sort of the FP32 casts with
// token ID breaking ties. top_k == 0 means the whole vocabulary. The final
// group can be partially kept by either cutoff.
struct Distribution {
  static constexpr int vocab = 262144;
  struct Group {
    int key, count;
    double weight;
  };
  std::optional<array> owner;
  const uint16_t *data;
  std::vector<Group> groups;
  double mass = 0;
  int boundary = vocab - 1;

  Distribution(const array &logits, double temperature, double top_p, int top_k)
      : owner(mx::contiguous(logits)) {
    if (logits.dtype() != mx::bfloat16 || logits.ndim() != 1 || logits.size() != vocab)
      throw std::invalid_argument("Expected a full BF16 vocabulary row");
    mx::eval(*owner);
    data = owner->data<uint16_t>();
    initialize(temperature, top_p, top_k, true);
  }

#if G4_TURBO
  // A borrowed row lives only until dispatch_apply_f joins its workers.
  Distribution(const uint16_t *row, double temperature, double top_p, int top_k, bool track_boundary)
      : data(row) {
    initialize(temperature, top_p, top_k, track_boundary);
  }
#endif

#if G4_TURBO && defined(__aarch64__)
  // Only advance over blocks proven empty. Adjacent score keys map to a
  // contiguous 128-bin interval in raw BF16, reversed for negative values.
  // Both limits of the finite score domain are aligned to such blocks.
  static int next_bin(const int *histogram, int k) {
    while (k >= 0x80) {
      if ((k & 127) == 127) {
        auto h = histogram + (raw_key(k) & ~127);
        int32x4_t z = vdupq_n_s32(0);
#pragma clang loop unroll(full)
        for (int j = 0; j < 128; j += 4)
          z = vorrq_s32(z, vld1q_s32(h + j));
        if (!vmaxvq_s32(z)) {
          k -= 128;
          continue;
        }
      }
      if (histogram[raw_key(k)])
        return k;
      --k;
    }
    return k;
  }
#endif

  void initialize(double temperature, double top_p, int top_k, bool track_boundary) {
    if (!std::isfinite(temperature) || temperature < 0 || !(0 < top_p && top_p <= 1) || top_k < 0 ||
        top_k > vocab)
      throw std::invalid_argument("Invalid sampler parameters");
    const auto *bits = data;
    std::vector<int> histogram(65536);
#if G4_TURBO
    // Index by raw BF16 bits. Check exponent-255 bins before consuming
    // any scores. Merge both zero encodings and walk the same total order
    // as order_key. This removes sign conversion from the hot input scan.
    if (!track_boundary) {
#pragma clang loop unroll_count(8)
      for (int i = 0; i < vocab; ++i)
        ++histogram[bits[i]];
    } else {
      for (int i = 0; i < vocab; ++i)
        ++histogram[bits[i]];
    }
    for (int i = 0x7f80; i <= 0x7fff; ++i)
      if (histogram[i] || histogram[i | 0x8000])
        throw std::runtime_error("Non-finite score");
    histogram[0] += histogram[0x8000];
    histogram[0x8000] = 0;

    // The first and last finite keys represent the two BF16 extremes.
    constexpr int first = 0x0080;
    int last = 0xff7f;
#if defined(__aarch64__)
    if (!track_boundary)
      last = next_bin(histogram.data(), last);
    else
#endif
      while (!histogram[raw_key(last)])
        --last;
    auto bin = [&](int k) { return histogram[raw_key(k)]; };
#else
    int first = 65535, last = 0;
    for (int i = 0; i < vocab; ++i) {
      if ((bits[i] & 0x7f80) == 0x7f80)
        throw std::runtime_error("Non-finite score");
      int k = order_key(bits[i]);
      ++histogram[k];
      first = std::min(first, k);
      last = std::max(last, k);
    }

    auto bin = [&](int k) { return histogram[k]; };
#endif
    int remaining = !temperature ? 1 : (top_k ? top_k : vocab);
    double peak = score(last), total = 0;
    groups.reserve(track_boundary ? 256 : 4096);
    for (int k = last; remaining > 0 && k >= first; --k) {
#if G4_TURBO && defined(__aarch64__)
      if (!track_boundary) {
        k = next_bin(histogram.data(), k);
        if (k < first)
          break;
      } else
#endif
      {
        if (!bin(k))
          continue;
      }
      int count = std::min(remaining, bin(k));
      double w = temperature ? std::exp((score(k) - peak) / temperature) : 1.;
      if (w == 0)
        break;
      total += w * count;
      groups.push_back({k, count, w});
      remaining -= count;
    }
    size_t kept = 0;
    for (auto &g : groups) {
      ++kept;
      if (top_p < 1 && mass + g.weight * g.count >= top_p * total) {
        double cut = std::ceil((top_p * total - mass) / g.weight);
        g.count = int(std::clamp(cut, 1., double(g.count)));
        mass += g.weight * g.count;
        break;
      }
      mass += g.weight * g.count;
    }
    groups.resize(kept);
    const auto &tail = groups.back();
    if (track_boundary && tail.count < bin(tail.key))
      boundary = locate(tail.key, tail.count - 1);
  }

  int locate(int key, int ordinal) const {
    const auto *bits = data;
#if G4_TURBO && defined(__aarch64__)
    uint16_t target = raw_key(key);
    // Count matches in 16 consecutive IDs. Only walk individual words
    // inside the selected group. Each equality contributes minus one
    // modulo 2^16, including when both signed zeros share the bin.
    const auto token = vdupq_n_u16(target);
    const auto mask = vdupq_n_u16(target ? 0xffff : 0x7fff);
    for (int i = 0; i < vocab; i += 16) {
      auto a = vandq_u16(vld1q_u16(bits + i), mask);
      auto b = vandq_u16(vld1q_u16(bits + i + 8), mask);
      int count = uint16_t(0 - vaddvq_u16(vaddq_u16(vceqq_u16(a, token), vceqq_u16(b, token))));
      if (ordinal < count) {
        for (int j = i; j < i + 16; ++j)
          if (order_key(bits[j]) == key && ordinal-- == 0)
            return j;
        break;
      }
      ordinal -= count;
    }
#else
    for (int i = 0; i < vocab; ++i)
      if (order_key(bits[i]) == key && ordinal-- == 0)
        return i;
#endif
    throw std::runtime_error("Sampler failed to locate a token");
  }

  int pick(double u) const {
    check_uniform(u);
    // Use the upper tail directly near 1 to avoid loss of rare events.
    bool reverse = u > .5;
    double threshold = (reverse ? (1 - u) : u) * mass, seen = 0;
    for (size_t i = 0; i < groups.size(); ++i) {
      const auto &g = groups[reverse ? groups.size() - 1 - i : i];
      double end = seen + g.weight * g.count;
      if ((reverse ? end >= threshold : end > threshold) || i + 1 == groups.size()) {
        double index = (threshold - seen) / g.weight;
        if (reverse)
          index = g.count - std::ceil(index);
        return locate(g.key, int(std::clamp(index, 0., double(g.count - 1))));
      }
      seen = end;
    }
    throw std::runtime_error("Empty sampling support");
  }

  double probability(int token) const {
    if (token < 0 || token >= vocab)
      throw std::invalid_argument("Invalid token");
    int key = order_key(data[token]);
    if (key == groups.back().key && token > boundary)
      return 0;
    auto it = std::lower_bound(groups.begin(), groups.end(), key,
                               [](const Group &g, int k) { return g.key > k; });
    return it != groups.end() && it->key == key ? it->weight / mass : 0.;
  }
};

inline int draw(const array &logits, double temperature, double top_p, int top_k, double u) {
  return Distribution(logits, temperature, top_p, top_k).pick(u);
}

#if G4_TURBO
// Evaluate each verifier row in parallel with the uniform for its
// logical position. Siblings never receive independent draws.
inline std::vector<int> draw_rows(const array &logits, const std::vector<double> &uniforms,
                                  double temperature, double top_p, int top_k) {
  if (logits.ndim() != 2 || logits.dtype() != mx::bfloat16 || logits.shape(1) != Distribution::vocab ||
      uniforms.empty() || uniforms.size() > 16 || logits.shape(0) != int(uniforms.size()))
    throw std::invalid_argument("Expected one uniform per full verifier row");
  auto matrix = mx::contiguous(logits);
  mx::eval(matrix);
  std::vector<int> ids(uniforms.size());
  std::vector<std::exception_ptr> exceptions(ids.size());
  struct Job {
    const uint16_t *data;
    const double *uniforms;
    int *ids;
    std::exception_ptr *errors;
    double temperature, cutoff;
    int k;
  };
  Job batch{matrix.data<uint16_t>(), uniforms.data(), ids.data(), exceptions.data(), temperature,
            top_p, top_k};
  dispatch_apply_f(ids.size(), DISPATCH_APPLY_AUTO, &batch, [](void *raw, size_t i) {
    auto &job = *static_cast<Job *>(raw);
    try {
      auto row = job.data + i * Distribution::vocab;
      Distribution target(row, job.temperature, job.cutoff, job.k, false);
      job.ids[i] = target.pick(job.uniforms[i]);
    } catch (...) {
      job.errors[i] = std::current_exception();
    }
  });
  for (auto &e : exceptions)
    if (e)
      std::rethrow_exception(e);
  return ids;
}

using Probabilities = std::vector<std::vector<double>>;

// Offline calibration only. Filter the full target distribution first,
// then read out the probabilities for the shared Japanese shortlist.
inline Probabilities shortlist_probabilities(const array &logits, double temp, double cutoff, int k,
                                             const std::vector<int> &requested) {
  if (logits.ndim() != 2 || logits.shape(0) < 1 || logits.shape(0) > 16 ||
      logits.shape(1) != Distribution::vocab || requested.size() != 32768 ||
      !(temp > 0) || logits.dtype() != mx::bfloat16)
    throw std::invalid_argument("Expected full vocabulary rows and one shortlist");
  int n = logits.shape(0);
  for (int z : requested)
    if (z < 0 || z >= Distribution::vocab)
      throw std::invalid_argument("Unknown candidate id");
  auto matrix = mx::contiguous(logits);
  mx::eval(matrix);
  Probabilities result(n);
  std::vector<std::exception_ptr> errors(n);
  struct Batch {
    const uint16_t *data;
    const std::vector<int> &requested;
    std::vector<double> *out;
    std::exception_ptr *errors;
    double temp, cutoff;
    int k;
  } batch{matrix.data<uint16_t>(), requested, result.data(), errors.data(), temp, cutoff, k};
  dispatch_apply_f(n, DISPATCH_APPLY_AUTO, &batch, [](void *raw, size_t i) {
    auto &a = *static_cast<Batch *>(raw);
    try {
      Distribution p(a.data + i * Distribution::vocab, a.temp, a.cutoff, a.k, true);
      auto &row = a.out[i];
      row.reserve(a.requested.size());
      for (int z : a.requested)
        row.push_back(p.probability(z));
    } catch (...) {
      a.errors[i] = std::current_exception();
    }
  });
  for (auto &error : errors)
    if (error)
      std::rethrow_exception(error);
  return result;
}
#endif
} // namespace gemma4
