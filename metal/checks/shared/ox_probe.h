// Only for the separate capacity experiment. Sample between forwards, never
// force lazy tensors or retain references. A snapshot can alias another row.
#pragma once
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <unordered_set>
#include <mlx/memory.h>
#include <mlx/backend/metal/device.h>

namespace probe {
struct KV {
  size_t full = 0, ring = 0, logical = 0, missing = 0, rows = 0, hi = 0;
  std::unordered_set<const void*> seen;
  template <typename A>
  void add(const A& a, bool local) {
    logical += a.nbytes();
    const auto* ptr = a.data_shared_ptr().get();
    if (!ptr) ++missing;
    else if (seen.insert(ptr).second)
      (local ? ring : full) += a.buffer_size();
  }
};
inline void sample(const char* tag);
} // namespace probe
