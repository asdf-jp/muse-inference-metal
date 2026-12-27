#pragma once
#include <deque>
#include <cstdint>
#include <vector>
namespace exroll {
// Cache coordinates differ from RoPE coordinates only for the auxiliary cache.
// Apply this transformation to the integer addresses at the final API boundary.
inline thread_local std::vector<int> shift;
struct Scope {
  Scope() {shift.clear();}
  ~Scope(){shift.clear();}
};
struct Window {
  int origin=0,queued=0;
  std::deque<std::vector<uint8_t>> blocks;
};
}
