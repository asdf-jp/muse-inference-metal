#pragma once
#include <atomic>
#include <vector>
namespace ox {
inline std::atomic<bool> multi_device{false};
inline thread_local int target_rows=0;
inline thread_local const std::vector<int>* draft_counts=nullptr;
struct DraftBlock {
  const std::vector<int>* prev;
  explicit DraftBlock(const std::vector<int>* next):prev(draft_counts){draft_counts=next;}
  ~DraftBlock(){draft_counts=prev;}
};
struct TargetBlock {
  int prev;
  explicit TargetBlock(int rows):prev(target_rows){target_rows=rows;}
  ~TargetBlock(){target_rows=prev;}
};
} // namespace ox
