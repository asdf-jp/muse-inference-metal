#pragma once
#include <atomic>
#include <chrono>

namespace multi {
inline constexpr int readers=4;
inline thread_local int prep_lane=0;
}

namespace multi {
inline std::atomic<int> long_pending{0};
inline std::atomic<long long> long_ready_us{0};
inline long long long_us() {
  return std::chrono::duration_cast<std::chrono::microseconds>(
      std::chrono::steady_clock::now().time_since_epoch()).count();
}
// Only the control thread and, at final release, the destructor own this
// flag. Do not wait for a particular order or infer visibility of a prompt
// from the process-wide advisory count.
struct LongWait {
  bool pending = false;
  void begin() {
    if(!pending){ pending=true; long_pending.fetch_add(1,std::memory_order_relaxed); }
  }
  void clear(bool completed=false) {
    if(!pending)return;
    pending=false;
    if(completed)long_ready_us.store(long_us(),std::memory_order_relaxed);
    long_pending.fetch_sub(1,std::memory_order_relaxed);
  }
  ~LongWait(){ clear(); }
};
}
