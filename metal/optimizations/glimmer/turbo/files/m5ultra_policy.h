#include <memory>
#include <atomic>
#pragma once
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace multi {
struct Frame;
inline thread_local Frame* current_frame=nullptr;
struct OutputLease {
  void *implementation=nullptr, *base=nullptr;
  const void *borrowed=nullptr;
  std::shared_ptr<void> keep;
  void (*restore)(void*,void*)=nullptr;
  OutputLease()=default;
  OutputLease(const OutputLease&)=delete;
  ~OutputLease() {
    if(restore) restore(implementation,base);
  }
  template<class Tensor> bool bind(Tensor& output,void* bytes,std::shared_ptr<void> holder){
    if (restore || !bytes || !holder) return false;
    auto impl=output.unsafeGetTensorImpl();
    implementation=impl;
    base=output.mutable_data_ptr();
    keep=std::move(holder);
    borrowed=bytes;
    restore=[](void* object,void* data) { static_cast<decltype(impl)>(object)->set_data(data); };
    impl->set_data(bytes);
    return true;
  }
};
struct Frame {
  Frame* previous=nullptr;
  int policy=0,rows=0,n=0;
  OutputLease logits,hidden;
  Frame(int bits,int width,int inputs):previous(current_frame),policy(bits),rows(width),n(inputs) {
    current_frame=this;
  }
  Frame(const Frame&)=delete;
  ~Frame(){current_frame=previous;}
  void check(const void* scores,const void* history=nullptr) const {
    if ((logits.borrowed && logits.borrowed!=scores) ||
        (hidden.borrowed && history && hidden.borrowed!=history))
      throw std::runtime_error("Unrecognized ET arena");
  }
};

inline thread_local bool in_draft=false;
// Cross-thread hints, never used for correctness, ownership or capacity.
// If the hint is late or a request is cancelled we still obey the wait deadline.
inline std::atomic<int> preparing{0};
struct Ticket {
  std::atomic<bool> active{false};
  void begin() {
    ++preparing;
    active.store(true,std::memory_order_release);
  }
  void clear() {
    if(active.exchange(false,std::memory_order_acq_rel)) --preparing;
  }
  ~Ticket() { clear(); }
};
inline thread_local bool early=false;

struct Choice {
  int draft=-1;
  int sample=2;
  int pair=0;
  int variant=0;
  int policy=0;
  int chunk=0;
};
inline thread_local Choice cfg{};
inline thread_local int active=0;
inline thread_local int narrow=0;
inline thread_local int controller=0;
inline thread_local int ad_prompt=0;
inline thread_local int ranker=0;
inline thread_local int blend=0;
inline thread_local int arithmetic=0;
inline thread_local int milestone=0;
inline bool one_family(){
  if(!current_frame || in_draft)return false;
  int m=current_frame->n;
  return arithmetic==7 || (arithmetic==8 && m<=4) ||
      (arithmetic==9 && m<=16) || arithmetic==1 || (arithmetic==2 && m<=4) || (arithmetic==3 && m==8)
      || (arithmetic==4 && m<=16) || (arithmetic==6 && current_frame->rows==m);
}
inline thread_local int history=0;

inline void select_batch(int count,int length) {
  active=count;
  history=length;


  cfg=Choice{7,2,0,10000,0,0};
  controller=0;
  ranker=5;
  arithmetic=7;
  narrow=6;
  ad_prompt=7;
  blend=2;
  milestone=0;
  int table=cfg.variant/10000;
  cfg.variant%=10000;
  switch(table) {
    case 1: {
      cfg.policy=1369863928;
      cfg.chunk=309500;
      if(length<=1048576) {
        if(count<=2) {cfg.draft=15; cfg.pair=0; cfg.variant=6325; break;}
        if(count<=4) {cfg.draft=11; cfg.pair=0; cfg.variant=6325; break;}
        if(count<=8) {cfg.draft=7; cfg.pair=0; cfg.variant=6325; break;}
        if(count<=12) {cfg.draft=7; cfg.pair=0; cfg.variant=6325; break;}
        if(count<=32) {cfg.draft=5; cfg.pair=0; cfg.variant=6325; break;}
        if(count<=64) {cfg.draft=3; cfg.pair=0; cfg.variant=6325; break;}
      }
      break; }
    default: break;
  }
}

inline bool enabled() {return cfg.draft!=0;}
} // namespace multi
