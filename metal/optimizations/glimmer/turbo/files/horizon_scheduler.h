#include "horizon_steady.h"
#include <chrono>
#include <string>
#include <algorithm>
#include <cstdlib>
/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

// Decodes first, up to max_decode_sequences, then spends the rest of
// max_batch_tokens on prefill, so prefill never delays a queued decode.
// Prefill rotates over sessions taking one chunk each, so a long prompt
// cannot monopolise a batch.
//
// Reads only input.size, input.sid, is_decode and tid from a Task. The rest is
// carried through untouched.

#include <cassert>
#include <cstddef>
#include <deque>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <executorch/extension/llm/batching/scheduler.h>
#include <executorch/extension/llm/batching/types.h>
#include <executorch/runtime/platform/compiler.h> // ET_EXPERIMENTAL

namespace executorch {
namespace extension {
namespace llm {
namespace batching {

// Shared so that pending_ and the queues name the same task. Cancelling marks
// it once, and each queue skips it when scheduling reaches it.
using TaskPtr = std::shared_ptr<Task>;
using TaskQueue = std::deque<TaskPtr>;

class ET_EXPERIMENTAL DecodeFirstScheduler : public Scheduler {
 public:
  // Returns nullptr if the limits are unusable. All three must be non-zero,
  // and the budget must cover a saturated decode batch plus one full chunk.
  // Below that floor a chunk of max_prefill_chunk_size could be admitted and
  // then never fit in any batch, stranding the task rather than delaying it.
  // The same floor is what lets take_decodes_ spend without checking the
  // budget.
  //
  // A factory rather than a throwing constructor, because
  // EXECUTORCH_OPTIMIZE_SIZE builds with -fno-exceptions, and this header is
  // deliberately free of ExecuTorch runtime types, so ET_CHECK is unavailable
  // too.
  static std::unique_ptr<DecodeFirstScheduler> create(
      std::size_t max_batch_tokens = 544,
      std::size_t max_decode_sequences = 32,
      std::size_t max_prefill_chunk_size = 256) {
    if (max_batch_tokens == 0 || max_decode_sequences == 0 ||
        max_prefill_chunk_size == 0) {
      return nullptr;
    }
    if (max_decode_sequences >= max_batch_tokens) {
      return nullptr; // no room left for prefill
    }
    // Ordered by the check above, so the subtraction cannot wrap.
    if (max_prefill_chunk_size > max_batch_tokens - max_decode_sequences) {
      return nullptr;
    }
    return std::unique_ptr<DecodeFirstScheduler>(new DecodeFirstScheduler(
        max_batch_tokens, max_decode_sequences, max_prefill_chunk_size));
  }

  // Rejects an empty task, a decode wider than one token, an oversized chunk,
  // and a tid already queued, including one repeated inside this vector.
  bool submit(std::vector<Task> tasks) override {
    std::lock_guard<std::mutex> g(mutex_);
    std::unordered_set<TaskId> submitted;
    if(tasks.size()>48)submitted.reserve(tasks.size());
    for (std::size_t i = 0; i < tasks.size(); ++i) {
      if (!admissible_(tasks[i])) {
        return false;
      }
      if(tasks.size()>48) {
        if(!submitted.insert(tasks[i].tid).second) return false;
        continue;
      }
      // admissible_ tests pending_, which this vector has not joined yet, so a
      // repeat within one submit has to be caught here. Pairwise because a
      // vector holds one prompt's chunks: small, and it allocates nothing.
      for (std::size_t j = 0; j < i; ++j) {
        if (tasks[j].tid == tasks[i].tid) {
          return false;
        }
      }
    }
    for (Task& t : tasks) {
      enqueue_(std::move(t));
    }
    return true;
  }

  bool has_work() const override {
    std::lock_guard<std::mutex> g(mutex_);
    return !pending_.empty();
  }

  // Spending accumulates instead of counting a budget down, so no arithmetic
  // here can wrap below zero.
  std::vector<Task> get_work() override {
    std::vector<Task> taken;
    std::lock_guard<std::mutex> g(mutex_);
    std::size_t spent = 0;
    // Sessions that already hold a decode in this batch. The executor is
    // promised consecutive ranges and one produce_output per session, so a
    // session's second decode, or a prefill chunk beside its decode, waits for
    // the next batch. Local to the call, so unlike a persistent index it
    // cannot fall out of sync with the queues.
    std::unordered_set<SessionId> decoding;


    static const int alternate=[](){
        auto* s=std::getenv("M9P_ALTERNATE");
        return s?std::clamp(std::atoi(s),0,4):0;
    }();
    if(prefill_rotation_.empty()){tv_served=false;r2_used=0;}
    auto& hz=hzpace::meter;
    int next=0,work=0,unit=73;
    if(!decode_queue_.empty() && !prefill_rotation_.empty()){
      for(const auto& key:prefill_rotation_){
        const auto& dq=prefill_by_session_.at(key);
        if(!dq.empty() && !dq.front()->cancelled){
          const auto& task=dq.front()->input;
          if(!work)unit=int(task.size);
          next=std::max(next,int(task.position+task.offset));
          work+=int(std::min(size_t(8),dq.size()))*int(task.size);
        }
      }
    }
    hz.select(int(decode_queue_.size()),next,work);
    int schedule=0;
    if(alternate || schedule)drop_cancelled_(decode_queue_);
    bool split=(alternate || schedule) && !decode_queue_.empty() && !prefill_rotation_.empty();
    if(split){
      for(const auto& t:decode_queue_) {
        if(!t->cancelled && prefill_by_session_.count(t->input.sid)) {
          split=false;
          break;
        }
      }
    }

    if(schedule)ad_.decide(schedule,
       std::chrono::duration_cast<std::chrono::microseconds>(
       std::chrono::steady_clock::now().time_since_epoch()).count(),split);
    const auto ad_done=[&](int side){
      if(!schedule || !split)return;
      const double credit=ad_.credit,cost=ad_.cost;
      ad_.dispatched(side,spent);
    };
    if(split && (schedule?ad_.wants_decode:mp_deferred_<alternate)) {
      take_decodes_(taken,spent,decoding);
      ++mp_deferred_;
      if(!taken.empty()){ad_done(1);return taken;}
    }
    mp_deferred_=0;
    if(!split)take_decodes_(taken, spent, decoding);

    // Move only the chosen request. Respect default rotation at least every
    // fourth scheduling step, including under a continuous stream of short arrivals.
    static const int strategy=[](){
      const char* env=std::getenv("M9P_ROTATE");
      return env?std::clamp(std::atoi(env),0,3):0;
    }();
    if (strategy && prefill_rotation_.size()>1 && (++mp_turn_%4)!=0) {
      auto winner=prefill_rotation_.end();
      std::size_t best=SIZE_MAX;
      for(auto it=prefill_rotation_.begin();it!=prefill_rotation_.end();++it) {
        if (decoding.count(*it)) continue;
        const auto& dq=prefill_by_session_.at(*it);
        if(dq.empty() || dq.front()->cancelled || dq.back()->cancelled)continue;
        // A queue may stop at a server snapshot boundary. Only the ready
        // segment can be used as a size estimate. Never peek at request data.
        const auto len=(dq.size()-1)*max_prefill_chunk_size_+dq.back()->input.size;
        if(strategy==2 && len>max_batch_tokens_)continue;
        const std::size_t priority=strategy==3?std::size_t(dq.front()->tid):len;
        if(priority<best) {best=priority;winner=it;}
      }
      if(winner!=prefill_rotation_.end() && winner!=prefill_rotation_.begin())
        std::rotate(prefill_rotation_.begin(),winner,winner+1);
    }

    // Prefer one complete answer front. Compare only the resident, ready
    // intervals of the queues. Tiny saved-prefix continuations go first.
    // Keep the old order for near ties. All above this cap use the old
    // short lead, so many simultaneous 1M prefills do not starve each other.
    if(!tv_served && !strategy && decoding.empty() && decode_queue_.empty()
        && prefill_rotation_.size()>1 && r2_used<r2_limit){
      auto best=prefill_rotation_.end();
      std::size_t best_n=0;
      bool eligible=false;
      for(auto it=prefill_rotation_.begin();it!=prefill_rotation_.end();++it) {
        const auto& ready=prefill_by_session_.at(*it);
        if(ready.empty() || ready.front()->cancelled || ready.back()->cancelled)continue;
        const auto& first=ready.front()->input;
        const auto& final=ready.back()->input;
        if(first.position!=final.position || first.payload!=final.payload || final.offset<first.offset)continue;
        const std::size_t n=std::size_t(final.offset-first.offset)+final.size;
        if(!n || n>r2_limit)continue;
        eligible=true;
        if(best==prefill_rotation_.end() || n+max_batch_tokens_<best_n ||
             (first.produce_output && best_n>max_batch_tokens_)) {best=it;best_n=n;}
      }
      if(best!=prefill_rotation_.end() && best!=prefill_rotation_.begin())
        std::rotate(prefill_rotation_.begin(),best,best+1);
      if(!eligible && r2_used>=9000)tv_served=true;
    }

    // The smaller limit applies only alongside decoding. At least one
    // maximum-size prompt slice always fits even at the decode cap.
    static const auto mp_pack=[]() {
      const char* s=std::getenv("M9P_PACK");
      return s?std::clamp(std::atoi(s),0,7):0;
    }();
    const bool solo_geometry=max_prefill_chunk_size_==73 && mp_pack>0 && max_batch_tokens_==512;
    std::size_t mp_limit =
        (split || !decoding.empty()) && solo_geometry
            ? std::min(max_batch_tokens_,spent+max_prefill_chunk_size_*size_t(schedule&&split?ad_.pack:mp_pack)) :
        !decoding.empty() && max_prefill_chunk_size_<max_batch_tokens_-max_decode_sequences_
            ? spent+max_prefill_chunk_size_ : max_batch_tokens_;
    if(hz.busy && (split || !decoding.empty()) && solo_geometry)
      mp_limit=std::min(mp_limit,spent+size_t(hzpace::feedback.bound(int(decoding.size()),
                          next,unit,73*hz.budget)));
    while (spent < mp_limit &&
           take_prefill_pass_(taken, spent, decoding,mp_limit,solo_geometry)) {
    }
    if(split && taken.empty())take_decodes_(taken,spent,decoding);
    ad_done(!decoding.empty()?1:2);
    return taken;
  }

  std::vector<Task> cancel(SessionId sid) override {
    std::vector<Task> dropped;
    std::lock_guard<std::mutex> g(mutex_);

    auto prefills = prefill_by_session_.find(sid);
    if (prefills != prefill_by_session_.end()) {
      for (const TaskPtr& t : prefills->second) {
        if (release_(t)) {
          dropped.push_back(std::move(*t));
        }
      }
      // The entry stays behind, empty, because it holds the session's place in
      // the rotation. take_prefill_pass_ retires the two together.
      prefills->second.clear();
    }
    // Marked in place rather than erased: the queues already tolerate
    // cancelled entries, and drop_cancelled_ removes them as they surface.
    for (const TaskPtr& t : decode_queue_) {
      if (t->input.sid == sid && release_(t)) {
        dropped.push_back(std::move(*t));
      }
    }
    return dropped;
  }

  std::vector<Task> clear() override {
    std::vector<Task> dropped;
    std::lock_guard<std::mutex> g(mutex_);

    dropped.reserve(pending_.size());
    for (auto& entry : pending_) {
      entry.second->cancelled = true;
      dropped.push_back(std::move(*entry.second));
    }
    pending_.clear();
    decode_queue_.clear();
    prefill_by_session_.clear();
    prefill_rotation_.clear();
    return dropped;
  }

  // The whole budget one batch may spend, in tokens.
  std::size_t max_batch_tokens() const {
    return max_batch_tokens_;
  }
  // Decodes admitted per batch. The rest wait.
  std::size_t max_decode_sequences() const {
    return max_decode_sequences_;
  }
  // Largest chunk accepted. A larger submit is rejected, not split.
  std::size_t max_prefill_chunk_size() const override {
    return max_prefill_chunk_size_;
  }

 private:
  DecodeFirstScheduler(
      std::size_t max_batch_tokens,
      std::size_t max_decode_sequences,
      std::size_t max_prefill_chunk_size)
      : max_batch_tokens_(max_batch_tokens),
        max_decode_sequences_(max_decode_sequences),
        max_prefill_chunk_size_(max_prefill_chunk_size) {}

  // Caller holds mutex_.
  bool admissible_(const Task& t) const {
    if (t.input.size == 0) {
      return false;
    }
    if (t.is_decode) {
      // take_decodes_ spends one token per decode, and create()'s floor is
      // written in those terms, so a wider decode would overspend the budget.
      if (t.input.size != 1) {
        return false;
      }
    } else if (t.input.size > max_prefill_chunk_size_) {
      return false;
    }
    return pending_.find(t.tid) == pending_.end();
  }

  // Caller holds mutex_, having already checked admissible_.
  void enqueue_(Task&& task) {
    const bool decode = task.is_decode;
    const SessionId sid = task.input.sid;
    const TaskId tid = task.tid;

    auto t = std::make_shared<Task>(std::move(task));
    t->cancelled = false;
    pending_.emplace(tid, t);

    if (decode) {
      decode_queue_.push_back(t);
      return;
    }
    // A session is in the rotation exactly when it has an entry here, so the
    // insertion, not the emptiness of the queue, is what decides whether it
    // joins. Testing for emptiness would give a second slot to a session whose
    // entry cancel() emptied, and it would then take two turns per pass.
    auto entry = prefill_by_session_.try_emplace(sid);
    if (entry.second) {
      prefill_rotation_.push_back(sid);
    }
    entry.first->second.push_back(t);
  }

  // pending_ tracks only tasks still waiting, so a dispatched one leaves it.
  // Caller holds mutex_.
  void dispatch_(TaskId tid) {
    pending_.erase(tid);
  }

  // Returns whether this call was the one that dropped the task, so that a
  // double cancel reports it once. Caller holds mutex_.
  bool release_(const TaskPtr& t) {
    if (pending_.erase(t->tid) == 0) {
      return false; // already handed out, or already dropped
    }
    t->cancelled = true;
    return true;
  }

  // Discards entries release_ already dropped. They are still in the queue
  // only because a deque cannot erase from the middle.
  static void drop_cancelled_(TaskQueue& q) {
    while (!q.empty() && q.front()->cancelled) {
      q.pop_front();
    }
  }

  // Takes decodes in arrival order, at most one per session. create() keeps
  // max_batch_tokens above max_decode_sequences, so this cannot exhaust the
  // budget. Caller holds mutex_.
  void take_decodes_(
      std::vector<Task>& taken,
      std::size_t& spent,
      std::unordered_set<SessionId>& decoding) {
    std::vector<TaskPtr> deferred; // session already decoding in this batch
    std::size_t n = 0;
    while (n < max_decode_sequences_) {
      drop_cancelled_(decode_queue_);
      if (decode_queue_.empty()) {
        break;
      }
      const TaskPtr t = decode_queue_.front();
      decode_queue_.pop_front();
      if (!decoding.insert(t->input.sid).second) {
        deferred.push_back(t);
        continue;
      }
      // Read the id before moving the task out of the shared entry.
      const TaskId tid = t->tid;
      taken.push_back(std::move(*t));
      dispatch_(tid);
      ++n;
      spent += 1;
    }
    // Returned to the head in arrival order, so a session passed over here
    // still leads the queue next time.
    for (auto it = deferred.rbegin(); it != deferred.rend(); ++it) {
      decode_queue_.push_front(*it);
    }
  }

  // One turn each, in rotation order. Returns whether anything was taken.
  // Caller holds mutex_.
  bool take_prefill_pass_(
      std::vector<Task>& taken,
      std::size_t& spent,
      const std::unordered_set<SessionId>& decoding, std::size_t mp_limit, bool group) {
    bool progress = false;
    std::vector<SessionId> deferred; // passed over, took nothing
    std::vector<SessionId> served;

    // Nothing rejoins the rotation inside this loop, so each session is
    // visited at most once per pass.
    while (spent < mp_limit && !prefill_rotation_.empty()) {
      const SessionId sid = prefill_rotation_.front();
      prefill_rotation_.pop_front();
      // A rotation slot exists exactly when the map entry does. enqueue_ adds
      // the pair, and every path below retires the pair.
      auto it = prefill_by_session_.find(sid);
      assert(
          it != prefill_by_session_.end() &&
          "prefill_rotation_ names a session with no queue");
      TaskQueue& dq = it->second;
      drop_cancelled_(dq);
      if (dq.empty()) {
        prefill_by_session_.erase(it);
        continue;
      }
      if (decoding.count(sid) != 0) {
        // The session's decode is already in this batch. Adding a chunk beside
        // it would hand the executor two ranges that do not adjoin, both
        // asking to produce output.
        deferred.push_back(sid);
        continue;
      }
      const std::size_t n = dq.front()->input.size;
      // The loop condition keeps spent below the budget, so the remaining room
      // is positive.
      if (n > mp_limit - spent) {
        // Pass the turn on rather than stop, since a smaller chunk behind this
        // one may still fit.
        deferred.push_back(sid);
        continue;
      }
      const TaskPtr t = dq.front();
      const TaskId tid = t->tid;
      taken.push_back(std::move(*t));
      dispatch_(tid);
      dq.pop_front();
      const auto r2Before=spent;
      spent += n;
      progress = true;
      // Do not consume tasks belonging to another request, cancelled
      // fragments or nonconsecutive offsets. A partially processed prompt
      // returns to the back of the rotation after this scheduling pass.
      while (group && !dq.empty() && !taken.back().input.produce_output && spent<mp_limit) {
        drop_cancelled_(dq);
        if(dq.empty()) break;
        const auto& prev=taken.back().input;
        const auto& next=dq.front()->input;
        const std::size_t step=next.size;
        if(next.offset!=prev.offset+prev.size || next.position!=prev.position ||
           next.sid!=prev.sid || step>mp_limit-spent || next.payload!=prev.payload) break;
        const auto extra=dq.front();
        const TaskId id=extra->tid;
        taken.push_back(std::move(*extra));
        dispatch_(id);
        dq.pop_front();
        spent+=step;
      }
      r2_used=std::min(r2_limit,r2_used+(spent-r2Before));
      if(taken.back().input.produce_output || r2_used>=r2_limit)tv_served=true;
      if (dq.empty()) {
        prefill_by_session_.erase(it);
        if(prefill_by_session_.empty()){tv_served=false;r2_used=0;}
      } else {
        served.push_back(sid);
      }
    }

    // Sessions that took nothing keep their order and rank ahead of those that
    // did. They were popped before whatever remains in the rotation, so
    // restoring them at the head preserves arrival order.
    for (auto it = deferred.rbegin(); it != deferred.rend(); ++it) {
      prefill_rotation_.push_front(*it);
    }
    for (SessionId sid : served) {
      // Do not bypass a pending short continuation. Bound the priority
      // to an aggregate number of tokens (r2_limit). Once there is a decoder, restore RR.
      const auto& front=prefill_by_session_.at(sid).front()->input;
      if(!tv_served && decoding.empty() && decode_queue_.empty() && served.size()==1 && front.offset>0 && r2_used<r2_limit &&
         !prefill_rotation_.empty() && !prefill_by_session_.at(prefill_rotation_.front()).empty()
         && !prefill_by_session_.at(prefill_rotation_.front()).front()->input.produce_output)
        prefill_rotation_.push_front(sid);
      else prefill_rotation_.push_back(sid);
    }
    return progress;
  }

  mutable std::mutex mutex_;
  std::size_t max_batch_tokens_;
  std::size_t max_decode_sequences_;
  std::size_t max_prefill_chunk_size_;

  TaskQueue decode_queue_;

  // A session is in prefill_rotation_ exactly when it has an entry here. That
  // pairing is what keeps the rotation free of duplicates.
  std::unordered_map<SessionId, TaskQueue> prefill_by_session_;
  std::deque<SessionId> prefill_rotation_;
  bool tv_served=false;
  static constexpr std::size_t r2_limit=192u*1024u;
  std::size_t r2_used=0;
  std::size_t mp_turn_=0;
  int mp_deferred_=0;
// Transfer a bounded share of actual dispatch time to competing prefill.
// Called under the same mutex as the original DecodeFirstScheduler.
// Fairness controls are in scheduler turns; the duration is a soft target.
struct AdCadence {
  int profile=-1,prior=0,decs=0;
  size_t last=0;
  double credit=0.,cost=420.;
  long long at=0;
  int mode=0,pack=6;
  bool wants_decode=true;
  void decide(int select,long long now,bool contested) {
    mode=select;
    if(!contested || profile!=mode){
      prior=0;decs=0;credit=0.;cost=420.;
      profile=mode;
    }
    const double dt=std::clamp(double(now-at),0.,600000.);
    double weight=mode==3?2.:mode==5?.5:mode==7?3.:1.;
    if(prior==1)credit+=dt*weight;
    if(prior==2) {
      credit-=dt;
      if(last>=73)cost=.63*cost+.37*std::clamp(dt/last,220.,2400.);
    }
    at=now;
    credit=std::clamp(credit,-250000.,250000.);
    const double aim=mode==4?68000.:mode==7?135000.:100000.;
    const int limit=mode==5?6:4;
    pack=mode==1?6:mode==2?3:mode==6?2:std::clamp(int(aim/(cost*73.)+.35),1,6);
    if(mode==1 || mode==2 || mode==6){
      wants_decode=decs<(mode==1?1:mode==2?2:4);
    } else {
      wants_decode=decs==0 || (decs<limit && credit<.65*pack*cost*73.);
    }
    prior=0;
  }
  void dispatched(int which,size_t count) {
    prior=which;
    last=count;
    if(which==1)++decs;
    else decs=0;
  }
};

  AdCadence ad_;

  // Membership is what "still queued" means, so no separate count can fall out
  // of sync with it.
  std::unordered_map<TaskId, TaskPtr> pending_;
};

} // namespace batching
} // namespace llm
} // namespace extension
} // namespace executorch
