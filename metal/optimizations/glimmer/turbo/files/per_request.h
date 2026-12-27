// Request-local accounting for the optional preview. No engine, RID or prompt
// map. The owner follows one Generation from submission through completion.
// A reused Session gets another owner even if every prompt token was a hit.
#pragma once
#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>
namespace ad_usage {
inline thread_local int opening_room=0;
constexpr int count=64;
using Number=std::atomic<uint64_t>;
struct Step{
    int asked=-1, width=0, accepted=0;
    bool loaded=false,early=false,boundary=false,invalid=false;
};
inline thread_local std::vector<Step> batch;
inline void begin(size_t n,int asked,bool loaded,bool early){
    batch.assign(n,Step{asked,0,0,loaded,early,false,false});
}
inline void verified(size_t i,int d,int j){
    if(i>=batch.size())return;
    auto& s=batch[i];
    if(s.width || d<1 || d>=count || j<0 || j>d)s.invalid=true;
    else {s.width=d;s.accepted=j;}
}
struct Counts{
    Number asked[count]{},used[count]{};
    Number accepted{0},raw{0},separate{0},off{0},early{0},limit{0},zero{0},other{0},unknown{0};
    void add(size_t i,size_t n){
        if(i>=batch.size()){++unknown;return;}
        const auto& s=batch[i];
        const auto bonus=size_t(s.accepted)+1;
        if(s.invalid || s.asked<0 || s.asked>=count || n<bonus || n>bonus+1 ||
           (s.width==0 && n!=1)){++unknown;return;}
        ++asked[s.asked];++used[s.width];
        accepted+=s.accepted;raw+=n;separate+=n-bonus;
        if(!s.width){
            if(!s.loaded)++off;
            else if(!s.asked)++zero;
            else if(s.early)++early;
            else if(s.boundary)++limit;
            else ++other;
        }
    }
};
// Used ONLY for two synchronous calls (generate_async submission, emitting
// the already settled terminal). Neither side depends on a thread surviving.
// Lifetime of counts is held by TextRequest and Generation independently.
using Handle=std::shared_ptr<Counts>;
inline thread_local Handle ticket;
struct Scope{
    Handle saved;
    explicit Scope(Handle h):saved(std::exchange(ticket,std::move(h))){}
    Scope(const Scope&)=delete;
    Scope& operator=(const Scope&)=delete;
    ~Scope(){ticket=std::move(saved);}
};
} // namespace ad_usage
