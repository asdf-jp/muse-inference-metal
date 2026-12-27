#include <vector>
#include <utility>
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cmath>
#include <cstring>
#include <stdexcept>
namespace extree {
struct Plan {
  bool split=false;
  uint8_t parent[16]{},level[16]{};
  int shift(int r)const{return split?r-int(level[r]):0;}
  template<typename Tokens>
  int next(int r,const Tokens& z,uint64_t target,int b)const{
    if(!split)return r+1<b && z[r+1]==target?r+1:-1;
    for(int j=r+1;j<b;++j)if(parent[j]==r && z[j]==target)return j;
    return -1;
  }
  uint64_t mapping(int r)const {
    const int depth=r-shift(r);
    uint64_t bits=r-depth;
    for(int h=depth;h>0;--h){
      bits|=uint64_t(r)<<(4*h);
      r=split?int(parent[r]):r-1;
    }
    if(r)throw std::runtime_error("bad ancestry");
    return bits;
  }
};
inline thread_local std::array<Plan,64> plan;
inline thread_local int width=0,owners=0;
inline thread_local bool active=false;
struct Restore {
  int sid=-1,src=0,dst=0,count=0;
  int last=0;
  std::array<int,16> offsets{};
};
inline thread_local Restore promotion;
inline int pack(int owner,int position){
  if(active && (position<0||position>=1048576||owner<0||owner>=owners))
    throw std::runtime_error("tree position");
  return position;
}
inline void append(std::vector<int>& info,int off,int b) {
  if(!active)return;
  if(width<2 || width>16 || off<0 || off+b>owners)throw std::runtime_error("tree map");
  for(int j=0;j<b;++j)for(int k=0;k<16;++k){
    uint64_t map=k<width?plan[off+j].mapping(k):0;
    info.push_back(int(map&0xffffffffu));info.push_back(int(map>>32));
  }
}
inline void reset(int b) {
  plan.fill({});width=b;owners=0;active=false;promotion={};
}
inline void begin(int n){
  owners=n;
  for(int i=0;i<n;++i)active|=plan[i].split;
}

// Set only for the verification subcall that also carries the reader.
// The owner count remains the number of actual tree proposals.
inline thread_local int reading=0;
struct ReadSpan {
  explicit ReadSpan(int n) { if(reading)throw std::runtime_error("nested reader");reading=n; }
  ~ReadSpan(){reading=0;}
};
struct ReaderOnly {
  bool prior=active;
  ReaderOnly(){active=false;}
  ~ReaderOnly(){active=prior;}
};

inline int shift(size_t index) {
  if(reading && index>=size_t(width*owners))return 0;
  return active ? plan.at(index/width).shift(index%width) : 0;
}
struct Scope {
  explicit Scope(int n){begin(n);}
  ~Scope(){active=false;}
};
struct Options {
  int cap=16,fan=4,context=1048576;
};
inline constexpr Options options;
// Offline fit on e3_pathlog and link0_links. Only the auxiliary verifier's
// proposal order depends on these coefficients. Include a "none of the
// proposed tokens" class with a constant logit of zero.
inline bool predict(const int64_t* ids,const float* logits,float u,int depth,double* posterior) {
  constexpr double coeff[24]={3.839235704993321,1.5087808881892828,-2.851568504687409,0.702253763361812,1.295587416674064,-1.4098337206839837,-1.0411494055227453,-0.10142523522155374,-0.03795445922505599,0.3041452010038576,0.2847380200318671,0.43131671602719335,-1.8837258510825254,0.14904563492150655,-0.10983031091695238,-1.2831226375999287,-0.384500119765398,-0.10316989892893254,-0.003623711700634209,0.3254685840724805,-0.7235762497427705,0.15915913228230072,0.2525844585448604,0.30928319384325403};
  int rank[16],by_id[16];
  for(int j=0;j<16;++j){
    if(!std::isfinite(logits[j]))return false;
    rank[j]=by_id[j]=j;
  }
  std::sort(rank,rank+16,[&](int a,int b){
    return logits[a]!=logits[b]?logits[a]>logits[b]:ids[a]<ids[b];});
  std::sort(by_id,by_id+16,[&](int a,int b){return ids[a]<ids[b];});
  const double best=logits[rank[0]];
  double weights[16],total=0.,s=0.;
  for(int j:rank){
    const double gap=(best-logits[j])/.8;
    weights[j]=float(std::exp(-gap));
    total+=weights[j];
    s+=gap*weights[j];
  }
  double mass=0.;
  bool keep[16]={};
  for(int j:rank){
    mass+=weights[j];keep[j]=true;
    if(mass>=.95f*total)break;
  }
  const double peak=1./total, normal=std::log(total);
  const double entropy=s/total+normal;
  double lo=0.,z=1.;
  for(int j:by_id){
    double p=weights[j]/total;
    double hi=keep[j]?lo+weights[j]/mass:lo;
    const double l=u-lo,r=hi-u;
    double delta=std::max(0.,-std::min(l,r));
    double hit=double(keep[j] && l>=0. && r>0.);
    const double scaled=delta/(p+.01);
    const double dist=std::min(5.,(best-logits[j])/.8+normal);
    const double values[24]={1.,peak,entropy,depth*.1,1./(depth+1),p,std::min(10.,best-logits[j]),
      double(j==rank[0]),double(keep[j]),hit,
      std::min(1.,delta*50),std::min(1.,delta*10),std::min(1.,delta*3),
      std::min(1.,10*std::max(0.,std::min(l,r))),std::min(1.,4*std::abs(u-.5*(lo+hi))),p*delta,
      std::min(1.,std::max(0.,.5-std::min(.5,delta))*3)*p,hit*peak,hit*depth*.1,
      std::min(1.,std::abs(u-.5)*2)*p,
      std::min(1.,scaled*.2),std::min(1.,scaled),hit*double(j==rank[0]),dist};
    double fitted=0.;
    for(int t=0;t<24;++t)fitted+=values[t]*coeff[t];
    posterior[j]=std::exp(fitted);
    z+=posterior[j];
    lo=hi;
  }
  if(!std::isfinite(z))return false;
  for(int j=0;j<16;++j)posterior[j]/=z;
  return true;
}
}


// One ephemeral prefix cache, confined to an uninterrupted cold text run.
// The backing is immutable and identity includes control-block ownership.
// Tokenized data, session id or the address alone are insufficient.
#include <memory>
namespace r2packet {
struct Storage { virtual ~Storage()=default; };
// Semantically immutable intervals. Repack adjacent full pages when the
// covered interval doubles. Only a benchmark build uses two sets of pages.
// No older table is retained after the request loses its contiguous prefix.
struct Windows {
  int lo[35]{},sz[35]{},count=0;
  Windows(int end,int step,int top,bool enabled){
    if(!enabled)return;
    if(end<0 || end>1048576 || end%1024 || step<32768 ||
       step%1024 || top<step || top>1048576)
      throw std::logic_error("invalid cold KV geometry");
    int start=0;
    while(start<end){
      int take=step;
      while(take<=top/2 && take<=((end-start)/2))take*=2;
      if(take>end-start)take=end-start;
      if(start%step || !take || count>=34)
        throw std::logic_error("broken cold KV schedule");
      lo[count]=start;sz[count]=take;++count;
      start+=take;
    }
    lo[count]=end;sz[count]=step; // masked tail uses lower end only
  }
};
template<class A>struct PageTable:Storage{
  struct Slice { int layer,base,extent,tag; std::vector<A> plane; };
  std::vector<Slice> records;
  std::vector<A>* findRange(int l,int pos,int size,int tag){
    for(auto& z:records)if(z.layer==l && z.base==pos &&
        z.extent==size && z.tag==tag)return &z.plane;
    return nullptr;
  }
  void storeRange(int l,int pos,int size,int tag,int edge,
                  std::vector<A>&& v){
    if(size<32768 || pos<0 || pos+size>edge || edge>1048576)
      throw std::logic_error("cold KV admission beyond prefix");
    for(auto it=records.begin();it!=records.end();){
      if(it->layer==l && it->tag==tag && it->base<pos+size && pos<it->base+it->extent){
        it=records.erase(it);
      }else ++it;
    }
    records.push_back({l,pos,size,tag,std::move(v)});
  }
};
inline thread_local std::unique_ptr<Storage> bank;
inline thread_local std::weak_ptr<const void> source;
inline thread_local int64_t seq=-1;
inline thread_local int current=-1,expected=-1;
inline void reset(){
  bank.reset();source.reset();current=-1;expected=-1;seq=-1;
}
inline void advance(const std::shared_ptr<const void>& request,int64_t sid,int pos,int n){
  if(pos==0 || sid!=seq || expected!=pos || !request || source.expired() ||
      source.owner_before(request) || request.owner_before(source) ||
      source.lock().get()!=request.get()){
    reset();
    if(pos!=0 || !request)return;
    source=request;seq=sid;
  }
  current=pos;expected=pos+n;
}
}

