#pragma once
// Research binary only. No component of this observer is linked into release workers.
#include <CommonCrypto/CommonDigest.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>
namespace ox_observe {
inline long long us() {
  return std::chrono::duration_cast<std::chrono::microseconds>(
      std::chrono::steady_clock::now().time_since_epoch()).count();
}
inline std::string sha(const void* data, size_t n) {
  unsigned char hash[32];
  CC_SHA256(data, static_cast<CC_LONG>(n), hash);
  static const char digits[] = "0123456789abcdef";
  std::string out(64,'0');
  for(size_t i=0;i<32;++i){
    out[2*i]=digits[hash[i]>>4];
    out[2*i+1]=digits[hash[i]&15];
  }
  return out;
}
inline FILE* open_out(const char* name) {
  auto root = std::getenv("OX_EVENTS");
  if(!root) return nullptr;
  FILE* f = std::fopen((std::string(root)+"/"+name).c_str(),"wbx");
  if(!f) throw std::runtime_error(name);
  std::setvbuf(f,nullptr,_IOLBF,0);
  return f;
}
struct Watch {
  using Key=std::pair<uint64_t,int>;
  struct Target {int id; bool take;};
  FILE *events=open_out("events.csv"), *rows=nullptr, *data=nullptr;
  std::map<Key,Target> expected;
  std::set<Key> seen;
  int written=0;
  Watch() {
    if(events) std::fprintf(events,"us,stage,elapsed_us,seed,position,n,rows,a,b,hash\n");
    const auto* history=std::getenv("OX_TEACHER");
    if(!history) return;
    FILE* f=std::fopen(history,"r");
    if(!f)throw std::runtime_error("history");
    unsigned long long seed;
    int pos,id,take;
    while(std::fscanf(f,"%llu %d %d %d",&seed,&pos,&id,&take)==4) {
      if(!expected.emplace(Key{seed,pos},Target{id,take!=0}).second)
        throw std::runtime_error("duplicate teacher key");
    }
    if(!std::feof(f) || expected.empty())throw std::runtime_error("invalid history");
    std::fclose(f);
    rows=open_out("draws.csv");
    if(!rows)throw std::runtime_error("no score report");
    std::fprintf(rows,"seed,position,draw,forced,rows,row,serial,sha256\n");
    if(auto path=std::getenv("OX_RAW")){
      data=std::fopen(path,"wbx");
      if(!data)throw std::runtime_error("score sink");
      std::setvbuf(data,nullptr,_IONBF,0);
    }
  }
  void event(const char* stage, long long start, uint64_t seed, int pos,
             int n=0, int r=0, int a=0, int b=0, const std::string& hash={}) {
    if (!events) return;
    auto now=us();
    std::fprintf(events,"%lld,%s,%lld,%llu,%d,%d,%d,%d,%d,%s\n",now,stage,
        start ? now-start : 0,static_cast<unsigned long long>(seed),pos,n,r,a,b,hash.c_str());
  }
  int sample(uint64_t seed,int pos,int drawn,const float* x,int vocab,int r,int row) {
    const Key key{seed,pos};
    auto it=expected.find(key);
    if(it==expected.end()) return drawn; // outside output limit or request subset
    if(vocab!=202048 || !seen.insert(key).second)
      throw std::runtime_error("invalid or repeated score row");
    const auto target=it->second;
    const auto hash=target.take?sha(x,sizeof(float)*vocab):std::string();
    if(target.take && data && std::fwrite(x,sizeof(float),vocab,data)!=size_t(vocab))
      throw std::runtime_error("score write");
    std::fprintf(rows,"%llu,%d,%d,%d,%d,%d,%d,%s\n",
        static_cast<unsigned long long>(seed),pos,drawn,target.id,r,row,
        target.take ? written++ : -1,hash.c_str());
    return target.id;
  }
};
inline Watch& watch() {
  static Watch w;
  return w;
}
} // namespace ox_observe
