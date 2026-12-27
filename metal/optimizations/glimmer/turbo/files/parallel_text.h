#pragma once
#include "ex_lanes.h"
#include <pytorch/tokenizers/hf_tokenizer.h>
#include <CommonCrypto/CommonDigest.h>
#include <array>
#include <filesystem>
#include <fstream>
#include <future>
#include <string>
#include <mutex>
#include <vector>
#include <algorithm>

namespace extext {
using Read=tokenizers::HFTokenizer;
using Result=decltype(std::declval<const Read&>().encode(std::declval<const std::string&>(),0,0));
// @shared tokenizer.inc
inline std::vector<size_t> cuts(const std::string& text,size_t count) {
  std::vector<size_t> limits{0};
  if(count<2||text.size()<count*8)return limits;
  const auto len=text.size()/count;
  for(size_t k=1;k<count;++k){
    size_t point=k*len, radius=len/3;
    for(size_t d=0;d<radius;++d){
      if(after_lf(text,point+d)){limits.push_back(point+d);break;}
      if(d&&after_lf(text,point-d)){limits.push_back(point-d);break;}
    }
    if(limits.size()!=k+1)return {0};
  }
  limits.push_back(text.size());
  return limits;
}
// A flight exists only while some live request is currently encoding a
// prefix. Never memoize plaintext or allow a hash to decide identity.
using Words=std::decay_t<decltype(*std::declval<Result&>())>;
using Shared=std::shared_ptr<const Words>;
struct Flight {
  const std::string* input;
  size_t cut;
  std::promise<Shared> output;
  std::shared_future<Shared> ready=output.get_future().share();
  Flight(const std::string& s,size_t n):input(&s),cut(n){}
};
struct Ongoing {
  std::mutex lock;
  std::array<Flight*,multi::readers> entries{};
};
struct Stop {
  Ongoing& work; int id;
  ~Stop(){
    std::lock_guard<std::mutex> hold(work.lock);
    work.entries[id]=nullptr;
  }
};

struct Pool {
  Ongoing work;
  std::array<std::mutex,multi::readers+2> busy;
  std::vector<std::shared_ptr<Read>> copies;
  bool enabled=false;
  explicit Pool(std::vector<std::shared_ptr<Read>> readers,bool allow)
    :copies(std::move(readers)),enabled(allow && copies.size()==multi::readers+2){}
};
inline thread_local Pool* visiting=nullptr;
struct Lease {
  Pool* previous;
  std::unique_lock<std::mutex> lock;
  Lease(Pool& owner,int i):previous(visiting),lock(owner.busy.at(i)) {visiting=&owner;}
  Lease(const Lease&)=delete;
  ~Lease(){visiting=previous;}
};
inline Result split(const std::string& text,Pool& owner,int id,size_t threshold=98304,
                    size_t* used=nullptr) {
  const auto& reader=*owner.copies.at(id);
  if(!owner.enabled || text.size()<threshold || multi::long_pending.load(std::memory_order_relaxed)>1)
    return reader.encode(text,0,0);
  std::vector<int> ids{id};
  std::vector<std::unique_lock<std::mutex>> borrowed;
  for(int i=multi::readers;i<multi::readers+2;++i){
    std::unique_lock<std::mutex> hold(owner.busy[i],std::try_to_lock);
    if(hold.owns_lock()){borrowed.emplace_back(std::move(hold));ids.push_back(i);}
  }
  auto parts=cuts(text,ids.size());
  if(parts.size()!=ids.size()+1 || ids.size()==1)return reader.encode(text,0,0);
  if(used)*used=ids.size();
  auto read_part=[&](size_t i){
    return owner.copies[ids[i]]->encode(text.substr(parts[i],parts[i+1]-parts[i]),0,0);
  };
  std::vector<std::future<Result>> work;
  for(size_t i=1;i<ids.size();++i)work.emplace_back(std::async(std::launch::async,read_part,i));
  auto first=read_part(0);
  if(!first.ok())return first;
  auto& all=*first;
  all.reserve(all.size()*ids.size()+8);
  for(auto& f:work){
    auto rest=f.get();
    if(!rest.ok())return rest;
    all.insert(all.end(),rest->begin(),rest->end());
  }
  return first;
}
inline Result wave(const std::string& text,Pool& owner,int id,size_t threshold=98304,
                   bool* paired=nullptr){
  auto fallback=[&](){return split(text,owner,id,threshold);};
  if(!owner.enabled || text.size()<threshold || text.size()<256 ||
      id<0 || id>=multi::readers)return fallback();
  const auto& reader=*owner.copies.at(id);
  size_t cut=0;
  std::shared_future<Shared> result;
  auto& work=owner.work;
  auto here=std::make_unique<Flight>(text,0);
  {
    std::lock_guard<std::mutex> guard(work.lock);
    for(auto* other:work.entries){
      if(!other || other->cut>=text.size() || !after_lf(text,other->cut))continue;
      if(text.compare(0,other->cut,*other->input,0,other->cut)!=0)continue;
      cut=other->cut;result=other->ready;break;
    }
    if(!result.valid()){
      size_t gap=std::min<size_t>(8192,text.size()/8);
      for(size_t j=text.size()-gap;j>text.size()-gap*2;--j)
        if(after_lf(text,j)){cut=j;break;}
      if(cut && !work.entries[id]){
        here->cut=cut;
        work.entries[id]=here.get();
      }else cut=0;
    }
  }
  if(!cut)return fallback();
  Shared words;
  if(result.valid()){
    if(paired)*paired=true;
    try {words=result.get();}catch(const std::future_error&){return fallback();}
  }else{
    Stop stop{work,id};
    auto part=split(text.substr(0,cut),owner,id,threshold);
    if(part.ok())words=std::make_shared<Words>(std::move(*part));
    here->output.set_value(words);
  }
  if(!words)return fallback();
  auto suffix=reader.encode(text.substr(cut),0,0);
  if(!suffix.ok())return fallback();
  Words joined;joined.reserve(words->size()+suffix->size());
  joined.insert(joined.end(),words->begin(),words->end());
  joined.insert(joined.end(),suffix->begin(),suffix->end());
  return Result(std::move(joined));
}

}
