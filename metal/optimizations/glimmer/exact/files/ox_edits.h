#pragma once
// File checks and audited break predicate adapted from tuning/exact/parallel_text.h.
// Singleton, immutable tokenizer loaded by the batching worker.
#include <CommonCrypto/CommonDigest.h>
#include <algorithm>
#include <atomic>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <vector>
namespace ox_text {
inline std::atomic<const void*> registered{nullptr};
// @shared tokenizer.inc
// Find a split on *both* sides of an edit. Check every byte of the
// retained prefix; no fingerprint is used as a key. Degenerate cases
// (very early edit, no safe LF, large removal/change) take the stock path.
inline size_t shared_cut(const std::string& old,const std::string& text) {
  size_t n=std::min(old.size(),text.size()), len=std::max(old.size(),text.size());
  size_t limit=std::min(len/4,size_t(65536));
  if(!n || n<=len-limit)return 0;
  size_t same=0;
  constexpr size_t step=8192;
  while(same+step<=n && !std::memcmp(old.data()+same,text.data()+same,step))same+=step;
  if(same+step < len-limit)return 0;
  while(same<n && old[same]==text[same])++same;
  while(same>len-limit){
    if(after_lf(text,same) && after_lf(old,same))return same;
    --same;
  }
  return 0;
}
template<class Tokenizer>
inline std::optional<std::vector<uint64_t>> suffix(const Tokenizer& tok,
    const std::string& old,const std::vector<uint64_t>& ids,
    const std::string& text,size_t threshold=16384) {
  if(old.size()<threshold || text.size()<threshold || ids.empty())return {};
  auto cut=shared_cut(old,text);
  if(!cut)return {};
  // Re-tokenize the old tail to locate and verify the exact token boundary.
  // BOS and EOS are both disabled. Each LF boundary ends an isolated
  // pre-token. Even an error in either tail returns to full official encode.
  auto previous=tok.encode(old.substr(cut),0,0);
  if(!previous.ok() || previous->empty() || previous->size()>=ids.size() ||
     !std::equal(previous->rbegin(),previous->rend(),ids.rbegin()))return {};
  size_t cnt=ids.size()-previous->size();
  auto next=tok.encode(text.substr(cut),0,0);
  if(!next.ok() || next->empty() || next->size()+cnt>1048576)return {};
  std::vector<uint64_t> out;
  out.reserve(cnt+next->size());
  out.insert(out.end(),ids.begin(),ids.begin()+cnt);
  out.insert(out.end(),next->begin(),next->end());
  return out;
}
} // namespace ox_text
