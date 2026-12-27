#pragma once
namespace ox {
inline thread_local bool filling=false, fill_chain=false;
struct FillScope{
  bool& state;
  bool before;
  FillScope(bool& v,bool next):state(v),before(v){state=next;}
  ~FillScope(){state=before;}
};
} // namespace ox
