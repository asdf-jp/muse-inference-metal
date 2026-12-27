#pragma once
// Information travels only across the matching, synchronous PTE invocation.
namespace exunused {
inline thread_local int skip=0;
struct Scope {
  int saved;
  explicit Scope(int kind):saved(skip){skip=kind;}
  Scope(const Scope&)=delete;
  ~Scope(){skip=saved;}
};
}
