#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
namespace r2bid {
struct Tree {
  int n;
  int rank[16];
  double cumulative[16];
};
static thread_local Tree forest[16];
static thread_local int strategy=0;
static thread_local int prior=0;
static inline int cap(int c,int base,int mode) {
  if(!mode||c<=1||c>16)return base;
  if(mode==3)return base;
  if(mode==4)return c==4?12:c==8?12:c==16?8:base;
  if(mode==5)return c<=8?16:12;
  return c<=4?16:c<=10?12:8;
}
// Wall time in ms, incl. shared draft, mask and rollback. The output price
// is computed on the complete simultaneous batch, not on individual trees.
static inline double price(int c,int n,int pos) {
  int m=c*n;
  double x=std::max(0.,std::min(8.,(pos-8192.)/122880.));
  double draft=3.44+.96*c+(n>8?.13*c:0.);
  double t=m<=16?23.9:m<=32?27.85:m<=48?32.9:m<=64?38.55:
        m<=80?43.7:m<=96?46.6:m<=112?50.4:m<=128?54.55:m<=160?73.4:79.8+.32*(m-192);
  double read=c<=1?4.78:c==2?9.45:4.3+std::max(m/16.,double(c)*.8)*2.99;
  return draft+t+x*read;
}
static inline int decide(int c,int cap,int pos,int mode) {
  if(!mode||mode==4||mode==5||cap<8||c==1||c>16)return cap;
  for(int j=0;j<c;++j)if(forest[j].n!=cap)return cap;
  int width=cap;
  double peak=-1.;
  for(int b=cap;b>=6;b-=2) {
    double mass=0.;
    for(int j=0;j<c;++j)mass+=forest[j].cumulative[b-1];
    // A conservative margin compensates for overconfidence at large depths.
    const double value=(c+(mass-c)*(mode==2?.79:1.))/price(c,b,pos);
    if(value>1.008*peak){peak=value;width=b;}
  }
  return width;
}
}
