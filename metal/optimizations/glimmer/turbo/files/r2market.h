#pragma once
#include <cstdint>
#include <algorithm>
#include <cmath>
namespace r2market {
// Physical rows in this block are C*b. Table entries are the host median
// (target + branch restoration), in ms for a fully occupied GPU step. The
// draft has already run, so charge the same draft price at all widths.
// Don't extrapolate the 8K FFN prices: 128 and 160 rows are not adjacent
// points on a smooth line. Larger positions use the 128K-512K slope.
struct Rate {int c,b; double d,v8,v128,v512;};
inline constexpr Rate table[]={
 {4,8,7.8,27.90,37.15,65.98},{4,12,7.8,33.37,44.13,79.57},
 {4,16,7.8,38.00,55.44,108.90},
 {8,4,13.4,28.88,37.74,65.98},{8,6,13.4,33.52,44.43,80.02},
 {8,8,13.4,39.24,56.14,112.06},{8,12,13.4,46.87,69.04,143.10},
 {8,16,13.4,53.54,87.18,206.20},
 {16,4,19.9,41.64,59.04,115.34},{16,6,19.9,49.08,72.09,145.70},
 {16,8,19.9,57.05,90.69,201.15}
};
inline double predicted(const Rate& r, int pos){
  double k=std::max(8.,double(pos)/1024.);
  if(k<=128.)return r.v8+(r.v128-r.v8)*((k-8.)/120.);
  return r.v128+(r.v512-r.v128)*((k-128.)/384.);
}
// Per-owner state, cleared with the tape. Never shared with another request.
struct Track{
  int next=-1,last_c=0,used=0,age=0;
  double d=0.,r=1.,err=0.;
  bool ready(int c,int pos)const{return age && c==last_c && pos==next;}
  void finish(int c,int b,int pos,int hit,double mass,long long aux,long long target){
    const Rate* ref=nullptr;
    for(auto& v:table)if(v.c==c && v.b==b)ref=&v;
    if(!ref||mass<1.||mass>b+1e-5||hit<0||hit>=b||aux<1||target<1){
      age=0;return;
    }
    if(!ready(c,pos)){age=0;d=ref->d;r=1.;err=0.;}
    next=pos+hit+1;last_c=c;used=b;age=std::min(8,age+1);
    // A single cache miss, JIT or temporary rejection is not the latency of
    // the next step. Bound both the sample and its influence.
    d=.76*d+.24*std::clamp(aux*.001,.6*ref->d,1.65*ref->d);
    r=.76*r+.24*std::clamp(target*.001/predicted(*ref,pos),.80,1.35);
    err=.7*err+.3*std::clamp((hit+1.-mass)/b,-.55,.55);
  }
};
struct Sample{
  Track* who=nullptr;
  int pos=0;
};
inline thread_local Sample sessions[16];
inline thread_local int limit_mode=0;
inline int cap(int c,int base,int mode,int pos){
  const int f=limit_mode;
  if(f>=10 && f<=13){
    if(c==4 && pos>=120*1024)return 12;
    if(c==8 && (f==11 || pos<96*1024))return 8;
    if(c==7 && f>=12 && pos<96*1024)return 8;
    if(c==6 && f==13 && pos<96*1024)return 8;
  }
  if(f==8 && c==4 && pos>=120*1024)return 12;
  if(f==9 && (c==4 || c==8) && pos>=120*1024)return c==4?12:8;
  if((f>=1 && f<=5) || (f==6 && pos>=96*1024) || (f==7 && pos>=144*1024)){
    if(c==4)return 12;
    if(c==8)return 8;
    if(c==16)return f==3?6:8;
    if(f==4 || f==5){
        if(c==3)return pos>=131072?12:16;
        if(c==5)return 12;
        if(c==6 || c==7)return (pos>=98304 || f==5)?8:12;
        if(c>=9 && c<=12)return 8;
        if(c>=13 && c<=15)return (pos>=196608 || f==5)?6:8;
    }
  }
  if(c==4)return pos>=162*1024?12:16;
  if(c==8)return pos>=256*1024?8:mode==8&&pos<48*1024?16:12;
  if(c==16)return 8;
  return base;
}
template<class Trees>
inline int decide(int c,int cap,int pos,int mode,const Trees& trees,int base){
  if(c!=4 && c!=8 && c!=16)return cap;
  if(limit_mode==2 || limit_mode==3)return cap;
  int prior=0,n=0;
  double d=0.,r=0.,e=0.;
  for(int j=0;j<c;++j){
    if(trees[j].n!=cap)return cap;
    const auto s=sessions[j];
    if(!s.who || !s.who->ready(c,s.pos))continue;
    ++n;d+=s.who->d;r+=s.who->r;e+=s.who->err;prior=s.who->used;
  }
  if(n*4<c*3 || mode==7){n=0;prior=0;}
// Compute a stopping time for each common width. At b we know only
// the first b nodes and the b-1 independent words that selected them.
// No test uses candidate scores from later nodes. When stopping at b,
// all b-1 opened words are coupled, even for nodes with no winning child.
  for (auto& old:table) {
    int b=old.b;
    if(old.c!=c || b<6 || b>=cap)continue;
    const double price=(n?d/n:old.d)+(n?r/n:1.)*predicted(old,pos);
    const double margin=prior==b?1.02:prior>b?.985:base==b?1.01:1.0;
    double present=0.,tail=0.,forecast[16]{},decay[16]{};
    for(int i=0;i<c;++i){
      const double* s=trees[i].cumulative;
      const double u=std::max(0.,s[b-1]-s[b-2]);
      const double v=std::max(0.,s[b-2]-s[b-3]);
      const double z=std::max(0.,s[b-3]-s[b-4]);
      // The next marginal is nonincreasing in greedy expansion order.
      // Shrink the ratio of the latest three marginals towards 0.885.
      const double history=n && sessions[i].who && sessions[i].who->ready(c,sessions[i].pos)
          ? sessions[i].who->err : 0.;
      const double factor=std::clamp(1.+history+(n?.25*e/n:0.),.8,1.2);
      present+=s[b-1];
      forecast[i]=(.85*u+.15*v)*factor;
      const double ratio=std::clamp(std::sqrt((u+.01)/(z+.01)),.63,1.);
      decay[i]=mode==7?.90:mode==9?.81:mode==10?.96:.55*ratio+.45*.885;
    }
    bool extend=false;
    int width=b;
    for(auto& next:table) {
      if(next.c!=c || next.b<=b || next.b>cap)continue;
      for(;width<next.b;++width)for(int i=0;i<c;++i){
        forecast[i]*=decay[i];tail+=forecast[i];
      }
      const double after=(n?d/n:next.d)+(n?r/n:1.)*predicted(next,pos);
      if((present+tail)*price>present*after*margin){extend=true;break;}
    }
    if(!extend)return b;
  }
  return cap;

}
}
