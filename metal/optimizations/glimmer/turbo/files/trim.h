#pragma once
namespace r2draft {
struct Frame {
  int c,p,mode;
};
inline thread_local Frame current{};
struct Guard {
  Frame old=current;
  Guard(int c,int p,int mode){current={c,p,mode};}
  ~Guard(){current=old;}
};
inline int keep(int layer,int batch,int p,int mode) {
  if(batch<4||batch>16||p<4||p>=16||!mode)return 16;
  if(mode==2 && layer<2)return 16;
  if(mode==5 && layer<4)return 16;
  if(mode==6 && batch<12)return 16;
  int live=p;
  if(mode==3)live+=2;
  if(mode==4)live=layer<=1?12:p;
  if(mode==7)live=layer>=2?p:16;
  if(mode==8)live=layer>=1?p:16;
  if(mode==9)live=layer>=3?p:16;
  if(mode==10)live=layer<2?p+4:p;
  if(live>16 || (batch*live+63)/64>=(batch*16+63)/64)return 16;
  return live;
}
}
