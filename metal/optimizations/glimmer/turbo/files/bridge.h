#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
namespace r2bridge {
constexpr int dim=40;
struct Proposal {
  int rank[16],ordered[16],count=0;
  float prob[16];
  double total=0.,valid=0.,entropy=0.;
  void init(const int64_t* ids,const float* logits) {
    for(int j=0;j<16;++j)rank[j]=j;
    std::sort(rank,rank+16,[&](int a,int b){
      return logits[a]!=logits[b]?logits[a]>logits[b]:ids[a]<ids[b];});
    for(int j:rank){
      const double gap=logits[rank[0]]-logits[j];
      prob[j]=float(std::exp(-gap));
      entropy+=gap*prob[j];total+=prob[j];
    }
    entropy=entropy/total+std::log(total);
    for(int j:rank){
      ordered[count++]=j;
      valid+=prob[j];
      if(valid>=.95f*total)break;
    }
    std::sort(ordered,ordered+count,[&](int i,int j){return ids[i]<ids[j];});
  }
  void features(const int64_t* ids,const float* logits,int depth,double u,double out[16][dim]) const {
    double left=0.,lo[16]{},hi[16]{};
    int ord[16]{},pick=0;
    for(int k=0;k<16;++k)ord[rank[k]]=k;
    for(int k=0;k<count;++k){
      const int j=ordered[k];
      lo[j]=left/valid;
      left+=prob[j];hi[j]=left/valid;
      if(u>=lo[j])pick=j;
    }
    double w=prob[pick]/valid,location=(u-lo[pick])/w;
    double side=std::min(1.,std::abs(2.*location-1.));
    for(int j=0;j<16;++j){
      if(ord[j]>=count){
        double a=0.;
        for(int k=0;k<count;++k)if(ids[ordered[k]]<ids[j])a+=prob[ordered[k]];
        hi[j]=lo[j]=a/valid;
      }
      double h=double(j==pick),k=double(ord[j]<count);
      double p=prob[j]/total,gap=std::min(9.,double(logits[rank[0]]-logits[j]));
      double d=depth*.1,z=double(!depth);
      double near=std::max(0.,std::max(u-hi[j],lo[j]-u));
      double peak=1./total,top=double(j==rank[0]);
      double dist=std::clamp(near/(p+.01),0.,4.);
      double edge=std::min(1.,std::max(0.,std::min(u-lo[j],hi[j]-u))*10.);
      const double a[dim]={1.,z,d,1./(depth+1),peak,entropy,top,p,gap,h,k,side,w,near,dist,
        std::min(1.,near*30),std::min(1.,near*5),std::min(1.,dist),double(ord[j]==1),
        h*side,h*side*side,h*entropy,h*top,h*edge,h*w,h*z,h*d,z*gap,p*side,p*peak,top*w,
        gap*d,dist*side,h*std::abs(2*u-1),top*std::abs(2*u-1),p*near,edge,
        h*std::min(.2,1.-side)*5.,h*std::min(1.,w*10),double(count)*.1};
      std::copy(a,a+dim,out[j]);
    }
  }
};
}
