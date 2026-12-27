#pragma once
#include <algorithm>
#include <cmath>
// Single scheduling thread. No request data, model state, or token data.
// Prices include model work and CPU overhead. They affect the amount read
// on the next turn, never a sequence position or a sampling decision.
namespace hzpace {
struct State {
    int budget=6,last=0;
    bool busy=false;
    double cost=1.,decode=36000.;
    static double slope(int p){return 272.+.00214*p;}
    void select(int n,int pos,int queued){
        busy=n>0 && queued>=146;
        budget=6;
        if(!busy)return;
        const double price=73*slope(pos)*cost;
        const double allowance=std::max(20000.,146000.-std::max(decode,23000.+n*3600.)-12500.);
        const double ceiling=allowance/price;
        int suggested=int(ceiling+.41);
        if(last>0 && std::abs(last-ceiling)<.7)suggested=last;
        budget=std::clamp(suggested,1,6);
    }
    void finish(int dt,int n,int q,int position){
        if(q){
            last=busy && n?budget:0;
            if(!busy)cost=1.;
        }
        if(dt>0 && dt<1200000){
            if(n>0 && q==0)decode=decode*.75+.25*std::clamp(double(dt),23000.,160000.);
            if(q>=73){
                double nominal=slope(position)*q;
                double observed=dt-(n?decode+15000.:8500.);
                cost=cost*.7+.3*std::clamp(observed/nominal,.78,1.6);
            }
        }
    }
};
inline thread_local State meter;
}

// Called by one engine. Use shape history only; no per-user data.
// A newly appended prompt may be emitted as multiple 32-position slices.
// Apart from the observed price this selects the grain, not the proposals.
namespace hzpace {
struct Feedback {
    int expected=0,previous=0,position=0;
    double gain=1.;
    static double estimate(int n,int q,int pos){
        const int width=n<=2?16:12;
        const int tiles=(q+n*width+63)/64;
        return 18600.+15800.*tiles+q*(32.+.00197*pos)+1500.*n;
    }
    int bound(int n,int pos,int unit,int limit){
        expected=0;
        if(!n || n>4 || unit<32 || unit>73)return limit;
        const int ceiling=std::min(438,unit*(16-n));
        const double goal=n<=2?130000.:150000.;
        int rows=unit;
        for(int q=unit;q<=ceiling;q+=unit){
            if(q<73)continue;
            double price=estimate(n,q,pos)*gain;
            const double slack=previous==q?4000.:-1200.;
            if(price<=goal+slack || rows<73)rows=q;
        }
        expected=rows;previous=rows;position=pos;
        return rows;
    }
    void record(int elapsed,int owners,int rows){
        if(expected && rows==expected && owners>0 && owners<=4 && elapsed>0 && elapsed<900000)
            gain=.68*gain+.32*std::clamp(elapsed/estimate(owners,rows,position),.78,1.55);
        if(!rows || !owners){previous=0;gain=1.;}
        expected=0;
    }
};
inline thread_local Feedback feedback;
}

