#pragma once
#include <array>
#include <algorithm>
#include <cstdint>
// A performance hint from the *previous* verification only. It grants
// no access to caches and never participates in owner/KV selection.
namespace hzwave {
struct State {
    int owners=0,observed=0;
    std::array<int64_t,8> ids{},positions{};
    void common(int n,int prefix,int pos){
        if(n==owners && n && prefix>=196608 && prefix>=pos*3/4) ++observed;
    }
    template<class Batch> bool begin(const Batch& batch,int n,bool eligible){
        auto count=observed;
        observed=0;
        if(!eligible || (n!=4 && n!=8) || int(batch.inputs.size())!=n){owners=0;return false;}
        bool reuse=(count==13 && owners==n);
        int j=0;
        for(const auto& input:batch.inputs){
            const int64_t p=int64_t(input.position)+int64_t(input.offset);
            if(input.size!=1 || !input.produce_output || p<196608 || p>1048576-16){
                owners=0;return false;
            }
            reuse=reuse && int64_t(input.sid)==ids[j] && p>positions[j] && p<=positions[j]+16;
            ids[j]=int64_t(input.sid);positions[j]=p;
            ++j;
        }
        owners=n;
        return reuse;
    }
};
inline thread_local State prior;
}

