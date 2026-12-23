// SPDX-License-Identifier: BSD-3-Clause
#pragma once
// Each correction is a sparse set of soft affine constraints mod 2^k.
// A row may have any k from 1 to 8, or no correction at all.
constexpr int K=32, MAXRULE=42;
#include "key.h"
inline U span(const Row& r){return r[K-1].start+r[K-1].freq;}
using LogRow=std::array<int8_t,256>;
struct Rule{
    int id;
    std::vector<LogRow> lut;
    Buf wire;
    explicit Rule(int k):id(k),lut(rows(k)),wire{B(k)}{}
};
using Field=std::vector<Rule>;
struct Gains{
    // log2 weights in steps of 1/8; reproduce all integer weights without libm.
    U w[129];
    Gains(){
        U t[]={65536,71468,77936,84990,92682,101070,110218,120194};
        for(int i=0;i<=128;i++){
            U a=t[i%8];int b=i/8-8;
            w[i]=b<0?a>>(-b):a<<b;
        }
    }
};
inline const Gains gains;
inline void addRule(int* scores,const Rule& rule,const Context& a,int p,int dir){
    Key k=project(rule.id,a);
    const auto& r=rule.lut[k.row];
    for(int j=0;j<K;j++)scores[j]+=r[B(p+k.bias+dir*delta(j))];
}
inline uint64_t weights(const Row& row,const int* scores,uint64_t* weight){
    uint64_t z=0;
    for(int j=0;j<K;j++){
        weight[j]=uint64_t(row[j].freq)*gains.w[clip(scores[j]+64,0,128)];
        z+=weight[j];
    }
    return z;
}
template<bool decoding>
inline Slot adapt(const Row& row,const Field& field,const Context& a,int p,int dir,U key){
    U m=span(row);
    if(m<=K)return {};
    int scores[K]={};
    for(auto& rule:field)addRule(scores,rule,a,p,dir);
    uint64_t w[K],z=weights(row,scores,w);
    if(!z)return {};
    uint64_t accum=0;U j=0;
    if(decoding){
        const uint64_t limit=uint64_t(key+1)*z;
        while(j<K&&(accum+w[j])*(m-K)+(j+1)*z<limit){accum+=w[j];j++;}
    }else{
        if(key>=K)return {};
        while(j<key)accum+=w[j++];
    }
    if(j>=K)return {};
    U lo=j+U(accum*(m-K)/z);
    U hi=j+1+U((accum+w[j])*(m-K)/z);
    return {uint16_t(hi-lo),uint16_t(lo),B(j),{}};
}
#ifdef ENCODE_ONLY
inline double fitRow(Rule& rule,int r,Stats& s){
    int best=0;double high=0;
    LogRow chosen{};
    for(int k=8;k>=1;k--){
        int n=1<<k,active=0;
        LogRow logs{};
        double gain=0;
        for(int j=0;j<n;j++){
            double x=s.obs[j],y=s.exp[j];
            if(std::abs(x-y)<1.45*std::sqrt(y+1))continue;
            int l=clip(int(std::round(8*std::log2((x+1.2)/(y+1.2)))),-48,48);
            if(!l)continue;
            double a=double(gains.w[l+64])/65536.;
            gain+=x*std::log2(a)-y*(a-1)*1.442695040889;
            logs[j]=int8_t(l);active++;
        }
        double penalty=9+active*(5.0+std::log2(double(n)/mx(1,active)));
        if(gain-penalty>high){high=gain-penalty;best=k;chosen=logs;}
        for(int j=0;j<n/2;j++){s.obs[j]+=s.obs[j+n/2];s.exp[j]+=s.exp[j+n/2];}
    }
    rule.wire.push_back(B(best));
    if(best){
        for(int j=0;j<1<<best;j++)rule.wire.push_back(B(chosen[j]));
        for(int j=0;j<256;j++)rule.lut[r][j]=chosen[j% (1<<best)];
    }
    return high;
}
void beginFit(int,int,const Row*,const U*);
void gpuIntervals(int,int,U*);
void gpuMoments(int,int,int,int,int,Stats*);
void gpuAdd(int,int,int,int,int,const int8_t*);
inline Field learnField(int c,int w,int h,const Row* model){
    int n=w*h;
    std::vector<int> ids;
    if(c==2)ids={2,20,3,4,0,14,15,12,13,19,1,17,16,21,18};
    if(c==1)ids={3,0,1,5,18};
    if(!c)ids={0,18};
    for(int id:{22,23,6,7,8,9,10,11})ids.push_back(id);
    Field field;
    if(n<4096)return field;
    beginFit(c,n,model,gains.w);
    for(int id:ids){
        Rule rule(id);
        std::vector<Stats> moments(rows(id));
        gpuMoments(w,h,c,id,rows(id),moments.data());
        double gain=0;
        for(int r=0;r<rows(id);r++){
            gain+=fitRow(rule,r,moments[r]);
        }
        if(gain<=64)continue;
        gpuAdd(w,h,c,id,rows(id),rule.lut[0].data());
        field.push_back(std::move(rule));
    }
    return field;
}
#endif
