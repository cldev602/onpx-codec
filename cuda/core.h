// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include <cstdint>
#include <vector>
#include <algorithm>
#include <cstring>
using B=uint8_t;
using U=uint32_t;
using Pix=int16_t;
using Buf=std::vector<B>;
constexpr int F=32,H=32,C=3,N=F*H+H*2,NT=20,NCTX=24,PREC=14,TOT=1<<PREC,START=1<<23;
#ifdef __CUDACC__
#define HD __host__ __device__ __forceinline__
#else
#define HD __forceinline
#endif
HD int mn(int a,int b){return a<b?a:b;}
HD int mx(int a,int b){return a>b?a:b;}
HD int clip(int x,int a,int b){return mn(b,mx(x,a));}
HD int mag(int a){return a<0?-a:a;}
HD int circ(int a){return ((a+128)&255)-128;}
HD int stripesize(int h){return mx(128,(h+7)/8);}
HD int countRows(int h){return (h+stripesize(h)-1)/stripesize(h);}
HD int area(int w,int h){return (w+6)*(h+countRows(h)*6);}
HD int offset(int x,int y,int w,int h){return (y+6*(y/stripesize(h))+3)*(w+6)+x+3;}
HD int med(int a,int b,int c){return clip(a+b-c,mn(a,b),mx(a,b));}
HD int a0(int m){return m<18?(m/6+1)%3:0;}
HD int a1(int m){return m<18?(a0(m)+(m/3%2?1:2))%3:1;}
HD int a2(int m){return 3-a0(m)-a1(m);}
HD int lift(int m,int c,int y,int u){
    if(!c||m>=18)return 0;
    if(c==1||m%3==0)return y;
    return m%3==1?y+u:y+(u>>1);
}
// Reversible colour transforms also appear in JPEG XL Modular. ONPX uses
// its own mode numbers. The Rust inverse is in src/neural.rs (Model::stripe).
HD int val(const B* p,int mode,int c){
    if(mode==19){
        int s=circ(p[0]-p[1]),t=circ(p[2]-p[1]);
        return c==0?(p[1]+((s+t+2)>>2))&255:c==1?s:t;
    }
    int y=p[a0(mode)],u=p[a1(mode)]-y;
    return !c?y:c==1?p[a1(mode)]-lift(mode,1,y,0):p[a2(mode)]-lift(mode,2,y,u);
}
HD int grad(const Pix* q,int s){return med(q[-1],q[-s],q[-s-1]);}
// Eight local hypotheses. Fixed integer penalties.
// Cost of 3W-2WW is 15 (not 16) since the outer tap vanishes modulo two.
#ifndef __CUDACC__
struct LUT{int t[514];LUT(){for(int k=1;k<=513;k++)t[k]=1+262144/(k*k);}};
inline const LUT poolTable;
#endif
HD int weight(int x){
#ifdef __CUDA_ARCH__
    return 1+262144/(x*x);
#elif !defined(__CUDACC__)
    return poolTable.t[mn(x,513)];
#else
    return 1+262144/(x*x);
#endif
}
HD int pool(const Pix* q,int s,int prior){
    int w=q[-1],ww=q[-2],www=q[-3],n=q[-s],nn=q[-2*s],nnn=q[-3*s];
    int d=q[-1-s],wnn=q[-1-2*s],wwn=q[-2-s],e=q[1-s],ne=q[1-2*s];
    int a=0,z=0;
#define VOTE(v,g,price) {int penalty=prior==0?0:(price); int b=8+penalty+4*(g);int t=weight(b);a+=t*(v);z+=t;}
    VOTE(w,mag(w-ww)+mag(n-d),8)
    VOTE(n,mag(n-nn)+mag(w-d),8)
    VOTE(e,mag(w-n)+mag(n-ne),11)
    VOTE(d,mag(w-wwn)+mag(n-wnn),11)
    VOTE(n+w-d,mag(w-ww-d+wwn)+mag(n-nn-d+wnn),16)
    VOTE(3*w-2*ww,mag(w-3*ww+2*www)+mag(n-3*d+2*wwn),prior==2?16:15)
    VOTE(3*n-2*nn,mag(n-3*nn+2*nnn)+mag(w-3*d+2*wnn),prior==2?16:15)
    VOTE(2*n-d,mag(w-2*d+wwn)+mag(n-2*nn+wnn),prior==2?14:13)
#undef VOTE
    return (a+(a>=0?z/2:-z/2))/z;
}
HD int features(const Pix* q,int s,int pitch,int c,int prior,Pix* f){
    int l=q[-1],n=q[-s],d=q[-1-s],r=q[1-s],ww=q[-2],nn=q[-2*s];
    int p=med(l,n,d);
    int v[F];
    v[0]=8;v[1]=l-p;v[2]=n-p;v[3]=d-p;v[4]=r-p;
    v[5]=ww-p;v[6]=nn-p;v[7]=q[-s-2]-p;v[8]=q[-2*s-1]-p;
    v[9]=q[1-2*s]-p;v[10]=q[2-s]-p;v[11]=q[-3]-p;
    v[12]=pool(q,s,prior)-p;
    v[13]=l-grad(q-1,s);v[14]=n-grad(q-s,s);
    v[15]=r-grad(q-s+1,s);
    v[16]=mag(v[13]);v[17]=mag(v[14]);v[18]=mag(v[15]);
    v[19]=mag(l-n);v[20]=mag(r-n);
    v[21]=c?(p>>1):((p-128)>>2);
    if(c){
        const Pix* k=q-c*pitch;
        int y=*k;
        v[22]=y-k[-1];v[23]=y-k[-s];v[24]=y-k[1];v[25]=y-k[s];
        v[26]=y-grad(k,s);v[27]=mag(v[26]);v[28]=(y-128)>>2;
        if(c==2){
            k=q-pitch;
            v[29]=k[0]-k[-1];v[30]=k[0]-k[-s];v[31]=k[0]-grad(k,s);
        }else{
            v[29]=y-k[-s-1];v[30]=y-k[1-s];v[31]=y-k[s+1];
        }
    }else{
        v[22]=q[-3*s]-p;v[23]=q[2-2*s]-p;v[24]=q[-2-2*s]-p;
        v[25]=q[3-s]-p;v[26]=d-grad(q-s-1,s);v[27]=mag(v[26]);
        v[28]=mag(l-ww);v[29]=mag(n-nn);
        v[30]=mag(d-n);v[31]=mag(d-l);
    }
    for(int j=0;j<F;j++)f[j]=Pix(clip(v[j],-63,63));
    return p;
}
struct Net{int8_t input[H*F];int16_t output[2*H];};
static_assert(sizeof(Net)==1152);
struct Forecast{int pred,ctx,flip;};
HD Forecast forecast(int base,int a,int b){
    // x/8 * weights/128, second layer /1024. Mean in units of 8 samples.
    int step=(a+65536)>>17;
    int frac=a-step*131072;
    int scale=clip((b+2359296)>>19,0,18);
    int ctx=scale<5?scale*2+(mag(frac)>32768):scale+5;
    return {base+step,ctx,frac<0?-1:0};
}
HD int sym(Forecast f,int value){
    int e=circ((value-f.pred)*(f.flip|1));
    return (e*2)^(e>>31);
}
HD int undo(Forecast f,int v,int bias,int m,int c){
    int x=f.pred+((v>>1)^-(v&1))*(f.flip|1);
    return m==19&&c?circ(x):((x+bias)&255)-bias;
}
struct Job{int row,len;};
inline std::vector<Job> jobs(int h){
    std::vector<Job> list;
    for(int i=0;i<h;i+=stripesize(h))list.push_back({i,mn(stripesize(h),h-i)});
    return list;
}
inline void put(Buf& b,U v){for(int j=0;j<4;j++)b.push_back(B(v>>(8*j)));}
inline void variable(Buf& b,U v){while(v>=128){b.push_back(B(v)|128);v>>=7;}b.push_back(B(v));}
