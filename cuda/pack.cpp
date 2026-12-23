// SPDX-License-Identifier: BSD-3-Clause
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include "core.h"
#include <stdexcept>
#include <array>
#include <cmath>
#include <intrin.h>
#include <compressapi.h>
#pragma comment(lib,"cabinet.lib")
struct Interval{uint16_t freq,start;};
struct Slot{uint16_t freq,start;B symbol;B padding[3];};
constexpr int HISTS=C*NCTX;
using Row=std::array<Interval,256>;
using Count=std::array<U,256>;
#include "field.h"
static void normalize(const Count& count,Row& row,Buf& header){
    int n=0;U total=0;
    for(int i=0;i<256;i++)if(count[i]){n=i+1;total+=count[i];}
    variable(header,n);
    if(!n)return;
    int sum=0,peak=0;
    for(int i=0;i<n;i++){
        U f=count[i]?mx(1,int((uint64_t(count[i])*TOT+total/2)/total)):0;
        row[i].freq=uint16_t(f);
        sum+=f;
        if(f>row[peak].freq)peak=i;
    }
    // Proportional reduction if there are many rare events and no large peak.
    int gap=TOT-sum;
    if(gap>0)row[peak].freq+=uint16_t(gap);
    while(gap<0){
        for(int i=0;i<n;i++)if(row[i].freq>row[peak].freq)peak=i;
        int take=mn(-gap,mx(1,row[peak].freq/8));
        row[peak].freq-=uint16_t(take);gap+=take;
    }
    sum=0;
    for(int i=0;i<n;i++){
        row[i].start=uint16_t(sum);sum+=row[i].freq;
        if(i+1<n)variable(header,row[i].freq);
    }
    for(int i=n;i<K;i++)row[i].start=TOT;
}
#ifdef ENCODE_ONLY
int pack4(const Net* nets,int w,int h,int mode,const U* syms,B* dest,int cap){
    int n=w*h;
    std::vector<Count> counts(HISTS);
    for(int c=0;c<3;c++){
        for(int i=0;i<n;i++){
            U v=syms[n*c+i]&65535;if(v>=NCTX*256)throw std::runtime_error("invalid context");
            counts[c*NCTX+v/256][v%256]++;
        }
    }
    Buf meta((const B*)nets,(const B*)(nets+3));
    std::vector<Row> model(HISTS);
    for(int i=0;i<HISTS;i++)normalize(counts[i],model[i],meta);
    Field fields[C];
    std::vector<U> adjusted(n*C);
    for(int c=0;c<C;c++){
        fields[c]=learnField(c,w,h,model.data()+c*NCTX);
        if(!fields[c].empty())gpuIntervals(n,c,adjusted.data()+c*n);
        meta.push_back(B(fields[c].size()));
        for(auto& rule:fields[c])meta.insert(meta.end(),rule.wire.begin(),rule.wire.end());
    }
    Buf out={B(mode),1};
    // Only weights and frequency metadata use the Windows metadata compressor.
    Buf compressed(meta.size()+65536);SIZE_T written=0;
    COMPRESSOR_HANDLE compressor{};
    if(CreateCompressor(COMPRESS_ALGORITHM_MSZIP,nullptr,&compressor)){
        if(!Compress(compressor,meta.data(),meta.size(),compressed.data(),compressed.size(),&written))written=0;
        CloseCompressor(compressor);
        if(written>=meta.size())written=0;
    }
    put(out,U(meta.size()));put(out,U(written));
    if(written)out.insert(out.end(),compressed.begin(),compressed.begin()+written);
    else out.insert(out.end(),meta.begin(),meta.end());
    // rANS decodes in reverse insertion order. Push the last plane and
    // last pixel first so the Rust decoder can rebuild causal neighbours.
    for(auto stripe:jobs(h)){
        Buf rev;rev.reserve(w*stripe.len*2);
        U x=START;
        for(int c=2;c>=0;--c){
            for(int i=(stripe.row+stripe.len)*w-1;i>=stripe.row*w;--i){
                U a=syms[c*n+i],v=a&65535;
                auto& row=model[c*NCTX+v/256];
                Interval s=row[v%256];
                U interval=adjusted[c*n+i];
                if(interval)s={uint16_t(interval&65535),uint16_t(interval>>16)};
                if(!s.freq)throw std::runtime_error("invalid model");
                while(x>=U(s.freq)*((START>>PREC)<<8)){rev.push_back(B(x));x>>=8;}
                x=(x/s.freq<<PREC)+x%s.freq+s.start;
            }
        }
        put(out,U(rev.size()+4));put(out,x);
        out.insert(out.end(),rev.rbegin(),rev.rend());
    }
    if(out.size()>size_t(cap))throw std::runtime_error("output buffer too small");
    memcpy(dest,out.data(),out.size());return int(out.size());
}
#endif
