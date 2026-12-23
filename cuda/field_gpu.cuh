// SPDX-License-Identifier: BSD-3-Clause
#include "key.h"
struct Interval{uint16_t freq,start;};
using Row=std::array<Interval,256>;
using Large=unsigned long long;
__constant__ U scales[129];
__constant__ U masses[24];
__constant__ U freqs[24*32];
static Device<Large> hist4;
static Device<int8_t> changes;
// The feature array holds 96 bytes per pixel and is dead once the RGB
// inference kernels finish. Reuse 64 of those bytes for one plane's logits.
static int16_t* scores4(){return reinterpret_cast<int16_t*>(dev.x.ptr);}
void beginFit(int c,int n,const Row* model,const U* lut){
    U m[24]={},f[24*32];
    for(int k=0;k<24;k++)for(int j=0;j<32;j++){
        U a=model[k][j].freq;f[k*32+j]=a;m[k]+=a;
    }
    GPU(cudaMemcpyToSymbol(scales,lut,129*sizeof(U)));
    GPU(cudaMemcpyToSymbol(masses,m,sizeof(m)));
    GPU(cudaMemcpyToSymbol(freqs,f,sizeof(f)));
    hist4.grow(2*65536);changes.grow(65536);
    GPU(cudaMemset(scores4(),0,size_t(n)*64));
}
template<bool Adding>
__global__ void projectCounts(const U* syms,int w,int h,int c,int id,int16_t* score,Large* hist,const int8_t* rule,const int* enabled=nullptr){
    if(enabled && !*enabled)return;
    int lane=threadIdx.x&31;
    int i=(blockIdx.x*blockDim.x+threadIdx.x)>>5;
    int n=w*h;
    if(i>=n)return;
    U word=syms[c*n+i];
    if((word&255)>=32)return;
    int y=i/w;
    auto info=getContext(syms,i,c,n,w,(y-y%stripesize(h))*w);
    int k=info.ctx;
    if(masses[k]<=32)return;
    auto key=project(id,info);
    int j=key.row*256+B((word>>16)+key.bias+(word>>24?-1:1)*delta(lane));
    int16_t* p=score+i*32+lane;
    if(Adding){*p+=rule[j];return;}
    Large a=Large(freqs[k*32+lane])*scales[clip(*p+64,0,128)],total=a;
    for(int l=16;l;l>>=1)total+=__shfl_xor_sync(0xffffffff,total,l);
    Large count=__double2ull_rn(double(a)*(16777216./double(total)));
    if(count)atomicAdd(hist+65536+j,count);
    if(lane==(word&255))atomicAdd(hist+j,1ULL);
}
void gpuMoments(int w,int h,int c,int id,int nrows,Stats* s){
    hist4.zero(2*65536);
    projectCounts<false><<<(w*h+7)/8,256>>>(dev.coded.ptr,w,h,c,id,scores4(),hist4.ptr,nullptr);
    GPU(cudaGetLastError());
    std::vector<Large> a(2*65536);
    for(int b=0;b<2;b++)GPU(cudaMemcpy(a.data()+b*65536,hist4.ptr+b*65536,nrows*256*sizeof(Large),cudaMemcpyDeviceToHost));
    for(int r=0;r<nrows;r++)for(int j=0;j<256;j++){
        s[r].obs[j]=double(a[r*256+j]);
        s[r].exp[j]=double(a[65536+r*256+j])/16777216.;
    }
}
void gpuAdd(int w,int h,int c,int id,int nrows,const int8_t* lut){
    changes.send(lut,nrows*256);
    projectCounts<true><<<(w*h+7)/8,256>>>(dev.coded.ptr,w,h,c,id,scores4(),nullptr,changes.ptr);
    GPU(cudaGetLastError());
}
// Convert fitted log weights into the exact integer intervals used by the CPU
// decoder. Warp prefix sums have the same result independent of summation order.
__global__ void intervals4(int n,int c,const U* syms,const int16_t* score,U* out,const int* enabled=nullptr){
    int i=(blockIdx.x*blockDim.x+threadIdx.x)>>5,lane=threadIdx.x&31;
    if(i>=n)return;
    U sym=syms[c*n+i],j=sym&255,k=(sym>>8)&255,m=masses[k];
    if(j>=32||m<=32||(enabled&&!*enabled)){if(!lane)out[i]=0;return;}
    Large a=Large(freqs[k*32+lane])*scales[clip(score[i*32+lane]+64,0,128)],sum=a;
    for(int t=1;t<32;t<<=1){
        Large prev=__shfl_up_sync(0xffffffff,sum,t);
        if(lane>=t)sum+=prev;
    }
    Large z=__shfl_sync(0xffffffff,sum,31);
    if(lane==j){
        U lo=j+U((sum-a)*(m-32)/z);
        U hi=j+1+U(sum*(m-32)/z);
        out[i]=(lo<<16)|(hi-lo);
    }
}
void gpuIntervals(int n,int c,U* dst){
    U* scratch=reinterpret_cast<U*>(dev.x.ptr+size_t(n)*64);
    intervals4<<<(n+7)/8,256>>>(n,c,dev.coded.ptr,scores4(),scratch);
    GPU(cudaGetLastError());
    GPU(cudaMemcpy(dst,scratch,n*sizeof(U),cudaMemcpyDeviceToHost));
}
