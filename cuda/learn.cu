// SPDX-License-Identifier: BSD-3-Clause
#include "core.h"
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cmath>
#include <cstdio>
#include <mutex>
#include <functional>
#include <stdexcept>
#include <random>
#include <array>
#include <numeric>
#define GPU(x) do{auto err_=(x);if(err_!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(err_));}while(0)
#define BL(x) do{auto code_=(x);if(code_!=CUBLAS_STATUS_SUCCESS)throw std::runtime_error("cuBLAS operation failed");}while(0)
constexpr int BS=2048,HH=10*256,PR=4;
using SB=signed char;
template<class T> struct Device{
    T*ptr=nullptr;size_t size=0;
    void grow(size_t n){
        if(size>=n)return;
        if(ptr){GPU(cudaFree(ptr));ptr=nullptr;size=0;}
        GPU(cudaMalloc(&ptr,n*sizeof(T)));size=n;
    }
    void zero(size_t n){GPU(cudaMemset(ptr,0,n*sizeof(T)));}
    void send(const T* data,size_t n){GPU(cudaMemcpy(ptr,data,n*sizeof(T),cudaMemcpyHostToDevice));}
    void get(T* data,size_t n){GPU(cudaMemcpy(data,ptr,n*sizeof(T),cudaMemcpyDeviceToHost));}
};
struct Memory{
    Device<B> rgb;
    Device<Pix> planes,base;
    Device<SB> x;
    Device<float> input,target,hidden,first,second,weights,quant,dW,delta;
    Device<U> hist,coded;
    Device<Net> nets;
    cublasHandle_t handle=nullptr;
    cudaStream_t stream=nullptr;
    void init(int w,int h){
        if(!handle){BL(cublasCreate(&handle));GPU(cudaStreamCreate(&stream));BL(cublasSetStream(handle,stream));}
        size_t n=size_t(w)*h*C;
        rgb.grow(n);planes.grow(C*area(w,h));base.grow(n);x.grow(n*F);
        input.grow(C*BS*F);target.grow(C*BS);hidden.grow(C*BS*H);delta.grow(C*BS*2*H);
        weights.grow(C*N);quant.grow(C*N);first.grow(C*N);second.grow(C*N);dW.grow(C*N);
        hist.grow(NT*PR*C*HH);coded.grow(n);nets.grow(C);
    }
};
static Memory dev;
#include "field_gpu.cuh"
static std::mutex lock;
__device__ U scramble(U x){
    x^=x>>16;x*=0x7feb352dU;x^=x>>15;x*=0x846ca68bU;return x^(x>>16);
}
// Stratified 64-pixel runs chosen without a reference file or filename.
__global__ void survey(const B* in,int w,int h,int runs,U *out){
    __shared__ U count[HH];
    int tid=threadIdx.x,j=blockIdx.y,m=j/(PR*C),c=j%C,kind=(j/C)%PR;
    for(int k=tid;k<HH;k+=blockDim.x)count[k]=0;
    __syncthreads();
    for(int k=blockIdx.x*blockDim.x+tid;k<runs*64;k+=gridDim.x*blockDim.x){
        int i=(scramble(k/64)%(w*h)+k%64)%(w*h);
        int xx=i%w,yy=i/w;
        if(xx<2||xx+1>=w||yy<2)continue;
        const B* a=in+3*i;
        int l=val(a-3,m,c),n=val(a-3*w,m,c),d=val(a-3*w-3,m,c);
        int r=val(a-3*w+3,m,c),ll=val(a-6,m,c),nn=val(a-6*w,m,c);
        int p=med(l,n,d);
        if(kind==1)p=(2*p+l+n+2)>>2;
        if(kind==2)p=(l+n+1)>>1;
        if(kind==3)p=clip((5*l+5*n-2*d+r-ll+4)>>3,mn(l,n),mx(l,n));
        int ctx=mn(9,31-__clz(1+mag(l-d)+mag(n-d)+mag(r-n)+mag(ll-l)+mag(nn-n)));
        atomicAdd(&count[256*ctx+((val(a,m,c)-p)&255)],1u);
    }
    __syncthreads();
    for(int k=tid;k<HH;k+=blockDim.x)if(count[k])atomicAdd(&out[j*HH+k],count[k]);
}
__global__ void makeplanes(const B *in,int w,int h,int mode,Pix* out,const int* choice=nullptr){
    if(choice)mode=*choice;
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=w*h)return;
    for(int c=0;c<3;c++)out[offset(i%w,i/w,w,h)+c*area(w,h)]=Pix(val(in+i*3,mode,c));
}
__global__ void prepare(const Pix *src,int w,int h,SB* x,Pix* base){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=w*h)return;
    int c=blockIdx.y,id=c*w*h+i;
    Pix f[F];const Pix* q=src+offset(i%w,i/w,w,h)+c*area(w,h);
    int p=features(q,w+6,area(w,h),c,1,f);
    base[id]=Pix(circ(*q-p));
    // feature-major storage gives contiguous reads in the integer inference kernel
    for(int j=0;j<F;j++)x[(c*F+j)*w*h+i]=SB(f[j]);
}
__global__ void sample(const SB* x,const Pix* base,int n,float* data,float* target,const U* it){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    int c=blockIdx.y;
    U k=scramble((j/32)+(*it)*BS/32);
    int r=(k%n+j%32)%n;
    target[c*BS+j]=float(clip(base[c*n+r],-100,100));
#ifdef COALESCED
    __shared__ float scratch[128][33];
    for(int i=0;i<F;i++)scratch[threadIdx.x][i]=float(x[(c*F+i)*n+r])*.125f;
    __syncthreads();
    int lane=j%32,warp=threadIdx.x/32;
    for(int i=0;i<F;i++)data[(c*BS+j-lane+i)*F+lane]=scratch[warp*32+i][lane];
#else
    for(int i=0;i<F;i++)data[(c*BS+j)*F+i]=float(x[(c*F+i)*n+r])*.125f;
#endif
}
__device__ float dotSum(float v){
    for(int d=16;d;d>>=1)v+=__shfl_xor_sync(0xffffffff,v,d);
    return v;
}
// Joint prediction of location and uncertainty (see Duplex in docs/architecture.md).
// Here mu adjusts the MED prediction and sc estimates log2 residual scale.
__global__ void loss(float* hidden,const float* weights,const float* target,float* deriv){
    int i=blockIdx.x*blockDim.x+threadIdx.x, j=i%H, b=i/H;
    const float *p=weights+(b/BS)*N+F*H;
    float t=hidden[i],v=fminf(31.99f,fmaxf(0,t));
    float mu=8*dotSum(v*p[j]),sc=dotSum(v*p[H+j]);
    float d=mu-target[b],ab=fabsf(d);
    float sigma=exp2f(fmaxf(-2.f,fminf(7.f,sc)));
    float dm=(8*d)/((ab+0.25f)*(sigma+.15f));
    float ds=.693147f*fmaxf(-8.f,1.f-(ab+.25f)/sigma);
    if(sc<-2.f)ds+=.08f*(sc+2);
    if(sc>7.f)ds+=.08f*(sc-7);
#ifdef COALESCED
    __shared__ float scratch[8][65];
    int y=threadIdx.x/32;
    scratch[y][j]=v*dm;scratch[y][j+H]=v*ds;
    __syncthreads();
    int row=threadIdx.x%8,col=threadIdx.x/8;
    int id=(b/BS)*BS*2*H+col*BS+(b%BS-y)+row;
    deriv[id]=scratch[row][col];deriv[id+BS*H]=scratch[row][col+H];
#else
    deriv[b*2*H+j]=v*dm;deriv[b*2*H+H+j]=v*ds;
#endif
    hidden[i]=t>0&&t<31.99f?(p[j]*dm+p[H+j]*ds):0;
}
__global__ void reduce_output(const float* delta,float* dw){
    __shared__ float sums[256];
    int j=blockIdx.x,t=threadIdx.x;
    float v=0;
#ifdef COALESCED
    for(int k=t;k<BS;k+=256)v+=delta[j*BS+k];
#else
    const float* p=delta+(j/(2*H))*BS*2*H+j%(2*H);
    for(int k=t;k<BS;k+=256)v+=p[k*2*H];
#endif
    sums[t]=v;
    __syncthreads();
    for(int s=128;s>0;s>>=1){
        if(t<s)sums[t]+=sums[t+s];
        __syncthreads();
    }
    if(t==0)dw[(j/(2*H))*N+F*H+j%(2*H)]=sums[0];
}
__global__ void update(float* W,float* Q,float* first,float* second,const float* dw,U* it,int steps){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=C*N)return;
    int j=i%N;
    float grad=dw[i];
    grad=grad/BS+.00015f*W[i];
    float a=first[i]=.9f*first[i]+.1f*grad;
    float b=second[i]=.99f*second[i]+.01f*grad*grad;
    float rate=.003f+.009f*fminf(1.f,2.f*(1.f-float(*it)/steps));
    if(*it>steps*9/10)rate=.0008f;
    float v=W[i]=fmaxf(-.99f,fminf(.99f,W[i]-rate*a*rsqrtf(b+1e-11f)));
    float scale=j>=H*F?1024.f:128.f;
    Q[i]=rintf(v*scale)/scale;
}
__global__ void advance(U*it){++*it;}
__global__ void inference(const SB* x,const Pix* base,int w,int h,const Pix* planes,const Net* model,U* result){
    int n=w*h;
    int j=blockIdx.x*blockDim.x+threadIdx.x,c=blockIdx.y;
    if(j>=n)return;
    int v[F/4];
    for(int r=0;r<F/4;r++){
        U a=0;
        for(int k=0;k<4;k++)a|=U(B(x[(c*F+4*r+k)*n+j]))<<(8*k);
        v[r]=int(a);
    }
    int A=0,D=0;
    for(int k=0;k<H;k++){
        int s=0;
        for(int r=0;r<F/4;r++){
            int w=reinterpret_cast<const int*>(model[c].input)[k*(F/4)+r];
            s=__dp4a(w,v[r],s);
        }
        s=clip(s,0,32767);
        A+=s*model[c].output[k];D+=s*model[c].output[k+H];
    }
    Forecast f=forecast(0,A,D);
    int i=c*n+j;
    int real=planes[offset(j%w,j/w,w,h)+c*area(w,h)];
    int p=real-base[i]+f.pred;
    result[i]=U(f.ctx*256+sym(f,base[i]))|(U(p&255)<<16)|(U(f.flip&1)<<24);
}
static double entropy(U* p){
    double s=0;
    for(int i=0;i<10;i++,p+=256){
        int n=0;
        for(int j=0;j<256;j++)if(p[j]){n+=p[j];s-=p[j]*log2(double(p[j]));}
        if(n)s+=n*log2(double(n));
    }
    return s;
}
__global__ void initialWeights(float *weights){
    // Same MT19937 sequence and seed as the reference training path.
    __shared__ U words[624];
    words[0]=1012;
    for(int i=1;i<624;i++)words[i]=1812433253u*(words[i-1]^(words[i-1]>>30))+i;
    int p=0;
    auto next=[&](){
        U a=(words[p]&0x80000000u)|(words[(p+1)%624]&0x7fffffffu);
        U v=words[p]=words[(p+397)%624]^(a>>1)^((a&1)?0x9908b0dfu:0);
        p=(p+1)%624;
        v^=v>>11; v^=(v<<7)&0x9d2c5680u; v^=(v<<15)&0xefc60000u;
        return v^(v>>18);
    };
    for(int c=0;c<C;c++){
        float* q=weights+c*N;
        for(int i=0;i<F*H;i++)q[i]=float(int(next()%101)-50)*.00125f;
        for(int i=0;i<H;i++){
            q[i]=.11f;
            q[F*H+i]=float(int(next()%21)-10)*.002f;
            q[F*H+H+i]=.09f;
        }
    }
}
__global__ void exportWeights(const float* q,Net* nets){
    int i=threadIdx.x+blockIdx.x*blockDim.x,c=blockIdx.y;
    q+=c*N;
    if(i<H*F)nets[c].input[i]=int8_t(q[i%F*H+i/F]*128);
    if(i<2*H)nets[c].output[i]=int16_t(q[H*F+i]*1024);
}
// Reuse device buffers across images, but reset weights and optimizer
// moments on every fit. The decoder only needs the exported integer model.
static void train(int n,int steps, Net* nets, const std::function<void()>& submit = {}){
    auto& d=dev;
    float W[N*C]={};
    if(!nets){
        initialWeights<<<1,1>>>(d.weights.ptr);
        GPU(cudaMemcpy(d.quant.ptr,d.weights.ptr,C*N*sizeof(float),cudaMemcpyDeviceToDevice));
    }else{
    std::mt19937 rng(1012);
    for(int c=0;c<C;c++){
        for(int j=0;j<H*F;j++)W[c*N+j]=float(int(rng()%101)-50)*.00125f;
        for(int k=0;k<H;k++){
            W[c*N+k]=.11f;
            W[c*N+H*F+k]=float(int(rng()%21)-10)*.002f;
            W[c*N+H*F+H+k]=.09f;
        }
    }
    d.weights.send(W,C*N);d.quant.send(W,C*N);
    }
    d.first.zero(C*N);d.second.zero(C*N);d.hist.zero(1);
    if(nets)GPU(cudaDeviceSynchronize());
    else GPU(cudaStreamSynchronize(nullptr));
    float one=1,zero=0;
    auto step=[&](){
        sample<<<dim3(BS/128,C),128,0,d.stream>>>(d.x.ptr,d.base.ptr,n,d.input.ptr,d.target.ptr,d.hist.ptr);
        BL(cublasSgemmStridedBatched(d.handle,CUBLAS_OP_N,CUBLAS_OP_N,H,BS,F,&one,
                d.quant.ptr,H,N,d.input.ptr,F,F*BS,&zero,d.hidden.ptr,H,H*BS,C));
        loss<<<C*BS*H/256,256,0,d.stream>>>(d.hidden.ptr,d.quant.ptr,d.target.ptr,d.delta.ptr);
        BL(cublasSgemmStridedBatched(d.handle,CUBLAS_OP_N,CUBLAS_OP_T,H,F,BS,&one,
                d.hidden.ptr,H,H*BS,d.input.ptr,F,F*BS,&zero,d.dW.ptr,H,N,C));
        reduce_output<<<C*H*2,256,0,d.stream>>>(d.delta.ptr,d.dW.ptr);
        update<<<(C*N+127)/128,128,0,d.stream>>>(d.weights.ptr,d.quant.ptr,d.first.ptr,d.second.ptr,d.dW.ptr,d.hist.ptr,steps);
        advance<<<1,1,0,d.stream>>>(d.hist.ptr);
    };
    const int group=nets?1:16;
    for(int i=0;i<group;i++)step();
    GPU(cudaStreamSynchronize(d.stream));
    cudaGraph_t graph;cudaGraphExec_t instance;
    GPU(cudaStreamBeginCapture(d.stream,cudaStreamCaptureModeThreadLocal));
    for(int i=0;i<group;i++)step();
    GPU(cudaStreamEndCapture(d.stream,&graph));
    GPU(cudaGraphInstantiate(&instance,graph,0));
    if(submit)submit();
    for(int j=group;j<steps;j+=group)GPU(cudaGraphLaunch(instance,d.stream));
    GPU(cudaStreamSynchronize(d.stream));GPU(cudaGraphExecDestroy(instance));GPU(cudaGraphDestroy(graph));
    if(!nets){
        exportWeights<<<dim3(4,C),256>>>(d.quant.ptr,d.nets.ptr);
        return;
    }
    d.quant.get(W,C*N);
    for(int c=0;c<C;c++){
        for(int i=0;i<F;i++)for(int j=0;j<H;j++)nets[c].input[j*F+i]=int8_t(W[c*N+i*H+j]*128);
        for(int i=0;i<2*H;i++)nets[c].output[i]=int16_t(W[c*N+F*H+i]*1024);
    }
    d.nets.send(nets,C);
}
int pack4(const Net*,int,int,int,const U*,B*,int);
#include "gpu_encode.cuh"
extern "C" __declspec(dllexport) int fit(const B* a,int w,int h,B* dst,int cap,char* err){
    std::lock_guard<std::mutex> hold(lock);
    try{
        if(w<1||h<1||w>8192||h>8192||int64_t(w)*h>16777216)throw std::runtime_error("invalid arguments");
        auto& d=dev;
        int n=w*h;
        d.init(w,h);d.rgb.send(a,n*3);
        int mode;
        {
            // Sampled entropy ranks transforms before training. The final
            // selector in src/encode.rs compares actual encoded byte counts.
            int runs=mn(2048,(n+63)/64);
            d.hist.zero(NT*PR*C*HH);
            survey<<<dim3(mn(24,(runs+3)/4),NT*PR*C),256>>>(d.rgb.ptr,w,h,runs,d.hist.ptr);
            GPU(cudaGetLastError());
            std::vector<U> hist(NT*PR*C*HH);d.hist.get(hist.data(),hist.size());
            std::vector<std::pair<double,int>> scores;
            for(int m=0;m<NT;m++){
                double score=0;
                for(int c=0;c<C;c++){
                    double best=1e30;
                    for(int j=0;j<PR;j++)best=std::min(best,entropy(&hist[((m*PR+j)*C+c)*HH]));
                    score+=best;
                }
                scores.emplace_back(score,m);
            }
            mode=std::min_element(scores.begin(),scores.end())->second;
        }
        d.planes.zero(C*area(w,h));
        makeplanes<<<(n+255)/256,256>>>(d.rgb.ptr,w,h,mode,d.planes.ptr);
        prepare<<<dim3((n+255)/256,C),256>>>(d.planes.ptr,w,h,d.x.ptr,d.base.ptr);
        GPU(cudaGetLastError());
        Net nets[C];train(n,2400,nets);
        inference<<<dim3((n+127)/128,C),128>>>(d.x.ptr,d.base.ptr,w,h,d.planes.ptr,d.nets.ptr,d.coded.ptr);
        GPU(cudaGetLastError());
        std::vector<U> syms(C*n);
        d.coded.get(syms.data(),syms.size());
        return pack4(nets,w,h,mode,syms.data(),dst,cap);
    }catch(const std::exception& ex){snprintf(err,512,"%s",ex.what());return -1;}
}
