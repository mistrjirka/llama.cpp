// Experimental direct-decoder ablation, linked only into the benchmark.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
extern "C" int original_trellis_dot(const void*,const void*,const void*,const void*,const void*,const void*,const void*,void*,int,int,int,void*);
static __device__ __forceinline__ float bf16_rne(float f) {
    unsigned v=__float_as_uint(f);
    v=(v+0x7fffu+((v>>16)&1u))&0xffff0000u;
    return __uint_as_float(v);
}
static __device__ __forceinline__ unsigned state16(const uint8_t *tile,int t,int rate,int bytes) {
    int pos=(t+1)*rate-16;
    if(pos<0) pos+=bytes*8;
    int b=pos>>3, shift=8-(pos&7);
    int b1=b+1,b2=b+2;
    if(b1>=bytes)b1-=bytes;
    if(b2>=bytes)b2-=bytes;
    unsigned value=(unsigned(tile[b])<<16) | (unsigned(tile[b1])<<8) | unsigned(tile[b2]);
    return (value>>shift)&0xffffu;
}
// Fixed geometry/rate direct decoder. The arithmetic and lane reduction
// order are identical to the generic kernel; no approximate codebook.
template<int C,int RATE,bool VEC>
__device__ __forceinline__ float dot_specialized_row(const uint8_t* rp,const float4* cb,
        const float* xp,float scale,int lane) {
    constexpr int bpt=144*RATE/8, tiles=C/576;
    float acc=0;
    #pragma unroll
    for(int it=0;it<(tiles*144+31)/32;++it) {
        int t=lane+32*it;
        if(t<tiles*144) {
            int tile=t/144,local=t%144,idx=4*t;
            float4 v=cb[state16(rp+tile*bpt,local,RATE,bpt)];
            float4 a;
            if constexpr(VEC) a=reinterpret_cast<const float4*>(xp)[t];
            else a=make_float4(xp[idx],xp[idx+1],xp[idx+2],xp[idx+3]);
            acc=fmaf(bf16_rne(v.x*scale),a.x,acc);
            acc=fmaf(bf16_rne(v.y*scale),a.y,acc);
            acc=fmaf(bf16_rne(v.z*scale),a.z,acc);
            acc=fmaf(bf16_rne(v.w*scale),a.w,acc);
        }
    }
    return acc;
}
template<int C,int W,bool VEC>
__global__ void dot_specialized_kernel(const uint8_t *__restrict__ packed,
                            const int64_t *__restrict__ offsets,
                            const int8_t *__restrict__ rates,
                            const __half *__restrict__ alpha,
                            const float4 *__restrict__ cb,
                            const float *__restrict__ x,
                            const int32_t *__restrict__ ids,
                            float *__restrict__ y,int rows,int routes) {
    int lane=threadIdx.x&31,row=blockIdx.x*W+threadIdx.x/32,route=blockIdx.y;
    if(row>=rows||route>=routes)return;
    int e=ids[route],rate=int(rates[e]);
    float scale=__half2float(alpha[int64_t(e)*rows+row]);
    const uint8_t* rp=packed+offsets[e]+int64_t(row)*(C/576)*(144*rate/8);
    const float* xp=x+int64_t(route)*C;
    float acc=0;
    switch(rate){
#define N2_RATE(R) case R:acc=dot_specialized_row<C,R,VEC>(rp,cb,xp,scale,lane);break
        N2_RATE(4);N2_RATE(5);N2_RATE(6);N2_RATE(7);N2_RATE(8);
#undef N2_RATE
    }
    for(int off=16;off;off>>=1)acc+=__shfl_down_sync(0xffffffffu,acc,off);
    if(lane==0)y[int64_t(route)*rows+row]=acc;
}
extern "C" int original_trellis_dot_direct_variant(const void *packed,const void *offsets,const void *rates,
        const void *alpha,const void *codebook,const void *input,const void *ids,void *output,
        int rows,int cols,int routes,void *stream,int variant) {
    if(variant==0)return original_trellis_dot(packed,offsets,rates,alpha,codebook,input,ids,output,rows,cols,routes,stream);
    if(!packed||!offsets||!rates||!alpha||!codebook||!input||!ids||!output||
       rows<=0||rows%4||(cols!=1152&&cols!=2304)||routes<=0||routes>65535)return -1;
#define N2_SPEC(C,W,V) dot_specialized_kernel<C,W,V><<<dim3((rows+W-1)/W,routes),32*W,0,(cudaStream_t)stream>>>( \
        (const uint8_t*)packed,(const int64_t*)offsets,(const int8_t*)rates, \
        (const __half*)alpha,(const float4*)codebook,(const float*)input,(const int32_t*)ids,(float*)output,rows,routes)
#define N2_COL(W,V) if(cols==1152){N2_SPEC(1152,W,V);}else{N2_SPEC(2304,W,V);}
    switch(variant){
        case 1:N2_COL(4,false);break;
        case 2:N2_COL(4,true);break;
        case 3:N2_COL(8,true);break;
        case 4:N2_COL(2,true);break;
        default:return -1;
    }
#undef N2_COL
#undef N2_SPEC
    return int(cudaGetLastError());
}

