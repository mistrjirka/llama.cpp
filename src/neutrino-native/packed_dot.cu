// Independent small batched GPU matrix-vector operation for the original
// circular trellis data representation. Does not expand the expert bank.
// Packed bytes and codebook factors are supplied by the official data loader.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

static __device__ __forceinline__ float bf16_rne(float f) {
    unsigned v=__float_as_uint(f);
    v=(v+0x7fffu+((v>>16)&1u))&0xffff0000u;
    return __uint_as_float(v);
}
static __device__ __forceinline__ unsigned state16(const uint8_t *tile,int t,int rate,int bytes) {
    int pos=(t+1)*rate-16;
    if(pos<0) pos+=bytes*8;
    int b=pos/8, shift=8-(pos%8);
    unsigned value=(unsigned(tile[b])<<16) | (unsigned(tile[(b+1)%bytes])<<8) | unsigned(tile[(b+2)%bytes]);
    return (value>>shift)&0xffffu;
}
__global__ void dot_kernel(const uint8_t *__restrict__ packed,
                            const int64_t *__restrict__ offsets,
                            const int8_t *__restrict__ rates,
                            const __half *__restrict__ alpha,
                            const float4 *__restrict__ cb,
                            const float *__restrict__ x,
                            const int32_t *__restrict__ ids,
                            float *__restrict__ y,int rows,int cols,int routes) {
    int lane=threadIdx.x&31;
    int row=blockIdx.x*4+threadIdx.x/32;
    int route=blockIdx.y;
    if(row>=rows||route>=routes)return;
    int e=ids[route],rate=int(rates[e]),tiles=cols/576,bpt=144*rate/8;
    float scale=__half2float(alpha[int64_t(e)*rows+row]);
    const uint8_t *rp=packed+offsets[e]+int64_t(row)*tiles*bpt;
    const float *xp=x+int64_t(route)*cols;
    float acc=0;
    for(int t=lane;t<tiles*144;t+=32){
        int tile=t/144,local=t%144,idx=4*t;
        float4 v=cb[state16(rp+tile*bpt,local,rate,bpt)];
        acc=fmaf(bf16_rne(v.x*scale),xp[idx],acc);
        acc=fmaf(bf16_rne(v.y*scale),xp[idx+1],acc);
        acc=fmaf(bf16_rne(v.z*scale),xp[idx+2],acc);
        acc=fmaf(bf16_rne(v.w*scale),xp[idx+3],acc);
    }
    for(int off=16;off;off>>=1)acc+=__shfl_down_sync(0xffffffffu,acc,off);
    if(lane==0)y[int64_t(route)*rows+row]=acc;
}
extern "C" int original_trellis_dot(const void *packed,const void *offsets,const void *rates,
        const void *alpha,const void *codebook,const void *input,const void *ids,void *output,
        int rows,int cols,int routes,void *stream){
    if(!packed||!offsets||!rates||!alpha||!codebook||!input||!ids||!output||
       rows<=0||rows%4||cols<=0||cols%576||routes<=0||routes>65535)return -1;
    dot_kernel<<<dim3((rows+3)/4,routes),128,0,(cudaStream_t)stream>>>(
        (const uint8_t*)packed,(const int64_t*)offsets,(const int8_t*)rates,
        (const __half*)alpha,(const float4*)codebook,(const float*)input,(const int32_t*)ids,
        (float*)output,rows,cols,routes);
    return int(cudaGetLastError());
}
