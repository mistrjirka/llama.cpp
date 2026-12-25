// Lossless dictionary of actual F32 codebook values.
// Each 4-component state uses four byte indices instead of four floats.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
namespace {
__device__ __forceinline__ float bf16_rne(float f){
    unsigned v=__float_as_uint(f);v=(v+0x7fffu+((v>>16)&1u))&0xffff0000u;return __uint_as_float(v);
}
__device__ __forceinline__ unsigned state16(const uint8_t* tile,int t,int rate,int bytes){
    int pos=(t+1)*rate-16;if(pos<0)pos+=bytes*8;
    int b=pos>>3,shift=8-(pos&7),b1=b+1,b2=b+2;
    if(b1>=bytes)b1-=bytes;if(b2>=bytes)b2-=bytes;
    return (((unsigned(tile[b])<<16)|(unsigned(tile[b1])<<8)|tile[b2])>>shift)&0xffffu;
}
template<int W,bool SHARED,bool PRESCALED=false>
__global__ void dot_lut(const uint8_t* __restrict__ packed,const int64_t* __restrict__ offsets,
    const int8_t* __restrict__ rates,const __half* __restrict__ alpha,
    const uint32_t* __restrict__ cb,const float* __restrict__ lut,const float* __restrict__ x,
    const int* __restrict__ ids,float* __restrict__ y,int rows,int cols,int routes){
    __shared__ float local_lut[256];
    __shared__ float weights[PRESCALED?W*256:1];
    if constexpr(SHARED){
        for(int i=threadIdx.x;i<256;i+=blockDim.x)local_lut[i]=lut[i];
        __syncthreads();
    }
    const float* table=SHARED?local_lut:lut;
    int lane=threadIdx.x&31,row=blockIdx.x*W+threadIdx.x/32,route=blockIdx.y;
    if(row>=rows||route>=routes)return;
    int e=ids[route],rate=rates[e],tiles=cols/576,bpt=144*rate/8;
    float scale=__half2float(alpha[int64_t(e)*rows+row]);
    if constexpr(PRESCALED){
        float* wt=weights+(threadIdx.x/32)*256;
        for(int i=lane;i<256;i+=32)wt[i]=bf16_rne(table[i]*scale);
        __syncwarp();
        table=wt;
    }
    const uint8_t* rp=packed+offsets[e]+int64_t(row)*tiles*bpt;
    const float* xp=x+int64_t(route)*cols;float acc=0;
    for(int t=lane;t<tiles*144;t+=32){
        int tile=t/144,local=t%144,idx=4*t;
        uint32_t v=cb[state16(rp+tile*bpt,local,rate,bpt)];
        if constexpr(PRESCALED){
            acc=fmaf(table[v&255u],xp[idx],acc);
            acc=fmaf(table[(v>>8)&255u],xp[idx+1],acc);
            acc=fmaf(table[(v>>16)&255u],xp[idx+2],acc);
            acc=fmaf(table[v>>24],xp[idx+3],acc);
        }else{
            acc=fmaf(bf16_rne(table[v&255u]*scale),xp[idx],acc);
            acc=fmaf(bf16_rne(table[(v>>8)&255u]*scale),xp[idx+1],acc);
            acc=fmaf(bf16_rne(table[(v>>16)&255u]*scale),xp[idx+2],acc);
            acc=fmaf(bf16_rne(table[v>>24]*scale),xp[idx+3],acc);
        }
    }
    for(int off=16;off;off>>=1)acc+=__shfl_down_sync(0xffffffffu,acc,off);
    if(lane==0)y[int64_t(route)*rows+row]=acc;
}
}
extern "C" int original_trellis_dot_lut(const void* packed,const void* offsets,const void* rates,
    const void* alpha,const void* cb,const void* table,const void* x,const void* ids,void* y,
    int rows,int cols,int routes,void* stream,int variant){
    if(!packed||!offsets||!rates||!alpha||!cb||!table||!x||!ids||!y||
       rows<=0||rows%4||cols%576||routes<=0||routes>65535)return -1;
#define N2_LUT(W,S,P) dot_lut<W,S,P><<<dim3((rows+W-1)/W,routes),32*W,0,(cudaStream_t)stream>>>( \
        (const uint8_t*)packed,(const int64_t*)offsets,(const int8_t*)rates,(const __half*)alpha, \
        (const uint32_t*)cb,(const float*)table,(const float*)x,(const int*)ids,(float*)y,rows,cols,routes)
    switch(variant){
        case 0:N2_LUT(4,true,false);break;
        case 1:N2_LUT(8,true,false);break;
        case 2:N2_LUT(2,true,false);break;
        case 3:N2_LUT(4,false,false);break;
        case 4:N2_LUT(8,false,false);break;
        case 5:N2_LUT(4,true,true);break;
        case 6:N2_LUT(8,true,true);break;
        case 7:N2_LUT(2,true,true);break;
        default:return -1;
    }
#undef N2_LUT
    return int(cudaGetLastError());
}
