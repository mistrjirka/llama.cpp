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

// All original trellis tile sizes are even. Read two aligned halfwords
// instead of three separate bytes, then permute to the original big-endian
// circular 24-bit window. Fall back for unexpectedly unaligned payloads.
__device__ __forceinline__ unsigned state16_half(const uint8_t* tile,int t,int rate,int bytes){
    if((reinterpret_cast<uintptr_t>(tile)&1u)||(bytes&1))return state16(tile,t,rate,bytes);
    int pos=(t+1)*rate-16;if(pos<0)pos+=bytes*8;
    int b=pos>>3,shift=8-(pos&7),h=b>>1,h1=h+1;
    if(h1>=bytes/2)h1=0;
    const auto* words=reinterpret_cast<const uint16_t*>(tile);
    unsigned a=words[h],c=words[h1];
    unsigned v=__byte_perm(a,c,(b&1)?0x2145:0x2014);
    return (v>>shift)&0xffffu;
}

template<int W,bool SHARED,bool PRESCALED=false,bool HALF_WINDOW=false,bool VEC_X=false>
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
        uint32_t v=cb[HALF_WINDOW?state16_half(rp+tile*bpt,local,rate,bpt):state16(rp+tile*bpt,local,rate,bpt)];
        float4 a=VEC_X?reinterpret_cast<const float4*>(xp)[t]:make_float4(xp[idx],xp[idx+1],xp[idx+2],xp[idx+3]);
        if constexpr(PRESCALED){
            acc=fmaf(table[v&255u],a.x,acc);
            acc=fmaf(table[(v>>8)&255u],a.y,acc);
            acc=fmaf(table[(v>>16)&255u],a.z,acc);
            acc=fmaf(table[v>>24],a.w,acc);
        }else{
            acc=fmaf(bf16_rne(table[v&255u]*scale),a.x,acc);
            acc=fmaf(bf16_rne(table[(v>>8)&255u]*scale),a.y,acc);
            acc=fmaf(bf16_rne(table[(v>>16)&255u]*scale),a.z,acc);
            acc=fmaf(bf16_rne(table[v>>24]*scale),a.w,acc);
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
#define N2_LUT(W,S,P,...) dot_lut<W,S,P,##__VA_ARGS__><<<dim3((rows+W-1)/W,routes),32*W,0,(cudaStream_t)stream>>>( \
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
        case 8:N2_LUT(8,false,false,true,false);break;
        case 9:N2_LUT(8,false,false,true,true);break;
        case 10:N2_LUT(8,false,false,false,true);break;
        case 11:N2_LUT(4,false,false,true,true);break;
        case 12:N2_LUT(4,true,false,true,true);break;
        default:return -1;
    }
#undef N2_LUT
    return int(cudaGetLastError());
}

// A second exact dictionary: precompute the BF16 weight for every original
// FP16 row scale and F32 codebook value. No extra rounding is introduced.
namespace {
template<int W,bool BF16_TABLE>
__global__ void dot_alpha_lut(const uint8_t* __restrict__ packed,const int64_t* __restrict__ offsets,
    const int8_t* __restrict__ rates,const uint16_t* __restrict__ alpha,
    const uint32_t* __restrict__ cb,const void* __restrict__ lut,const float* __restrict__ x,
    const int* __restrict__ ids,float* __restrict__ y,int rows,int cols,int routes,int amin){
    int lane=threadIdx.x&31,row=blockIdx.x*W+threadIdx.x/32,route=blockIdx.y;
    if(row>=rows||route>=routes)return;
    int e=ids[route],rate=rates[e],tiles=cols/576,bpt=144*rate/8;
    int a=int(alpha[int64_t(e)*rows+row])-amin;
    const uint8_t* rp=packed+offsets[e]+int64_t(row)*tiles*bpt;
    const float* xp=x+int64_t(route)*cols;float acc=0;
    for(int t=lane;t<tiles*144;t+=32){
        int tile=t/144,local=t%144,idx=4*t;
        uint32_t v=cb[state16(rp+tile*bpt,local,rate,bpt)];
        float4 w;
        if constexpr(BF16_TABLE){
            const auto* table=(const uint16_t*)lut+256*a;
            w=make_float4(__uint_as_float(uint32_t(table[v&255u])<<16),__uint_as_float(uint32_t(table[(v>>8)&255u])<<16),
                __uint_as_float(uint32_t(table[(v>>16)&255u])<<16),__uint_as_float(uint32_t(table[v>>24])<<16));
        }else{
            const auto* table=(const float*)lut+256*a;
            w=make_float4(table[v&255u],table[(v>>8)&255u],table[(v>>16)&255u],table[v>>24]);
        }
        acc=fmaf(w.x,xp[idx],acc);
        acc=fmaf(w.y,xp[idx+1],acc);
        acc=fmaf(w.z,xp[idx+2],acc);
        acc=fmaf(w.w,xp[idx+3],acc);
    }
    for(int off=16;off;off>>=1)acc+=__shfl_down_sync(0xffffffffu,acc,off);
    if(lane==0)y[int64_t(route)*rows+row]=acc;
}
}
extern "C" int original_trellis_dot_alpha_lut(const void* packed,const void* offsets,const void* rates,
    const void* alpha,const void* cb,const void* table,const void* x,const void* ids,void* y,
    int rows,int cols,int routes,void* stream,int variant,int amin){
    if(!packed||!offsets||!rates||!alpha||!cb||!table||!x||!ids||!y||rows<=0||rows%4||cols%576||routes<=0||routes>65535)return -1;
#define N2_AL(W,S) dot_alpha_lut<W,S><<<dim3((rows+W-1)/W,routes),32*W,0,(cudaStream_t)stream>>>( \
        (const uint8_t*)packed,(const int64_t*)offsets,(const int8_t*)rates,(const uint16_t*)alpha, \
        (const uint32_t*)cb,table,(const float*)x,(const int*)ids,(float*)y,rows,cols,routes,amin)
    switch(variant){
        case 0:N2_AL(4,true);break;
        case 1:N2_AL(8,true);break;
        case 2:N2_AL(2,true);break;
        case 3:N2_AL(4,false);break;
        case 4:N2_AL(8,false);break;
        case 5:N2_AL(2,false);break;
        default:return -1;
    }
#undef N2_AL
    return int(cudaGetLastError());
}
