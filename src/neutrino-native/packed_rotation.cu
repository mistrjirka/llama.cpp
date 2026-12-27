// Independent fused signed Hadamard + 9x9 orthogonal transformation.
// Inputs and outputs are F32 storage carrying exactly BF16-rounded values.
#include <cuda_runtime.h>
#include <cmath>
#include "n2-index.cuh"
#include "select-routes.cuh"

static __device__ __forceinline__ float bf16_rne(float f) {
 unsigned v=__float_as_uint(f);
 return __uint_as_float((v+0x7fffu+((v>>16)&1u))&0xffff0000u);
}
// Share the reduction across all nine groups and quantize before leaving the block.
template<int H>
static __device__ __forceinline__ void pack_rotated(const float (&v)[9], n2_quant_input & dst) {
    const int lane = threadIdx.x;
    float maximum = 0.0f;
#pragma unroll
    for (int j = 0; j < 9; ++j) {
        maximum = fmaxf(maximum, fabsf(v[j]));
    }
    for (int d = 16; d; d >>= 1) {
        maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, d));
    }
    __shared__ float maxima[H/32];
    if ((lane & 31) == 0) { maxima[lane/32] = maximum; }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < H/32; ++j) {
        maximum = fmaxf(maximum, maxima[j]);
    }
    if (lane == 0) { dst.scale = maximum / (127.f * 36.f); }
    const float inv = maximum > 0.f ? 127.f / maximum : 0.f;
#pragma unroll
    for (int j = 0; j < 9; ++j) {
        const float u = v[j]*inv;
        const int hi = __float2int_rn(u);
        reinterpret_cast<signed char *>(dst.high)[j*H + lane] = (signed char) hi;
        reinterpret_cast<signed char *>(dst.low)[j*H + lane] = (signed char) __float2int_rn((u-hi)*254.f);
    }
}

template<int H, bool compact, bool activate = false, bool pack = false>
static __device__ __forceinline__ void rotate_row(const float * __restrict__ input,const float * __restrict__ signs,
 const float * __restrict__ q,float * __restrict__ output,int row) {
 const int lane=threadIdx.x;
 __shared__ float cross[9][H];
 float x[9];
 #pragma unroll
 for(int g=0;g<9;++g){
  const int j=g*H+lane;
  float v;
  if constexpr(activate){
   // Feed the rounded gate directly into the transform. Preserve the
   // original order, including both intermediate BF16 roundings.
   const float gate=bf16_rne(input[row*18*H+j]);
   const float up=bf16_rne(input[row*18*H+9*H+j]);
   const float sig=1.0f/(1.0f+expf(-gate));
   v=bf16_rne(4.0f*tanhf(gate/4.0f)*sig*25.0f*tanhf(up/25.0f));
  } else {
   v=input[row*9*H+j];
  }
  x[g]=v*signs[j];
 }
 #pragma unroll
 for(int s=1;s<32;s*=2){
  #pragma unroll
  for(int g=0;g<9;++g){
   float p=__shfl_xor_sync(0xffffffffu,x[g],s);
   x[g]=(lane&s)?p-x[g]:x[g]+p;
  }
 }
 #pragma unroll
 for(int s=32;s<H;s*=2){
  #pragma unroll
  for(int g=0;g<9;++g)cross[g][lane]=x[g];
  __syncthreads();
  #pragma unroll
  for(int g=0;g<9;++g){
   float p=cross[g][lane^s];
   x[g]=(lane&s)?p-x[g]:x[g]+p;
  }
  __syncthreads();
 }
 const float norm=1.0f/sqrtf(float(H));
 #pragma unroll
 for(int g=0;g<9;++g)x[g]*=norm;
 float rotated[9];
 #pragma unroll
 for(int a=0;a<9;++a){
  float t=0.0f;
  #pragma unroll
  for(int b=0;b<9;++b)t=fmaf(q[a*9+b],x[b],t);
  int idx=row*9*H+a*H+lane;
  float v=bf16_rne(t);
  if constexpr(pack) rotated[a]=v;
  else if constexpr(compact) reinterpret_cast<unsigned short *>(output)[idx]=__float_as_uint(v)>>16;
  else output[idx]=v;
 }
 if constexpr(pack) pack_rotated<H>(rotated, reinterpret_cast<n2_quant_input *>(output)[row]);
}
template<int H, bool compact, bool activate = false, bool pack = false>
__global__ void rotate_kernel(const float * __restrict__ input,const float * __restrict__ signs,
 const float * __restrict__ q,float * __restrict__ output,int nt) {
 if (blockIdx.x < nt) rotate_row<H, compact, activate, pack>(input, signs, q, output, blockIdx.x);
}

// The ranking and the input transform are independent until the expert product.
// Keep each in its own block so the transform can use block-wide barriers.
static __global__ void route_rotate(const float * raw, const float * bias, int * ids, float * weights,
                                    float scale, const float * input, const float * signs, const float * q, float * output) {
    if (blockIdx.x == 0) {
        n2::select_routes(raw, bias, ids, weights, 1, scale);
    } else {
        rotate_row<256, false, false, true>(input, signs, q, output, 0);
    }
}

extern "C" int n2_route_rotate_int8(const float * raw, const float * bias, int * ids, float * weights, float scale,
                                     const void * input, const void * signs, const void * q, void * output, void * stream) {
    route_rotate<<<2, 256, 0, (cudaStream_t) stream>>>(raw, bias, ids, weights, scale, (const float *) input,
        (const float *) signs, (const float *) q, (float *) output);
    return int(cudaGetLastError());
}

extern "C" int original_trellis_rotate(const void *src,const void *sign,const void *q,void *dst,int h,int nt,void *stream){
 if(!src||!sign||!q||!dst||nt<=0)return -1;
 if(h==128)rotate_kernel<128,false><<<nt,128,0,(cudaStream_t)stream>>>((const float*)src,(const float*)sign,(const float*)q,(float*)dst,nt);
 else if(h==256)rotate_kernel<256,false><<<nt,256,0,(cudaStream_t)stream>>>((const float*)src,(const float*)sign,(const float*)q,(float*)dst,nt);
 else return -1;
 return int(cudaGetLastError());
}
extern "C" int n2_compact_rotate(const void *src,const void *sign,const void *q,void *dst,int h,int nt,void *stream){
 if(!src||!sign||!q||!dst||nt<=0)return -1;
 if(h==128)rotate_kernel<128,true><<<nt,128,0,(cudaStream_t)stream>>>((const float*)src,(const float*)sign,(const float*)q,(float*)dst,nt);
 else if(h==256)rotate_kernel<256,true><<<nt,256,0,(cudaStream_t)stream>>>((const float*)src,(const float*)sign,(const float*)q,(float*)dst,nt);
 else return -1;
 return int(cudaGetLastError());
}

extern "C" int n2_activate_rotate(const void *src,const void *sign,const void *q,void *dst,int h,int nt,void *stream){
 if(!src||!sign||!q||!dst||nt<=0||h!=128)return -1;
 const auto kernel=nt>=128?rotate_kernel<128,true,true>:rotate_kernel<128,false,true>;
 kernel<<<nt,128,0,(cudaStream_t)stream>>>((const float*)src,(const float*)sign,(const float*)q,(float*)dst,nt);
 return int(cudaGetLastError());
}

extern "C" int n2_rotate_int8(const void * src, const void * sign, const void * q, void * dst,
                              int h, int nt, bool activate, void * stream) {
    if (!src || !sign || !q || !dst || nt <= 0 || h != (activate ? 128 : 256)) {
        return int(cudaErrorInvalidValue);
    }
    const auto kernel = activate ? rotate_kernel<128, false, true, true> : rotate_kernel<256, false, false, true>;
    kernel<<<nt, h, 0, (cudaStream_t) stream>>>((const float *) src, (const float *) sign, (const float *) q, (float *) dst, nt);
    return int(cudaGetLastError());
}
