// Direct one-route tensor-core microkernel. Computes one output column per
// expert route without the grouped-route setup path. No new quantization.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <cstdint>
namespace {
__device__ __forceinline__ unsigned state16(const uint8_t* tile,int t,int rate,int bytes){
 int pos=(t+1)*rate-16;if(pos<0)pos+=bytes*8;int b=pos>>3,shift=8-(pos&7),b1=b+1,b2=b+2;
 if(b1>=bytes)b1-=bytes;if(b2>=bytes)b2-=bytes;
 return (((unsigned(tile[b])<<16)|(unsigned(tile[b1])<<8)|tile[b2])>>shift)&0xffffu;
}
template<int M,int K,bool PRE>
__global__ void direct_wmma(const uint8_t* packed,const int64_t* offsets,const int8_t* rates,
 const uint16_t* alpha,const float4* cb,const uint32_t* codes,const uint16_t* table,int amin,
 const float* x,const int* ids,float* y,int rows,int cols,int routes){
#if __CUDA_ARCH__ >= 800
 using namespace nvcuda;
 int route=blockIdx.y,row0=blockIdx.x*M,e=ids[route],rate=rates[e],bpt=144*rate/8;
 int tid=threadIdx.x,warp=tid/32;
 __shared__ __align__(32) __nv_bfloat16 A[M*K],B[16*K];
 __shared__ __align__(32) float Y[M*16];
 wmma::fragment<wmma::matrix_a,16,16,16,__nv_bfloat16,wmma::row_major> fa;
 wmma::fragment<wmma::matrix_b,16,16,16,__nv_bfloat16,wmma::col_major> fb;
 wmma::fragment<wmma::accumulator,16,16,16,float> acc;wmma::fill_fragment(acc,0.f);
 for(int k0=0;k0<cols;k0+=K){
  for(int i=tid;i<M*K/4;i+=blockDim.x){
   int m=i/(K/4),c4=i%(K/4),row=row0+m;
   __nv_bfloat16* dst=A+4*i;
   if(row>=rows){dst[0]=dst[1]=dst[2]=dst[3]=__float2bfloat16_rn(0.f);continue;}
   int t=k0/4+c4,tile=t/144,local=t%144;
   const uint8_t* rp=packed+offsets[e]+int64_t(row)*(cols/576)*bpt;
   unsigned state=state16(rp+tile*bpt,local,rate,bpt);
   uint16_t a=alpha[int64_t(e)*rows+row];
   if constexpr(PRE){
    uint32_t c=codes[state];const uint16_t* lut=table+256*(int(a)-amin);
    auto* out=(uint16_t*)dst;
    out[0]=lut[c&255u];out[1]=lut[(c>>8)&255u];out[2]=lut[(c>>16)&255u];out[3]=lut[c>>24];
   }else{
    float s=__half2float(__ushort_as_half(a));float4 v=cb[state];
    dst[0]=__float2bfloat16_rn(v.x*s);dst[1]=__float2bfloat16_rn(v.y*s);dst[2]=__float2bfloat16_rn(v.z*s);dst[3]=__float2bfloat16_rn(v.w*s);
   }
  }
  for(int i=tid;i<16*K;i+=blockDim.x)B[i]=__float2bfloat16_rn(i<K?x[int64_t(route)*cols+k0+i]:0.f);
  __syncthreads();
  #pragma unroll
  for(int k=0;k<K;k+=16){wmma::load_matrix_sync(fa,A+warp*16*K+k,K);wmma::load_matrix_sync(fb,B+k,K);wmma::mma_sync(acc,fa,fb,acc);}
  __syncthreads();
 }
 wmma::store_matrix_sync(Y+warp*16*16,acc,16,wmma::mem_row_major);
 __syncthreads();
 for(int m=tid;m<M;m+=blockDim.x)if(row0+m<rows)y[int64_t(route)*rows+row0+m]=Y[m*16];
#endif
}
}
extern "C" int original_trellis_direct_wmma(const void* packed,const void* offsets,const void* rates,
 const void* alpha,const void* cb,const void* codes,const void* table,int amin,const void* x,const void* ids,void* y,
 int rows,int cols,int routes,void* stream,int variant){
 if(!packed||!offsets||!rates||!alpha||!cb||!codes||!table||!x||!ids||!y||rows<=0||cols%64||routes<=0||routes>65535)return -1;
 bool pre=variant>=6;variant%=6;auto s=(cudaStream_t)stream;
#define N2_D_ONE(M,K,P) direct_wmma<M,K,P><<<dim3((rows+M-1)/M,routes),M*2,0,s>>>( \
 (const uint8_t*)packed,(const int64_t*)offsets,(const int8_t*)rates,(const uint16_t*)alpha,(const float4*)cb,(const uint32_t*)codes,(const uint16_t*)table,amin,(const float*)x,(const int*)ids,(float*)y,rows,cols,routes)
#define N2_D(M,K) if(pre){N2_D_ONE(M,K,true);}else{N2_D_ONE(M,K,false);}
 switch(variant){case 0:N2_D(16,32);break;case 1:N2_D(16,64);break;case 2:N2_D(32,32);break;case 3:N2_D(32,64);break;case 4:N2_D(64,32);break;case 5:N2_D(64,64);break;default:return -1;}
#undef N2_D
#undef N2_D_ONE
 return int(cudaGetLastError());
}
