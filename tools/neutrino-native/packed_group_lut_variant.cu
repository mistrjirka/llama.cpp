// Benchmark-only lossless codebook adaptation of our grouped WMMA kernel.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <mma.h>
#include <cstdint>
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

namespace {
struct RouteGroup { int expert, start, count; };
__global__ void group_routes(const int32_t *ids, int routes, int *lists,
                             RouteGroup *groups, int *group_count,int group_n) {
    int e=blockIdx.x*blockDim.x+threadIdx.x;
    if(e>=128)return;
    int count=0;
    for(int r=0;r<routes;++r) if(ids[r]==e) lists[e*routes+count++]=r;
    for(int start=0;start<count;start+=group_n) {
        int g=atomicAdd(group_count,1);
        groups[g]={e,start,min(group_n,count-start)};
    }
}


// One warp per expert, deterministic ascending route order within each
// expert list. A ballot compacts 32 routes at a time instead of a single
// thread scanning the entire batch.
__global__ void group_routes_warp(const int32_t* ids,int routes,int* lists,
    RouteGroup* groups,int* group_count,int group_n){
  int lane=threadIdx.x&31,e=(blockIdx.x*blockDim.x+threadIdx.x)/32;
  if(e>=128)return;
  int count=0;
  for(int base=0;base<routes;base+=32){
    int r=base+lane;
    unsigned match=__ballot_sync(0xffffffffu,r<routes&&ids[r]==e);
    if(match&(1u<<lane)){
      int pos=count+__popc(match&((1u<<lane)-1u));
      lists[e*routes+pos]=r;
    }
    count+=__popc(match);
  }
  if(lane==0){
    for(int start=0;start<count;start+=group_n){
      int g=atomicAdd(group_count,1);
      groups[g]={e,start,min(group_n,count-start)};
    }
  }
}

__device__ __forceinline__ unsigned state16_half(const uint8_t* tile,int t,int rate,int bytes){
    if((reinterpret_cast<uintptr_t>(tile)&1u)||(bytes&1))return state16(tile,t,rate,bytes);
    int pos=(t+1)*rate-16;if(pos<0)pos+=bytes*8;
    int b=pos>>3,shift=8-(pos&7),h=b>>1,h1=h+1;
    if(h1>=bytes/2)h1=0;
    const auto* words=reinterpret_cast<const uint16_t*>(tile);
    unsigned a=words[h],c=words[h1];
    return (__byte_perm(a,c,(b&1)?0x2145:0x2014)>>shift)&0xffffu;
}

template<int M,int K,int N,bool SHARED,int OPT=0>
__global__ void grouped_dot_kernel(const uint8_t *__restrict__ packed,
                            const int64_t *__restrict__ offsets,
                            const int8_t *__restrict__ rates,
                            const __half *__restrict__ alpha,
                            const uint32_t *__restrict__ cb,
                            const float *__restrict__ dict,
                            const float *__restrict__ x,
                            const int *__restrict__ lists,
                            const RouteGroup *__restrict__ groups,
                            const int *__restrict__ group_count,
                            float *__restrict__ y,int rows,int cols,int routes) {
#if __CUDA_ARCH__ >= 800
    using namespace nvcuda;
    int group=blockIdx.y;
    if(group>=*group_count)return;
    RouteGroup g=groups[group];
    int row0=blockIdx.x*M;
    int rate=int(rates[g.expert]), bpt=144*rate/8;
    int tid=threadIdx.x, warp=tid/32;
    int warp_m=warp/(N/16),warp_n=warp%(N/16);
    __shared__ __align__(32) __nv_bfloat16 A[M*K], B[N*K];
    __shared__ float local_dict[SHARED?256:1];
    if constexpr(SHARED)for(int i=tid;i<256;i+=blockDim.x)local_dict[i]=dict[i];
    const float* table=SHARED?local_dict:dict;
    __shared__ __align__(32) float Y[M*N];
    __shared__ int route_ids[N];
    if(tid<N)route_ids[tid]=tid<g.count?lists[g.expert*routes+g.start+tid]:-1;
    __syncthreads();
    wmma::fragment<wmma::matrix_a,16,16,16,__nv_bfloat16,wmma::row_major> fa;
    wmma::fragment<wmma::matrix_b,16,16,16,__nv_bfloat16,wmma::col_major> fb;
    wmma::fragment<wmma::accumulator,16,16,16,float> acc;
    wmma::fill_fragment(acc,0.f);
    for(int k0=0;k0<cols;k0+=K) {
        for(int i=tid;i<M*K/4;i+=blockDim.x) {
            int m=i/(K/4), c4=i%(K/4), r=row0+m;
            float4 v=make_float4(0,0,0,0);
            if(r<rows){
              int t=(k0/4)+c4,tile=t/144,local=t%144;
              const uint8_t *rp=packed+offsets[g.expert]+int64_t(r)*(cols/576)*bpt;
              uint32_t c=cb[(OPT&1)?state16_half(rp+tile*bpt,local,rate,bpt):state16(rp+tile*bpt,local,rate,bpt)];
              v=make_float4(table[c&255u],table[(c>>8)&255u],table[(c>>16)&255u],table[c>>24]);
              float s=__half2float(alpha[int64_t(g.expert)*rows+r]);
              v.x*=s;v.y*=s;v.z*=s;v.w*=s;
            }
            if constexpr(OPT&2){
              auto* a=reinterpret_cast<__nv_bfloat162*>(A);
              a[i*2]=__floats2bfloat162_rn(v.x,v.y);a[i*2+1]=__floats2bfloat162_rn(v.z,v.w);
            }else{
            A[i*4]=__float2bfloat16_rn(v.x); A[i*4+1]=__float2bfloat16_rn(v.y);
            A[i*4+2]=__float2bfloat16_rn(v.z); A[i*4+3]=__float2bfloat16_rn(v.w);
            }
        }
        if constexpr(OPT&2){
          for(int i=tid;i<N*K/4;i+=blockDim.x){
            int n=i/(K/4),k=(i%(K/4))*4,r=route_ids[n];
            float4 v=r<0?make_float4(0,0,0,0):reinterpret_cast<const float4*>(x+int64_t(r)*cols+k0+k)[0];
            auto* b=reinterpret_cast<__nv_bfloat162*>(B);
            b[i*2]=__floats2bfloat162_rn(v.x,v.y);b[i*2+1]=__floats2bfloat162_rn(v.z,v.w);
          }
        }else{
        for(int i=tid;i<N*K;i+=blockDim.x) {
            int n=i/K,k=i%K,r=route_ids[n];
            B[i]=__float2bfloat16_rn(r<0?0.f:x[int64_t(r)*cols+k0+k]);
        }
        }
        __syncthreads();
        #pragma unroll
        for(int k=0;k<K;k+=16) {
            wmma::load_matrix_sync(fa,A+warp_m*16*K+k,K);
            wmma::load_matrix_sync(fb,B+warp_n*16*K+k,K);
            wmma::mma_sync(acc,fa,fb,acc);
        }
        __syncthreads();
    }
    wmma::store_matrix_sync(Y+warp_m*16*N+warp_n*16,acc,N,wmma::mem_row_major);
    __syncthreads();
    for(int i=tid;i<M*N;i+=blockDim.x){
        int m=i/N,n=i%N,r=route_ids[n];
        if(row0+m<rows&&r>=0)y[int64_t(r)*rows+row0+m]=Y[i];
    }
#endif
}
}
extern "C" int original_trellis_dot_grouped_lut(const void *packed,const void *offsets,const void *rates,
        const void *alpha,const void *codebook,const void *dict,const void *input,const void *ids,void *output,
        int rows,int cols,int routes,void *workspace,void *stream,int variant){
    if(!workspace||cols%32||rows%16||routes<=0||routes>8192)return -1;
    auto s=(cudaStream_t)stream;
    int *lists=(int*)workspace;
    int *count=lists+size_t(128)*routes;
    auto *groups=(RouteGroup*)(count+1);
    auto rc=cudaMemsetAsync(count,0,sizeof(int),s);if(rc!=cudaSuccess)return int(rc);
    bool warp_sort=variant>=27;
    int opt=warp_sort?(variant==29?2:3):variant>=18?1+(variant-18)/3:0;
    int tile=warp_sort?variant-27:variant>=18?(variant-18)%3:0;
    bool shared=variant>=9;variant%=9;
    int group_n=opt?(16<<tile):(variant==7?64:variant>=5?32:16);
    if(warp_sort)group_routes_warp<<<32,128,0,s>>>((const int32_t*)ids,routes,lists,groups,count,group_n);
    else group_routes<<<1,128,0,s>>>((const int32_t*)ids,routes,lists,groups,count,group_n);
    rc=cudaGetLastError();if(rc!=cudaSuccess)return int(rc);
#define N2_LAUNCH_ONE(M,K,N,S,...) grouped_dot_kernel<M,K,N,S,##__VA_ARGS__><<<dim3((rows+M-1)/M,128+(routes+N-1)/N),M*N/8,0,s>>>( \
        (const uint8_t*)packed,(const int64_t*)offsets,(const int8_t*)rates, \
        (const __half*)alpha,(const uint32_t*)codebook,(const float*)dict,(const float*)input,lists,groups,count, \
        (float*)output,rows,cols,routes)
    #define N2_LAUNCH(M,K,N) if(shared){N2_LAUNCH_ONE(M,K,N,true);}else{N2_LAUNCH_ONE(M,K,N,false);}
    if(opt){
#define N2_OPT(N,O) N2_LAUNCH_ONE(32,32,N,true,O)
#define N2_OPT_TILE(O) if(tile==0){N2_OPT(16,O);}else if(tile==1){N2_OPT(32,O);}else{N2_OPT(64,O);}
      if(opt==1){N2_OPT_TILE(1);}else if(opt==2){N2_OPT_TILE(2);}else if(opt==3){N2_OPT_TILE(3);}else return -1;
      return int(cudaGetLastError());
#undef N2_OPT_TILE
#undef N2_OPT
    }
    switch(variant){
      case 0:N2_LAUNCH(32,32,16);break;
      case 1:N2_LAUNCH(32,64,16);break;
      case 2:N2_LAUNCH(32,128,16);break;
      case 3:N2_LAUNCH(64,64,16);break;
      case 4:N2_LAUNCH(64,128,16);break;
      case 5:N2_LAUNCH(32,32,32);break;
      case 6:N2_LAUNCH(64,64,32);break;
      case 7:N2_LAUNCH(32,32,64);break;
      case 8:N2_LAUNCH(32,64,32);break;
      default:return -1;
    }
#undef N2_LAUNCH
#undef N2_LAUNCH_ONE
    return int(cudaGetLastError());
}


