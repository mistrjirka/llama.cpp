// Independent top-8 router ablation with exact tie ordering and FP32 weights.
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cstdio>
#include <vector>
#include <random>
#include <cstring>
#include <stdexcept>
__device__ __forceinline__ float sigmoid_exact(float x){return 1.0f/(1.0f+expf(-x));}
__global__ void serial_routes(const float* raw,const float* bias,int* ids,float* weights,int n,float scale){
 int t=blockIdx.x*blockDim.x+threadIdx.x;if(t>=n)return;float score[128],rank[128];
 for(int e=0;e<128;++e){score[e]=sigmoid_exact(raw[t*128+e]);rank[e]=score[e]+bias[e];}
 float sum=0;
 for(int k=0;k<8;++k){int best=0;float bestv=-CUDART_INF_F;for(int e=0;e<128;++e)if(rank[e]>bestv){best=e;bestv=rank[e];}
  ids[t*8+k]=best;weights[t*8+k]=score[best];sum+=score[best];rank[best]=-CUDART_INF_F;
 }
 float inv=scale/sum;for(int k=0;k<8;++k)weights[t*8+k]*=inv;
}
__device__ __forceinline__ bool better(float u,int i,float v,int j){return u>v||(u==v&&i<j);}
__global__ void warp_routes(const float* raw,const float* bias,int* ids,float* weights,int n,float scale){
 int t=(blockIdx.x*blockDim.x+threadIdx.x)/32,lane=threadIdx.x&31;if(t>=n)return;
 float score[4],rank[4];
 #pragma unroll
 for(int i=0;i<4;++i){int e=lane+32*i;score[i]=sigmoid_exact(raw[t*128+e]);rank[i]=score[i]+bias[e];}
 float selected[8];float sum=0;
 #pragma unroll
 for(int k=0;k<8;++k){
  float best=rank[0];int e=lane;
  #pragma unroll
  for(int j=1;j<4;++j){int idx=lane+32*j;if(better(rank[j],idx,best,e)){best=rank[j];e=idx;}}
  #pragma unroll
  for(int off=16;off;off>>=1){
   float v=__shfl_xor_sync(0xffffffffu,best,off);int idx=__shfl_xor_sync(0xffffffffu,e,off);
   if(better(v,idx,best,e)){best=v;e=idx;}
  }
  float s=__shfl_sync(0xffffffffu,score[e/32],e%32);sum+=s;selected[k]=s;
  if(lane==0)ids[t*8+k]=e;
  if(lane==e%32)rank[e/32]=-CUDART_INF_F;
 }
 if(lane==0){float inv=scale/sum;
 #pragma unroll
  for(int k=0;k<8;++k)weights[t*8+k]=selected[k]*inv;
 }
}
static void ck(cudaError_t v){if(v!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(v));}
struct Buf{void* p;explicit Buf(size_t n){ck(cudaMalloc(&p,n));}~Buf(){cudaFree(p);}};
int main(){
 try{
  std::mt19937 rng(1731);std::normal_distribution<float> normal(0,1.3f);
  for(int biased:{0,1})for(int n:{1,8,32,128,512}){
   std::vector<float> raw(n*128),bias(128);for(auto& x:raw)x=normal(rng);for(auto& x:bias)x=normal(rng)*.02f;
   // Attach deliberate ties in the first token of each batch.
   for(int i=0;i<128;++i)raw[i]=0;if(!biased)for(auto& b:bias)b=0;
   Buf r(raw.size()*4),b(512),i0(n*8*4),i1(n*8*4),w0(n*8*4),w1(n*8*4);
   ck(cudaMemcpy(r.p,raw.data(),raw.size()*4,cudaMemcpyHostToDevice));ck(cudaMemcpy(b.p,bias.data(),512,cudaMemcpyHostToDevice));
   auto serial=[&](){serial_routes<<<(n+31)/32,32>>>((float*)r.p,(float*)b.p,(int*)i0.p,(float*)w0.p,n,8.f);};
   auto warp=[&](){warp_routes<<<(n+3)/4,128>>>((float*)r.p,(float*)b.p,(int*)i1.p,(float*)w1.p,n,8.f);};
   serial();warp();ck(cudaDeviceSynchronize());
   std::vector<int> a(n*8),c(n*8);std::vector<float> d(n*8),e(n*8);
   ck(cudaMemcpy(a.data(),i0.p,a.size()*4,cudaMemcpyDeviceToHost));ck(cudaMemcpy(c.data(),i1.p,c.size()*4,cudaMemcpyDeviceToHost));ck(cudaMemcpy(d.data(),w0.p,d.size()*4,cudaMemcpyDeviceToHost));ck(cudaMemcpy(e.data(),w1.p,e.size()*4,cudaMemcpyDeviceToHost));
   if(a!=c||std::memcmp(d.data(),e.data(),d.size()*4)!=0)throw std::runtime_error("router changed ids or FP32 bits");
   cudaEvent_t start,end;ck(cudaEventCreate(&start));ck(cudaEventCreate(&end));
   auto time=[&](auto f){ck(cudaEventRecord(start));for(int i=0;i<200;++i)f();ck(cudaEventRecord(end));ck(cudaEventSynchronize(end));float ms;ck(cudaEventElapsedTime(&ms,start,end));return ms*5;};
   float a_us=time(serial),b_us=time(warp);printf("%d,%d,%.5f,%.5f,%.4f,exact\n",biased,n,a_us,b_us,a_us/b_us);fflush(stdout);
   cudaEventDestroy(start);cudaEventDestroy(end);
  }
 }catch(const std::exception& e){fprintf(stderr,"ERROR: %s\n",e.what());return 1;}
}
