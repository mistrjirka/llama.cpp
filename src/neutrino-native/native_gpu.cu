// Independent native SM86 execution of original packed expert data.
// Uses our own fused rotation and trellis dot kernels. No Torch or Fermion
// runtime. All intermediates with BF16 semantics are rounded explicitly.
#include "native_gpu.h"
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cublas_v2.h>
#include <cmath>
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>
#include <string>
#include <mutex>
#include <map>
#include <cstring>

extern "C" int original_trellis_dot(const void*,const void*,const void*,const void*,const void*,const void*,const void*,void*,int,int,int,void*);
extern "C" int original_trellis_rotate(const void*,const void*,const void*,void*,int,int,void*);

extern "C" size_t original_trellis_group_workspace(int);
extern "C" int native_trellis_dot_lut(const void*,const void*,const void*,const void*,const void*,const void*,const void*,const void*,void*,int,int,int,void*);
extern "C" int native_trellis_grouped_lut(const void*,const void*,const void*,const void*,const void*,const void*,const void*,const void*,void*,int,int,int,void*,void*);
extern "C" int original_trellis_dot_grouped(const void*,const void*,const void*,const void*,const void*,const void*,const void*,void*,int,int,int,void*,void*);

namespace n2 {
static void ck(cudaError_t v,const char* s){if(v!=cudaSuccess)throw std::runtime_error(std::string(s)+": "+cudaGetErrorString(v));}
static void cb(cublasStatus_t v,const char* s){if(v!=CUBLAS_STATUS_SUCCESS)throw std::runtime_error(std::string(s)+": cuBLAS "+std::to_string(int(v)));}
struct Buffer {
 void* p=nullptr;size_t bytes=0;
 Buffer()=default;Buffer(const Buffer&)=delete;Buffer& operator=(const Buffer&)=delete;
 Buffer(Buffer&& o)noexcept:p(o.p),bytes(o.bytes){o.p=nullptr;o.bytes=0;}
 Buffer& operator=(Buffer&& o)noexcept{if(this!=&o){if(p)cudaFree(p);p=o.p;bytes=o.bytes;o.p=nullptr;o.bytes=0;}return *this;}
 ~Buffer(){if(p)cudaFree(p);}
 void reserve(size_t n){if(n<=bytes)return;if(p){ck(cudaFree(p),"cudaFree");p=nullptr;bytes=0;}ck(cudaMalloc(&p,n),"cudaMalloc");bytes=n;}
 void upload(const void* src,size_t n){reserve(n);ck(cudaMemcpy(p,src,n,cudaMemcpyHostToDevice),"upload");}
 template<class T> void upload(const std::vector<T>& v){upload(v.data(),v.size()*sizeof(T));}
 template<class T> T* as(){return (T*)p;}
};
struct GpuBank {
 Buffer packed,offsets,rates,alpha;int R=0,C=0;
 explicit GpuBank(const Bank& b):R(b.R),C(b.C){packed.upload(b.packed,b.packed_bytes);offsets.upload(b.offsets);rates.upload(b.rates);alpha.upload(b.alpha);}
};
struct GpuRotation {
 Buffer sign,q;int H=0;
 explicit GpuRotation(const Rotation& r):H(r.H){std::vector<float> s(r.sign.begin(),r.sign.end());sign.upload(s);q.upload(r.q);}
};
struct GpuLayer {
 GpuBank gu,dn;GpuRotation gur,dnr;Buffer router,bias;
 explicit GpuLayer(const Layer& l):gu(l.gu),dn(l.dn),gur(l.gu_rot),dnr(l.dn_rot){router.upload(l.router);bias.upload(l.bias);}
};
static __device__ __forceinline__ float bf16(float x){
 unsigned v=__float_as_uint(x);return __uint_as_float((v+0x7fffu+((v>>16)&1u))&0xffff0000u);
}
static __device__ __forceinline__ float sigmoid(float x){return 1.0f/(1.0f+expf(-x));}
__global__ void round_input(const float* x,float* y,int n){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)y[i]=bf16(x[i]);}
__device__ __forceinline__ bool better(float u,int i,float v,int j){return u>v||(u==v&&i<j);}
__global__ void top_routes(const float* raw,const float* bias,int* ids,float* weights,int n,float scale){
 int t=(blockIdx.x*blockDim.x+threadIdx.x)/32,lane=threadIdx.x&31;if(t>=n)return;
 float score[4],rank[4];
 #pragma unroll
 for(int i=0;i<4;++i){int e=lane+32*i;score[i]=sigmoid(raw[t*128+e]);rank[i]=score[i]+bias[e];}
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
__global__ void gather_route(const float* tok,float* route,int tokens,int cols){
 int i=blockIdx.x*blockDim.x+threadIdx.x,n=tokens*8*cols;
 if(i<n){int r=i/cols,j=i%cols;route[i]=tok[(r/8)*cols+j];}
}
__global__ void situ(const float* gu,float* out,int routes,int I){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=routes*I)return;
 int r=i/I,j=i%I;float g=bf16(gu[r*2*I+j]),u=bf16(gu[r*2*I+I+j]);
 out[i]=bf16(4.0f*tanhf(g/4.0f)*sigmoid(g)*25.0f*tanhf(u/25.0f));
}
__global__ void sum_route(const float* y,const float* weight,float* out,int tokens,int C){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=tokens*C)return;
 int t=i/C,j=i%C;float s=0;for(int k=0;k<8;++k)s+=weight[t*8+k]*bf16(y[(t*8+k)*C+j]);out[i]=bf16(s);
}
struct GpuExperts::Impl {
 cudaStream_t stream=nullptr, owned_stream=nullptr, last_stream=nullptr;
 cudaEvent_t completion=nullptr;bool has_completion=false;
 cublasHandle_t handle=nullptr;float route_scale;
 std::vector<GpuLayer> layers;Buffer codebook,codes,dict;bool lossless_lut=false;
 std::mutex forward_mutex;
 Buffer x,xr,score,ids,weights,route,gu,act,ar,dn,group_work;
 explicit Impl(const ModelData& m):route_scale(m.route_scale){
  int current=0;ck(cudaGetDevice(&current),"current device");
  cudaDeviceProp prop{};ck(cudaGetDeviceProperties(&prop,current),"GPU properties");
  if(prop.major<8)throw std::runtime_error("native GPU backend currently targets Ampere SM86");
  ck(cudaStreamCreateWithFlags(&owned_stream,cudaStreamNonBlocking),"stream");stream=owned_stream;
  try{
   ck(cudaEventCreateWithFlags(&completion,cudaEventDisableTiming),"completion event");cb(cublasCreate(&handle),"create");cb(cublasSetStream(handle,stream),"set stream");cb(cublasSetMathMode(handle,CUBLAS_PEDANTIC_MATH),"set exact FP32 router math");
   codebook.upload(m.expert_codebook);
   // Exact bit-pattern dictionary, not a second quantization. Fall back to the
   // original F32 table if a future checkpoint exceeds the byte-index alphabet.
   std::map<uint32_t,uint32_t> index;std::vector<uint32_t> packed(m.expert_codebook.size()/4,0);std::vector<float> table(256,0.f);
   bool valid=m.expert_codebook.size()==65536*4;
   for(size_t i=0;valid&&i<m.expert_codebook.size();++i){
    uint32_t bits;std::memcpy(&bits,&m.expert_codebook[i],4);
    auto it=index.find(bits);
    if(it==index.end()){if(index.size()==256){valid=false;break;}uint32_t j=index.size();table[j]=m.expert_codebook[i];it=index.emplace(bits,j).first;}
    packed[i/4]|=it->second<<((i%4)*8);
   }
   for(size_t i=0;valid&&i<m.expert_codebook.size();++i){
    uint32_t a,b;std::memcpy(&a,&m.expert_codebook[i],4);std::memcpy(&b,&table[(packed[i/4]>>((i%4)*8))&255u],4);valid=a==b;
   }
   if(valid){codes.upload(packed);dict.upload(table);lossless_lut=true;}
   layers.reserve(m.layers.size());for(auto& l:m.layers)layers.emplace_back(l);
  }catch(...){if(handle)cublasDestroy(handle);if(completion)cudaEventDestroy(completion);if(owned_stream)cudaStreamDestroy(owned_stream);handle=nullptr;stream=nullptr;throw;}
 }
 ~Impl(){if(has_completion)cudaEventSynchronize(completion);if(handle)cublasDestroy(handle);if(completion)cudaEventDestroy(completion);if(owned_stream)cudaStreamDestroy(owned_stream);}
 void begin(cudaStream_t target){
  if(has_completion&&target!=last_stream)ck(cudaStreamWaitEvent(target,completion,0),"shared expert scratch dependency");
  if(target!=stream){stream=target;cb(cublasSetStream(handle,stream),"set backend stream");}
 }
 void finish(){
  ck(cudaEventRecord(completion,stream),"expert completion");last_stream=stream;has_completion=true;
 }
 void rotate(GpuRotation& r,Buffer& in,Buffer& out,int n){
  int rc=original_trellis_rotate(in.p,r.sign.p,r.q.p,out.p,r.H,n,(void*)stream);ck((cudaError_t)rc,"packed rotation");
 }
 void dot(GpuBank& b,Buffer& in,Buffer& out,int n){
  int rc;
  if(n>=128) {
   group_work.reserve(original_trellis_group_workspace(n));
   if(lossless_lut&&n>=512)rc=native_trellis_grouped_lut(b.packed.p,b.offsets.p,b.rates.p,b.alpha.p,codes.p,dict.p,in.p,ids.p,out.p,b.R,b.C,n,group_work.p,(void*)stream);
   else rc=original_trellis_dot_grouped(b.packed.p,b.offsets.p,b.rates.p,b.alpha.p,codebook.p,in.p,ids.p,out.p,b.R,b.C,n,group_work.p,(void*)stream);
  } else if(lossless_lut)rc=native_trellis_dot_lut(b.packed.p,b.offsets.p,b.rates.p,b.alpha.p,codes.p,dict.p,in.p,ids.p,out.p,b.R,b.C,n,(void*)stream);
  else rc=original_trellis_dot(b.packed.p,b.offsets.p,b.rates.p,b.alpha.p,codebook.p,in.p,ids.p,out.p,b.R,b.C,n,(void*)stream);
  ck((cudaError_t)rc,"packed dot");
 }
 void forward(int li,int n,const float* input,float* output){
  if(li<0||li>=int(layers.size())||n<=0||n>512||!input||!output)throw std::runtime_error("invalid MoE invocation");
  auto& l=layers[li];int C=l.gu.C,I=l.dn.C,R=n*8;const int block=256;
  x.reserve(size_t(n)*C*4);xr.reserve(size_t(n)*C*4);score.reserve(size_t(n)*128*4);
  ids.reserve(size_t(R)*4);weights.reserve(size_t(R)*4);route.reserve(size_t(R)*C*4);
  gu.reserve(size_t(R)*2*I*4);act.reserve(size_t(R)*I*4);ar.reserve(size_t(R)*I*4);dn.reserve(size_t(R)*C*4);
  round_input<<<(n*C+block-1)/block,block,0,stream>>>(input,x.as<float>(),n*C);ck(cudaGetLastError(),"BF16 input round");
  float one=1,zero=0;
  cb(cublasSgemm(handle,CUBLAS_OP_T,CUBLAS_OP_N,128,n,C,&one,l.router.as<float>(),C,x.as<float>(),C,&zero,score.as<float>(),128),"router GEMM");
  top_routes<<<(n+3)/4,128,0,stream>>>(score.as<float>(),l.bias.as<float>(),ids.as<int>(),weights.as<float>(),n,route_scale);ck(cudaGetLastError(),"top routes");
  rotate(l.gur,x,xr,n);
  gather_route<<<(R*C+block-1)/block,block,0,stream>>>(xr.as<float>(),route.as<float>(),n,C);ck(cudaGetLastError(),"route gather");
  dot(l.gu,route,gu,R);
  situ<<<(R*I+block-1)/block,block,0,stream>>>(gu.as<float>(),act.as<float>(),R,I);ck(cudaGetLastError(),"SITU");
  rotate(l.dnr,act,ar,R);
  dot(l.dn,ar,dn,R);
  sum_route<<<(n*C+block-1)/block,block,0,stream>>>(dn.as<float>(),weights.as<float>(),output,n,C);ck(cudaGetLastError(),"route sum");

 }
};
GpuExperts::GpuExperts(const ModelData& m):p(new Impl(m)){}
GpuExperts::~GpuExperts()=default;
int GpuExperts::forward(int layer,int tokens,const float* in,float* out){
 if(tokens<=0)throw std::runtime_error("invalid token count");
 // A model may own multiple contexts; the CUDA stream, cuBLAS handle, and
 // all temporary expert buffers belong to the shared model.
 std::lock_guard<std::mutex> guard(p->forward_mutex);
 // A token's experts are independent of all other tokens. Bound scratch memory
 // for large application microbatches without imposing an API batch-size limit.
 constexpr int C=2304;
 p->begin(p->owned_stream);
 for(int off=0;off<tokens;off+=512)p->forward(layer,std::min(512,tokens-off),in+size_t(off)*C,out+size_t(off)*C);
 p->finish();ck(cudaStreamSynchronize(p->owned_stream),"legacy compact expert finish");
 return 0;
}
int GpuExperts::forward_on_stream(int layer,int tokens,const float* in,float* out,void* stream){
 if(tokens<=0)throw std::runtime_error("invalid token count");
 std::lock_guard<std::mutex> guard(p->forward_mutex);
 constexpr int C=2304;
 p->begin((cudaStream_t)stream);
 for(int off=0;off<tokens;off+=512)p->forward(layer,std::min(512,tokens-off),in+size_t(off)*C,out+size_t(off)*C);
 p->finish();
 return 0;
}
}
