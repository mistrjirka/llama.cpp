// Independent native SM86 execution of original packed expert data.
// Uses our own fused rotation and trellis dot kernels. No Torch or Fermion
// runtime. All intermediates with BF16 semantics are rounded explicitly.
#include "native_gpu.h"
#include "n2-index.cuh"
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cublas_v2.h>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>
#include <string>
#include <mutex>
#include <unordered_map>
#include <map>

extern "C" int original_trellis_dot(const void*,const void*,const void*,const void*,const void*,const void*,const void*,void*,int,int,int,void*);
extern "C" int original_trellis_rotate(const void*,const void*,const void*,void*,int,int,void*);

extern "C" size_t original_trellis_group_workspace(int);
extern "C" int native_trellis_dot_lut(const void*,const void*,const void*,const void*,const void*,const void*,const void*,const void*,void*,int,int,int,void*);
extern "C" int native_trellis_grouped_lut(const void*,const void*,const void*,const void*,const void*,const void*,const void*,const void*,void*,int,int,int,void*,void*);
extern "C" int original_trellis_dot_grouped(const void*,const void*,const void*,const void*,const void*,const void*,const void*,void*,int,int,int,void*,void*);

extern "C" int n2_rotate_int8(const void*,const void*,const void*,void*,int,int,bool,void*);
extern "C" int n2_activate_rotate(const void*,const void*,const void*,void*,int,int,void*);
extern "C" int n2_compact_rotate(const void*,const void*,const void*,void*,int,int,void*);
extern "C" int n2_aligned_dot(const void*,const void*,const void*,const void*,const void*,const void*,const void*,const void*,void*,int,int,void*,void*,bool);

extern "C" int n2_int_expert(const void*,const void*,const void*,const void*,const void*,const void*,const void*,const void*,void*,int,int,n2_decode_mode,void*,void*);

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
 explicit GpuBank(const Bank& b,bool aligned):R(b.R),C(b.C){
  rates.upload(b.rates);alpha.upload(b.alpha);
  if(!aligned){packed.upload(b.packed,b.packed_bytes);offsets.upload(b.offsets);return;}
  std::vector<int64_t> starts(b.E);
  size_t total=0;
  for(int e=0;e<b.E;++e){
   starts[e]=total;
   total+=size_t(R)*b.tiles*((18*b.rates[e]+5)/4)*4;
  }
  // Store the two-byte wrap prefix and a zero guard word once at load.
  std::vector<uint32_t> data(total/4+1);
  for(int e=0;e<b.E;++e){
   const int bytes=18*b.rates[e],words=(bytes+5)/4;
   auto src=b.packed+b.offsets[e];
   auto dst=data.data()+starts[e]/4;
   for(int i=0;i<R*b.tiles;++i,src+=bytes,dst+=words){
    dst[0]=(unsigned(src[bytes-2])<<24)|(unsigned(src[bytes-1])<<16)|(unsigned(src[0])<<8)|src[1];
    for(int j=1;j<words;++j){
     int k=j*4-2;
     dst[j]=(unsigned(src[k])<<24)|(unsigned(src[k+1])<<16);
     if(k+3<bytes)dst[j]|=(unsigned(src[k+2])<<8)|src[k+3];
    }
   }
  }
  packed.upload(data);offsets.upload(starts);
 }
};
struct GpuRotation {
 Buffer sign,q;int H=0;
 explicit GpuRotation(const Rotation& r):H(r.H){std::vector<float> s(r.sign.begin(),r.sign.end());sign.upload(s);q.upload(r.q);}
};
struct GpuLayer {
 GpuBank gu,dn;GpuRotation gur,dnr;Buffer router,bias;
 GpuLayer(const Layer& l,bool aligned):gu(l.gu,aligned),dn(l.dn,aligned),gur(l.gu_rot),dnr(l.dn_rot){router.upload(l.router);bias.upload(l.bias);}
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
  // Unroll dynamic indexing to keep the four lane candidates in registers.
  float chosen=0.0f;
  #pragma unroll
  for(int j=0;j<4;++j){
   if(j==e/32)chosen=score[j];
   if(e==lane+32*j)rank[j]=-CUDART_INF_F;
  }
  float s=__shfl_sync(0xffffffffu,chosen,e%32);sum+=s;selected[k]=s;
  if(lane==0)ids[t*8+k]=e;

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
// Use larger groups only on explicit request. Both buffers are sized before
// graph capture. The aligned path supports up to 16384 routes.
static int expert_chunk_size() {
    static const int limit = [] {
        const char * value = std::getenv("LLAMA_NEUTRINO_EXPERT_BATCH");
        if (value && std::strcmp(value,"2048")==0) return 2048;
        if (value && std::strcmp(value, "1024")==0) return 1024;
        if (value && std::strcmp(value, "512")!=0) throw std::runtime_error("invalid LLAMA_NEUTRINO_EXPERT_BATCH");
        return 512;
    }();
    return limit;
}
struct Scratch {
 cudaStream_t stream=nullptr;cublasHandle_t handle=nullptr;
 // All stages execute in order on one stream. Reuse the two buffers
 // after each consumer instead of keeping all intermediates live.
 // A: rounded input -> gate/up output -> down output
 // B: rotated input -> rotated activation
 Buffer a,b,score,ids,weights,route,act,group_work,cublas_work;
 bool compact;
 Scratch(cudaStream_t s,bool fixed,bool packed_inputs):stream(s),compact(packed_inputs){
  cb(cublasCreate(&handle),"create");
  try{
   cb(cublasSetStream(handle,stream),"set stream");
   cb(cublasSetMathMode(handle,CUBLAS_PEDANTIC_MATH),"set exact FP32 router math");
   if(fixed){
    reserve(expert_chunk_size(),2304,1152);
    cublas_work.reserve(4*1024*1024);
    cb(cublasSetWorkspace(handle,cublas_work.p,cublas_work.bytes),"fixed graph workspace");
   }
  }catch(...){cublasDestroy(handle);handle=nullptr;throw;}
 }
 ~Scratch(){if(handle)cublasDestroy(handle);}
 void set_stream(cudaStream_t s){if(s!=stream){stream=s;cb(cublasSetStream(handle,s),"set backend stream");}}
 void reserve(int n,int C,int I){
  int R=n*8;
  a.reserve(size_t(R)*std::max(C,2*I)*sizeof(float));
  const size_t rotated_bytes = size_t(compact ? std::max(2*R,4*15*8) : 4*R)*I;
  b.reserve(std::max(size_t(n)*C*sizeof(float),rotated_bytes));
  score.reserve(size_t(n)*128*4);
  ids.reserve(size_t(R)*4);weights.reserve(size_t(R)*4);
  if(!compact){
   route.reserve(size_t(R)*C*4);
   act.reserve(size_t(R)*I*4);
  }
  group_work.reserve(std::max(n2_decode_workspace, original_trellis_group_workspace(R)));
 }
};
// Four rotations of 1024 tuples fit in 16 KiB. Check all 262144
// coefficients, including the sign of zero, before using this layout.
static bool make_decode_tables(const std::vector<float> & model, bool fast,
                               std::vector<uint32_t> & bytes, std::vector<float> & lookup) {
    if (model.size() != 65536*4) {
        return false;
    }
    bytes.assign(4096, 0);
    lookup.resize(256);
    for (int i = 0; i < 128; ++i) {
        lookup[i] = float(i) / 36.f;
        lookup[i + 128] = -lookup[i];
    }
    for (uint32_t i = 0; i < 65536; ++i) {
        const uint32_t group = n2_index(i);
        if (group >= 1024) {
            continue;
        }
        for (int j = 0; j < 4; ++j) {
            const float coefficient = model[4*i+j];
            const float mag = std::round(std::fabs(coefficient) * 36.f);
            if (!(mag <= 127)) {
                return false;
            }
            const uint32_t code = uint32_t(mag) | (std::signbit(coefficient) ? 128u : 0u);
            for (int r = 0; r < 4; ++r) {
                bytes[group+1024*r] |= code << (8*((j+4-r)%4));
            }
        }
    }
    for (uint32_t i = 0; i < 65536; ++i) {
        const uint32_t state = n2_index(i);
        const uint32_t raw = bytes[(state & 1023) + ((state >> 14) << 10)];
        for (int j = 0; j < 4; ++j) {
            const uint32_t k = ((raw >> (8*j)) & 255) ^ (((state >> (10+j)) & 1u) << 7);
            if (std::memcmp(&lookup[k], &model[4*i+j], sizeof(float)) != 0) {
                return false;
            }
        }
    }
    if (fast) {
        // Keep rotation zero in sign-magnitude form for exact prompt
        // products. The integer representation loses the sign of zero.
        const std::vector<uint32_t> exact(bytes.begin(), bytes.begin() + 1024);
        for (uint32_t & word : bytes) {
            uint32_t biased = 0;
            for (int j = 0; j < 4; ++j) {
                const int v = (word >> (8*j)) & 255;
                biased |= uint32_t(128 + ((v & 128) ? -(v & 127) : v)) << (8*j);
            }
            word = biased;
        }
        bytes.insert(bytes.end(), exact.begin(), exact.end());
    }
    return true;
}

struct GpuExperts::Impl {
 bool serial_router = false;
 n2_decode_mode decode_mode = n2_decode_mode::legacy;
 Buffer decode_codes, decode_dict;
 cudaStream_t owned_stream=nullptr,last_stream=nullptr;
 cudaEvent_t completion=nullptr;bool has_completion=false;
 float route_scale;
 std::vector<GpuLayer> layers;Buffer codebook,codes,dict;bool lossless_lut=false,aligned=false;
 std::mutex forward_mutex;
 std::unique_ptr<Scratch> shared;
 std::unordered_map<cudaStream_t,std::unique_ptr<Scratch>> graphs;
 explicit Impl(const ModelData& m):route_scale(m.route_scale){
  int current=0;ck(cudaGetDevice(&current),"current device");
  cudaDeviceProp prop{};ck(cudaGetDeviceProperties(&prop,current),"GPU properties");
  if(prop.major<8)throw std::runtime_error("native GPU backend currently targets Ampere SM86");
  ck(cudaStreamCreateWithFlags(&owned_stream,cudaStreamNonBlocking),"stream");
  try{
   ck(cudaEventCreateWithFlags(&completion,cudaEventDisableTiming),"completion event");

   codebook.upload(m.expert_codebook);
   // The aligned path requires an exact byte-index dictionary.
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
   const char* setting=std::getenv("LLAMA_NEUTRINO_ALIGNED");
   if (setting && std::strcmp(setting, "0") && std::strcmp(setting, "1")) {
       throw std::runtime_error("LLAMA_NEUTRINO_ALIGNED must be 0 or 1");
   }
   aligned=lossless_lut && (setting ? std::strcmp(setting,"1")==0 : prop.major==8 && prop.minor==6);
   for(const auto& l:m.layers){
    if(l.gu.R!=2304 || l.dn.R!=2304 || l.gu.C!=2304 || l.dn.C!=1152 || l.gu.E!=128 || l.dn.E!=128)aligned=false;
   }
   const char * mode = std::getenv("LLAMA_NEUTRINO_DECODE");
   if (mode && std::strcmp(mode,"legacy") && std::strcmp(mode,"exact") && std::strcmp(mode,"int8")) {
       throw std::runtime_error("unknown LLAMA_NEUTRINO_DECODE mode");
   }
   const bool sm86 = prop.major == 8 && prop.minor == 6;
   if (!aligned && ((setting && std::strcmp(setting, "1") == 0) || (!setting && sm86) ||
                    (mode && std::strcmp(mode,"legacy")))) {
       throw std::runtime_error("requested Neutrino aligned expert layout is unavailable");
   }
   if (!sm86 && mode && std::strcmp(mode,"legacy")) {
       throw std::runtime_error("requested Neutrino decode mode requires SM86");
   }
   if (aligned && prop.major == 8 && prop.minor == 6 && !(mode && std::strcmp(mode, "legacy") == 0)) {
       const bool fast = mode && std::strcmp(mode, "int8") == 0;
       std::vector<uint32_t> bytes;
       std::vector<float> lookup;
       if (make_decode_tables(m.expert_codebook, fast, bytes, lookup)) {
           decode_codes.upload(bytes);
           decode_dict.upload(lookup);
           decode_mode = fast ? n2_decode_mode::int8 : n2_decode_mode::exact;
       } else {
           throw std::runtime_error("Neutrino coefficient table did not match the model");
       }
   }
   shared=std::make_unique<Scratch>(owned_stream,false,aligned);
   layers.reserve(m.layers.size());for(auto& l:m.layers)layers.emplace_back(l,aligned);
  }catch(...){shared.reset();if(completion)cudaEventDestroy(completion);if(owned_stream)cudaStreamDestroy(owned_stream);throw;}
 }
 ~Impl(){
  if(has_completion)cudaEventSynchronize(completion);
  if(!graphs.empty()){cudaDeviceSynchronize();graphs.clear();}
  shared.reset();
  if(completion)cudaEventDestroy(completion);
  if(owned_stream)cudaStreamDestroy(owned_stream);
 }
 void begin(cudaStream_t target){
  if(has_completion&&target!=last_stream)ck(cudaStreamWaitEvent(target,completion,0),"shared expert scratch dependency");
  shared->set_stream(target);
 }
 void finish(){
  ck(cudaEventRecord(completion,shared->stream),"expert completion");last_stream=shared->stream;has_completion=true;
 }
 void rotate(Scratch& s,GpuRotation& r,Buffer& in,Buffer& out,int n,bool compact){
  int rc=(compact?n2_compact_rotate:original_trellis_rotate)(in.p,r.sign.p,r.q.p,out.p,r.H,n,(void*)s.stream);ck((cudaError_t)rc,"packed rotation");
 }
 bool integer_batch(int routes) const {
  return decode_mode == n2_decode_mode::int8 && (routes == 8 || (serial_router && routes <= 72));
 }
 void dot(Scratch& s,GpuBank& b,Buffer& in,Buffer& out,int n){
  int rc;
  if ((decode_mode == n2_decode_mode::exact && n <= 72) ||
      integer_batch(n)) {
      rc = n2_int_expert(b.packed.p, b.offsets.p, b.rates.p, b.alpha.p, decode_codes.p, decode_dict.p, in.p,
                         s.ids.p, out.p, b.C, n, decode_mode, s.group_work.p, (void *)s.stream);
  } else if (aligned) {
      // Only the validated SM86 codebook supports the 1024-tuple layout.
      const bool compact = decode_mode != n2_decode_mode::legacy;
      const auto * raw = compact ? decode_codes.as<uint32_t>() + (decode_mode == n2_decode_mode::int8 ? 4096 : 0)
                                 : codes.as<uint32_t>();
      const void * values = compact ? decode_dict.p : dict.p;
      if (compact && n < 128) {
          // Reuse coefficients across up to three routes without changing
          // the per-lane FMA order for batches below the tensor-core cutoff.
          rc = n2_int_expert(b.packed.p, b.offsets.p, b.rates.p, b.alpha.p, raw, values, in.p,
                             s.ids.p, out.p, b.C, n, n2_decode_mode::exact, s.group_work.p, (void *)s.stream);
      } else {
          rc = n2_aligned_dot(b.packed.p, b.offsets.p, b.rates.p, b.alpha.p, raw, values, in.p,
                              s.ids.p, out.p, b.C, n, s.group_work.p, (void *)s.stream, compact);
      }
  }
  else if(n>=128){
   if(lossless_lut&&n>=512)rc=native_trellis_grouped_lut(b.packed.p,b.offsets.p,b.rates.p,b.alpha.p,codes.p,dict.p,in.p,s.ids.p,out.p,b.R,b.C,n,s.group_work.p,(void*)s.stream);
   else rc=original_trellis_dot_grouped(b.packed.p,b.offsets.p,b.rates.p,b.alpha.p,codebook.p,in.p,s.ids.p,out.p,b.R,b.C,n,s.group_work.p,(void*)s.stream);
  } else if(lossless_lut)rc=native_trellis_dot_lut(b.packed.p,b.offsets.p,b.rates.p,b.alpha.p,codes.p,dict.p,in.p,s.ids.p,out.p,b.R,b.C,n,(void*)s.stream);
  else rc=original_trellis_dot(b.packed.p,b.offsets.p,b.rates.p,b.alpha.p,codebook.p,in.p,s.ids.p,out.p,b.R,b.C,n,(void*)s.stream);
  ck((cudaError_t)rc,"packed dot");
 }
 // A final group below 16 tokens uses ordered per-lane FMAs, while
 // larger groups use tensor cores. Never fold that tail into a large group.
 int chunk_size(int tokens) const {
  if(!aligned) return tokens%1024==0 ? std::min(expert_chunk_size(),1024) : 512;
  if(tokens%512>0 && tokens%512<16)return 512;
  return expert_chunk_size();
 }
 void forward(Scratch& s,int li,int n,const float* input,float* output){
  if(li<0||li>=int(layers.size())||n<=0||n>expert_chunk_size()||!input||!output)throw std::runtime_error("invalid MoE invocation");
  auto& l=layers[li];int C=l.gu.C,I=l.dn.C,R=n*8;const int block=256;
  s.reserve(n,C,I);
  auto stream=s.stream;
  round_input<<<(n*C+block-1)/block,block,0,stream>>>(input,s.a.as<float>(),n*C);ck(cudaGetLastError(),"BF16 input round");
  float one=1,zero=0;
  // Keep the 512-token router tiling. Different GEMM sizes can change a
  // near-tie and send a token to a different expert.
  // For a draft plus up to eight guesses, match the exact GEMV order
  // used by serial decoding. A different score can cross a BF16 tie.
  const int tile = serial_router && n <= 9 ? 1 : 512;
  for(int off=0;off<n;off+=tile){
   cb(cublasSgemm(s.handle,CUBLAS_OP_T,CUBLAS_OP_N,128,std::min(tile,n-off),C,&one,
      l.router.as<float>(),C,s.a.as<float>()+off*C,C,&zero,s.score.as<float>()+off*128,128),"router GEMM");
  }
  top_routes<<<(n+3)/4,128,0,stream>>>(s.score.as<float>(),l.bias.as<float>(),s.ids.as<int>(),s.weights.as<float>(),n,route_scale);ck(cudaGetLastError(),"top routes");
  if (integer_batch(R)) {
   if (size_t(R)*sizeof(n2_quant_input) > s.b.bytes) { throw std::runtime_error("Neutrino integer input too large"); }
   ck((cudaError_t)n2_rotate_int8(s.a.p,l.gur.sign.p,l.gur.q.p,s.b.p,l.gur.H,n,false,(void*)stream),"integer gate rotation");
  } else {
   rotate(s,l.gur,s.a,s.b,n,aligned && R>=128);
  }
  if(!aligned){gather_route<<<(R*C+block-1)/block,block,0,stream>>>(s.b.as<float>(),s.route.as<float>(),n,C);ck(cudaGetLastError(),"route gather");}
  dot(s,l.gu,aligned?s.b:s.route,s.a,R);
  if (integer_batch(R)) {
   ck((cudaError_t)n2_rotate_int8(s.a.p,l.dnr.sign.p,l.dnr.q.p,s.b.p,l.dnr.H,R,true,(void*)stream),"integer activation rotation");
  } else if(aligned){
   ck((cudaError_t)n2_activate_rotate(s.a.p,l.dnr.sign.p,l.dnr.q.p,s.b.p,l.dnr.H,R,(void*)stream),"fused SITU rotation");
  } else {
   situ<<<(R*I+block-1)/block,block,0,stream>>>(s.a.as<float>(),s.act.as<float>(),R,I);ck(cudaGetLastError(),"SITU");
   rotate(s,l.dnr,s.act,s.b,R,false);
  }
  dot(s,l.dn,s.b,s.a,R);
  sum_route<<<(n*C+block-1)/block,block,0,stream>>>(s.a.as<float>(),s.weights.as<float>(),output,n,C);ck(cudaGetLastError(),"route sum");
 }
 Scratch& graph_scratch(cudaStream_t stream){
  auto it=graphs.find(stream);
  if(it==graphs.end()){
   cudaStreamCaptureStatus status;
   ck(cudaStreamIsCapturing(stream,&status),"graph scratch capture state");
   if(status!=cudaStreamCaptureStatusNone)throw std::runtime_error("graph scratch was not initialized in warmup");
   it=graphs.emplace(stream,std::make_unique<Scratch>(stream,true,aligned)).first;
  }
  return *it->second;
 }
};
GpuExperts::GpuExperts(const ModelData& m):p(new Impl(m)){}
GpuExperts::~GpuExperts()=default;
bool GpuExperts::enable_serial_router(){
 if (p->decode_mode == n2_decode_mode::legacy) { return false; }
 p->serial_router=true;
 return true;
}
int GpuExperts::forward(int layer,int tokens,const float* in,float* out){
 if(tokens<=0)throw std::runtime_error("invalid token count");
 // A model may own multiple contexts; the CUDA stream, cuBLAS handle, and
 // all temporary expert buffers belong to the shared model.
 std::lock_guard<std::mutex> guard(p->forward_mutex);
 // A token's experts are independent of all other tokens. Bound scratch memory
 // for large application microbatches without imposing an API batch-size limit.
 constexpr int C=2304;
 p->begin(p->owned_stream);
 const int chunk=p->chunk_size(tokens);
 for(int off=0;off<tokens;off+=chunk)p->forward(*p->shared,layer,std::min(chunk,tokens-off),in+size_t(off)*C,out+size_t(off)*C);
 p->finish();ck(cudaStreamSynchronize(p->owned_stream),"legacy compact expert finish");
 return 0;
}
int GpuExperts::forward_on_stream(int layer,int tokens,const float* in,float* out,void* stream){
 if(tokens<=0)throw std::runtime_error("invalid token count");
 std::lock_guard<std::mutex> guard(p->forward_mutex);
 constexpr int C=2304;
 p->begin((cudaStream_t)stream);
 const int chunk=p->chunk_size(tokens);
 for(int off=0;off<tokens;off+=chunk)p->forward(*p->shared,layer,std::min(chunk,tokens-off),in+size_t(off)*C,out+size_t(off)*C);
 p->finish();
 return 0;
}
int GpuExperts::forward_graph(int layer,int tokens,const float* in,float* out,void* stream){
 if(tokens<=0)throw std::runtime_error("invalid token count");
 std::lock_guard<std::mutex> guard(p->forward_mutex);
 auto& scratch=p->graph_scratch((cudaStream_t)stream);
 constexpr int C=2304;
 const int chunk=p->chunk_size(tokens);
 for(int off=0;off<tokens;off+=chunk)p->forward(scratch,layer,std::min(chunk,tokens-off),in+size_t(off)*C,out+size_t(off)*C);
 return 0;
}
void GpuExperts::release_graph(void* stream){
 std::lock_guard<std::mutex> guard(p->forward_mutex);
 p->graphs.erase((cudaStream_t)stream);
}

}
