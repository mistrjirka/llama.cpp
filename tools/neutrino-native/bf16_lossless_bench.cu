// Lossless BF16 head layout experiment: preserve low byte and encode the
// upper exponent bits using a small block-local dictionary. Rare blocks use
// a raw BF16 side pool. The decoded 16-bit value is checked for every weight.
#include "native_data.h"
#include <cuda_runtime.h>
#include <vector>
#include <random>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <stdexcept>
struct Block128 {uint8_t dict[8],high[64],low[128];};
static_assert(sizeof(Block128)==200);
static void ck(cudaError_t v){if(v!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(v));}
struct Buf{
 void* p;explicit Buf(size_t n){ck(cudaMalloc(&p,std::max<size_t>(n,1)));}
 Buf(const void* a,size_t n):Buf(n){if(n)ck(cudaMemcpy(p,a,n,cudaMemcpyHostToDevice));}
 ~Buf(){cudaFree(p);}
};
static void pack(const uint16_t* w,size_t n,std::vector<Block128>& blocks,std::vector<uint16_t>& raw){
 if(n%128)throw std::runtime_error("nonaligned input");
 blocks.resize(n/128);
 for(size_t b=0;b<blocks.size();++b){
  auto& v=blocks[b];uint8_t values[128];int nvalues=0;uint8_t map[128];std::fill(map,map+128,255);
  for(int j=0;j<128;++j){int e=(w[b*128+j]>>8)&127;if(map[e]==255){map[e]=nvalues;values[nvalues++]=e;}}
  if(nvalues>8){
   if(raw.size()/128>UINT32_MAX)throw std::runtime_error("raw index overflow");
   uint32_t offset=raw.size()/128;v.dict[0]=255;std::memcpy(v.dict+1,&offset,4);raw.insert(raw.end(),w+b*128,w+(b+1)*128);
   continue;
  }
  std::memcpy(v.dict,values,nvalues);
  for(int j=0;j<128;++j){
   auto bits=w[b*128+j];uint8_t code=(bits>>15)*8+map[(bits>>8)&127];v.low[j]=uint8_t(bits);
   if(j%2)v.high[j/2]|=code<<4;else v.high[j/2]=code;
   uint16_t decoded=uint16_t(code>>3)<<15 | uint16_t(v.dict[code&7])<<8 | v.low[j];
   if(decoded!=bits)throw std::runtime_error("lossless pack mismatch");
  }
 }
}
__device__ __forceinline__ uint16_t unpack(const Block128* blocks,const uint16_t* raw,int64_t p){
 const auto& b=blocks[p/128];int j=p%128;
 if(b.dict[0]==255){uint32_t offset=uint32_t(b.dict[1])|uint32_t(b.dict[2])<<8|uint32_t(b.dict[3])<<16|uint32_t(b.dict[4])<<24;return raw[int64_t(offset)*128+j];}
 unsigned c=(b.high[j/2]>>((j&1)*4))&15u;
 return uint16_t(c>>3)<<15|uint16_t(b.dict[c&7])<<8|b.low[j];
}

__device__ __forceinline__ uint2 unpack4(const Block128* blocks,const uint16_t* raw,int64_t p){
 const auto& b=blocks[p/128];int j=p%128;
 uint2 dict=*reinterpret_cast<const uint2*>(b.dict);
 if((dict.x&255u)==255u){
  uint32_t offset=(dict.x>>8)|(dict.y<<24);
  return *reinterpret_cast<const uint2*>(raw+int64_t(offset)*128+j);
 }
 uint32_t c=*reinterpret_cast<const uint16_t*>(b.high+j/2);
 uint32_t hi=__byte_perm(dict.x,dict.y,c&0x7777u);
 hi|=((c&0x0008u)<<4)|((c&0x0080u)<<8)|((c&0x0800u)<<12)|((c&0x8000u)<<16);
 uint32_t lo=*reinterpret_cast<const uint32_t*>(b.low+j);
 return make_uint2(__byte_perm(lo,hi,0x5140),__byte_perm(lo,hi,0x7362));
}

template<int THREADS,bool PACKED,bool VECTOR>
__global__ void dot(const void* weight,const uint16_t* raw,const float* x,float* y,int R,int C){
 int row=blockIdx.x;
 if(row>=R)return;
 float acc=0;
 constexpr int V=VECTOR?4:1;
 for(int j=threadIdx.x*V;j<C;j+=THREADS*V){
  if constexpr(VECTOR&&PACKED){
   uint2 w=unpack4((const Block128*)weight,raw,int64_t(row)*C+j);
   acc=fmaf(__uint_as_float(w.x<<16),x[j],acc);
   acc=fmaf(__uint_as_float(w.x&0xffff0000u),x[j+1],acc);
   acc=fmaf(__uint_as_float(w.y<<16),x[j+2],acc);
   acc=fmaf(__uint_as_float(w.y&0xffff0000u),x[j+3],acc);
  }else{
  #pragma unroll
  for(int k=0;k<V;++k){
   int64_t p=int64_t(row)*C+j+k;
   uint16_t b=PACKED?unpack((const Block128*)weight,raw,p):((const uint16_t*)weight)[p];
   acc=fmaf(__uint_as_float(uint32_t(b)<<16),x[j+k],acc);
  }
  }
 }
 for(int off=16;off;off>>=1)acc+=__shfl_down_sync(0xffffffffu,acc,off);
 __shared__ float sums[THREADS/32];
 int lane=threadIdx.x&31,warp=threadIdx.x/32;
 if(lane==0)sums[warp]=acc;
 __syncthreads();
 if(warp==0){acc=lane<THREADS/32?sums[lane]:0.f;for(int off=16;off;off>>=1)acc+=__shfl_down_sync(0xffffffffu,acc,off);if(lane==0)y[row]=acc;}
}
static void bank(const n2::Tensor& t,const char* name){
 if(t.type!=n2::Tensor::BF16||t.shape.size()!=2||t.shape[1]%128)throw std::runtime_error("unsupported tensor");
 int R=t.shape[0],C=t.shape[1];const auto* w=(const uint16_t*)t.bytes.data();
 std::vector<Block128> blocks;std::vector<uint16_t> raw;pack(w,t.count(),blocks,raw);
 // Decode every fallback too. Sign/NaN/zero bits are never modified.
 for(size_t b=0;b<blocks.size();++b)if(blocks[b].dict[0]==255){uint32_t i;std::memcpy(&i,blocks[b].dict+1,4);if(std::memcmp(raw.data()+size_t(i)*128,w+b*128,256))throw std::runtime_error("fallback mismatch");}
 printf("%s %d x %d original=%zu packed=%zu fallback=%zu exact\n",name,R,C,t.bytes.size(),blocks.size()*sizeof(Block128)+raw.size()*2,raw.size()/128);fflush(stdout);
 std::mt19937 rng(1731);std::normal_distribution<float> normal(0,0.3f);std::vector<float>x(C);for(auto&f:x)f=normal(rng);
 Buf wb(w,t.bytes.size()),pb(blocks.data(),blocks.size()*sizeof(Block128)),rb(raw.data(),raw.size()*2),xb(x.data(),x.size()*4),y0(size_t(R)*4),y1(size_t(R)*4);
 cudaEvent_t a,z;ck(cudaEventCreate(&a));ck(cudaEventCreate(&z));
 auto bench=[&](auto f){f();ck(cudaDeviceSynchronize());ck(cudaEventRecord(a));for(int i=0;i<20;++i)f();ck(cudaEventRecord(z));ck(cudaEventSynchronize(z));float t;ck(cudaEventElapsedTime(&t,a,z));return t/20;};
#define CASE(T,V) {auto dense=[&](){dot<T,false,V><<<R,T>>>(wb.p,nullptr,(float*)xb.p,(float*)y0.p,R,C);}; \
 auto packed=[&](){dot<T,true,V><<<R,T>>>(pb.p,(const uint16_t*)rb.p,(float*)xb.p,(float*)y1.p,R,C);}; \
 float d=bench(dense),p=bench(packed);std::vector<float>u(R),v(R);ck(cudaMemcpy(u.data(),y0.p,R*4,cudaMemcpyDeviceToHost));ck(cudaMemcpy(v.data(),y1.p,R*4,cudaMemcpyDeviceToHost)); \
 if(std::memcmp(u.data(),v.data(),R*4)!=0)throw std::runtime_error("packed dot differs");printf("%s,%d,%d,%.5f,%.5f,%.3f,bit-exact\n",name,T,V?4:1,d,p,d/p);fflush(stdout);}
 CASE(64,false);CASE(128,false);CASE(256,false);CASE(64,true);CASE(128,true);CASE(256,true);
#undef CASE
 ck(cudaEventDestroy(a));ck(cudaEventDestroy(z));
}
int main(int argc,char** argv){
 if(argc!=2)return 2;
 try{
  n2::ModelData m(std::string(argv[1])+"/neutrino-2-server.weights",std::string(argv[1])+"/native-numeric-data.pack");
  bank(m.tensors.at("output.weight"),"head");
  bank(m.tensors.at("blk.0.attn_q.weight"),"q");
 }catch(const std::exception& e){fprintf(stderr,"ERROR %s\n",e.what());return 1;}
}
