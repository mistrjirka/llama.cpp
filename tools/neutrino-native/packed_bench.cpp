// Independent arithmetic and measured timing comparison of original packed
// matrix-vector and grouped BF16 tensor-core matrix-matrix paths.
#include "native_data.h"
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
extern "C" int original_trellis_dot(const void*,const void*,const void*,const void*,const void*,const void*,const void*,void*,int,int,int,void*);
extern "C" size_t original_trellis_group_workspace(int);
extern "C" int original_trellis_dot_grouped(const void*,const void*,const void*,const void*,const void*,const void*,const void*,void*,int,int,int,void*,void*);
extern "C" int original_trellis_dot_grouped_variant(const void*,const void*,const void*,const void*,const void*,const void*,const void*,void*,int,int,int,void*,void*,int);
extern "C" int original_trellis_dot_direct_variant(const void*,const void*,const void*,const void*,const void*,const void*,const void*,void*,int,int,int,void*,int);
extern "C" size_t original_trellis_gemm_workspace(int,int,int,int,int);
extern "C" int original_trellis_dot_gemm(const void*,const void*,const void*,const void*,const void*,const void*,const void*,void*,int,int,int,int,int,void*,void*,void*);
extern "C" int original_trellis_dot_lut(const void*,const void*,const void*,const void*,const void*,const void*,const void*,const void*,void*,int,int,int,void*,int);
extern "C" int original_trellis_dot_grouped_lut(const void*,const void*,const void*,const void*,const void*,const void*,const void*,const void*,void*,int,int,int,void*,void*,int);
extern "C" int original_trellis_dot_alpha_lut(const void*,const void*,const void*,const void*,const void*,const void*,const void*,const void*,void*,int,int,int,void*,int,int);
extern "C" int original_trellis_direct_wmma(const void*,const void*,const void*,const void*,const void*,const void*,const void*,int,const void*,const void*,void*,int,int,int,void*,int);
static void ck(cudaError_t v){if(v!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(v));}
struct Buf{
 void* p=nullptr;explicit Buf(size_t n){ck(cudaMalloc(&p,n));}
 Buf(const void* a,size_t n):Buf(n){ck(cudaMemcpy(p,a,n,cudaMemcpyHostToDevice));}
 ~Buf(){if(p)cudaFree(p);}
 Buf(const Buf&)=delete;Buf&operator=(const Buf&)=delete;
};
static void bank(const n2::Bank& b,const std::vector<float>& codebook,const char* label,bool direct_only,bool gemm_only,bool lut_only,bool group_lut,bool alpha_lut,bool direct_wmma){
 Buf pb(b.packed,b.packed_bytes),off(b.offsets.data(),b.offsets.size()*8), rate(b.rates.data(),b.rates.size()),alpha(b.alpha.data(),b.alpha.size()*2),cb(codebook.data(),codebook.size()*4);
 std::map<uint32_t,uint32_t> dictionary;std::vector<uint32_t> codes(codebook.size()/4);std::vector<float> lookup(256,0.0f);
 if(lut_only||group_lut||alpha_lut||direct_wmma){
  for(size_t i=0;i<codebook.size();++i){uint32_t bits;std::memcpy(&bits,&codebook[i],4);auto it=dictionary.find(bits);if(it==dictionary.end()){if(dictionary.size()==256)throw std::runtime_error("codebook exceeds 256 distinct bit patterns");uint32_t id=dictionary.size();dictionary.emplace(bits,id);lookup[id]=codebook[i];it=dictionary.find(bits);}codes[i/4]|=it->second<<((i%4)*8);}
  for(size_t i=0;i<codebook.size();++i){uint32_t bits,decoded;std::memcpy(&bits,&codebook[i],4);float v=lookup[(codes[i/4]>>((i%4)*8))&255u];std::memcpy(&decoded,&v,4);if(bits!=decoded)throw std::runtime_error("dictionary not lossless");}
  fprintf(stderr,"exact codebook dictionary: %zu distinct F32 values\n",dictionary.size());
 }
 Buf codesb(codes.data(),codes.size()*4),lookupb(lookup.data(),lookup.size()*4);
 int amin=0,amax=0;std::vector<uint16_t> at16(1);std::vector<float> at32(1);
 if(alpha_lut||direct_wmma){
  amin=*std::min_element(b.alpha.begin(),b.alpha.end());amax=*std::max_element(b.alpha.begin(),b.alpha.end());
  at16.resize(size_t(amax-amin+1)*256);at32.resize(at16.size());
  for(int a=amin;a<=amax;++a)for(int j=0;j<256;++j){size_t i=size_t(a-amin)*256+j;at16[i]=n2::f32_to_bf16(n2::fp16_to_f32(uint16_t(a))*lookup[j]);at32[i]=n2::bf16_to_f32(at16[i]);}
  fprintf(stderr,"exact alpha table: %d..%d, %zu bytes BF16\n",amin,amax,at16.size()*2);
 }
 Buf at16b(at16.data(),at16.size()*2),at32b(at32.data(),at32.size()*4);
 cudaStream_t s;ck(cudaStreamCreate(&s));cublasHandle_t h=nullptr;if(gemm_only){if(cublasCreate(&h)!=CUBLAS_STATUS_SUCCESS||cublasSetStream(h,s)!=CUBLAS_STATUS_SUCCESS)throw std::runtime_error("cublas init");}cudaEvent_t a,z;ck(cudaEventCreate(&a));ck(cudaEventCreate(&z));
 std::mt19937 rng(1731);std::normal_distribution<float> normal(0,0.3f);
 for(int n:{8,32,64,128,256,512,1024,2048,4096}){
  if((direct_only||lut_only||alpha_lut) && n>128)break;
  if(direct_wmma&&n>32)break;
  if((gemm_only||group_lut) && n<512)continue;
  std::vector<float> x(size_t(n)*b.C);for(auto&v:x)v=n2::bf16_to_f32(n2::f32_to_bf16(normal(rng)));
  std::vector<int> ids(n);for(auto& i:ids)i=int(rng()%b.E);
  Buf xb(x.data(),x.size()*4),ib(ids.data(),ids.size()*4),yd(size_t(n)*b.R*4),yg(size_t(n)*b.R*4),work(original_trellis_group_workspace(n));
  auto direct=[&](){ck((cudaError_t)original_trellis_dot(pb.p,off.p,rate.p,alpha.p,cb.p,xb.p,ib.p,yd.p,b.R,b.C,n,s));};
  auto grouped=[&](int v){ck((cudaError_t)original_trellis_dot_grouped_variant(pb.p,off.p,rate.p,alpha.p,cb.p,xb.p,ib.p,yg.p,b.R,b.C,n,work.p,s,v));};
  direct();grouped(0);ck(cudaStreamSynchronize(s));
  auto time=[&](auto f){constexpr int loops=6;ck(cudaEventRecord(a,s));for(int i=0;i<loops;++i)f();ck(cudaEventRecord(z,s));ck(cudaEventSynchronize(z));float ms;ck(cudaEventElapsedTime(&ms,a,z));return ms/loops;};
  float td=(gemm_only||group_lut)?time([&](){grouped(n>=4096?7:n>=2048?5:n>=1024?3:5);}):time(direct);
  if(gemm_only||group_lut){grouped(n>=4096?7:n>=2048?5:n>=1024?3:5);ck(cudaStreamSynchronize(s));ck(cudaMemcpy(yd.p,yg.p,size_t(n)*b.R*4,cudaMemcpyDeviceToDevice));}
  for(int variant=0;variant<(direct_wmma?12:alpha_lut?6:group_lut?30:lut_only?13:direct_only?5:gemm_only?6:9);++variant){
  int N=variant<3?32:64,chunk=8<<(variant%3);Buf gw(gemm_only?original_trellis_gemm_workspace(n,b.R,b.C,N,chunk):1);
  auto candidate=[&](){if(gemm_only){int rc=original_trellis_dot_gemm(pb.p,off.p,rate.p,alpha.p,cb.p,xb.p,ib.p,yg.p,b.R,b.C,n,N,chunk,gw.p,s,h);if(rc!=0)throw std::runtime_error("packed gemm error "+std::to_string(rc));}else if(direct_wmma)ck((cudaError_t)original_trellis_direct_wmma(pb.p,off.p,rate.p,alpha.p,cb.p,codesb.p,at16b.p,amin,xb.p,ib.p,yg.p,b.R,b.C,n,s,variant));else if(alpha_lut)ck((cudaError_t)original_trellis_dot_alpha_lut(pb.p,off.p,rate.p,alpha.p,codesb.p,variant<3?at16b.p:at32b.p,xb.p,ib.p,yg.p,b.R,b.C,n,s,variant,amin));else if(group_lut)ck((cudaError_t)original_trellis_dot_grouped_lut(pb.p,off.p,rate.p,alpha.p,codesb.p,lookupb.p,xb.p,ib.p,yg.p,b.R,b.C,n,work.p,s,variant));else if(lut_only)ck((cudaError_t)original_trellis_dot_lut(pb.p,off.p,rate.p,alpha.p,codesb.p,lookupb.p,xb.p,ib.p,yg.p,b.R,b.C,n,s,variant));else if(direct_only)ck((cudaError_t)original_trellis_dot_direct_variant(pb.p,off.p,rate.p,alpha.p,cb.p,xb.p,ib.p,yg.p,b.R,b.C,n,s,variant));else grouped(variant);};
  candidate();ck(cudaStreamSynchronize(s));float tg=time(candidate);
  std::vector<float> d(size_t(n)*b.R),g(d.size());ck(cudaMemcpy(d.data(),yd.p,d.size()*4,cudaMemcpyDeviceToHost));ck(cudaMemcpy(g.data(),yg.p,g.size()*4,cudaMemcpyDeviceToHost));
  double e2=0,v2=0,mae=0,maxe=0;size_t exact=0;
  for(size_t i=0;i<d.size();++i){if(!std::isfinite(d[i])||!std::isfinite(g[i]))throw std::runtime_error("nonfinite dot");double v=double(d[i])-g[i];e2+=v*v;v2+=double(d[i])*d[i];mae+=std::abs(v);maxe=std::max(maxe,std::abs(v));exact+=n2::f32_to_bf16(d[i])==n2::f32_to_bf16(g[i]);}
  printf("%s,%d,%d,%d,%d,%.6f,%.6f,%.3f,%.9g,%.9g,%.9g,%.9g\n",label,n,b.R,b.C,variant,td,tg,td/tg,sqrt(e2/v2),mae/d.size(),maxe,double(exact)/d.size());fflush(stdout);
  }
 }
 if(h)cublasDestroy(h);
 ck(cudaEventDestroy(a));ck(cudaEventDestroy(z));ck(cudaStreamDestroy(s));
}
int main(int argc,char**argv){
 if(argc!=2&&argc!=3)return 2;
 bool direct_only=argc==3&&std::string(argv[2])=="--direct";
 bool gemm_only=argc==3&&std::string(argv[2])=="--gemm";
 bool lut_only=argc==3&&std::string(argv[2])=="--lut";
 bool group_lut=argc==3&&std::string(argv[2])=="--group-lut";
 bool alpha_lut=argc==3&&std::string(argv[2])=="--alpha-lut";
 bool direct_wmma=argc==3&&std::string(argv[2])=="--direct-wmma";
 try{
  n2::ModelData m(std::string(argv[1])+"/neutrino-2-server.weights",std::string(argv[1])+"/native-numeric-data.pack");m.release_backbone();
  puts("bank,routes,rows,cols,variant,direct_ms,grouped_ms,speedup,relative_l2,mae,max_abs,bf16_exact_fraction");
  bank(m.layers.front().gu,m.expert_codebook,"gate_up",direct_only,gemm_only,lut_only,group_lut,alpha_lut,direct_wmma);bank(m.layers.front().dn,m.expert_codebook,"down",direct_only,gemm_only,lut_only,group_lut,alpha_lut,direct_wmma);
 }catch(const std::exception&e){fprintf(stderr,"ERROR %s\n",e.what());return 1;}
}

