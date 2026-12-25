// Independent arithmetic and measured timing comparison of original packed
// matrix-vector and grouped BF16 tensor-core matrix-matrix paths.
#include "native_data.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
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
static void ck(cudaError_t v){if(v!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(v));}
struct Buf{
 void* p=nullptr;explicit Buf(size_t n){ck(cudaMalloc(&p,n));}
 Buf(const void* a,size_t n):Buf(n){ck(cudaMemcpy(p,a,n,cudaMemcpyHostToDevice));}
 ~Buf(){if(p)cudaFree(p);}
 Buf(const Buf&)=delete;Buf&operator=(const Buf&)=delete;
};
static void bank(const n2::Bank& b,const std::vector<float>& codebook,const char* label,bool direct_only){
 Buf pb(b.packed,b.packed_bytes),off(b.offsets.data(),b.offsets.size()*8), rate(b.rates.data(),b.rates.size()),alpha(b.alpha.data(),b.alpha.size()*2),cb(codebook.data(),codebook.size()*4);
 cudaStream_t s;ck(cudaStreamCreate(&s));cudaEvent_t a,z;ck(cudaEventCreate(&a));ck(cudaEventCreate(&z));
 std::mt19937 rng(1731);std::normal_distribution<float> normal(0,0.3f);
 for(int n:{8,32,64,128,256,512,1024,2048,4096}){
  if(direct_only && n>128)break;
  std::vector<float> x(size_t(n)*b.C);for(auto&v:x)v=n2::bf16_to_f32(n2::f32_to_bf16(normal(rng)));
  std::vector<int> ids(n);for(auto& i:ids)i=int(rng()%b.E);
  Buf xb(x.data(),x.size()*4),ib(ids.data(),ids.size()*4),yd(size_t(n)*b.R*4),yg(size_t(n)*b.R*4),work(original_trellis_group_workspace(n));
  auto direct=[&](){ck((cudaError_t)original_trellis_dot(pb.p,off.p,rate.p,alpha.p,cb.p,xb.p,ib.p,yd.p,b.R,b.C,n,s));};
  auto grouped=[&](int v){ck((cudaError_t)original_trellis_dot_grouped_variant(pb.p,off.p,rate.p,alpha.p,cb.p,xb.p,ib.p,yg.p,b.R,b.C,n,work.p,s,v));};
  direct();grouped(0);ck(cudaStreamSynchronize(s));
  auto time=[&](auto f){constexpr int loops=6;ck(cudaEventRecord(a,s));for(int i=0;i<loops;++i)f();ck(cudaEventRecord(z,s));ck(cudaEventSynchronize(z));float ms;ck(cudaEventElapsedTime(&ms,a,z));return ms/loops;};
  float td=time(direct);
  for(int variant=0;variant<(direct_only?5:9);++variant){
  auto candidate=[&](){if(direct_only)ck((cudaError_t)original_trellis_dot_direct_variant(pb.p,off.p,rate.p,alpha.p,cb.p,xb.p,ib.p,yg.p,b.R,b.C,n,s,variant));else grouped(variant);};
  candidate();ck(cudaStreamSynchronize(s));float tg=time(candidate);
  std::vector<float> d(size_t(n)*b.R),g(d.size());ck(cudaMemcpy(d.data(),yd.p,d.size()*4,cudaMemcpyDeviceToHost));ck(cudaMemcpy(g.data(),yg.p,g.size()*4,cudaMemcpyDeviceToHost));
  double e2=0,v2=0,mae=0,maxe=0;size_t exact=0;
  for(size_t i=0;i<d.size();++i){if(!std::isfinite(d[i])||!std::isfinite(g[i]))throw std::runtime_error("nonfinite dot");double v=double(d[i])-g[i];e2+=v*v;v2+=double(d[i])*d[i];mae+=std::abs(v);maxe=std::max(maxe,std::abs(v));exact+=n2::f32_to_bf16(d[i])==n2::f32_to_bf16(g[i]);}
  printf("%s,%d,%d,%d,%d,%.6f,%.6f,%.3f,%.9g,%.9g,%.9g,%.9g\n",label,n,b.R,b.C,variant,td,tg,td/tg,sqrt(e2/v2),mae/d.size(),maxe,double(exact)/d.size());fflush(stdout);
  }
 }
 ck(cudaEventDestroy(a));ck(cudaEventDestroy(z));ck(cudaStreamDestroy(s));
}
int main(int argc,char**argv){
 if(argc!=2&&argc!=3)return 2;
 bool direct_only=argc==3&&std::string(argv[2])=="--direct";
 try{
  n2::ModelData m(std::string(argv[1])+"/neutrino-2-server.weights",std::string(argv[1])+"/native-numeric-data.pack");m.release_backbone();
  puts("bank,routes,rows,cols,variant,direct_ms,grouped_ms,speedup,relative_l2,mae,max_abs,bf16_exact_fraction");
  bank(m.layers.front().gu,m.expert_codebook,"gate_up",direct_only);bank(m.layers.front().dn,m.expert_codebook,"down",direct_only);
 }catch(const std::exception&e){fprintf(stderr,"ERROR %s\n",e.what());return 1;}
}

