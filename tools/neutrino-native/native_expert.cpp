#include "native_expert.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>
#include <numeric>
#include <omp.h>
namespace n2 {
static inline float bf_round(float a){return bf16_to_f32(f32_to_bf16(a));}
static inline float sigmoid(float v){return 1.0f/(1.0f+std::exp(-v));}
static void rotate_forward(const float* input,float* output,int C,const Rotation& rot){
 int H=rot.H,N=C/H;
 std::vector<float> x(C);
 for(int j=0;j<C;++j)x[j]=input[j]*float(rot.sign[j]);
 for(int g=0;g<N;++g){
  auto v=x.data()+g*H;
  for(int s=1;s<H;s*=2)for(int b=0;b<H;b+=2*s)for(int j=0;j<s;++j){
   float a=v[b+j],c=v[b+j+s];v[b+j]=a+c;v[b+j+s]=a-c;
  }
 }
 const float norm=1.0f/std::sqrt(float(H));for(float& v:x)v*=norm;
 for(int a=0;a<N;++a)for(int j=0;j<H;++j){
  float t=0;for(int b=0;b<N;++b)t=std::fma(rot.q[a*N+b],x[b*H+j],t);
  output[a*H+j]=bf_round(t);
 }
}
static inline unsigned state16(const uint8_t* tile,int t,int rate,int bytes){
 int pos=(t+1)*rate-16;if(pos<0)pos+=bytes*8;int b=pos/8,shift=8-pos%8;
 unsigned val=(unsigned(tile[b])<<16)|(unsigned(tile[(b+1)%bytes])<<8)|unsigned(tile[(b+2)%bytes]);return (val>>shift)&0xffffu;
}
// Match independent SIMT dot's 32-lane reduction order. Direct original bytes,
// no dense expert materialization or secondary quantization.
static float packed_dot(const Bank& b,const std::vector<float>& cb,const float* x,int e,int row){
 const int r=b.rates[e],tiles=b.tiles,bpt=144*r/8;
 const float scale=fp16_to_f32(b.alpha[size_t(e)*b.R+row]);
 const auto* p=b.packed+b.offsets[e]+size_t(row)*tiles*bpt;
 float acc[32]={};
 for(int lane=0;lane<32;++lane){
  float s=0;
  for(int t=lane;t<tiles*144;t+=32){
   int tile=t/144,j=t%144,idx=4*t;const float* v=cb.data()+4*state16(p+tile*bpt,j,r,bpt);
   for(int k=0;k<4;++k)s=std::fma(bf_round(v[k]*scale),x[idx+k],s);
  }
  acc[lane]=s;
 }
 for(int off=16;off;off>>=1)for(int l=0;l<off;++l)acc[l]+=acc[l+off];
 return bf_round(acc[0]);
}
int expert_cpu(const ModelData& m,int li,int tokens,const float* input,float* output){
 if(li<0||li>=int(m.layers.size())||tokens<=0||!input||!output)return -1;
 const Layer& l=m.layers[li];const int C=l.gu.C,I=l.dn.C,K=8;
 std::vector<float> x(size_t(tokens)*C),xr(x.size()),weights(size_t(tokens)*K);
 std::vector<int> ids(size_t(tokens)*K);
 #pragma omp parallel for schedule(static)
 for(int t=0;t<tokens;++t){
  float* xt=x.data()+size_t(t)*C;
  for(int j=0;j<C;++j)xt[j]=bf_round(input[size_t(t)*C+j]);
  std::array<float,128> scores;std::array<int,128> order;std::iota(order.begin(),order.end(),0);
  for(int e=0;e<128;++e){
   float a=0;for(int j=0;j<C;++j)a=std::fma(xt[j],l.router[size_t(e)*C+j],a);
   scores[e]=sigmoid(a);
  }
  std::partial_sort(order.begin(),order.begin()+K,order.end(),[&](int a,int b){float s=scores[a]+l.bias[a],z=scores[b]+l.bias[b];return s!=z?s>z:a<b;});
  float sum=0;for(int k=0;k<K;++k)sum+=scores[order[k]];
  for(int k=0;k<K;++k){ids[size_t(t)*K+k]=order[k];weights[size_t(t)*K+k]=scores[order[k]]*m.route_scale/sum;}
  rotate_forward(xt,xr.data()+size_t(t)*C,C,l.gu_rot);
 }
 int routes=tokens*K;std::vector<float> gu(size_t(routes)*2*I),act(size_t(routes)*I),ar(act.size()),dn(size_t(routes)*C);
 #pragma omp parallel for collapse(2) schedule(static)
 for(int route=0;route<routes;++route)for(int row=0;row<2*I;++row)
  gu[size_t(route)*2*I+row]=packed_dot(l.gu,m.expert_codebook,xr.data()+size_t(route/K)*C,ids[route],row);
 #pragma omp parallel for schedule(static)
 for(int route=0;route<routes;++route){
  const float* p=gu.data()+size_t(route)*2*I;float* a=act.data()+size_t(route)*I;
  for(int j=0;j<I;++j){float g=p[j],u=p[I+j];a[j]=bf_round(4.0f*std::tanh(g/4.0f)*sigmoid(g)*25.0f*std::tanh(u/25.0f));}
  rotate_forward(a,ar.data()+size_t(route)*I,I,l.dn_rot);
 }
 #pragma omp parallel for collapse(2) schedule(static)
 for(int route=0;route<routes;++route)for(int row=0;row<C;++row)
  dn[size_t(route)*C+row]=packed_dot(l.dn,m.expert_codebook,ar.data()+size_t(route)*I,ids[route],row);
 #pragma omp parallel for collapse(2) schedule(static)
 for(int t=0;t<tokens;++t)for(int j=0;j<C;++j){float s=0;for(int k=0;k<K;++k)s+=weights[size_t(t)*K+k]*dn[size_t(t*K+k)*C+j];output[size_t(t)*C+j]=bf_round(s);}
 return 0;
}
}
