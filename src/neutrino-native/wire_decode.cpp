// Deterministic independent original-model numeric decoder.
// No proprietary runtime code. Fixed scalar float32 accumulation order, explicit
// IEEE FP16->FP32 and FP32->BF16 round-to-nearest-even; rows are independent.
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <limits>
#include <omp.h>

static inline float fp16(uint16_t h) {
    unsigned sign=(h>>15)&1, e=(h>>10)&31, m=h&1023;
    float x;
    if(e==0) x=std::ldexp(float(m),-24);
    else if(e==31) x=m?std::numeric_limits<float>::quiet_NaN():std::numeric_limits<float>::infinity();
    else x=std::ldexp(float(1024+m),int(e)-25);
    return sign?-x:x;
}
static inline uint16_t bf16(float x) {
    uint32_t v;std::memcpy(&v,&x,4);
    if((v&0x7f800000u)==0x7f800000u && (v&0x007fffffu))return uint16_t((v>>16)|0x40);
    return uint16_t((v+0x7fffu+((v>>16)&1u))>>16);
}
static inline unsigned unpack(const uint8_t* p,size_t bytes,size_t i,int bits) {
    size_t pos=i*bits,b=pos/8;unsigned v=p[b];
    if((pos%8)+bits>8 && b+1<bytes)v|=unsigned(p[b+1])<<8;
    return (v>>(pos%8))&((1u<<bits)-1);
}
static inline unsigned state16(const uint8_t *tile,int t,int rate,int bytes) {
    int pos=(t+1)*rate-16;if(pos<0)pos+=bytes*8;
    int b=pos/8, shift=8-(pos%8);
    unsigned value=(unsigned(tile[b])<<16)|(unsigned(tile[(b+1)%bytes])<<8)|unsigned(tile[(b+2)%bytes]);
    return (value>>shift)&0xffffu;
}
static void inverse_rotate(float* x,float* tmp,int C,int H,const int8_t* sign,const float* q) {
    if(H==0)return;
    const int N=C/H;
    for(int g=0;g<N;++g){
        float* v=x+g*H;
        for(int s=1;s<H;s*=2)for(int b=0;b<H;b+=2*s)for(int j=0;j<s;++j){
            float a=v[b+j],c=v[b+j+s];v[b+j]=a+c;v[b+j+s]=a-c;
        }
    }
    const float norm=1.0f/std::sqrt(float(H));
    for(int i=0;i<C;++i)x[i]*=norm;
    for(int a=0;a<N;++a)for(int j=0;j<H;++j){
        float acc=0;
        for(int b=0;b<N;++b)acc+=q[b*N+a]*x[b*H+j];
        tmp[a*H+j]=acc*float(sign[a*H+j]);
    }
    std::memcpy(x,tmp,size_t(C)*sizeof(float));
}
extern "C" int wire_decode_nf(const uint8_t* raw,const uint16_t* scales,const float* levels,
        int rows,int cols,int bits,int group,int H,const int8_t* sign,const float* q,
        const uint16_t* eoraA,const uint16_t* eoraB,int rank,uint16_t* out){
    if(!raw||!scales||!levels||!out||rows<=0||cols<=0||bits<2||bits>8||group<=0||cols%group||
       (cols*bits)%8|| H<0||(H>0&&(!sign||!q||cols%H||(H&(H-1))))||
       rank<0||(rank>0&&(!eoraA||!eoraB)))return -1;
    const size_t rowbytes=size_t(cols)*bits/8;
    const int G=cols/group;
    std::vector<float> sc(size_t(rows)*G),A(size_t(rows)*rank),B(size_t(rank)*cols);
    #pragma omp parallel for schedule(static)
    for(size_t i=0;i<sc.size();++i)sc[i]=fp16(scales[i]);
    if(rank){
        #pragma omp parallel for schedule(static)
        for(size_t i=0;i<A.size();++i)A[i]=fp16(eoraA[i]);
        #pragma omp parallel for schedule(static)
        for(size_t i=0;i<B.size();++i)B[i]=fp16(eoraB[i]);
    }
    #pragma omp parallel
    {
        std::vector<float> x(cols),tmp(cols);
        #pragma omp for schedule(static)
        for(int r=0;r<rows;++r){
            const auto* p=raw+size_t(r)*rowbytes;
            for(int j=0;j<cols;++j)x[j]=levels[unpack(p,rowbytes,j,bits)]*sc[size_t(r)*G+j/group];
            inverse_rotate(x.data(),tmp.data(),cols,H,sign,q);
            for(int j=0;j<cols;++j){
                float v=x[j];
                if(rank){
                    float acc=0;
                    for(int k=0;k<rank;++k)acc+=A[size_t(r)*rank+k]*B[size_t(k)*cols+j];
                    v+=acc;
                }
                out[size_t(r)*cols+j]=bf16(v);
            }
        }
    }
    return 0;
}
extern "C" int wire_decode_vocab_tail(const uint8_t* raw,const uint16_t* alpha,const float* cb,
        int rows,int cols,int rate,int H,const int8_t* sign,const float* q,uint16_t* out){
    if(!raw||!alpha||!cb||!out||rows<=0||cols<=0||cols%576||rate<4||rate>8||
       H<0||(H>0&&(!sign||!q||cols%H||(H&(H-1)))))return -1;
    const int tiles=cols/576,bpt=144*rate/8;
    const size_t rowbytes=size_t(tiles)*bpt;
    #pragma omp parallel
    {
        std::vector<float> x(cols),tmp(cols);
        #pragma omp for schedule(static)
        for(int r=0;r<rows;++r){
            const uint8_t* p=raw+size_t(r)*rowbytes;
            const float scale=fp16(alpha[r]);
            for(int t=0;t<tiles;++t)for(int j=0;j<144;++j){
                const float* v=cb+4*state16(p+size_t(t)*bpt,j,rate,bpt);
                for(int k=0;k<4;++k)x[t*576+j*4+k]=v[k]*scale;
            }
            inverse_rotate(x.data(),tmp.data(),cols,H,sign,q);
            for(int j=0;j<cols;++j)out[size_t(r)*cols+j]=bf16(x[j]);
        }
    }
    return 0;
}
