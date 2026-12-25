// Independent alternative: decode each routed expert tile once into BF16,
// then dispatch batched cuBLAS tensor-core GEMMs. Benchmark-only experiment.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <cstdint>
#include <algorithm>
namespace {
struct Group {int e,start,count;};
__global__ void find_groups(const int* ids,int routes,int N,int* lists,Group* groups,int* count) {
    int e=threadIdx.x;
    if(e>=128)return;
    int n=0;
    for(int r=0;r<routes;++r)if(ids[r]==e)lists[e*routes+n++]=r;
    for(int start=0;start<n;start+=N){int p=atomicAdd(count,1);groups[p]={e,start,min(N,n-start)};}
}
__device__ __forceinline__ unsigned state16(const uint8_t* tile,int t,int rate,int bytes){
    int pos=(t+1)*rate-16;if(pos<0)pos+=bytes*8;
    int b=pos>>3,shift=8-(pos&7),b1=b+1,b2=b+2;
    if(b1>=bytes)b1-=bytes;if(b2>=bytes)b2-=bytes;
    return (((unsigned(tile[b])<<16)|(unsigned(tile[b1])<<8)|tile[b2])>>shift)&0xffffu;
}
__global__ void unpack_group(const uint8_t* packed,const int64_t* offsets,const int8_t* rates,
    const __half* alpha,const float4* cb,const Group* groups,int base,
    __nv_bfloat16* A,int rows,int cols){
    int j=blockIdx.x*blockDim.x+threadIdx.x,g=blockIdx.y;
    if(j>=rows*(cols/4))return;
    int e=groups[base+g].e,rate=rates[e],bpt=144*rate/8;
    int row=j/(cols/4),t=j%(cols/4),tile=t/144,local=t%144;
    const uint8_t* rp=packed+offsets[e]+int64_t(row)*(cols/576)*bpt;
    float4 v=cb[state16(rp+tile*bpt,local,rate,bpt)];
    float s=__half2float(alpha[int64_t(e)*rows+row]);
    auto* out=A+(int64_t(g)*rows*cols+int64_t(j)*4);
    out[0]=__float2bfloat16_rn(v.x*s);out[1]=__float2bfloat16_rn(v.y*s);
    out[2]=__float2bfloat16_rn(v.z*s);out[3]=__float2bfloat16_rn(v.w*s);
}
__global__ void gather_group(const float* x,const int* lists,const Group* groups,int base,
    __nv_bfloat16* B,int cols,int N,int routes){
    int j=blockIdx.x*blockDim.x+threadIdx.x,g=blockIdx.y;
    if(j>=N*cols)return;
    Group group=groups[base+g];int n=j/cols,k=j%cols;
    int r=n<group.count?lists[group.e*routes+group.start+n]:-1;
    B[int64_t(g)*N*cols+j]=__float2bfloat16_rn(r<0?0.f:x[int64_t(r)*cols+k]);
}
__global__ void scatter_group(const float* Y,const int* lists,const Group* groups,int base,
    float* y,int rows,int N,int routes){
    int j=blockIdx.x*blockDim.x+threadIdx.x,g=blockIdx.y;
    if(j>=N*rows)return;
    Group group=groups[base+g];int n=j/rows,m=j%rows;
    if(n<group.count){int r=lists[group.e*routes+group.start+n];y[int64_t(r)*rows+m]=Y[int64_t(g)*N*rows+j];}
}
size_t align256(size_t n){return (n+255)&~size_t(255);}
struct Layout {
    size_t lists, count, groups, A, B, Y, size;
    Layout(int routes,int rows,int cols,int N,int chunk){
        lists=0;count=align256(size_t(128)*routes*4);groups=count+256;
        A=groups+align256(size_t(128+(routes+N-1)/N)*sizeof(Group));
        B=A+align256(size_t(chunk)*rows*cols*2);
        Y=B+align256(size_t(chunk)*N*cols*2);
        size=Y+align256(size_t(chunk)*N*rows*4);
    }
};
}
extern "C" size_t original_trellis_gemm_workspace(int routes,int rows,int cols,int N,int chunk){
    return Layout(routes,rows,cols,N,chunk).size;
}
extern "C" int original_trellis_dot_gemm(const void* packed,const void* offsets,const void* rates,
    const void* alpha,const void* cb,const void* x,const void* ids,void* y,int rows,int cols,
    int routes,int N,int chunk,void* workspace,void* stream,void* handle){
    if(!workspace||!handle||!packed||!offsets||!rates||!alpha||!cb||!x||!ids||!y||routes<=0||routes>8192||rows<=0||cols%576||N<=0||chunk<=0)return -1;
    auto s=(cudaStream_t)stream;auto h=(cublasHandle_t)handle;
    Layout l(routes,rows,cols,N,chunk);auto* ptr=(uint8_t*)workspace;
    auto* lists=(int*)(ptr+l.lists);auto count=(int*)(ptr+l.count);auto groups=(Group*)(ptr+l.groups);
    auto A=(__nv_bfloat16*)(ptr+l.A);auto B=(__nv_bfloat16*)(ptr+l.B);auto Y=(float*)(ptr+l.Y);
    auto rc=cudaMemsetAsync(count,0,sizeof(int),s);if(rc!=cudaSuccess)return int(rc);
    find_groups<<<1,128,0,s>>>((const int*)ids,routes,N,lists,groups,count);
    int ng=0;rc=cudaMemcpyAsync(&ng,count,4,cudaMemcpyDeviceToHost,s);if(rc!=cudaSuccess)return int(rc);
    rc=cudaStreamSynchronize(s);if(rc!=cudaSuccess)return int(rc);
    float one=1,zero=0;
    for(int base=0;base<ng;base+=chunk){
        int n=std::min(chunk,ng-base);
        unpack_group<<<dim3((rows*(cols/4)+255)/256,n),256,0,s>>>((const uint8_t*)packed,(const int64_t*)offsets,(const int8_t*)rates,(const __half*)alpha,(const float4*)cb,groups,base,A,rows,cols);
        gather_group<<<dim3((N*cols+255)/256,n),256,0,s>>>((const float*)x,lists,groups,base,B,cols,N,routes);
        auto status=cublasGemmStridedBatchedEx(h,CUBLAS_OP_T,CUBLAS_OP_N,rows,N,cols,&one,
            A,CUDA_R_16BF,cols,int64_t(rows)*cols,B,CUDA_R_16BF,cols,int64_t(cols)*N,
            &zero,Y,CUDA_R_32F,rows,int64_t(rows)*N,n,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if(status!=CUBLAS_STATUS_SUCCESS)return -100-int(status);
        scatter_group<<<dim3((N*rows+255)/256,n),256,0,s>>>(Y,lists,groups,base,(float*)y,rows,N,routes);
    }
    return int(cudaGetLastError());
}
