// Tiny CPU backend portability smoke; no model, CUDA or production API access.
#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include <vector>
#include <cstdio>
#include <cmath>
int main() {
    constexpr int C=2304,R=32,N=2;
    ggml_context *ctx=ggml_init({2*1024*1024,nullptr,true});
    if(!ctx)return 1;
    auto *w=ggml_new_tensor_2d(ctx,GGML_TYPE_BF16,C,R);
    auto *x=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,C,N);
    auto *y=ggml_mul_mat(ctx,w,x);
    auto *g=ggml_new_graph(ctx);
    ggml_build_forward_expand(g,y);
    auto backend=ggml_backend_cpu_init();
    if(!backend)return 2;
    ggml_backend_cpu_set_n_threads(backend,2);
    auto buffer=ggml_backend_alloc_ctx_tensors(ctx,backend);
    if(!buffer)return 3;
    std::vector<ggml_bf16_t> weights(C*R);
    std::vector<float> input(C*N),out(R*N);
    for(int r=0;r<R;r++)for(int c=0;c<C;c++)weights[r*C+c]=ggml_fp32_to_bf16(float((r*3+c)%17-8)/16);
    for(int n=0;n<N;n++)for(int c=0;c<C;c++)input[n*C+c]=float((n*5+c)%13-6)/8;
    ggml_backend_tensor_set(w,weights.data(),0,weights.size()*sizeof(ggml_bf16_t));
    ggml_backend_tensor_set(x,input.data(),0,input.size()*sizeof(float));
    if(ggml_backend_graph_compute(backend,g)!=GGML_STATUS_SUCCESS)return 4;
    ggml_backend_tensor_get(y,out.data(),0,out.size()*sizeof(float));
    float maxerr=0;
    for(int n=0;n<N;n++)for(int r=0;r<R;r++){
        float expected=0;
        for(int c=0;c<C;c++)expected+=ggml_bf16_to_fp32(weights[r*C+c])*input[n*C+c];
        maxerr=fmaxf(maxerr,fabsf(expected-out[n*R+r]));
    }
    printf("CPU_BF16_MATMUL %d outputs max_abs_error %.9g\n",R*N,maxerr);
    ggml_backend_buffer_free(buffer);ggml_backend_free(backend);ggml_free(ctx);
    return maxerr==0?0:5;
}
