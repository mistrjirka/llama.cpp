#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

int main(int argc, char ** argv) {
    constexpr int D = 256, H = 16, HK = 2, NQ = 48, NK = 32768, MAX = 1024;
    constexpr float scale = 1.f / 16.f;
    const int device = argc > 1 ? std::atoi(argv[1]) : 0;
    auto * ctx = ggml_init({16 * 1024 * 1024, nullptr, true});
    auto * be = ggml_backend_cuda_init(device);
    if (!ctx || !be) return 1;
    auto * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, NQ, H);
    auto * k = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, D, NK, HK);
    auto * v = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, D, NK, HK);
    auto * m = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, NK, NQ);
    auto * o = ggml_flash_attn_ext(ctx, q, k, v, m, scale, 0, 0);
    ggml_flash_attn_ext_set_n_kv_max(o, MAX);
    if (!ggml_backend_supports_op(be, o)) return 2;
    auto * g = ggml_new_graph(ctx);
    ggml_build_forward_expand(g, o);
    auto * buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    if (!buf) return 3;
    std::mt19937 rng(43);
    std::uniform_real_distribution<float> f(-1,1);
    std::vector<float> qv(D*NQ*H), actual(D*NQ*H);
    std::vector<ggml_fp16_t> kv(D*NK*HK), vv(D*NK*HK), mask(NK*NQ,ggml_fp32_to_fp16(-INFINITY));
    for (auto & x:qv) x=f(rng);
    for (auto & x:kv) x=ggml_fp32_to_fp16(f(rng));
    for (auto & x:vv) x=ggml_fp32_to_fp16(f(rng));
    std::vector<std::vector<int>> active;
    std::vector<int> rows(NK);
    std::iota(rows.begin(),rows.end(),0);
    for (int j=0; j<NQ; ++j) {
        const int n = (j%4==0 ? 1 : j%4==1 ? 17 : j%4==2 ? 257 : MAX);
        std::shuffle(rows.begin(),rows.end(),rng);
        active.emplace_back(rows.begin(),rows.begin()+n);
        auto & a=active.back();
        std::sort(a.begin(),a.end());
        for (int r:a) mask[r+NK*j]=ggml_fp32_to_fp16(r%11==0 ? -0.5f : 0.f);
    }
    ggml_backend_tensor_set(q,qv.data(),0,ggml_nbytes(q));
    ggml_backend_tensor_set(k,kv.data(),0,ggml_nbytes(k));
    ggml_backend_tensor_set(v,vv.data(),0,ggml_nbytes(v));
    ggml_backend_tensor_set(m,mask.data(),0,ggml_nbytes(m));
    if (ggml_backend_graph_compute(be,g) != GGML_STATUS_SUCCESS) return 4;
    ggml_backend_tensor_get(o,actual.data(),0,ggml_nbytes(o));
    double ss=0, ssref=0, maxabs=0;
    for (int j=0;j<NQ;++j) for (int h=0;h<H;++h) {
        double sum=0;
        double ref[D]={};
        for (int row:active[j]) {
            const int pos=D*(row+NK*(h/(H/HK)));
            double dot=0;
            for (int d=0;d<D;++d) dot+=double(qv[d+D*(j+NQ*h)])*ggml_fp16_to_fp32(kv[pos+d]);
            const double w=std::exp(dot*scale+ggml_fp16_to_fp32(mask[row+NK*j]));
            sum+=w;
            for (int d=0;d<D;++d) ref[d]+=w*ggml_fp16_to_fp32(vv[pos+d]);
        }
        for (int d=0;d<D;++d) {
            double gold=ref[d]/sum, est=actual[d+D*(h+H*j)];
            if (!std::isfinite(est)) return 5;
            double e=est-gold;
            ss+=e*e;
            ssref+=gold*gold;
            maxabs=std::max(maxabs,std::fabs(e));
        }
    }
    double rel=std::sqrt(ss/ssref);
    std::printf("{\"relative_l2\":%.9g,\"max_abs\":%.9g,\"n\":%zu}\n",rel,maxabs,actual.size());
    ggml_backend_buffer_free(buf);
    ggml_backend_free(be);
    ggml_free(ctx);
    return rel < 0.003 && maxabs < 0.003 ? 0 : 6;
}
