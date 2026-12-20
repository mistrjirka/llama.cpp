// Standalone CUDA test. Every selected, visible value is +1. A wrong page,
// an ignored mask or an unintended dense fallback introduces negative values.
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

static bool check(ggml_backend_t be, ggml_type type, int ratio) {
    constexpr int d = 128, nq = 128, nk = 32768, h = 48, hk = 8;
    auto *        ctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
    auto *        q   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d, nq, h);
    auto *        k   = ggml_new_tensor_3d(ctx, type, d, hk, nk);
    auto *        v   = ggml_new_tensor_3d(ctx, type, d, hk, nk);
    auto *        m   = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, nk, nq);
    auto * out = ggml_flash_attn_ext(ctx, q, ggml_permute(ctx, k, 0, 2, 1, 3), ggml_permute(ctx, v, 0, 2, 1, 3), m,
                                     1.0f / d, 0, 0);
    out->op_params[5] = ratio;
    auto * graph      = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    auto * buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    if (!buf) {
        return false;
    }
    std::vector<float>         query(ggml_nelements(q), 1.0f), rows(ggml_nelements(k)), actual(ggml_nelements(out));
    std::vector<ggml_fp16_t>   mask(nk * nq, ggml_fp32_to_fp16(0));
    std::vector<unsigned char> packed(ggml_nbytes(k));
    ggml_backend_tensor_set(q, query.data(), 0, ggml_nbytes(q));
    for (int j = 0; j < nq; ++j) {
        std::fill_n(mask.begin() + (j + 1) * nk - 512, 512, ggml_fp32_to_fp16(-INFINITY));
    }
    ggml_backend_tensor_set(m, mask.data(), 0, ggml_nbytes(m));
    const int end = 4 + (nk / 256 - 4 - 16) / ratio * ratio;
    for (auto * tensor : { k, v }) {
        for (int t = 0; t < nk; ++t) {
            const int   page  = t / 256;
            const bool  keep  = page < 4 || page >= end || (page - 4) % ratio == ratio - 1;
            const float key   = keep ? 1.0f : 0.5f;
            const float value = keep && t < nk - 512 ? 1.0f : -1.0f;
            std::fill_n(rows.begin() + t * d * hk, d * hk, tensor == k ? key : value);
        }
        ggml_quantize_chunk(type, rows.data(), packed.data(), 0, nk * hk, d, nullptr);
        ggml_backend_tensor_set(tensor, packed.data(), 0, packed.size());
    }
    if (ggml_backend_graph_compute(be, graph) != GGML_STATUS_SUCCESS) {
        return false;
    }
    ggml_backend_tensor_get(out, actual.data(), 0, ggml_nbytes(out));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    float error = 0;
    for (float x : actual) {
        if (!std::isfinite(x)) {
            return false;
        }
        error = std::max(error, std::abs(x - 1.0f));
    }
    std::printf("%s ratio %d max error %g\n", ggml_type_name(type), ratio, error);
    return error < 0.003f;
}

int main(int argc, char ** argv) {
    auto * be = ggml_backend_cuda_init(argc > 1 ? std::atoi(argv[1]) : 0);
    if (!be) {
        return 1;
    }
    bool ok = true;
    for (ggml_type type : { GGML_TYPE_Q4_0, GGML_TYPE_Q8_0 }) {
        for (int ratio : { 2, 5, 8 }) {
            ok &= check(be, type, ratio);
        }
    }
    ggml_backend_free(be);
    return ok ? 0 : 1;
}
