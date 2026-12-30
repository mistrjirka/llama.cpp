// Standalone GA10x regression. Run with GGML_CUDA_GQA6_PAIRS=1 GGML_CUDA_GQA6_SPLIT_K=1.
// Check the mask bit for bit and a long, uniform attention sum against its analytic result.
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

static bool check(ggml_backend_t be, ggml_type type, int nk, int nq) {
    constexpr int d = 128, h = 48, hk = 8;
    auto * ctx = ggml_init({ 8 * 1024 * 1024, nullptr, true });
    auto * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d, h, nq);
    auto * k = ggml_new_tensor_3d(ctx, type, d, hk, nk);
    auto * v = ggml_new_tensor_3d(ctx, type, d, hk, nk);
    auto * positions = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, nk + nq);
    ggml_set_input(positions);
    auto * mask = ggml_custom_4d(ctx, GGML_TYPE_F16, nk, nq, 1, 1, &positions, 1, nullptr, 1,
            const_cast<char *>("ggml_internal_causal_mask"));
    auto permute = [ctx](ggml_tensor * t) { return ggml_permute(ctx, t, 0, 2, 1, 3); };
    auto * out = ggml_flash_attn_ext(ctx, permute(q), permute(k), permute(v), mask, 1.0f / std::sqrt(float(d)), 0, 0);
    ggml_prec_set_acc(out, GGML_PREC_F32);
    GGML_ASSERT(ggml_backend_supports_op(be, mask) && ggml_backend_supports_op(be, out));
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    auto * buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    GGML_ASSERT(buf);

    std::vector<int32_t> pos(nk + nq);
    std::vector<float> values(ggml_nelements(v), 1.0f);
    std::vector<unsigned char> packed(ggml_nbytes(v));
    std::vector<float> data(ggml_nelements(q), 0.0f);
    std::vector<ggml_fp16_t> actual(nk * nq);
    ggml_backend_tensor_set(q, data.data(), 0, ggml_nbytes(q));
    ggml_quantize_chunk(type, values.data(), packed.data(), 0, nk * hk, d, nullptr);
    ggml_backend_tensor_set(k, packed.data(), 0, packed.size());
    ggml_backend_tensor_set(v, packed.data(), 0, packed.size());

    float error = 0;
    for (int pass = 0; pass < 2; ++pass) {
        for (int j = 0; j < nk; ++j) {
            pos[j] = j >= nk - 17 || (pass && j % 29 == 0) ? -1 : (pass ? (j * 31) % nk : j);
        }
        for (int i = 0; i < nq; ++i) {
            pos[nk + i] = pass ? nk/2 + i : nk - 17 - nq + i;
        }
        ggml_backend_tensor_set(positions, pos.data(), 0, ggml_nbytes(positions));
        GGML_ASSERT(ggml_backend_graph_compute(be, graph) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(mask, actual.data(), 0, ggml_nbytes(mask));
        ggml_backend_tensor_get(out, data.data(), 0, ggml_nbytes(out));
        for (int i = 0; i < nq; ++i) {
            for (int j = 0; j < nk; ++j) {
                const bool hidden = pos[j] == -1 || pos[j] > pos[nk + i];
                GGML_ASSERT(actual[i*nk + j] == (hidden ? 0xfc00 : 0));
            }
        }
        for (float x : data) {
            GGML_ASSERT(std::isfinite(x));
            error = std::max(error, std::abs(x - 1.0f));
        }
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    std::printf("%s keys %d queries %d max error %g\n", ggml_type_name(type), nk, nq, error);
    return error < 0.003f;
}

int main() {
    auto * be = ggml_backend_cuda_init(0);
    GGML_ASSERT(be);
    bool ok = true;
    for (auto type : { GGML_TYPE_Q4_0, GGML_TYPE_Q8_0 }) {
        ok &= check(be, type, 32768, 128);
        ok &= check(be, type, 70144, 513);
        ok &= check(be, type, 71168, 1024);
        ok &= check(be, type, 102400, 512);
    }
    ggml_backend_free(be);
    return ok ? 0 : 1;
}
