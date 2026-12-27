// Standalone A/B probe. Link against the same ggml API for both builds.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"

#include <chrono>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <vector>

static void run(ggml_backend_t gpu, int nk, int nq, bool shuffled, FILE * output, bool window = false, bool dense = false, bool causal = false) {
    auto * ctx = ggml_init({16u << 20, nullptr, true});
    constexpr int bins = 1025;
    auto * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 128, nq, 24);
    auto * k = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, 128, 8, nk);
    auto * v = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, 128, 8, nk);
    auto * mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, nk, nq);
    auto * idx = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, dense ? nk : nk + nq);
    auto * bias = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, bins, 24, nq);
    auto * dst = ggml_flash_attn_ext(ctx, q, ggml_permute(ctx, k, 0, 2, 1, 3),
            ggml_permute(ctx, v, 0, 2, 1, 3), mask, 1.f/std::sqrt(128.f), 0.f, 0.f);
    ggml_flash_attn_ext_set_bias(dst, bias, idx);
    // Single-token server graphs use a precomputed distance row and sinks.
    ggml_tensor * sink = nullptr;
    if (dense || causal) {
        GGML_ASSERT(!dense || nq == 1);
        sink = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 24);
        ggml_flash_attn_ext_set_sinks(dst, sink);
    }
    auto * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, dst);
    ggml_tensor * implicit = nullptr;
    ggml_cgraph * comparison = nullptr;
    if (causal) {
        ggml_tensor * args[] = {q, dst->src[1], dst->src[2], bias, idx, sink};
        implicit = ggml_custom_4d(ctx, GGML_TYPE_F32, 128, 24, nq, 1, args, 6, nullptr, 1,
                const_cast<char *>("ggml_internal_n2kv_causal"));
        implicit->op_params[GGML_INTERNAL_OP_PARAMS] = dst->op_params[0];
        comparison = ggml_new_graph(ctx);
        ggml_build_forward_expand(comparison, implicit);
    }
    auto buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
    GGML_ASSERT(buf && ggml_backend_supports_op(gpu, dst));
    uint32_t state = 398;
    auto next = [&]() {
        state = state*1664525u + 1013904223u;
        return float(int(state >> 16) - 32768)/32768.f;
    };
    for (auto * t : {q, bias}) {
        std::vector<float> f(ggml_nelements(t));
        for (auto & x : f) { x = next(); }
        ggml_backend_tensor_set(t, f.data(), 0, ggml_nbytes(t));
    }
    if (dense) {
        std::vector<float> sinks(24, 0.0f);
        ggml_backend_tensor_set(sink, sinks.data(), 0, sinks.size()*sizeof(float));
    }
    for (auto * t : {k, v, mask}) {
        if (causal && t == mask) {
            continue;
        }
        std::vector<ggml_fp16_t> h(ggml_nelements(t));
        for (size_t i = 0; i < h.size(); i++) {
            h[i] = t == mask ? (i%nk > nk - nq + i/nk || i%157 == 11 ? 0xfc00 : 0)
                             : ggml_fp32_to_fp16(next());
        }
        if (window && t == mask) {
            // Exercise both contiguous and wrapped windows, with partial
            // boundary warps and a hole inside the visible region.
            const int start = shuffled ? nk - 413 : 67;
            for (int i = 0; i < nk; ++i) {
                if ((i + nk - start)%nk >= 1024) { h[i] = 0xfc00; }
            }
        }
        ggml_backend_tensor_set(t, h.data(), 0, ggml_nbytes(t));
    }
    std::vector<int32_t> pos(nk + nq);
    for (int i = 0; i < nk; ++i) {
        pos[i] = shuffled ? (i%31 == 0 ? -1 : (i*37)%nk) : i;
    }
    for (int i = 0; i < nq; ++i) {
        pos[nk + i] = nk - nq + (shuffled ? (i*17)%nq : i);
    }
    if (causal) {
        GGML_ASSERT(ggml_backend_supports_op(gpu, implicit));
        std::vector<ggml_fp16_t> h(size_t(nq)*nk);
        for (int j = 0; j < nq; ++j) {
            for (int i = 0; i < nk; ++i) {
                h[size_t(j)*nk+i] = pos[i] < 0 || pos[i] > pos[nk+j] ? 0xfc00 : 0;
            }
        }
        ggml_backend_tensor_set(mask, h.data(), 0, ggml_nbytes(mask));
    }
    if (dense) {
        for (int i = 0; i < nk; ++i) {
            const int d = pos[nk] - pos[i];
            pos[i] = pos[i] >= 0 && d >= 0 && d < bins ? d : bins-1;
        }
    }
    ggml_backend_tensor_set(idx, pos.data(), 0, ggml_nbytes(idx));
    auto compute = [&]() { GGML_ASSERT(ggml_backend_graph_compute(gpu, gf) == GGML_STATUS_SUCCESS); };
    compute();
    const int count = nq == 1 ? 64 : 5;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < count; ++i) { compute(); }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count()/count;
    printf("keys=%d queries=%d shuffled=%d %.4f ms\n", nk, nq, shuffled, ms);
    std::vector<float> out(ggml_nelements(dst));
    ggml_backend_tensor_get(dst, out.data(), 0, ggml_nbytes(dst));
    for (float x : out) { GGML_ASSERT(std::isfinite(x)); }
    if (causal) {
        std::vector<float> other(out.size());
        GGML_ASSERT(ggml_backend_graph_compute(gpu, comparison) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(implicit, other.data(), 0, ggml_nbytes(implicit));
        GGML_ASSERT(std::memcmp(out.data(), other.data(), ggml_nbytes(dst)) == 0);
    } else {
        GGML_ASSERT(fwrite(out.data(), sizeof(float), out.size(), output) == out.size());
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

int main(int argc, char ** argv) {
    if (argc != 2) { return 1; }
    if (std::strcmp(argv[1], "--causal") == 0) {
        auto gpu = ggml_backend_cuda_init(0);
        GGML_ASSERT(gpu);
        for (bool shuffled : {false, true}) {
            for (int nq : {64, 65, 127, 512, 1024, 1536, 2044}) {
                run(gpu, 8192, nq, shuffled, nullptr, false, false, true);
            }
        }
        ggml_backend_free(gpu);
        return 0;
    }
    FILE * f = fopen(argv[1], "wb");
    GGML_ASSERT(f);
    auto gpu = ggml_backend_cuda_init(0);
    GGML_ASSERT(gpu);
    for (bool shuffled : {false, true}) {
        // Vary the number of attention splits and cross the 8192-key scheduling boundary.
        for (int n : { 512, 1024, 1536, 2048, 3072, 4096, 8192, 8448 }) {
            run(gpu, n, 1, shuffled, f, true);
        }
        for (int n : { 512, 2048, 3072, 4096 }) {
            run(gpu, n, 1, shuffled, f, true, true);
        }
        run(gpu, 100096, 1, shuffled, f);
        // The checkpoint cuts leave partial query tiles, even with aligned K/V.
        for (int nq : { 65, 127, 131, 1279, 1892, 2044 }) {
            run(gpu, 16384, nq, shuffled, f);
        }
        run(gpu, 100096, 1024, shuffled, f);
        run(gpu, 2048, 1024, shuffled, f);
        run(gpu, 3072, 2048, shuffled, f);
    }
    ggml_backend_free(gpu);
    return fclose(f);
}
