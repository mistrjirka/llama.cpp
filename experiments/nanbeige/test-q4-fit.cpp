// Verify the CUDA Q4 writer against unchanged Q4_0 readers on shuffled rows.
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>

template <class Index> void check(ggml_backend_t be, int n) {
    constexpr int width = 1024;
    auto *        ctx   = ggml_init({ 16 * 1024 * 1024, nullptr, true });
    auto *        src   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, n);
    auto *        ids   = ggml_new_tensor_1d(ctx, sizeof(Index) == 4 ? GGML_TYPE_I32 : GGML_TYPE_I64, n);
    auto *        a     = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, width, n);
    auto *        b     = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, width, n);
    auto *        old   = ggml_set_rows(ctx, a, src, ids);
    auto *        fit   = ggml_set_rows(ctx, b, src, ids);
    fit->op_params[14]  = 1;
    auto * graph        = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, old);
    ggml_build_forward_expand(graph, fit);
    auto * buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    GGML_ASSERT(buf);
    std::vector<Index> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::mt19937 rng(159);
    std::shuffle(order.begin(), order.end(), rng);
    std::normal_distribution<float> gaussian;
    std::vector<float>              x(n * width);
    for (auto & v : x) {
        v = gaussian(rng);
    }
    std::fill_n(x.begin(), 32, 0.f);
    std::fill_n(x.begin() + 32, 32, 1.0f);
    x[64] = 12.f;
    x[65] = -12.f;
    ggml_backend_tensor_set(src, x.data(), 0, ggml_nbytes(src));
    ggml_backend_tensor_set(ids, order.data(), 0, ggml_nbytes(ids));
    GGML_ASSERT(ggml_backend_graph_compute(be, graph) == GGML_STATUS_SUCCESS);
    auto restore = [&](ggml_tensor * t) {
        std::vector<unsigned char> data(ggml_nbytes(t));
        std::vector<float>         result(x.size());
        ggml_backend_tensor_get(t, data.data(), 0, data.size());
        ggml_get_type_traits(t->type)->to_float(data.data(), result.data(), result.size());
        return result;
    };
    auto   x0 = restore(old), x1 = restore(fit);
    double s0 = 0, s1 = 0;
    for (int row = 0; row < n; ++row) {
        for (int j = 0; j < width; j += 32) {
            double e0 = 0, e1 = 0;
            for (int d = j; d < j + 32; ++d) {
                float v      = x[row * width + d];
                int   offset = order[row] * width + d;
                e0 += std::pow(v - x0[offset], 2);
                e1 += std::pow(v - x1[offset], 2);
            }
            GGML_ASSERT(e1 <= e0 + 1.e-5);
            s0 += e0;
            s1 += e1;
        }
    }
    GGML_ASSERT(s1 < s0);
    std::printf("%d rows, %zu-bit indices, relative error reduction %.2f%%\n", n, sizeof(Index) * 8,
                100 * (1 - s1 / s0));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

int main(int argc, char ** argv) {
    auto * be = ggml_backend_cuda_init(argc > 1 ? std::atoi(argv[1]) : 0);
    GGML_ASSERT(be);
    for (int n : { 1, 8, 512 }) {
        check<int64_t>(be, n);
        check<int32_t>(be, n);
    }
    ggml_backend_free(be);
}
