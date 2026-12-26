// Dump the results of the Neutrino attention and controller subgraphs for
// comparison against a second build using the same ggml API.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"

#include <cstdint>
#include <cstdio>
#include <vector>

static void probe(ggml_backend_t gpu, FILE * output, bool dependent_v, int rows) {
    auto * ctx = ggml_init({16u << 20, nullptr, true});
    auto * graph = ggml_new_graph(ctx);
    std::vector<ggml_tensor *> inputs;
    std::vector<ggml_tensor *> results;
    auto input = [&](int width, int height = 1) {
        auto * t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, height);
        inputs.push_back(t);
        return t;
    };
    auto save = [&](ggml_tensor * t) {
        ggml_set_output(t);
        ggml_build_forward_expand(graph, t);
        results.push_back(t);
    };
    auto clip = [&](ggml_tensor * x) {
        return ggml_scale(ctx, ggml_l2_norm(ctx, x, 1.5f), 1.5f);
    };

    auto * features = clip(ggml_mul(ctx, input(16, 24), input(16)));
    auto * sinks = ggml_reshape_2d(ctx, input(24), 1, 24);
    auto * weights = ggml_pad(ctx, input(16, 1024), 0, 1, 0, 0);
    ggml_build_forward_expand(graph, features);
    ggml_build_forward_expand(graph, sinks);
    save(ggml_sub(ctx, ggml_mul_mat(ctx, weights, features), sinks));

    save(clip(ggml_mul(ctx, input(128, 24), input(128, 24))));
    auto * k = clip(ggml_reshape_2d(ctx, input(1024), 128, 8));
    // A dependent reshape must read the computed key, so it cannot use
    // the kernel that prepares all three inputs in parallel.
    auto * v = ggml_rms_norm(ctx, ggml_reshape_2d(ctx, dependent_v ? k : input(1024), 128, 8), 1e-6f);
    ggml_build_forward_expand(graph, k);
    ggml_build_forward_expand(graph, v);
    auto * ki = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, 1);
    auto * vi = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, 1);
    auto * keys = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 1024, 4);
    auto * vals = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 1024, 4);
    save(ggml_set_rows(ctx, keys, ggml_view_1d(ctx, k, 1024, 0), ki));
    save(ggml_set_rows(ctx, vals, ggml_view_1d(ctx, v, 1024, 0), vi));

    auto * x = ggml_view_2d(ctx, input(4608, rows), 2304, rows, 4608*sizeof(float), 2304*sizeof(float));
    auto * forget = ggml_mul(ctx, ggml_tanh(ctx, input(2304, rows)), x);
    ggml_build_forward_expand(graph, x);
    auto * prior = ggml_sub(ctx, x, forget);
    save(prior);
    save(ggml_add(ctx, prior, ggml_mul(ctx, ggml_tanh(ctx, input(2304, rows)), x)));

    auto buffer = ggml_backend_alloc_ctx_tensors(ctx, gpu);
    GGML_ASSERT(buffer);
    uint32_t state = 398;
    for (auto * t : inputs) {
        std::vector<float> data(ggml_nelements(t));
        for (auto & f : data) {
            state = state*1664525u + 1013904223u;
            f = float(int(state >> 16) - 32768)/32768.f;
        }
        ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
    }
    const int64_t key_row = 3, val_row = 1;
    ggml_backend_tensor_set(ki, &key_row, 0, sizeof(key_row));
    ggml_backend_tensor_set(vi, &val_row, 0, sizeof(val_row));
    ggml_backend_tensor_memset(keys, 0, 0, ggml_nbytes(keys));
    ggml_backend_tensor_memset(vals, 0, 0, ggml_nbytes(vals));
    GGML_ASSERT(ggml_backend_graph_compute(gpu, graph) == GGML_STATUS_SUCCESS);
    for (auto * t : results) {
        std::vector<unsigned char> data(ggml_nbytes(t));
        ggml_backend_tensor_get(t, data.data(), 0, data.size());
        GGML_ASSERT(fwrite(data.data(), 1, data.size(), output) == data.size());
    }
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
}

int main(int argc, char ** argv) {
    if (argc != 2) { return 1; }
    auto * file = fopen(argv[1], "wb");
    auto gpu = ggml_backend_cuda_init(0);
    GGML_ASSERT(file && gpu);
    probe(gpu, file, false, 10);
    probe(gpu, file, true, 127);
    ggml_backend_free(gpu);
    return fclose(file);
}
