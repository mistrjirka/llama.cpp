// Dump the results of the Neutrino attention and controller subgraphs for
// comparison against a second build using the same ggml API.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"

#include <cstdint>
#include <cstdio>
#include <vector>

static void probe(ggml_backend_t gpu, FILE * output, bool dependent_v, int rows, bool decode_pair) {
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

    // Exercise each single-token depth mix and the four-row fallback.
    for (int count = 1; count <= 4; ++count) {
        auto * stack = input(2304, count);
        auto * cur = ggml_rms_norm(ctx, input(2304), 1e-6f);
        auto * all = ggml_concat(ctx, stack, cur, 1);
        auto * scores = ggml_mul_mat(ctx, all, input(2304, dependent_v ? 2 : 1));
        auto * weights = ggml_soft_max_ext(ctx, scores, nullptr, 1.0f/48, 0.0f);
        save(ggml_out_prod(ctx, all, ggml_transpose(ctx, weights)));
    }

    // Two differently strided rows feed the controller normalization.
    // Probe a partial tile and exact tile boundaries, including the state
    // stored for use by the next batch.
    const int tokens = dependent_v ? 129 : 128;
    const int channels = dependent_v ? 2304 : 1024;
    auto * left = ggml_view_3d(ctx, input(4608, tokens), 2304, 1, tokens, 2304*4, 4608*4, 2304*4);
    auto * right = ggml_view_3d(ctx, input(6912, tokens), 2304, 1, tokens, 2304*4, 6912*4, 0);
    save(ggml_rms_norm(ctx, ggml_concat(ctx, left, right, 1), 1e-6f));

    auto * history = input(3*channels);
    auto * current = input(channels, tokens);
    auto * taps = input(4, channels);
    auto * past = ggml_view_3d(ctx, history, 3, channels, 1, 3*4, 3*channels*4, 0);
    auto * seq = ggml_transpose(ctx, ggml_reshape_3d(ctx, current, channels, tokens, 1));
    auto * joined = ggml_concat(ctx, past, seq, 0);
    auto * tail = ggml_view_3d(ctx, joined, 3, channels, 1, joined->nb[1], joined->nb[2], tokens*4);
    auto * cell = ggml_view_1d(ctx, history, 3*channels, 0);
    save(ggml_cpy(ctx, tail, cell));
    auto * conv = ggml_reshape_2d(ctx, ggml_ssm_conv(ctx, joined, taps), channels, tokens);
    auto * scaled = ggml_scale(ctx, ggml_add(ctx, current, conv), 0.4472136f);
    auto * result = dependent_v ? ggml_add(ctx, input(channels, tokens), scaled) : scaled;
    save(result);

    std::vector<ggml_tensor *> matrices;
    if (decode_pair) {
        // Three controllers share the same current row in local attention.
        // Compare independent rows as well, including different norm weights.
        auto * bank = input(2304, 3);
        auto * shared = input(2304);
        for (int j = 0; j < 3; ++j) {
            auto * cur = dependent_v ? input(2304) : shared;
            auto * msg = ggml_view_2d(ctx, bank, 2304, 1, bank->nb[1], j*bank->nb[1]);
            auto as_row = [&](ggml_tensor * t) {
                return ggml_view_3d(ctx, t, 2304, 1, 1, t->nb[1], t->nb[1], 0);
            };
            auto * pair = ggml_concat(ctx, as_row(cur), as_row(msg), 1);
            auto * norm = ggml_reshape_2d(ctx, ggml_rms_norm(ctx, pair, 1e-6f), 4608, 1);
            auto * down = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, 4608, 64);
            matrices.push_back(down);
            auto * gate = ggml_mul_mat(ctx, down, norm);
            // An observable gate must survive. Leave this triple on the
            // original path when the caller asks to inspect the second gate.
            if (dependent_v && j == 1) {
                ggml_set_output(gate);
                results.push_back(gate);
            }
            auto * gain = ggml_tanh(ctx, ggml_mul_mat(ctx, input(64, 2304), gate));
            auto * forget = ggml_tanh(ctx, ggml_mul_mat(ctx, input(64, 2304), gate));
            auto * mixed = ggml_add(ctx, ggml_sub(ctx, cur, ggml_mul(ctx, forget, cur)), ggml_mul(ctx, gain, msg));
            save(ggml_mul(ctx, ggml_rms_norm(ctx, mixed, 1e-6f), input(2304)));
        }
    }

    // Both histories are updated in place. Compare their new values along
    // with the cache rows, the query and the position bias.
    auto local = [&]() {
        auto * history = input(3072);
        auto * cur = input(1024);
        auto * taps = input(4, 1024);
        auto * past = ggml_view_3d(ctx, history, 3, 1024, 1, 12, 12288, 0);
        auto * seq = ggml_transpose(ctx, ggml_reshape_3d(ctx, cur, 1024, 1, 1));
        auto * joined = ggml_concat(ctx, past, seq, 0);
        auto * tail = ggml_view_3d(ctx, joined, 3, 1024, 1, joined->nb[1], joined->nb[2], 4);
        save(ggml_cpy(ctx, tail, ggml_view_1d(ctx, history, 3072, 0)));
        auto * conv = ggml_reshape_2d(ctx, ggml_ssm_conv(ctx, joined, taps), 1024, 1);
        auto * result = ggml_scale(ctx, ggml_add(ctx, cur, conv), 0.4472136f);
        ggml_build_forward_expand(graph, result);
        return result;
    };
    auto * key = decode_pair ? local() : input(1024);
    auto * val = decode_pair ? local() : input(1024);
    auto * features = clip(ggml_mul(ctx, ggml_reshape_2d(ctx, input(384), 16, 24), input(16)));
    auto * sinks = ggml_reshape_2d(ctx, input(24), 1, 24);
    auto * weights = ggml_pad(ctx, input(16, 1024), 0, 1, 0, 0);
    ggml_build_forward_expand(graph, features);
    ggml_build_forward_expand(graph, sinks);
    save(ggml_sub(ctx, ggml_mul_mat(ctx, weights, features), sinks));

    // Match the decode graph with independent bias and Q/K/V rows.
    auto * q = ggml_reshape_2d(ctx, input(3072), 128, 24);
    save(clip(ggml_mul(ctx, q, input(128, 24))));
    auto * k = clip(ggml_reshape_2d(ctx, key, 128, 8));
    // A dependent reshape must read the computed key, so it cannot use
    // the kernel that prepares all three inputs in parallel.
    auto * v = ggml_rms_norm(ctx, ggml_reshape_2d(ctx, dependent_v ? k : val, 128, 8), 1e-6f);
    ggml_build_forward_expand(graph, k);
    ggml_build_forward_expand(graph, v);
    auto * ki = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, 1);
    auto * vi = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, 1);
    auto * keys = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 1024, 4);
    auto * vals = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 1024, 4);
    save(ggml_set_rows(ctx, keys, ggml_view_1d(ctx, k, 1024, 0), ki));
    save(ggml_set_rows(ctx, vals, ggml_view_1d(ctx, v, 1024, 0), vi));

    // Include a full prompt tile and an odd length on the fallback path.
    const int columns = 24*(dependent_v ? 65 : 64);
    auto * prompt = input(16, columns);
    auto * offsets = ggml_reshape_2d(ctx, input(columns), 1, columns);
    auto * padded = ggml_pad(ctx, input(16, 1024), 0, 1, 0, 0);
    ggml_build_forward_expand(graph, prompt);
    ggml_build_forward_expand(graph, offsets);
    save(ggml_sub(ctx, ggml_mul_mat(ctx, padded, prompt), offsets));

    auto * x = ggml_view_2d(ctx, input(4608, rows), 2304, rows, 4608*sizeof(float), 2304*sizeof(float));
    auto * forget = ggml_mul(ctx, ggml_tanh(ctx, input(2304, rows)), x);
    ggml_build_forward_expand(graph, x);
    auto * prior = ggml_sub(ctx, x, forget);
    save(prior);
    save(ggml_add(ctx, prior, ggml_mul(ctx, ggml_tanh(ctx, input(2304, rows)), x)));

    save(ggml_mul(ctx, ggml_rms_norm(ctx, input(2304), 1e-6f), input(2304)));

    // Model the allocator reusing K input storage for the V output. K
    // must finish reading before any block starts writing V.
    auto * key_input = input(2304);
    auto * other_input = input(2304);
    const size_t start = matrices.size();
    ggml_tensor * value = nullptr;
    for (int n : { 3072, 3072, 1024, 1024, 384, 24 }) {
        auto * w = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, 2304, n);
        matrices.push_back(w);
        auto * y = ggml_mul_mat(ctx, w, matrices.size() == start + 3 ? key_input : other_input);
        if (matrices.size() == start + 4) { value = y; }
        save(y);
    }

    if (!dependent_v) {
        // Full attention adds the two 32-row convolution products to the
        // group. Read different inputs so swapping the two cannot pass.
        for (auto * x_in : { key_input, other_input }) {
            auto * w = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, 2304, 32);
            matrices.push_back(w);
            save(ggml_mul_mat(ctx, w, x_in));
        }
    }

    // Check the projected vector and its history with and without a residual.
    // Exposing the product or reusing its input for the result must disable fusion.
    auto * attn_input = input(3072);
    auto * wo = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, 3072, 2304);
    matrices.push_back(wo);
    auto * projection = ggml_mul_mat(ctx, wo, attn_input);
    if (!decode_pair && !dependent_v) { save(projection); }
    auto * state_out = input(3*2304);
    auto * previous = ggml_view_3d(ctx, state_out, 3, 2304, 1, 3*4, 3*2304*4, 0);
    auto * row_out = ggml_transpose(ctx, ggml_reshape_3d(ctx, projection, 2304, 1, 1));
    auto * samples = ggml_concat(ctx, previous, row_out, 0);
    auto * updated = ggml_view_3d(ctx, samples, 3, 2304, 1, samples->nb[1], samples->nb[2], sizeof(float));
    save(ggml_cpy(ctx, updated, ggml_view_1d(ctx, state_out, 3*2304, 0)));
    auto * filtered = ggml_reshape_2d(ctx, ggml_ssm_conv(ctx, samples, input(4, 2304)), 2304, 1);
    auto * post = ggml_scale(ctx, ggml_add(ctx, projection, filtered), 0.4472136f);
    auto * attn_out = dependent_v ? ggml_add(ctx, input(2304), post) : post;
    save(attn_out);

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
    for (auto * w : matrices) {
        std::vector<ggml_bf16_t> data(ggml_nelements(w));
        for (auto & f : data) {
            state = state*1664525u + 1013904223u;
            f = ggml_fp32_to_bf16(float(int(state >> 16) - 32768)/32768.f);
        }
        ggml_backend_tensor_set(w, data.data(), 0, ggml_nbytes(w));
    }
    void * attn_storage = attn_out->data;
    if (!decode_pair && dependent_v) { attn_out->data = attn_input->data; }
    void * conv_storage = result->data;
    result->data = dependent_v ? result->src[0]->data : current->data;
    void * original = value->data;
    if (dependent_v) { value->data = key_input->data; }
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
    attn_out->data = attn_storage;
    result->data = conv_storage;
    value->data = original;
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
}

int main(int argc, char ** argv) {
    if (argc != 2) { return 1; }
    auto * file = fopen(argv[1], "wb");
    auto gpu = ggml_backend_cuda_init(0);
    GGML_ASSERT(file && gpu);
    for (bool decode_pair : {false, true}) {
        probe(gpu, file, false, 10, decode_pair);
        probe(gpu, file, true, 127, decode_pair);
    }
    ggml_backend_free(gpu);
    return fclose(file);
}
