// Exercise a complete shuffled write/read and each of the eight transforms.
// With one file argument, read 64x8x128 floats and dump the packed rows
// and their F16 reconstructions in token order to stdout for A/B testing.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"

#include <algorithm>
#include <cstring>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

// Equal scores must select the first token, including ties across warps.
static void check_greedy(ggml_backend_t gpu) {
    constexpr int n = 200058;
    auto * ctx = ggml_init({16u << 20, nullptr, true});
    auto * scores = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, 4);
    auto * ids = ggml_argmax(ctx, scores);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, ids);
    auto buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
    GGML_ASSERT(buf && ggml_backend_supports_op(gpu, ids));
    std::vector<float> data(4*n, -INFINITY);
    data[1] = data[16] = 4;
    data[n+63] = data[n+512] = data[n+1024] = 1;
    data[2*n+923] = data[2*n+1024] = data[3*n-1] = -3;
    ggml_backend_tensor_set(scores, data.data(), 0, ggml_nbytes(scores));
    GGML_ASSERT(ggml_backend_graph_compute(gpu, graph) == GGML_STATUS_SUCCESS);
    int32_t result[4];
    ggml_backend_tensor_get(ids, result, 0, sizeof(result));
    GGML_ASSERT(result[0] == 1 && result[1] == 63 && result[2] == 923 && result[3] == 0);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

static void check_attention(ggml_backend_t gpu, int n, bool dense, int nq = 1, bool dump = false) {
    auto * ctx = ggml_init({16u << 20, nullptr, true});
    auto * k = ggml_new_tensor_3d(ctx, GGML_TYPE_I8, 528, n, 1);
    auto * v = ggml_new_tensor_3d(ctx, GGML_TYPE_I8, 528, n, 1);
    auto * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 128, 24, nq);
    auto * m = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n, nq);
    auto * b = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 33, 24, nq);
    auto * p = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, dense ? n : n+nq, dense ? nq : 1);
    auto * s = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 24);
    ggml_tensor * args[] = { k, v, q, m, b, p, s };
    auto * out = ggml_custom_4d(ctx, GGML_TYPE_F32, 3072, nq, 1, 1, args, 7, nullptr, 1,
                                const_cast<char *>("ggml_internal_n2kv_attention"));
    const float scale = 1.f/std::sqrt(128.f);
    out->op_params[GGML_INTERNAL_OP_PARAMS] = 4;
    out->op_params[GGML_INTERNAL_OP_PARAMS+1] = n;
    std::memcpy(&out->op_params[GGML_INTERNAL_OP_PARAMS+2], &scale, sizeof(scale));
    auto unpack = [&](ggml_tensor * cache) {
        auto * t = ggml_custom_4d(ctx, GGML_TYPE_F16, 128, 8, n, 1, &cache, 1, nullptr, 1,
                                 const_cast<char *>("ggml_internal_n2kv"));
        t->op_params[GGML_INTERNAL_OP_PARAMS] = 4;
        return t;
    };
    auto * key = unpack(k);
    auto * val = unpack(v);
    auto * gf = ggml_new_graph(ctx);
    for (auto * t : {key, val, out}) { ggml_build_forward_expand(gf, t); }
    auto buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
    GGML_ASSERT(buf && ggml_backend_supports_op(gpu, out));
    std::mt19937 rng(482);
    for (auto * t : {k,v}) {
        std::vector<uint16_t> bytes(n*264);
        for (int i = 0; i < n*264; ++i) {
            bytes[i] = i%264 < 256 ? uint16_t(rng()) : ggml_fp32_to_fp16(0.25f+(rng()%200)*0.004f);
        }
        ggml_backend_tensor_set(t, bytes.data(), 0, ggml_nbytes(t));
    }
    std::vector<int> pos(n+nq), indices(n*nq);
    std::vector<ggml_fp16_t> mask(n*nq);
    for (int i = 0; i < n; ++i) {
        pos[i] = i%37 == 0 ? -1 : (i*17)%n;
    }
    for (int t = 0; t < nq; ++t) {
        pos[n+t] = n-1+t;
        for (int i = 0; i < n; ++i) {
            // Different holes per query, a masked tile, fully visible distant keys
            // and an incomplete final warp with a different bias for each query.
            const bool hole = (i+t)%7 == 0 && (i < 512 || i >= n-512);
            mask[t*n+i] = (hole || (i>=128 && i<256)) ? 0xfc00 : 0;
            indices[t*n+i] = pos[i] < 0 ? 32 : std::min(pos[n+t]-pos[i],32);
        }
    }
    if (!dense) { indices = pos; }
    ggml_backend_tensor_set(p, indices.data(), 0, ggml_nbytes(p));
    ggml_backend_tensor_set(m, mask.data(), 0, ggml_nbytes(m));
    auto init = [&](ggml_tensor * t) {
        std::vector<float> z(ggml_nelements(t));
        for (auto & a : z) { a = (int(rng()%2048)-1024)/1024.f; }
        ggml_backend_tensor_set(t, z.data(), 0, ggml_nbytes(t));
        return z;
    };
    auto query = init(q), bias = init(b), sink = init(s);
    GGML_ASSERT(ggml_backend_graph_compute(gpu,gf) == GGML_STATUS_SUCCESS);
    std::vector<float> y(3072*nq);
    ggml_backend_tensor_get(out, y.data(), 0, ggml_nbytes(out));
    if (dump) {
        GGML_ASSERT(fwrite(y.data(), sizeof(float), y.size(), stdout) == y.size());
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return;
    }
    std::vector<ggml_fp16_t> keys(n*1024), values(n*1024);
    ggml_backend_tensor_get(key, keys.data(), 0, ggml_nbytes(key));
    ggml_backend_tensor_get(val, values.data(), 0, ggml_nbytes(val));
    double err = 0, norm = 0;
    for (int h = 0; h < 24*nq; ++h) {
        const int t = h/24;
        double sum = std::exp(sink[h%24]), acc[128] = {};
        for (int i = 0; i < n; ++i) {
            if (mask[t*n+i]) { continue; }
            const int index = i*1024+(h%24/3)*128;
            double dot = 0;
            for (int j = 0; j < 128; ++j) {
                dot += query[h*128+j]*ggml_fp16_to_fp32(keys[index+j]);
            }
            const int bin = pos[i] < 0 ? 32 : std::min(pos[n+t]-pos[i],32);
            const double w = std::exp(dot*scale + bias[h*33+bin]);
            sum += w;
            for (int j = 0; j < 128; ++j) { acc[j] += w*ggml_fp16_to_fp32(values[index+j]); }
        }
        for (int j = 0; j < 128; ++j) {
            const double target = acc[j]/sum;
            const double diff = y[h*128+j]-target;
            norm += target*target;
            err += diff*diff;
        }
    }
    printf("direct attention n=%d dense=%d nq=%d relative error %.6f\n", n, dense, nq, std::sqrt(err/norm));
    // The direct path avoids the intermediate rounding to BF16.
    GGML_ASSERT(err < 0.000025*norm);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

int main(int argc, char ** argv) {
    constexpr int n = 64;
    auto gpu = ggml_backend_cuda_init(0);
    GGML_ASSERT(gpu && argc <= 2);
    // Compare the same probe against two CUDA builds using cmp. Include
    // partial groups, split distance bins and both query schedules.
    if (argc == 2 && std::strcmp(argv[1], "--dump-attention") == 0) {
        for (bool dense : { false, true }) {
            for (int nq = 1; nq <= 9; ++nq) {
                for (int keys : { 31, 128, 4099 }) {
                    check_attention(gpu, keys, dense, nq, true);
                }
            }
            check_attention(gpu, 100063, dense, 1, true);
        }
        ggml_backend_free(gpu);
        return 0;
    }
    auto * ctx = ggml_init({16u << 20, nullptr, true});
    auto * cache = ggml_new_tensor_3d(ctx, GGML_TYPE_I8, 528, n, 1);
    auto * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1024, n);
    auto * idx = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n);
    ggml_tensor * args[] = { x, idx };
    auto * id = const_cast<char *>("ggml_internal_n2kv");
    auto * store = ggml_custom_inplace(ctx, cache, args, 2, nullptr, 1, id);
    auto * load = ggml_custom_4d(ctx, GGML_TYPE_F16, 128, 8, n, 1, &cache, 1, nullptr, 1, id);
    auto * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, store);
    ggml_build_forward_expand(gf, load);
    auto buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
    GGML_ASSERT(buf && ggml_backend_supports_op(gpu, store) && ggml_backend_supports_op(gpu, load));
    std::vector<float> input(n*1024);
    std::vector<int64_t> rows(n);
    std::vector<ggml_fp16_t> result(n*1024);
    std::mt19937 rng(481);
    std::normal_distribution<float> normal;
    for (int i = 0; i < n; ++i) {
        rows[i] = argc == 2 ? i : (i*37+3)%n;
    }
    if (argc == 2) {
        FILE * f = fopen(argv[1], "rb");
        GGML_ASSERT(f && fread(input.data(), sizeof(float), input.size(), f) == input.size());
        fclose(f);
    } else {
        for (size_t i = 1024; i < input.size(); ++i) { input[i] = normal(rng); }
    }
    ggml_backend_tensor_set(x, input.data(), 0, ggml_nbytes(x));
    ggml_backend_tensor_set(idx, rows.data(), 0, ggml_nbytes(idx));
    for (int pass = 0; pass < (argc == 2 ? 1 : 8); ++pass) {
        store->op_params[GGML_INTERNAL_OP_PARAMS] = load->op_params[GGML_INTERNAL_OP_PARAMS] = pass;
        GGML_ASSERT(ggml_backend_graph_compute(gpu, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(load, result.data(), 0, ggml_nbytes(load));
        if (argc == 2) {
            std::vector<uint8_t> bytes(ggml_nbytes(cache));
            ggml_backend_tensor_get(cache, bytes.data(), 0, bytes.size());
            GGML_ASSERT(fwrite(bytes.data(), 1, bytes.size(), stdout) == bytes.size());
            GGML_ASSERT(fwrite(result.data(), 2, result.size(), stdout) == result.size());
            break;
        }
        double sq = 0, norm = 0;
        for (int i = 0; i < n*1024; ++i) {
            const float out = ggml_fp16_to_fp32(result[rows[i/1024]*1024+i%1024]);
            GGML_ASSERT(std::isfinite(out) && (i >= 1024 || out == 0));
            sq += (out-input[i])*(out-input[i]);
            norm += input[i]*input[i];
        }
        printf("pass %d relative error %.6f\n", pass, std::sqrt(sq/norm));
        GGML_ASSERT(sq < .011*norm);
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    if (argc == 1) {
        check_greedy(gpu);
        for (int nq : { 2, 3, 4, 8, 9 }) {
            check_attention(gpu, 4099, false, nq);
            check_attention(gpu, 4099, true, nq);
        }
        for (int n_keys : { 31, 1025, 8192, 100000 }) {
            check_attention(gpu, n_keys, false);
            check_attention(gpu, n_keys, true);
        }
    }
    ggml_backend_free(gpu);
}
