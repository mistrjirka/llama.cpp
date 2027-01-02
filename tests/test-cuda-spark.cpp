// Standalone CUDA regression for GA10x draft verification.
// Run with GGML_CUDA_SPARK_Q8=1 and repeat with 0 for the generic path.
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "ggml.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

static bool check(ggml_backend_t be, int nk, int nq, int d, int h, int hk, ggml_type type, int slots = 1) {
    auto * ctx = ggml_init({ 8 * 1024 * 1024, nullptr, true });
    auto * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d, h, nq, slots);
    auto * k = ggml_new_tensor_4d(ctx, type, d, hk, nk, slots);
    auto * v = ggml_new_tensor_4d(ctx, type, d, hk, nk, slots);
    auto * mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, nk, nq, 1, slots);
    auto permute = [ctx](ggml_tensor * t) { return ggml_permute(ctx, t, 0, 2, 1, 3); };
    const float scale = 1.f/std::sqrt(float(d));
    auto * out = ggml_flash_attn_ext(ctx, permute(q), permute(k), permute(v), mask, scale, 0, 0);
    ggml_prec_set_acc(out, GGML_PREC_F32);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    auto * buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    GGML_ASSERT(buf);

    // Repeated rows keep the independent FP64 reference inexpensive even at 140k.
    constexpr int period = 251;
    std::mt19937 gen(791);
    std::normal_distribution<float> normal;
    auto randomize = [&](std::vector<float> & x) {
        for (auto & a : x) { a = normal(gen); }
    };
    std::vector<float> queries(d*h*nq*slots), output(d*h*nq*slots);
    randomize(queries);
    ggml_backend_tensor_set(q, queries.data(), 0, ggml_nbytes(q));
    auto upload = [&](ggml_tensor * t) {
        std::vector<float> data(d*hk*period);
        randomize(data);
        const size_t bytes = ggml_row_size(type, d)*hk*period;
        std::vector<unsigned char> packed(bytes);
        ggml_quantize_chunk(type, data.data(), packed.data(), 0, period*hk, d, nullptr);
        ggml_get_type_traits(type)->to_float(packed.data(), data.data(), data.size());
        for (size_t offset = 0; offset < ggml_nbytes(t); offset += bytes) {
            ggml_backend_tensor_set(t, packed.data(), offset, std::min(bytes, ggml_nbytes(t)-offset));
        }
        return data;
    };
    const auto keys = upload(k);
    const auto values = upload(v);
    std::vector<ggml_fp16_t> masks(nk*nq*slots);
    std::vector<int> counts(period*nq*slots);
    for (int t = 0; t < nq*slots; ++t) {
        for (int i = 0; i < nk; ++i) {
            // Include partial tails and fully masked partitions.
            const bool visible = i < nk-17-nq+t && (t != 0 || i < 69) && (t != 1 || i%11 != 0);
            masks[t*nk+i] = visible ? 0 : 0xfc00;
            counts[t*period+((t/nq)*nk+i)%period] += visible;
        }
    }
    ggml_backend_tensor_set(mask, masks.data(), 0, ggml_nbytes(mask));
    auto compute = [&]() { GGML_ASSERT(ggml_backend_graph_compute(be, graph) == GGML_STATUS_SUCCESS); };
    compute();
    compute();
    auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < 20; ++i) { compute(); }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now()-start).count()/20;
    ggml_backend_tensor_get(out, output.data(), 0, ggml_nbytes(out));
    double err = 0, sum2 = 0, ref2 = 0;
    for (int row = 0; row < h*nq*slots; ++row) {
        std::vector<double> sum(d);
        double total = 0;
        for (int j = 0; j < period; ++j) {
            const int pos = (j*hk + (row%h)/(h/hk))*d;
            double dot = 0;
            for (int x = 0; x < d; ++x) { dot += double(queries[row*d+x])*keys[pos+x]; }
            const double w = std::exp(dot*scale)*counts[(row/h)*period+j];
            total += w;
            for (int x = 0; x < d; ++x) { sum[x] += w*values[pos+x]; }
        }
        for (int x = 0; x < d; ++x) {
            const double ref = sum[x]/total;
            const double delta = output[row*d+x]-ref;
            GGML_ASSERT(std::isfinite(delta));
            err = std::max(err, std::abs(delta));
            sum2 += delta*delta;
            ref2 += ref*ref;
        }
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    std::printf("%s D%d, %d x %d x %d: %.3f ms max %.6f relative %.6f\n",
            ggml_type_name(type), d, nk, nq, slots, ms, err, std::sqrt(sum2/ref2));
    return err < 0.003 && sum2 < 0.003*0.003*ref2;
}

int main() {
    auto * be = ggml_backend_cuda_init(0);
    GGML_ASSERT(be);
    bool ok = true;
    for (int nq : { 4, 8 }) {
        for (int nk : { 8192, 116992, 143360 }) {
            ok &= check(be, nk, nq, 256, 16, 4, GGML_TYPE_Q8_0);
        }
    }
    for (int nq : { 2, 3, 4, 5, 6, 7, 8 }) {
        ok &= check(be, 32768, nq, 256, 16, 4, GGML_TYPE_Q8_0, 2);
    }
    ok &= check(be, 143360, 8, 256, 16, 4, GGML_TYPE_Q8_0, 2);
    ok &= check(be, 16384, 8, 128, 48, 8, GGML_TYPE_Q4_0);
    ok &= check(be, 16384, 1, 128, 32, 2, GGML_TYPE_Q8_0);
    ggml_backend_free(be);
    return ok ? 0 : 1;
}
