// Compare complete expert layers across dispatch boundaries on an actual checkpoint.
#include "native_gpu.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

static void check(cudaError_t status) {
    if (status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(status));
    }
}

int main(int argc, char ** argv) try {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s DATA_DIR\n", argv[0]);
        return 2;
    }
    const std::string dir = argv[1];
    n2::ModelData     data(dir + "/neutrino-2-server.weights", dir + "/native-numeric-data.pack");
    data.release_backbone();
    const int          sizes[] = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 30, 63, 64,
                                   127, 128, 129, 191, 192, 223, 257, 383, 384,
                                   511, 512, 513, 527, 528, 767, 768, 815, 1024, 1025, 1535, 1536, 1537, 2048 };
    constexpr size_t   width   = 2304;
    std::vector<float> x(2048 * width), y(x.size());
    std::mt19937       rng(1701);
    for (auto & v : x) {
        v = (int(rng() % 2049) - 1024) / 512.f;
    }
    // Force repeated routes in addition to those selected for distinct tokens.
    std::copy_n(x.data(), width, x.data() + width);
    auto allocate = [&]() {
        float * p = nullptr;
        check(cudaMalloc(&p, x.size() * sizeof(float)));
        return std::unique_ptr<float, decltype(&cudaFree)>(p, &cudaFree);
    };
    auto                     in = allocate(), out = allocate();
    std::vector<std::string> hashes;
    for (bool aligned : { false, true }) {
        if (setenv("LLAMA_NEUTRINO_ALIGNED", aligned ? "1" : "0", 1)) {
            return 2;
        }
        n2::GpuExperts experts(data);
        size_t         index   = 0;
        auto           compare = [&](int layer, int n) {
            const size_t bytes = n * width * sizeof(float);
            check(cudaMemset(out.get(), 255, bytes));
            check(cudaStreamSynchronize(nullptr));
            experts.forward(layer, n, in.get(), out.get());
            check(cudaMemcpy(y.data(), out.get(), bytes, cudaMemcpyDeviceToHost));
            if (!std::all_of(y.begin(), y.begin() + n * width, [](float a) { return std::isfinite(a); })) {
                std::fprintf(stderr, "aligned %d layer %d batch %d test %zu\n", aligned, layer, n, index);
                throw std::runtime_error("nonfinite expert output");
            }
            auto hash = n2::sha256(y.data(), bytes);
            if (!aligned) {
                hashes.push_back(hash);
            } else if (hashes.at(index) != hash) {
                std::fprintf(stderr, "output mismatch at layer %d, batch %d\n", layer, n);
                throw std::runtime_error("expert comparison failed");
            }
            ++index;
        };
        check(cudaMemcpy(in.get(), x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice));
        for (int layer : { 0, 7, 23 }) {
            for (int n : sizes) {
                compare(layer, n);
            }
        }
        // Identical tokens choose the same eight experts. With a 2048-token
        // expert batch, force eight complete 192-route tiles and test each
        // smaller kernel at the precise upper and lower boundaries.
        std::vector<float> repeated(x.size());
        for (size_t offset = 0; offset < repeated.size(); offset += width) {
            std::copy_n(x.data(), width, repeated.data() + offset);
        }
        check(cudaMemcpy(in.get(), repeated.data(), repeated.size() * sizeof(float), cudaMemcpyHostToDevice));
        for (int n = 2; n <= 15; ++n) { compare(0, n); }
        for (int extra : { 0, 31, 32, 33, 64, 65, 128, 129, 191, 192, 193 }) {
            compare(0, 1536 + extra);
        }
    }
    std::printf("Matched %zu complete expert outputs\n", hashes.size());

    // Single-token INT8 uses the joint selector and rotation and the shared
    // coefficient table. Compare every row against the separate kernels
    // used for multi-token verification, with identical router arithmetic.
    if (setenv("LLAMA_NEUTRINO_DECODE", "int8", 1)) {
        return 2;
    }
    n2::GpuExperts experts(data);
    if (!experts.enable_serial_router()) {
        throw std::runtime_error("serial router unavailable");
    }
    constexpr int batch = 9;
    std::vector<float> single(batch*width);
    std::fill_n(x.data() + (batch-1)*width, width, 0.0f);
    check(cudaMemcpy(in.get(), x.data(), single.size()*sizeof(float), cudaMemcpyHostToDevice));
    for (int layer = 0; layer < int(data.layers.size()); ++layer) {
        for (int i = 0; i < batch; ++i) {
            experts.forward(layer, 1, in.get() + i*width, out.get() + i*width);
        }
        check(cudaMemcpy(single.data(), out.get(), single.size()*sizeof(float), cudaMemcpyDeviceToHost));
        if (!std::all_of(single.begin(), single.end(), [](float v) { return std::isfinite(v); })) {
            throw std::runtime_error("nonfinite INT8 output");
        }
        for (int n = 2; n <= batch; ++n) {
            const size_t bytes = n*width*sizeof(float);
            check(cudaMemset(out.get(), 255, bytes));
            check(cudaStreamSynchronize(nullptr));
            experts.forward(layer, n, in.get(), out.get());
            check(cudaMemcpy(y.data(), out.get(), bytes, cudaMemcpyDeviceToHost));
            if (std::memcmp(y.data(), single.data(), bytes) != 0) {
                std::fprintf(stderr, "INT8 output mismatch at layer %d, batch %d\n", layer, n);
                throw std::runtime_error("single-token expert comparison failed");
            }
        }
    }
    std::printf("Matched single-token INT8 experts across %zu layers and batch sizes 2 through 9\n", data.layers.size());
    return 0;
} catch (const std::exception & e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
