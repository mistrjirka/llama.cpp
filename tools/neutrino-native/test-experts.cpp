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
    const int          sizes[] = { 1,   2,   3,   4,   5,   6,   15,  16,  63,  64,   191,  192,  383,
                                   384, 511, 512, 513, 527, 528, 767, 768, 815, 1024, 1025, 1536, 2048 };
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
    auto in = allocate(), out = allocate();
    check(cudaMemcpy(in.get(), x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice));
    std::vector<std::string> hashes;
    for (bool aligned : { false, true }) {
        if (setenv("LLAMA_NEUTRINO_ALIGNED", aligned ? "1" : "0", 1)) {
            return 2;
        }
        n2::GpuExperts experts(data);
        size_t         index = 0;
        for (int layer : { 0, 7, 23 }) {
            for (int n : sizes) {
                const size_t bytes = n * width * sizeof(float);
                check(cudaMemset(out.get(), 255, bytes));
                experts.forward(layer, n, in.get(), out.get());
                check(cudaMemcpy(y.data(), out.get(), bytes, cudaMemcpyDeviceToHost));
                if (!std::all_of(y.begin(), y.begin() + n * width, [](float a) { return std::isfinite(a); })) {
                    throw std::runtime_error("nonfinite expert output");
                }
                auto hash = n2::sha256(y.data(), bytes);
                if (!aligned) {
                    hashes.push_back(hash);
                } else if (hashes.at(index) != hash) {
                    std::fprintf(stderr, "output mismatch at layer %d, batch %d\n", layer, n);
                    return 1;
                }
                ++index;
            }
        }
    }
    std::printf("Matched %zu complete expert outputs\n", hashes.size());
    return 0;
} catch (const std::exception & e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
