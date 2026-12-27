#pragma once

#include <cuda_runtime.h>
#include <math_constants.h>

namespace n2 {
static __device__ __forceinline__ bool better(float u, int i, float v, int j) {
    return u > v || (u == v && i < j);
}

// One warp ranks 128 experts. The bias affects selection only. Normalize the
// eight original sigmoid scores in selection order, breaking ties by index.
static __device__ __forceinline__ void select_routes(const float * raw, const float * bias,
                                                      int * ids, float * weights, int n, float scale) {
    const int t = (blockIdx.x*blockDim.x + threadIdx.x)/32;
    const int lane = threadIdx.x & 31;
    if (t >= n) {
        return;
    }
    float score[4], rank[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int e = lane + 32*i;
        score[i] = 1.0f/(1.0f + expf(-raw[t*128 + e]));
        rank[i] = score[i] + bias[e];
    }
    float selected[8];
    float sum = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        float best = rank[0];
        int e = lane;
#pragma unroll
        for (int j = 1; j < 4; ++j) {
            const int idx = lane + 32*j;
            if (better(rank[j], idx, best, e)) {
                best = rank[j];
                e = idx;
            }
        }
#pragma unroll
        for (int off = 16; off; off >>= 1) {
            const float v = __shfl_xor_sync(0xffffffffu, best, off);
            const int idx = __shfl_xor_sync(0xffffffffu, e, off);
            if (better(v, idx, best, e)) {
                best = v;
                e = idx;
            }
        }
        // Unroll dynamic indexing to keep the four lane candidates in registers.
        float chosen = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (j == e/32) {
                chosen = score[j];
            }
            if (e == lane + 32*j) {
                rank[j] = -CUDART_INF_F;
            }
        }
        const float s = __shfl_sync(0xffffffffu, chosen, e%32);
        sum += s;
        selected[k] = s;
        if (lane == 0) {
            ids[t*8 + k] = e;
        }
    }
    if (lane == 0) {
        const float inv = scale/sum;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            weights[t*8 + k] = selected[k]*inv;
        }
    }
}
} // namespace n2
