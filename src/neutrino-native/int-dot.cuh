// Small-batch expert paths for SM86. The model's four coefficients
// per state are signed multiples of 1/36. The caller verifies the
// complete codebook round trip before selecting this path.
namespace {
__device__ __forceinline__ uint32_t n2_coefficients(const int * codes, uint32_t state) {
    const uint32_t index = n2_index(state);
    const uint32_t sign = (((index >> 10) & 15u) * 0x10204080u) & 0x80808080u;
    uint32_t neg;
    asm("prmt.b32 %0,%1,0,0xba98;" : "=r"(neg) : "r"(sign));
    const uint32_t raw = codes[(index & 1023) + ((index >> 14) << 10)];

    // Offset binary keeps all four bytes in [1,255]. Independent
    // negations cannot carry across byte boundaries, even for zero.
    return ((raw ^ neg) + (sign >> 7)) ^ 0x80808080u;
}

struct n2_quant_input {
    int high[576];
    int low[576];
    float scale;
};

static_assert(9 * 8 * sizeof(n2_quant_input) <= n2_decode_workspace);

// Keep the nearest signed byte plus a second byte for the residual.
// A rounding error is at most 0.5, so a factor of 254 fits in int8.
template<int C>
__global__ void pack_expert_input(const float * x, n2_quant_input * out) {
    constexpr int threads = 192;
    constexpr int chunks = C / threads;
    const int row = blockIdx.x, tid = threadIdx.x;
    float values[chunks];
    float maximum = 0.f;
#pragma unroll
    for (int j = 0; j < chunks; ++j) {
        values[j] = x[row*C + j*threads + tid];
        maximum = fmaxf(maximum, fabsf(values[j]));
    }
    __shared__ float maxima[threads / 32];
    for (int d = 16; d; d >>= 1) {
        maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, d));
    }
    if ((tid & 31) == 0) {
        maxima[tid / 32] = maximum;
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < threads / 32; ++j) {
        maximum = fmaxf(maximum, maxima[j]);
    }
    if (tid == 0) {
        out[row].scale = maximum / (127.f * 36.f);
    }
    const float inv = maximum > 0.f ? 127.f / maximum : 0.f;
#pragma unroll
    for (int j = 0; j < chunks; ++j) {
        const float u = values[j]*inv;
        const int hi = __float2int_rn(u);
        reinterpret_cast<signed char *>(out[row].high)[j*threads + tid] = (signed char) hi;
        const int lo = __float2int_rn((u - hi) * 254.f);
        reinterpret_cast<signed char *>(out[row].low)[j*threads + tid] = (signed char) lo;
    }
}

template<int C, int F, int W>
__global__ void int_expert_rows(const uint8_t * __restrict__ packed,
                                const int64_t * __restrict__ offsets,
                                const int8_t * __restrict__ rates,
                                const __half * __restrict__ alpha,
                                const int * __restrict__ codes,
                                const n2_quant_input * __restrict__ input,
                                const int * __restrict__ ids, float * __restrict__ y) {
    constexpr int tiles = C / 576, rows = 2304;
    static_assert(rows % (F*W) == 0);
    const int lane = threadIdx.x & 31;
    const int row = (blockIdx.x * W + threadIdx.x / 32) * F;
    const int route = blockIdx.y, e = ids[route], rate = rates[e], words = (18*rate + 5)/4;
    const auto * rp = reinterpret_cast<const uint32_t *>(packed + offsets[e]) + row * tiles * words;
    const auto & a = input[C == 2304 ? route/8 : route];
    // Even the largest dot fits in int32 (2304 * 127 * 127).
    int hi[F] = {}, lo[F] = {};
    // Three successive 16-bit states span 16 + 2*rate <= 32 bits.
    // Decode them from the same window. Each packed tile has 144
    // states, so a group of three never crosses a tile boundary.
    static_assert(C % (32*3*4) == 0);
#pragma unroll 1
    for (int group = lane; group < C/12; group += 32) {
        const int tile = group/48, local = 3*(group%48);
        const int bit = (local + 1)*rate;
        const uint32_t * start = rp + tile*words + (bit >> 5);
        int x[3], r[3];
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            x[i] = a.high[3*group+i];
            r[i] = a.low[3*group+i];
        }
#pragma unroll
        for (int j = 0; j < F; ++j) {
            const uint32_t * p = start + j*tiles*words;
#if __CUDA_ARCH__ == 860
            const uint32_t window = __funnelshift_l(__ldcs(p+1), __ldcs(p), bit & 31);
#else
            const uint32_t window = __funnelshift_l(p[1], p[0], bit & 31);
#endif
#pragma unroll
            for (int i = 0; i < 3; ++i) {
                const uint32_t state = (window << (rate*i)) >> 16;
                const int v = n2_coefficients(codes, state);
#if __CUDA_ARCH__ >= 610
                hi[j] = __dp4a(v, x[i], hi[j]);
                lo[j] = __dp4a(v, r[i], lo[j]);
#else
                // A mixed build can contain PTX targeting pre-DP4A devices.
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int w = int8_t(uint32_t(v) >> (8*k));
                    hi[j] += w * int8_t(uint32_t(x[i]) >> (8*k));
                    lo[j] += w * int8_t(uint32_t(r[i]) >> (8*k));
                }
#endif
            }
        }
    }
#pragma unroll
    for (int j = 0; j < F; ++j) {
#if __CUDA_ARCH__ >= 800
        const int h = __reduce_add_sync(0xffffffffu, hi[j]);
        const int l = __reduce_add_sync(0xffffffffu, lo[j]);
#else
        int h = hi[j], l = lo[j];
        for (int d = 16; d; d >>= 1) {
            h += __shfl_down_sync(0xffffffffu, h, d);
            l += __shfl_down_sync(0xffffffffu, l, d);
        }
#endif
        if (lane == 0) {
            y[route*rows + row+j] = (float(h) + float(l)*(1.f/254.f)) *
                (a.scale * __half2float(alpha[e*rows + row+j]));
        }
    }
}

template<int C, int F, int W>
int run_int_expert(const void * packed, const void * offsets, const void * rates, const void * alpha,
                   const void * codes, const void * x, const void * ids, void * y, int routes, void * workspace,
                   cudaStream_t stream) {
    auto input = static_cast<n2_quant_input *>(workspace);
    // Gate and up share a vector per token. Down uses one per route.
    pack_expert_input<C><<<C == 2304 ? routes/8 : routes, 192, 0, stream>>>((const float *) x, input);
    auto rc = cudaGetLastError();
    if (rc != cudaSuccess) {
        return int(rc);
    }
    int_expert_rows<C,F,W><<<dim3(2304/(F*W), routes), 32*W, 0, stream>>>(
        (const uint8_t *) packed, (const int64_t *) offsets, (const int8_t *) rates, (const __half *) alpha,
        (const int *) codes, input, (const int *) ids, (float *) y);
    return int(cudaGetLastError());
}
// Count previous uses of each expert. Every third occurrence starts a
// group of at most three. Keep route indices so rejected draft rows never
// affect the reduction of an earlier token.
struct n2_group {
    int route[3], count;
};

__global__ void group_drafts(const int * ids, int routes, n2_group * groups) {
    const int i = threadIdx.x;
    if (i >= routes) { return; }
    const int expert = ids[i];
    int prior = 0;
    for (int j = 0; j < i; ++j) { prior += ids[j] == expert; }
    n2_group g = {};
    if (prior % 3 == 0) {
        for (int j = i; j < routes && g.count < 3; ++j) {
            if (ids[j] == expert) { g.route[g.count++] = j; }
        }
    }
    groups[i] = g;
}

// The compact dictionary contains four byte rotations of one 4 KiB
// table. Stage just that table and the 1 KiB scalar alphabet per CTA.
// Rotate in registers and reuse the exact same BF16 coefficients for
// all tokens that selected this expert.
template<int batch, int F>
__device__ __forceinline__ void apply_group(
        const uint8_t * packed, const int64_t * offsets, const int8_t * rates, const __half * alpha,
        const uint32_t * words, const float * values, const float * x, const int * ids, float * y,
        int cols, const n2_group & group) {
    constexpr int rows = 2304;
    const int lane = threadIdx.x & 31;
    const int row = (blockIdx.x * (blockDim.x/32) + threadIdx.x/32)*F;
    const int e = ids[blockIdx.y], rate = rates[e], tiles = cols/576, stride = (18*rate+5)/4;
    const auto * rp = reinterpret_cast<const uint32_t *>(packed+offsets[e]) + row*tiles*stride;
    float scales[F], acc[batch][F] = {};
#pragma unroll
    for (int j = 0; j < F; ++j) { scales[j] = __half2float(alpha[e*rows+row+j]); }
#pragma unroll 1
    for (int t = lane; t < tiles*144; t += 32) {
        float4 input[batch];
#pragma unroll
        for (int b = 0; b < batch; ++b) {
            const int r = group.route[b];
            input[b] = reinterpret_cast<const float4 *>(x)[(cols == rows ? r/8 : r)*(cols/4)+t];
        }
#pragma unroll
        for (int j = 0; j < F; ++j) {
            const unsigned state = aligned_state<true>(rp + (t/144 + j*tiles)*stride, t%144, rate);
            const unsigned index = n2_index(state), z = words[index & 1023];
            const unsigned signs = (((index >> 10) & 15u)*0x10204080u) & 0x80808080u;
            const unsigned v = __funnelshift_r(z, z, (index >> 14)*8) ^ signs;
            const float s = scales[j];
            const float2 a = __bfloat1622float2(__floats2bfloat162_rn(values[v&255u]*s, values[(v>>8)&255u]*s));
            const float2 b = __bfloat1622float2(__floats2bfloat162_rn(values[(v>>16)&255u]*s, values[v>>24]*s));
#pragma unroll
            for (int k = 0; k < batch; ++k) {
                acc[k][j] = fmaf(a.x, input[k].x, acc[k][j]);
                acc[k][j] = fmaf(a.y, input[k].y, acc[k][j]);
                acc[k][j] = fmaf(b.x, input[k].z, acc[k][j]);
                acc[k][j] = fmaf(b.y, input[k].w, acc[k][j]);
            }
        }
    }
#pragma unroll
    for (int k = 0; k < batch; ++k) {
#pragma unroll
        for (int j = 0; j < F; ++j) {
            for (int d = 16; d; d >>= 1) {
                acc[k][j] += __shfl_down_sync(0xffffffffu, acc[k][j], d);
            }
            if (!lane) { y[group.route[k]*rows+row+j] = acc[k][j]; }
        }
    }
}

template<bool multiple, int F>
__global__ void exact_rows(const uint8_t * packed, const int64_t * offsets, const int8_t * rates,
                           const __half * alpha, const uint32_t * codes, const float * table,
                           const float * x, const int * ids, float * y, int cols, const n2_group * groups) {
    const n2_group g = multiple ? groups[blockIdx.y] : n2_group{{int(blockIdx.y),0,0},1};
    if (!g.count) { return; }
    __shared__ float values[256];
    __shared__ uint32_t words[1024];
    values[threadIdx.x] = table[threadIdx.x];
#pragma unroll
    for (int j = 0; j < 4; ++j) { words[j*256+threadIdx.x] = codes[j*256+threadIdx.x]; }
    __syncthreads();
    if (g.count == 1) {
        apply_group<1,F>(packed, offsets, rates, alpha, words, values, x, ids, y, cols, g);
    } else if (g.count == 2) {
        apply_group<2,F>(packed, offsets, rates, alpha, words, values, x, ids, y, cols, g);
    } else {
        apply_group<3,F>(packed, offsets, rates, alpha, words, values, x, ids, y, cols, g);
    }
}
} // namespace

extern "C" int n2_int_expert(const void * packed, const void * offsets, const void * rates,
                              const void * alpha, const void * codes, const void * dict, const void * x, const void * ids,
                              void * y, int cols, int routes, n2_decode_mode mode, void * workspace, void * stream) {
    if (mode == n2_decode_mode::exact) {
        auto * groups = static_cast<n2_group *>(workspace);
        auto s = (cudaStream_t) stream;
        if (routes > 8 && cols == 2304) {
            group_drafts<<<1, 96, 0, s>>>((const int *) ids, routes, groups);
            auto rc = cudaGetLastError();
            if (rc != cudaSuccess) { return int(rc); }
        }
        // Gate/up and down have the same expert order.
        const auto kernel = routes == 8 ? exact_rows<false,6> : exact_rows<true,4>;
        kernel<<<dim3(routes == 8 ? 48 : 72, routes), 256, 0, s>>>(
            (const uint8_t *) packed, (const int64_t *) offsets, (const int8_t *) rates, (const __half *) alpha,
            (const uint32_t *) codes, (const float *) dict, (const float *) x, (const int *) ids, (float *) y, cols, groups);
        return int(cudaGetLastError());
    }
    if (mode != n2_decode_mode::int8 || routes < 8 || routes > 72 || routes%8) { return int(cudaErrorInvalidValue); }
    const auto kernel = cols == 2304 ? run_int_expert<2304,6,4> : run_int_expert<1152,3,6>;
    return kernel(packed, offsets, rates, alpha, codes, x, ids, y, routes, workspace, (cudaStream_t) stream);
}
