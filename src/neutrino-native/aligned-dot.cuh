// Lossless aligned version of the circular trellis. Each tile starts with
// a copy of the last 16 bits. One guard word at bank end permits a two-word
// load even when the selected bits fit entirely in the first word.
namespace {
template<bool stream = false>
__device__ __forceinline__ unsigned aligned_state(const uint32_t * p, int t, int rate) {
    int bit = (t + 1) * rate;
    p += bit >> 5;
#if __CUDA_ARCH__ == 860
    // Decode streams through the packed bank once. Avoid displacing the
    // repeatedly used 1 KiB table with the two overlapping input words.
    if constexpr (stream) {
        return __funnelshift_l(__ldcs(p + 1), __ldcs(p), bit & 31) >> 16;
    }
#endif
    return __funnelshift_l(p[1], p[0], bit & 31) >> 16;
}

__device__ __forceinline__ float decode_value(const float * p) {
#if __CUDA_ARCH__ == 860 && CUDART_VERSION >= 11040
    float value;
    asm("ld.global.L1::evict_last.f32 %0, [%1];" : "=f"(value) : "l"(p));
    return value;
#else
    return *p;
#endif
}

// Eight unique experts per token. For at most five tokens, only the first
// route for each expert launches work. Reuse its weights in register order.
struct List {
    int count, idx[5];
};

__global__ void collect(const int * ids, int n, List * lists) {
    int i = threadIdx.x;
    if (i >= n) {
        return;
    }
    List l = {};
    int  e = ids[i];
    for (int j = 0; j < n; j++) {
        if (ids[j] == e && l.count < 5) {
            l.idx[l.count++] = j;
        }
    }
    if (l.idx[0] != i) {
        l.count = 0;
    }
    lists[i] = l;
}

template <int F>
__device__ __forceinline__ void shared_dot(const uint8_t * __restrict__ packed,
                                           const int64_t * __restrict__ offsets,
                                           const int8_t * __restrict__ rates,
                                           const __half * __restrict__ alpha,
                                           const uint32_t * __restrict__ codes,
                                           const float * __restrict__ table,
                                           const float * __restrict__ x,
                                           const int * __restrict__ ids,
                                           float * __restrict__ y,
                                           int          rows,
                                           int          cols,
                                           const List & list) {
    int          lane = threadIdx.x & 31, row = blockIdx.x * 16 + threadIdx.x / 32, route = blockIdx.y;
    int          e = ids[route], rate = rates[e], tiles = cols / 576, words = (18 * rate + 5) / 4;
    float        scale  = __half2float(alpha[int64_t(e) * rows + row]);
    const auto * rp     = reinterpret_cast<const uint32_t *>(packed + offsets[e]) + row * tiles * words;
    float        acc[F] = {};
    for (int t = lane; t < tiles * 144; t += 32) {
        int      tile = t / 144, local = t % 144;
        uint32_t v = codes[aligned_state(rp + tile * words, local, rate)];
        float2   u = __bfloat1622float2(__floats2bfloat162_rn(table[v & 255u] * scale, table[(v >> 8) & 255u] * scale));
        float2   w = __bfloat1622float2(__floats2bfloat162_rn(table[(v >> 16) & 255u] * scale, table[v >> 24] * scale));
#pragma unroll
        for (int j = 0; j < F; j++) {
            float4 f =
                reinterpret_cast<const float4 *>(x)[(cols == 2304 ? list.idx[j] / 8 : list.idx[j]) * (cols / 4) + t];
            acc[j] = fmaf(u.x, f.x, acc[j]);
            acc[j] = fmaf(u.y, f.y, acc[j]);
            acc[j] = fmaf(w.x, f.z, acc[j]);
            acc[j] = fmaf(w.y, f.w, acc[j]);
        }
    }
#pragma unroll
    for (int j = 0; j < F; j++) {
        for (int off = 16; off; off >>= 1) {
            acc[j] += __shfl_down_sync(0xffffffffu, acc[j], off);
        }
        if (lane == 0) {
            y[(list.idx[j]) * rows + row] = acc[j];
        }
    }
}

__global__ void fused(const uint8_t *  packed,
                      const int64_t *  offsets,
                      const int8_t *   rates,
                      const __half *   alpha,
                      const uint32_t * codes,
                      const float *    table,
                      const float *    x,
                      const int *      ids,
                      float *          y,
                      int              rows,
                      int              cols,
                      const List *     lists) {
    List l;
    if (lists) {
        l = lists[blockIdx.y];
    } else {
        l.count  = 1;
        l.idx[0] = blockIdx.y;
    }
#define FUSE(Q)                                                                               \
    case Q:                                                                                   \
        shared_dot<Q>(packed, offsets, rates, alpha, codes, table, x, ids, y, rows, cols, l); \
        break;
    switch (l.count) { FUSE(1) FUSE(2) FUSE(3) FUSE(4) FUSE(5) }
#undef FUSE
}

// Replicate the four sign bits into the high bit of each byte.
__device__ __forceinline__ uint32_t n2_exact_indices(const uint32_t * codes, uint32_t state) {
    const uint32_t index = n2_index(state);
    const uint32_t sign = (((index >> 10) & 15u) * 0x10204080u) & 0x80808080u;
    return codes[(index & 1023) + ((index >> 14) << 10)] ^ sign;
}

// Each warp applies the same rotated input to six independent rows.
// Keep the original FMA sequence and warp reduction for every row.
template<bool compact = false>
__global__ void decode_rows(const uint8_t * __restrict__ packed,
                            const int64_t * __restrict__ offsets,
                            const int8_t * __restrict__ rates,
                            const __half * __restrict__ alpha,
                            const uint32_t * __restrict__ codes,
                            const float * __restrict__ table,
                            const float * __restrict__ x,
                            const int * __restrict__ ids,
                            float * __restrict__ y,
                            int cols) {
    constexpr int F = 6, W = 16, rows = 2304;
    int           lane = threadIdx.x & 31, row = (blockIdx.x * W + threadIdx.x / 32) * F, route = blockIdx.y;
    int           e = ids[route], rate = rates[e], tiles = cols / 576, words = (18 * rate + 5) / 4;
    float         scales[F];
#pragma unroll
    for (int j = 0; j < F; j++) {
        scales[j] = __half2float(alpha[e * rows + row + j]);
    }
    const auto *   rp     = reinterpret_cast<const uint32_t *>(packed + offsets[e]) + row * tiles * words;
    float          acc[F] = {};
    const float4 * xp     = reinterpret_cast<const float4 *>(x) + (cols == 2304 ? route / 8 : route) * (cols / 4);
    const float *  lut    = table;
#pragma unroll 1
    for (int t = lane; t < tiles * 144; t += 32) {
        int    tile = t / 144, local = t % 144;
        float4 f = xp[t];
#pragma unroll
        for (int j = 0; j < F; j++) {
            const uint32_t state = aligned_state<true>(rp + (tile + j * tiles) * words, local, rate);
            uint32_t v = compact ? n2_exact_indices(codes, state) : codes[state];
            float scale = scales[j];
            float2 u = __bfloat1622float2(__floats2bfloat162_rn(
                decode_value(lut + (v & 255u)) * scale, decode_value(lut + ((v >> 8) & 255u)) * scale));
            float2 w = __bfloat1622float2(__floats2bfloat162_rn(
                decode_value(lut + ((v >> 16) & 255u)) * scale, decode_value(lut + (v >> 24)) * scale));
            acc[j]     = fmaf(u.x, f.x, acc[j]);
            acc[j]     = fmaf(u.y, f.y, acc[j]);
            acc[j]     = fmaf(w.x, f.z, acc[j]);
            acc[j]     = fmaf(w.y, f.w, acc[j]);
        }
    }
#pragma unroll
    for (int j = 0; j < F; j++) {
        for (int off = 16; off; off >>= 1) {
            acc[j] += __shfl_down_sync(0xffffffffu, acc[j], off);
        }
        if (lane == 0) {
            y[route * rows + row + j] = acc[j];
        }
    }
}

template <int N, int M, int K, int RM, int RN, int Low = 0>
__global__ void prefill_dot(const uint8_t *    packed,
                            const int64_t *    offsets,
                            const int8_t *     rates,
                            const __half *     alpha,
                            const uint32_t *   codes,
                            const float *      table,
                            const uint4 *      input,
                            float *            output,
                            const int *        lists,
                            const RouteGroup * groups,
                            const int *        count,
                            int                cols,
                            int                routes) {
#if __CUDA_ARCH__ >= 800
    using namespace nvcuda;
    if (blockIdx.y >= *count) {
        return;
    }
    const auto g = groups[blockIdx.y];
    if (g.count <= Low || g.count > N) {
        return;
    }

    static_assert(N % (16 * RN) == 0 && M % (16 * RM) == 0 && 2304 % M == 0 && 1152 % K == 0);
    int          row = blockIdx.x * M, tid = threadIdx.x, warp = tid / 32;
    int          wm = warp / (N / (16 * RN)), wn = warp % (N / (16 * RN));
    int          rate = rates[g.expert], words = (rate * 18 + 5) / 4;
    const auto * bank = reinterpret_cast<const uint32_t *>(packed + offsets[g.expert]);
    __shared__ __align__(32) __nv_bfloat16 A[M * K], B[N * K];

    // The last barrier ends the lifetime of packed weights before the
    // same shared memory is used to scatter the output fragments.
    union __align__(32) TileStorage {
        uint32_t words[N >= 64 ? M * 37 + 1 : 1];
        float    y[M * N / (RM * RN)];
    };

    __shared__ TileStorage scratch;
    __shared__ float       dict[256];
    __shared__ int         ids[N];
    for (int i = tid; i < 256; i += blockDim.x) {
        dict[i] = table[i];
    }
    for (int q = tid; q < N; q += blockDim.x) {
        ids[q] = q < g.count ? lists[g.expert * routes + g.start + q] : -1;
    }
    __syncthreads();
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> fa[RM];
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> fb[RN];
    wmma::fragment<wmma::accumulator, 16, 16, 16, float>                       acc[RM][RN];
#    pragma unroll
    for (int i = 0; i < RM; ++i) {
#    pragma unroll
        for (int j = 0; j < RN; ++j) {
            wmma::fill_fragment(acc[i][j], 0.f);
        }
    }
    static_assert(K == 16);
    auto accumulate = [&]() {
        constexpr int z = 0;
#    pragma unroll
        for (int i = 0; i < RM; i++) {
            wmma::load_matrix_sync(fa[i], A + (wm * RM + i) * 16 * K + z, K);
        }
#    pragma unroll
        for (int j = 0; j < RN; j++) {
            wmma::load_matrix_sync(fb[j], B + (wn * RN + j) * 16 * K + z, K);
        }
#    pragma unroll
        for (int i = 0; i < RM; i++) {
#    pragma unroll
            for (int j = 0; j < RN; j++) {
                wmma::mma_sync(acc[i][j], fa[i], fb[j], acc[i][j]);
            }
        }
    };
    if constexpr (N >= 64) {
        constexpr int threads = M * N / (8 * RM * RN);
        constexpr int Areg = M * 4 / threads, Breg = N * 2 / threads;
        static_assert(threads * Areg == M * 4 && threads * Breg == N * 2);
        float scales[Areg];
        int   srcs[Breg];
#    pragma unroll
        for (int i = 0; i < Areg; i++) {
            int r     = row + (tid + threads * i) / 4;
            scales[i] = __half2float(alpha[g.expert * 2304 + r]);
        }
#    pragma unroll
        for (int i = 0; i < Breg; i++) {
            int r   = ids[(tid + threads * i) / 2];
            srcs[i] = r < 0 ? -1 : (cols == 2304 ? r / 8 : r) * (cols / 8) + (tid % 2);
        }
        auto cache = scratch.words;
        // Look up one K step ahead, so the irregular codebook read overlaps
        // the current tensor-core products. k is local to this 576-value tile.
        auto fetch = [&](int k, unsigned * code) {
            int bit  = (k / 4 + (tid % 4) + 1) * rate;
            int word = bit >> 5;
#    pragma unroll
            for (int i = 0; i < Areg; i++) {
                auto     p     = cache + ((tid + threads * i) / 4) * words + word;
                unsigned state = __funnelshift_l(p[1], p[0], bit & 31) >> 16;
                code[i]        = codes[state];
            }
        };
        // Stage each compressed row once instead of rereading overlapping
        // words from global memory for each of the 36 matrix products.
        for (int tile = 0; tile < cols / 576; tile++) {
            __syncthreads();
            for (int t = tid; t < M * words; t += threads) {
                int r = t / words, w = t - r * words;
                cache[t] = bank[((row + r) * (cols / 576) + tile) * words + w];
            }
            if (tid == 0) {
                cache[M * words] = 0;
            }
            __syncthreads();

            unsigned ahead[Areg];
            fetch(0, ahead);
            for (int k = 0; k < 576; k += K) {
#    pragma unroll
                for (int j = 0; j < Breg; j++) {
                    int  i   = tid + j * threads;
                    int  src = srcs[j];
                    auto dst = reinterpret_cast<uint4 *>(B) + i;
                    auto p   = input + (src < 0 ? 0 : src) + k / 8 + tile * 72;
                    // A padded route copies zero bytes from a valid address.
                    asm volatile(
                        "cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"((unsigned) __cvta_generic_to_shared(dst)),
                        "l"(p), "r"(src < 0 ? 0 : 16)
                        : "memory");
                }
                unsigned next[Areg];
                fetch(k + K == 576 ? 0 : k + K, next);
#    pragma unroll
                for (int j = 0; j < Areg; j++) {
                    int      i     = tid + j * threads;
                    unsigned c     = ahead[j];
                    float    scale = scales[j];
                    auto     a     = reinterpret_cast<__nv_bfloat162 *>(A);
                    a[2 * i]       = __floats2bfloat162_rn(dict[c & 255] * scale, dict[(c >> 8) & 255] * scale);
                    a[2 * i + 1]   = __floats2bfloat162_rn(dict[(c >> 16) & 255] * scale, dict[c >> 24] * scale);
                    ahead[j]       = next[j];
                }
                asm volatile("cp.async.wait_all;" ::: "memory");
                __syncthreads();
                accumulate();
                __syncthreads();
            }
        }

    } else {
        for (int k = 0; k < cols; k += K) {
            for (int i = tid; i < M * K / 4; i += blockDim.x) {
                int   r = row + i / (K / 4), t = k / 4 + i % (K / 4);
                auto  p      = bank + (r * (cols / 576) + t / 144) * words;
                auto  c      = codes[aligned_state(p, t % 144, rate)];
                float scale  = __half2float(alpha[g.expert * 2304 + r]);
                auto  a      = reinterpret_cast<__nv_bfloat162 *>(A);
                a[2 * i]     = __floats2bfloat162_rn(dict[c & 255] * scale, dict[(c >> 8) & 255] * scale);
                a[2 * i + 1] = __floats2bfloat162_rn(dict[(c >> 16) & 255] * scale, dict[c >> 24] * scale);
            }
            for (int i = tid; i < N * K / 8; i += blockDim.x) {
                int r   = ids[i / (K / 8)];
                // Gate and up share the rotated token across its eight expert routes.
                int src = cols == 2304 ? r / 8 : r;
                reinterpret_cast<uint4 *>(B)[i] =
                    r < 0 ? make_uint4(0, 0, 0, 0) : input[src * (cols / 8) + k / 8 + i % (K / 8)];
            }
            __syncthreads();

            accumulate();
            __syncthreads();
        }
    }
    float * y = scratch.y + warp * 256;
#    pragma unroll
    for (int i = 0; i < RM; i++) {
#    pragma unroll
        for (int j = 0; j < RN; j++) {
            wmma::store_matrix_sync(y, acc[i][j], 16, wmma::mem_col_major);
            __syncwarp();
            int base = row + (wm * RM + i) * 16;
            for (int a = tid % 32; a < 64; a += 32) {
                int r = ids[(wn * RN + j) * 16 + a / 4];
                if (r >= 0) {
                    reinterpret_cast<float4 *>(output + r * 2304 + base)[a % 4] = reinterpret_cast<float4 *>(y)[a];
                }
            }
            __syncwarp();
        }
    }
#endif
}
}  // namespace

extern "C" int n2_aligned_dot(const void * packed,
                              const void * offsets,
                              const void * rates,
                              const void * alpha,
                              const void * codes,
                              const void * table,
                              const void * x,
                              const void * ids,
                              void *       y,
                              int          cols,
                              int          routes,
                              void *       workspace,
                              void *       stream) {
    auto s    = (cudaStream_t) stream;
    auto idx  = static_cast<const int *>(ids);
    bool gate = cols == 2304;
#define N2_BANK_ARGS                                                                                     \
    (const uint8_t *) packed, (const int64_t *) offsets, (const int8_t *) rates, (const __half *) alpha, \
        (const uint32_t *) codes, (const float *) table
    if (routes == 8) {
        decode_rows<<<dim3(2304 / (6 * 16), 8), 512, 0, s>>>(N2_BANK_ARGS, (const float *) x, idx, (float *) y, cols);
    } else if (routes < 128) {
        auto list = routes > 8 && routes <= 40 ? static_cast<List *>(workspace) : nullptr;
        if (gate && list) {
            collect<<<1, 64, 0, s>>>(idx, routes, list);
        }
        fused<<<dim3(2304 / 16, routes), 512, 0, s>>>(N2_BANK_ARGS, (const float *) x, idx, (float *) y, 2304, cols,
                                                      list);
    } else {
        int * lists  = static_cast<int *>(workspace);
        int * count  = lists + 128 * routes;
        auto  groups = reinterpret_cast<RouteGroup *>(count + 1);
        int   width  = routes >= 12288 ? 192 : routes >= 6144 ? 128 : routes >= 3072 ? 64 : routes >= 1536 ? 32 : 16;
        // The down projection uses exactly the gate projection's route ordering.
        if (gate) {
            auto rc = cudaMemsetAsync(count, 0, 4, s);
            if (rc != cudaSuccess) {
                return rc;
            }
            group_routes_warp<<<32, 128, 0, s>>>(idx, routes, lists, groups, count, width);
        }
#define N2_PREFILL(N, M, K, RM, RN, L)                                                         \
    prefill_dot<N, M, K, RM, RN, L>                                                            \
        <<<dim3(2304 / M, 128 + (routes + width - 1) / width), M * N / (8 * RM * RN), 0, s>>>( \
            N2_BANK_ARGS, (const uint4 *) x, (float *) y, lists, groups, count, cols, routes)
        // Every group is evaluated by exactly one kernel. The last group
        // for an expert can be much smaller than the selected maximum.
        if (width == 192) {
            N2_PREFILL(192, 64, 16, 2, 6, 128);
        }
        if (width >= 128) {
            N2_PREFILL(128, 64, 16, 2, 4, 64);
        }
        if (width >= 64) {
            N2_PREFILL(64, 64, 16, 2, 2, 0);
        } else if (width == 32) {
            N2_PREFILL(32, 32, 16, 1, 1, 0);
        } else {
            N2_PREFILL(16, 32, 16, 1, 1, 0);
        }
#undef N2_PREFILL
    }
#undef N2_BANK_ARGS
    return cudaGetLastError();
}
