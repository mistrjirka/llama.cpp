// Lossless aligned version of the circular trellis. Each tile starts with
// a copy of the last 16 bits. One guard word at bank end permits a two-word
// load even when the selected bits fit entirely in the first word.
namespace {
__device__ __forceinline__ unsigned aligned_state(const uint32_t * p, int t, int rate) {
    int bit = (t + 1) * rate;
    p += bit >> 5;
    return __funnelshift_l(p[1], p[0], bit & 31) >> 16;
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

template <int N, int M, int K, int RM, int RN>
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

    static_assert(N % (16 * RN) == 0 && M % (16 * RM) == 0 && 2304 % M == 0 && 1152 % K == 0);
    int          row = blockIdx.x * M, tid = threadIdx.x, warp = tid / 32;
    int          wm = warp / (N / (16 * RN)), wn = warp % (N / (16 * RN));
    int          rate = rates[g.expert], words = (rate * 18 + 5) / 4;
    const auto * bank = reinterpret_cast<const uint32_t *>(packed + offsets[g.expert]);
    __shared__ __align__(32) __nv_bfloat16 A[M * K], B[N * K];
    __shared__ __align__(32) float Y[M * N / (RM * RN)];
    __shared__ float               dict[256];
    __shared__ int                 ids[N];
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
#    pragma unroll
        for (int z = 0; z < K; z += 16) {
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
        }
        __syncthreads();
    }
    float * y = Y + warp * 256;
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
    if (routes < 128) {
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
        int   width  = routes >= 6144 ? 128 : routes >= 3072 ? 64 : routes >= 1536 ? 32 : 16;
        // The down projection uses exactly the gate projection's route ordering.
        if (gate) {
            auto rc = cudaMemsetAsync(count, 0, 4, s);
            if (rc != cudaSuccess) {
                return rc;
            }
            group_routes_warp<<<32, 128, 0, s>>>(idx, routes, lists, groups, count, width);
        }
#define N2_PREFILL(N, M, K, RM, RN)                                                                            \
    prefill_dot<N, M, K, RM, RN><<<dim3(2304 / M, 128 + (routes + N - 1) / N), M * N / (8 * RM * RN), 0, s>>>( \
        N2_BANK_ARGS, (const uint4 *) x, (float *) y, lists, groups, count, cols, routes)
        if (width == 128) {
            N2_PREFILL(128, 64, 16, 2, 4);
        } else if (width == 64) {
            N2_PREFILL(64, 64, 32, 2, 2);
        } else if (width == 32) {
            N2_PREFILL(32, 32, 16, 1, 1);
        } else {
            N2_PREFILL(16, 32, 16, 1, 1);
        }
#undef N2_PREFILL
    }
#undef N2_BANK_ARGS
    return cudaGetLastError();
}
