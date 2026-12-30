#pragma once

// GA10x attention for Q8_0 single-token decode and Q4_0 verification.
// Each warp unpacks K/V in registers for 16 query rows.
namespace ggml_q8_gqa16 {
constexpr int dim = 128;
constexpr int heads = 32;
constexpr int group = 16;
constexpr int max_splits = 512;

static inline int splits(int n) {
    return std::min(max_splits, n / 16);
}

static inline size_t alloc_size(const ggml_tensor * dst) {
    const size_t rows = heads * splits(dst->src[1]->ne[1]);
    return ggml_nbytes(dst) + rows * (dim + 2) * sizeof(float);
}

#if __CUDA_ARCH__ >= 800
// Each lane holds two adjacent columns of one row of an 8x8 tile.
// Add a biased exponent to each signed byte, then remove the bias in FP16.
static __device__ __forceinline__ unsigned unpack(const block_q8_0 & b, int i) {
    const unsigned x = *reinterpret_cast<const unsigned short *>(b.qs + i);
    const unsigned u = (0x64806480u ^ ((x & 255) | ((x & 0xff00) << 8)));
    const half2 h = __hsub2(*reinterpret_cast<const half2 *>(&u), __float2half2_rn(1152.f));
    const half2 y = __hmul2(h, __half2half2(b.d));
    return *reinterpret_cast<const unsigned *>(&y);
}

// Q4_0 packs the first and second 16 values into the low and high nibbles.
static __device__ __forceinline__ unsigned unpack(const block_q4_0 & b, int i) {
    const unsigned x = *reinterpret_cast<const unsigned short *>(b.qs + (i & 15));
    const unsigned v = (x >> ((i >> 4)*4)) & 0x0f0f;
    const unsigned u = 0x64006400u | (v & 15) | ((v & 0xf00) << 8);
    const half2 h = __hsub2(*reinterpret_cast<const half2 *>(&u), __float2half2_rn(1032.f));
    const half2 y = __hmul2(h, __half2half2(b.d));
    return *reinterpret_cast<const unsigned *>(&y);
}

static __device__ __forceinline__ unsigned transpose(unsigned a) {
    unsigned b;
    asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(b) : "r"(a));
    return b;
}

static __device__ __forceinline__ void mma(float * d, const unsigned * a, unsigned b0, unsigned b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

static __device__ __forceinline__ unsigned pack(float x, float y) {
    const half2 h = __floats2half2_rn(x, y);
    return *reinterpret_cast<const unsigned *>(&h);
}
#endif

// Verification packs eight tokens x six heads into three 16-row warp tiles per KV head.
template <bool verify, typename Block>
static __global__ void partial(const float * q, const Block * k, const Block * v,
        const half * mask, int n, int ns, float scale, int qs, int ks, int vs, int kh, int vh,
        float * out, float2 * stats, int qt, int mt) {
#if __CUDA_ARCH__ >= 800
    const int row = threadIdx.x / 4;
    const int col = 2 * (threadIdx.x % 4);
    // Keep the three tiles of a verification group adjacent to reuse the same cache lines.
    const int split = verify ? blockIdx.z : blockIdx.x;
    const int tile = blockIdx.x*16 + row;
    const int head = blockIdx.y * group + row;
    const int token0 = verify ? tile / 6 : 0;
    const int token1 = verify ? (tile + 8) / 6 : 0;
    const int head0 = verify ? blockIdx.y*6 + tile%6 : head;
    const int head1 = verify ? blockIdx.y*6 + (tile + 8)%6 : head + 8;
    k += blockIdx.y * kh;
    v += blockIdx.y * vh;

    unsigned query[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
#pragma unroll
        for (int a = 0; a < 4; ++a) {
            const int base = a%2 ? token1*qt + head1*qs : token0*qt + head0*qs;
            const int i = j*16 + col + 8*(a/2) + base;
            query[j][a] = pack(q[i], q[i+1]);
        }
    }

    float acc[16][4] = {};
    float peak[2] = {-FLT_MAX, -FLT_MAX};
    float sum[2] = {};
    // The mask can hide a whole partition, including its first tile.
    for (int pos = 16 * split; pos < n; pos += 16 * ns) {
        float score[2][4] = {};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                const Block & b = k[(pos + row + 8*s)*ks + j/2];
                const int i = col + 16*(j%2);
                mma(score[s], query[j], unpack(b, i), unpack(b, i+8));
            }
        }

        unsigned prob[4];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            float m = peak[r];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float & x = score[i/2][2*r + i%2];
                x = x*scale + __half2float(mask[(r ? token1 : token0)*mt + pos + col + 8*(i/2) + i%2]);
                m = fmaxf(m, x);
            }
            m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 1));
            m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 2));
            const float alpha = __expf(peak[r]-m);
            peak[r] = m;
            float total = 0.f;
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                const float p0 = __expf(score[s][2*r]-m);
                const float p1 = __expf(score[s][2*r+1]-m);
                prob[s*2+r] = pack(p0, p1);
                total += p0+p1;
            }
            sum[r] = sum[r]*alpha + total;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                acc[j][2*r]   *= alpha;
                acc[j][2*r+1] *= alpha;
            }
        }

#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int i = col + 8*(j%4);
            const unsigned v0 = unpack(v[(pos + row)*vs + j/4], i);
            const unsigned v1 = unpack(v[(pos + row + 8)*vs + j/4], i);
            mma(acc[j], prob, transpose(v0), transpose(v1));
        }
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int dst_row = r ? token1*48 + head1 : token0*48 + head0;
        const int idx = dst_row*ns + split;
        float z = sum[r];
        z += __shfl_xor_sync(0xffffffff, z, 1);
        z += __shfl_xor_sync(0xffffffff, z, 2);
        if (col == 0) {
            stats[idx] = make_float2(peak[r], z);
        }
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            *reinterpret_cast<float2 *>(out + idx*dim + j*8 + col) = make_float2(acc[j][2*r], acc[j][2*r+1]);
        }
    }
#else
    NO_DEVICE_CODE;
#endif
}

static __global__ void combine(const float4 * partials, const float2 * stats, int ns, float4 * dst) {
    // Each warp reduces a strided subset of the partitions for one head.
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    const int h = blockIdx.x;
    stats += h * ns;
    partials += h * ns * 32;
    __shared__ float weight[max_splits];
    __shared__ float4 sums[8][32];
    __shared__ float scratch[256];
    const int tid = threadIdx.x;
    float m = -FLT_MAX;
    for (int i = tid; i < ns; i += 256) {
        m = fmaxf(m, stats[i].x);
    }
    scratch[tid] = m;
    __syncthreads();
    for (int s = 128; s; s /= 2) {
        if (tid < s) {
            scratch[tid] = fmaxf(scratch[tid], scratch[tid+s]);
        }
        __syncthreads();
    }
    m = scratch[0];
    __syncthreads();
    float z = 0.f;
    for (int i = tid; i < ns; i += 256) {
        const float w = __expf(stats[i].x - m);
        weight[i] = w;
        z += stats[i].y * w;
    }
    scratch[tid] = z;
    __syncthreads();
    for (int s = 128; s; s /= 2) {
        if (tid < s) {
            scratch[tid] += scratch[tid+s];
        }
        __syncthreads();
    }
    float4 a = {};
    for (int i = warp; i < ns; i += 8) {
        const float4 x = partials[32*i + lane];
        const float w = weight[i];
        a.x += x.x*w; a.y += x.y*w; a.z += x.z*w; a.w += x.w*w;
    }
    sums[warp][lane] = a;
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int i = 1; i < 8; ++i) {
            const float4 b = sums[i][lane];
            a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w;
        }
        const float inv = scratch[0] > 0.f ? 1.f/scratch[0] : 0.f;
        dst[h*32 + lane] = make_float4(a.x*inv, a.y*inv, a.z*inv, a.w*inv);
    }
}

static inline void launch(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const auto * q = dst->src[0];
    const auto * k = dst->src[1];
    const auto * v = dst->src[2];
    const int ns = splits(k->ne[1]);
    float * tmp = (float *) dst->data + dim*heads;
    float2 * stats = (float2 *) (tmp + ns*heads*dim);
    float scale;
    memcpy(&scale, dst->op_params, sizeof(scale));
    partial<false><<<dim3(ns, 2), 32, 0, ctx.stream()>>>(
        (const float *) q->data, (const block_q8_0 *) k->data, (const block_q8_0 *) v->data,
        (const half *) dst->src[3]->data, k->ne[1], ns, scale, q->nb[2]/sizeof(float),
        k->nb[1]/sizeof(block_q8_0), v->nb[1]/sizeof(block_q8_0),
        k->nb[2]/sizeof(block_q8_0), v->nb[2]/sizeof(block_q8_0), tmp, stats, 0, 0);
    CUDA_CHECK(cudaGetLastError());
    combine<<<heads, 256, 0, ctx.stream()>>>((const float4 *)tmp, stats, ns, (float4 *)dst->data);
    CUDA_CHECK(cudaGetLastError());
}

constexpr int verify_rows = 8*48;
constexpr int verify_splits = 64;

static inline size_t verify_alloc_size(const ggml_tensor * dst) {
    return ggml_nbytes(dst) + verify_rows * verify_splits * (dim + 2) * sizeof(float);
}

static inline void launch_verify(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const auto * q = dst->src[0];
    const auto * k = dst->src[1];
    const auto * v = dst->src[2];
    const auto * mask = dst->src[3];
    float * tmp = (float *) dst->data + dim*verify_rows;
    float2 * stats = (float2 *) (tmp + verify_splits*verify_rows*dim);
    float scale;
    memcpy(&scale, dst->op_params, sizeof(scale));
    partial<true><<<dim3(3, 8, verify_splits), 32, 0, ctx.stream()>>>(
        (const float *) q->data, (const block_q4_0 *) k->data, (const block_q4_0 *) v->data,
        (const half *) mask->data, k->ne[1], verify_splits, scale, q->nb[2]/sizeof(float),
        32, 32, 4, 4, tmp, stats, q->nb[1]/sizeof(float), mask->nb[1]/sizeof(half));
    CUDA_CHECK(cudaGetLastError());
    combine<<<verify_rows, 256, 0, ctx.stream()>>>((const float4 *)tmp, stats, verify_splits, (float4 *)dst->data);
    CUDA_CHECK(cudaGetLastError());
}
} // namespace ggml_q8_gqa16
