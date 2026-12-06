// Experimental SM70/SM75 D128 indexed-bias attention.
// FA2-style online softmax, register-resident FP32 output fragments,
// and FP16 tensor-core QK/PV. Retain the existing KV conversion and split-KV
// combine; no persistent cache format changes.
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include "common.cuh"
#include "fattn-common.cuh"
#include <mma.h>

namespace {
constexpr int D = 128;
constexpr int BQ = 16;
constexpr int BK = 64;
constexpr int NW = 4;
constexpr int NT = 32*NW;

__launch_bounds__(NT, 2)
__global__ void flash_attn_indexed_wmma(
        const float2 * Q_ptr, const char * K_ptr, const char * V_ptr,
        const half * mask_ptr, const float * sinks, const int * KV_max,
        const int * KV_rows, float * dst, float2 * meta,
        const float scale, const float max_bias, const float m0, const float m1,
        const uint32_t n_head_log2, const float logit_softcap,
        const int32_t ne00, const uint3 ne01, const int32_t ne02, const int32_t ne03,
        const int32_t s01, const int32_t s02, const int32_t s03,
        const int32_t ne10, const int32_t ne11, const int32_t ne12, const int32_t ne13,
        const int32_t s11, const int32_t s12, const int64_t s13,
        const int32_t s21, const int32_t s22, const int64_t s23,
        const int32_t ne31, const int32_t ne32, const int32_t ne33,
        const int32_t s31, const int64_t s32, const int64_t s33,
        const fattn_bias_indexed bias) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    using namespace nvcuda;
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid = warp*32 + lane;
    const int seq = blockIdx.z/ne02;
    const int head = blockIdx.z%ne02;
    const int q0 = blockIdx.x*BQ;
    const int nk = KV_max ? KV_max[seq*gridDim.x + blockIdx.x] : ne11;
    const int kvhead = head/(ne02/ne12);
    const float2 * qh = Q_ptr + int64_t(seq)*s03 + int64_t(head)*s02;
    const half2 * kh = reinterpret_cast<const half2 *>(K_ptr) + int64_t(seq)*s13 + int64_t(kvhead)*s12;
    const half2 * vh = reinterpret_cast<const half2 *>(V_ptr) + int64_t(seq)*s23 + int64_t(kvhead)*s22;
    const half * mh = mask_ptr + int64_t(seq%ne33)*s33 + int64_t(head%ne32)*s32;
    const fattn_bias_indexed bh = bias.for_head(int64_t(seq)*ne01.z, head);

    __shared__ __align__(32) half qs[BQ*D];
    // K and V are never live in shared memory at the same time.
    // Reuse this buffer for the output fragments at the end.
    __shared__ __align__(32) half kv[BK*D];
    __shared__ __align__(32) float scores[BQ*BK];
    __shared__ __align__(32) half probs[BQ*BK];
    __shared__ __align__(32) float rescales[BQ*16];
    __shared__ float maxima[BQ], sums[BQ];

    for (int i = tid; i < BQ*D; i += NT) {
        const int q = q0 + i/D;
        const int d = i%D;
        float x = 0.0f;
        if (q < int(ne01.z)) {
            x = reinterpret_cast<const float *>(qh + int64_t(q)*s01)[d]*scale;
        }
        // Match TILE's effective Q rounding and 4x score rescaling.
        qs[i] = __hmul(__float2half_rn(x), __float2half_rn(0.25f));
    }
    if (tid < BQ) {
        maxima[tid] = -FLT_MAX/2.0f;
        sums[tid] = 0.0f;
    }
    wmma::fragment<wmma::accumulator,16,16,16,float> out0, out1;
    wmma::fill_fragment(out0, 0.0f);
    wmma::fill_fragment(out1, 0.0f);
    __syncthreads();

    for (int k0 = blockIdx.y*BK; k0 < nk; k0 += gridDim.y*BK) {
        // Stage K in rows of 128, with paired loads.
        for (int i = tid; i < BK*(D/2); i += NT) {
            const int k = k0 + i/(D/2);
            reinterpret_cast<half2 *>(kv)[i] =
                k < nk ? kh[int64_t(k)*s11 + i%(D/2)] : __float2half2_rn(0.0f);
        }
        __syncthreads();
        wmma::fragment<wmma::accumulator,16,16,16,float> qk;
        wmma::fill_fragment(qk, 0.0f);
#pragma unroll
        for (int d = 0; d < D; d += 16) {
            wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major> a;
            wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::col_major> b;
            wmma::load_matrix_sync(a, qs+d, D);
            wmma::load_matrix_sync(b, kv+warp*16*D+d, D);
            wmma::mma_sync(qk, a, b, qk);
        }
        wmma::store_matrix_sync(scores+warp*16, qk, BK, wmma::mem_row_major);
        __syncthreads();

        // Each warp computes four softmax rows. The denominator uses the
        // unrounded probability, while PV operands retain half rounding.
        for (int r = warp; r < BQ; r += NW) {
            const int q = q0+r;
            const int k = k0+lane;
            float a = -INFINITY, b = -INFINITY;
            if (q < int(ne01.z)) {
                if (k < nk) {
                    const float mask = __half2float(mh[int64_t(q)*s31+k]);
                    a = 4.0f*scores[r*BK+lane] + bh.add(mask, q, k);
                }
                if (k+32 < nk) {
                    const float mask = __half2float(mh[int64_t(q)*s31+k+32]);
                    b = 4.0f*scores[r*BK+lane+32] + bh.add(mask, q, k+32);
                }
            }
            float mx = fmaxf(a, b) + FATTN_KQ_MAX_OFFSET;
#pragma unroll
            for (int i = 16; i > 0; i >>= 1) {
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, i));
            }
            mx = fmaxf(mx, maxima[r]);
            const float rs = expf(maxima[r]-mx);
            const float p0 = expf(a-mx), p1 = expf(b-mx);
            float sum = p0+p1;
#pragma unroll
            for (int i = 16; i > 0; i >>= 1) {
                sum += __shfl_xor_sync(0xffffffff, sum, i);
            }
            probs[r*BK+lane] = __float2half_rn(p0);
            probs[r*BK+lane+32] = __float2half_rn(p1);
            // Load rescale as a replicated matrix fragment later, so no
            // architecture-dependent WMMA register-layout assumptions are used.
            if (lane < 16) {
                rescales[r*16+lane] = rs;
            }
            if (lane == 0) {
                sums[r] = sums[r]*rs+sum;
                maxima[r] = mx;
            }
        }
        // The softmax no longer reads K, and each warp has finished QK.
        for (int i = tid; i < BK*(D/2); i += NT) {
            const int k = k0 + i/(D/2);
            reinterpret_cast<half2 *>(kv)[i] =
                k < nk ? vh[int64_t(k)*s21 + i%(D/2)] : __float2half2_rn(0.0f);
        }
        __syncthreads();

        wmma::fragment<wmma::accumulator,16,16,16,float> rescale;
        wmma::load_matrix_sync(rescale, rescales, 16, wmma::mem_row_major);
#pragma unroll
        for (int i = 0; i < out0.num_elements; ++i) {
            out0.x[i] *= rescale.x[i];
            out1.x[i] *= rescale.x[i];
        }
#pragma unroll
        for (int k = 0; k < BK; k += 16) {
            wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major> p;
            wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::row_major> v0, v1;
            wmma::load_matrix_sync(p, probs+k, BK);
            wmma::load_matrix_sync(v0, kv+k*D+warp*32, D);
            wmma::load_matrix_sync(v1, kv+k*D+warp*32+16, D);
            wmma::mma_sync(out0, p, v0, out0);
            wmma::mma_sync(out1, p, v1, out1);
        }
        // K staging must not overwrite V while a warp is still consuming it.
        __syncthreads();
    }

    float * out = reinterpret_cast<float *>(kv);
    static_assert(BK*D*sizeof(half) >= BQ*D*sizeof(float));
    wmma::store_matrix_sync(out+warp*32, out0, D, wmma::mem_row_major);
    wmma::store_matrix_sync(out+warp*32+16, out1, D, wmma::mem_row_major);
    __syncthreads();
    for (int i = tid; i < BQ*D; i += NT) {
        const int r = i/D, d = i%D, q = q0+r;
        if (q >= int(ne01.z)) {
            continue;
        }
        float mx = maxima[r], sum = sums[r], value = out[i];
        if (sinks && blockIdx.y == 0) {
            const float sink = sinks[head];
            const float newmax = fmaxf(mx, sink);
            const float rs = expf(mx-newmax);
            value *= rs;
            sum = sum*rs + expf(sink-newmax);
            mx = newmax;
        }
        const int64_t row = ((int64_t(seq)*ne01.z+q)*ne02+head)*gridDim.y+blockIdx.y;
        dst[row*D+d] = gridDim.y == 1 ? fattn_normalize(value, sum) : value;
        if (gridDim.y != 1 && d == 0) {
            meta[row] = make_float2(mx, sum);
        }
    }
#else
    NO_DEVICE_CODE;
#endif
}
} // namespace

void ggml_cuda_flash_attn_ext_indexed_wmma(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(ggml_flash_attn_ext_bias_is_indexed(dst) && !dst->src[5]);
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    GGML_ASSERT(cc == GGML_CUDA_CC_VOLTA || cc == GGML_CUDA_CC_TURING);
    GGML_ASSERT(dst->src[0]->ne[0] == D && dst->src[1]->ne[0] == D && dst->src[2]->ne[0] == D);
    GGML_ASSERT(dst->src[3] && dst->src[3]->ne[2] == 1);
    launch_fattn<D, BQ, 1, half2, half2>(ctx, dst, flash_attn_indexed_wmma, NW, 0, BK, true, true, false, false, 32);
}
#endif
