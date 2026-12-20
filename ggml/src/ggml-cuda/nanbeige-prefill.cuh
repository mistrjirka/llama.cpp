#pragma once

// Approximate single-sequence prefill. Select one 256-token page from each group
// in the middle. Preserve the first 1024 and at least the last 4096 positions.
// Only use the first query of the microbatch to avoid looking ahead.
namespace nanbeige {
constexpr int page_size = 256;
constexpr int prefix    = 4;
constexpr int recent    = 16;
constexpr int heads     = 8;
constexpr int dim       = 128;

static __device__ float key_value(const block_q4_0 * key, int d) {
    const auto & b    = key[d / QK4_0];
    const int    i    = d % QK4_0;
    const int    byte = b.qs[i % (QK4_0 / 2)];
    return __half2float(b.d) * ((i < QK4_0 / 2 ? byte & 15 : byte >> 4) - 8);
}

static __device__ float key_value(const block_q8_0 * key, int d) {
    const auto & b = key[d / QK8_0];
    return __half2float(b.d) * b.qs[d % QK8_0];
}

template <typename block>
static __global__ void
select_pages(const char * q, size_t qh, const block * k, const half * mask, int * pages, int groups, int ratio) {
    const int page = blockIdx.x;
    const int h = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (page < prefix || page >= prefix + groups) {
        if (threadIdx.x == 0) {
            pages[page] = page + (page >= prefix ? groups * (ratio - 1) : 0);
        }
        return;
    }
    const int        first = prefix + (page - prefix) * ratio;
    // One representative from each group of six query heads.
    const float *    query = (const float *) (q + (6 * h + 2) * qh);
    __shared__ float scores[heads];
    float            best   = -INFINITY;
    int              winner = first;
    for (int p = first; p < first + ratio; ++p) {
        float peak = -INFINITY;
        for (int token = p * page_size + 16; token < (p + 1) * page_size; token += 32) {
            if (__half2float(mask[token]) != 0.0f) {
                continue;
            }
            const block * key = k + (token * heads + h) * (dim / 32);
            float         dot = 0;
#pragma unroll
            for (int i = lane; i < dim; i += 32) {
                dot += query[i] * key_value(key, i);
            }
            for (int d = 16; d; d >>= 1) {
                dot += __shfl_xor_sync(0xffffffff, dot, d);
            }
            peak = fmaxf(peak, dot);
        }
        if (!lane) {
            scores[h] = peak;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            float sum = 0;
            for (int i = 0; i < heads; ++i) {
                sum += scores[i];
            }
            if (sum > best) {
                best   = sum;
                winner = p;
            }
        }
        __syncthreads();
    }
    if (!threadIdx.x) {
        pages[page] = winner;
    }
}

// K and V are token-major with all eight heads contiguous. A block copies
// one page of packed rows. The CUDA converter reads the compacted cache.
static __global__ void pack(const int * pages, const int4 * src, int4 * dst, int width) {
    const int source = pages[blockIdx.x];
    for (int i = threadIdx.x; i < page_size * width; i += blockDim.x) {
        dst[blockIdx.x * page_size * width + i] = src[source * page_size * width + i];
    }
}

static __global__ void gather_mask(const int * pages, const half * src, half * dst, int stride) {
    const int i = threadIdx.x, p = blockIdx.x, row = blockIdx.y;
    dst[(row * gridDim.x + p) * page_size + i] = src[row * stride + pages[p] * page_size + i];
}

static bool packed(const ggml_tensor * t) {
    return (t->type == GGML_TYPE_Q4_0 || t->type == GGML_TYPE_Q8_0) && t->nb[0] == ggml_type_size(t->type) &&
           t->nb[2] == ggml_row_size(t->type, dim) && t->nb[1] == heads * t->nb[2] &&
           (uintptr_t) t->data % sizeof(int4) == 0;
}
}  // namespace nanbeige

static bool nanbeige_prefill(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    using namespace nanbeige;
    const int          ratio = dst->op_params[5];
    const ggml_tensor *q = dst->src[0], *k = dst->src[1], *v = dst->src[2], *m = dst->src[3];
    if (ratio < 2 || ratio > 8 || !m || dst->src[4] || dst->src[5] || dst->src[6] || dst->src[7] ||
        q->type != GGML_TYPE_F32 || !packed(k) || !packed(v) || k->data == v->data || m->type != GGML_TYPE_F16 ||
        q->ne[0] != dim || q->ne[2] != 48 || q->nb[0] != 4 || q->ne[1] < 128 || q->ne[1] > 512 || k->ne[0] != dim ||
        k->ne[2] != heads || !ggml_are_same_shape(k, v) || k->ne[1] < 16384 || k->ne[1] > 524288 ||
        k->ne[1] % page_size || q->ne[3] != 1 || k->ne[3] != 1 || m->ne[0] != k->ne[1] || m->ne[1] != q->ne[1] ||
        m->ne[2] != 1 || m->ne[3] != 1 || !ggml_is_contiguous(m) || ggml_get_op_params_i32(dst, 4) > 0) {
        return false;
    }
    const int   groups = (int(k->ne[1]) / page_size - prefix - recent) / ratio;
    const int   np     = int(k->ne[1]) / page_size - groups * (ratio - 1);
    ggml_tensor out = *dst, keys = *k, values = *v, mask = *m;
    out.src[1] = &keys;
    out.src[2] = &values;
    out.src[3] = &mask;
    keys.ne[1] = values.ne[1] = mask.ne[0] = np * page_size;
    keys.nb[3]                             = keys.nb[1] * keys.ne[1];
    values.nb[3]                           = values.nb[1] * values.ne[1];
    mask.nb[1]                             = sizeof(half) * mask.ne[0];
    mask.nb[2] = mask.nb[3] = mask.nb[1] * mask.ne[1];

    // Reuse only the unused suffix of the dense FP16 conversion workspace.
    const auto full  = ggml_cuda_flash_attn_ext_get_f16_extra_data(dst, true, true);
    const auto small = ggml_cuda_flash_attn_ext_get_f16_extra_data(&out, true, true);
    uintptr_t  base  = GGML_PAD(small.end, 128);
    keys.data        = (void *) base;
    base += ggml_nbytes(&keys);
    values.data = (void *) base;
    base += ggml_nbytes(&values);
    mask.data = (void *) base;
    base += ggml_nbytes(&mask);
    int * pages = (int *) base;
    if (base + np * sizeof(int) > full.end) {
        return false;
    }
    static const bool logged = (GGML_LOG_INFO("CUDA: approximate Nanbeige prefill 1/%d enabled\n", ratio), true);
    (void) logged;
    auto stream = ctx.stream();
    if (k->type == GGML_TYPE_Q4_0) {
        select_pages<<<np, 256, 0, stream>>>((const char *) q->data, q->nb[2], (const block_q4_0 *) k->data,
                                             (const half *) m->data, pages, groups, ratio);
    } else {
        select_pages<<<np, 256, 0, stream>>>((const char *) q->data, q->nb[2], (const block_q8_0 *) k->data,
                                             (const half *) m->data, pages, groups, ratio);
    }
    pack<<<np, 256, 0, stream>>>(pages, (const int4 *) k->data, (int4 *) keys.data, k->nb[1] / sizeof(int4));
    pack<<<np, 256, 0, stream>>>(pages, (const int4 *) v->data, (int4 *) values.data, v->nb[1] / sizeof(int4));
    gather_mask<<<dim3(np, m->ne[1]), page_size, 0, stream>>>(pages, (const half *) m->data, (half *) mask.data,
                                                              m->ne[0]);
    CUDA_CHECK(cudaGetLastError());
    ggml_cuda_flash_attn_ext_mma_f16(ctx, &out);
    return true;
}
