// Single-slot Neutrino prefill on GA10x. Reuse the indexed attention
// kernel and its stream-K reduction without a dense [keys,queries] mask.
#include "fattn-mma-f16.cuh"

namespace n2kv {
static bool causal_supported(const ggml_tensor * op) {
#if defined(FLASH_ATTN_AVAILABLE)
    const auto * a = op->src;
    const ggml_type types[] = { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_F16, GGML_TYPE_F32,
                               GGML_TYPE_I32, GGML_TYPE_F32 };
    for (int i = 0; i < 6; ++i) {
        if (!a[i] || a[i]->type != types[i] || a[i]->ne[3] != 1 || a[i]->nb[0] != ggml_element_size(a[i]) ||
                (i >= 3 && !ggml_is_contiguous(a[i]))) {
            return false;
        }
    }
    const auto & info = ggml_cuda_info();
    const int64_t nk = a[1]->ne[1], nq = a[0]->ne[1];
    return info.device_count == 1 && info.devices[0].cc == GGML_CUDA_CC_AMPERE_GA10X &&
        cp_async_available(info.devices[0].cc) &&
        a[0]->ne[0] == 128 && a[0]->ne[2] == 24 && nq >= 64 && nq <= 2048 &&
        a[1]->ne[0] == 128 && a[1]->ne[2] == 8 && nk >= 2048 && nk % 256 == 0 && nk <= 1048576 &&
        ggml_are_same_shape(a[1], a[2]) && a[3]->ne[0] > 0 && a[3]->ne[1] == 24 && a[3]->ne[2] == nq &&
        ggml_nelements(a[4]) == nk+nq && ggml_nelements(a[5]) == 24 &&
        op->type == GGML_TYPE_F32 && ggml_is_contiguous(op) &&
        op->ne[0] == 128 && op->ne[1] == 24 && op->ne[2] == nq && op->ne[3] == 1;
#else
    GGML_UNUSED(op);
    return false;
#endif
}

static void causal_run(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
#ifdef FLASH_ATTN_AVAILABLE
    GGML_ASSERT(causal_supported(dst));
    // The prefetch specialization uses 16-byte asynchronous copies.
    for (int i = 1; i <= 2; ++i) {
        const auto * t = dst->src[i];
        GGML_ASSERT((reinterpret_cast<uintptr_t>(t->data) | t->nb[1] | t->nb[2] | t->nb[3]) % 16 == 0);
    }
    // The launcher needs standard attention source slots and scale. Do
    // not modify the graph node, which can be replayed after this call.
    ggml_tensor fa = *dst;
    fa.op = GGML_OP_FLASH_ATTN_EXT;
    fa.src[3] = nullptr;
    fa.src[4] = dst->src[5];
    fa.src[5] = nullptr;
    fa.src[6] = dst->src[3];
    fa.src[7] = dst->src[4];
    memset(fa.op_params, 0, sizeof(fa.op_params));
    fa.op_params[0] = dst->op_params[GGML_INTERNAL_OP_PARAMS];
    constexpr int cc = GGML_CUDA_CC_AMPERE_GA10X;
    const int warps = ggml_cuda_fattn_mma_get_nthreads(128, 128, 64, cc)/32;
    const int rows = ggml_cuda_fattn_mma_get_nbatch_fa_layout(128, 128, 64, 1, cc);
    const int pad = ggml_cuda_fattn_mma_get_swizzled(128, 128, 64, cc) ? 0 : 4;
    const int sk = ggml_cuda_fattn_mma_get_nbatch_K2(128, 128, 64, cc) + pad;
    const int sv = ggml_cuda_fattn_mma_get_nbatch_V2(128, 128, 64, cc) + pad;
    const int combine = ggml_cuda_fattn_mma_get_nbatch_combine(128, 128, 64, cc);
    const size_t shared = sizeof(half2)*std::max({64*68, rows*(sk+sv), warps*16*(combine+4)});
    fattn_kernel_t kernel = flash_attn_ext_f16<128,128,64,1,false,false,false,GGML_TYPE_F16,GGML_TYPE_F16,
            false,-1,-1,false,true,true,true>;
    launch_fattn<128, 64, 1, half2, half2>(ctx, &fa, kernel, warps, shared, rows, true, true, true, false, 32, true);
#else
    GGML_UNUSED_VARS(ctx, dst);
    GGML_ABORT("Neutrino causal attention requires CUDA FlashAttention");
#endif
}
} // namespace n2kv
