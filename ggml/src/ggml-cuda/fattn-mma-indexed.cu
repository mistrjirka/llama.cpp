// This indexed specialization always accumulates values in FP32, even
// when the rest of the CUDA backend is built with its legacy precision.
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_CUDA_FA_FP32_ACC)
#define GGML_CUDA_FA_FP32_ACC
#endif
#define GGML_CUDA_INKLING_INDEXED_MMA_TUNING
#include "fattn-mma-f16.cuh"

void ggml_cuda_flash_attn_ext_mma_f16_indexed(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
#if defined(GGML_CUDA_FA_FP32_ACC) && defined(FLASH_ATTN_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    constexpr int ncols1 = 32;
    constexpr int nbatch_fa = ggml_cuda_fattn_mma_get_config_volta(128, 128, ncols1).nbatch_fa;

    GGML_ASSERT(ggml_cuda_info().devices[ctx.device].cc == GGML_CUDA_CC_VOLTA);
    GGML_ASSERT(Q->ne[0] == 128 && K->ne[0] == 128 && V->ne[0] == 128);
    GGML_ASSERT(Q->ne[1] % ncols1 == 0 && K->ne[1] % nbatch_fa == 0);
    GGML_ASSERT(K->type == GGML_TYPE_Q8_0 && V->type == GGML_TYPE_Q8_0);
    GGML_ASSERT(ggml_flash_attn_ext_bias_is_indexed(dst) && dst->src[3] && !dst->src[5]);
    GGML_ASSERT(ggml_get_op_params_f32(dst, 1) == 0.0f && ggml_get_op_params_f32(dst, 2) == 0.0f);

    ggml_cuda_flash_attn_ext_mma_f16_case_impl<128, 128, ncols1, 1, GGML_TYPE_F16, GGML_TYPE_F16, true>(ctx, dst);
#else
    GGML_UNUSED_VARS(ctx, dst);
    GGML_ABORT("indexed MMA requires CUDA FlashAttention with FP32 accumulation");
#endif
}
