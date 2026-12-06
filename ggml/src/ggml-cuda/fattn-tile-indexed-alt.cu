// Alternate accumulation precision for the D128 indexed-bias TILE route.
// Compile from the same implementation, keeping the other kernel symbols
// distinct. The normal CMake default is unchanged for all other routes.
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include "common.cuh"
#include "fattn-common.cuh"
#ifdef GGML_CUDA_FA_FP32_ACC
#undef GGML_CUDA_FA_FP32_ACC
#else
#define GGML_CUDA_FA_FP32_ACC
#endif

#define flash_attn_tile flash_attn_tile_indexed_alt_precision
#define ggml_cuda_flash_attn_ext_tile_case ggml_cuda_flash_attn_ext_tile_case_alt_precision
#include "fattn-tile.cuh"
#undef ggml_cuda_flash_attn_ext_tile_case
#undef flash_attn_tile

template<bool softcap>
static void launch_indexed_alt(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (dst->src[5]) {
        launch_fattn_tile_switch_ncols1<128, 128, 1, softcap, GGML_TYPE_F16, GGML_TYPE_F16, true, true>(ctx, dst);
    } else {
        launch_fattn_tile_switch_ncols1<128, 128, 1, softcap, GGML_TYPE_F16, GGML_TYPE_F16, true, false>(ctx, dst);
    }
}

void ggml_cuda_flash_attn_ext_tile_indexed_alt(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(ggml_flash_attn_ext_bias_is_indexed(dst));
    GGML_ASSERT(dst->src[0]->ne[0] == 128 && dst->src[1]->ne[0] == 128 && dst->src[2]->ne[0] == 128);
    float softcap;
    memcpy(&softcap, dst->op_params + 2, sizeof(float));
    if (softcap == 0.0f) {
        launch_indexed_alt<false>(ctx, dst);
    } else {
        launch_indexed_alt<true>(ctx, dst);
    }
}
#endif
