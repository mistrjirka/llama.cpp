#include "common.cuh"
#include "fattn-tile.cuh"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include <cstdlib>
#include <cstring>
void ggml_cuda_flash_attn_ext_tile_indexed_alt(ggml_backend_cuda_context &, ggml_tensor *);
void ggml_cuda_flash_attn_ext_indexed_wmma(ggml_backend_cuda_context &, ggml_tensor *);
void ggml_cuda_flash_attn_ext_mma_f16_indexed(ggml_backend_cuda_context &, ggml_tensor *);
#endif

template <ggml_type type_K, ggml_type type_V>
static void ggml_cuda_flash_attn_ext_tile_switch_head_size(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    switch (K->ne[0]) {
        case  40: {
            GGML_ASSERT(V->ne[0] == K->ne[0]);
            ggml_cuda_flash_attn_ext_tile_case< 40,  40, type_K, type_V>(ctx, dst);
        } break;
        case  64: {
            GGML_ASSERT(V->ne[0] == K->ne[0]);
            ggml_cuda_flash_attn_ext_tile_case< 64,  64, type_K, type_V>(ctx, dst);
        } break;
        case  72: {
            GGML_ASSERT(V->ne[0] == K->ne[0]);
            ggml_cuda_flash_attn_ext_tile_case< 72,  72, type_K, type_V>(ctx, dst);
        } break;
        case  80: {
            GGML_ASSERT(V->ne[0] == K->ne[0]);
            ggml_cuda_flash_attn_ext_tile_case< 80,  80, type_K, type_V>(ctx, dst);
        } break;
        case  96: {
            GGML_ASSERT(V->ne[0] == K->ne[0]);
            ggml_cuda_flash_attn_ext_tile_case< 96,  96, type_K, type_V>(ctx, dst);
        } break;
        case 112: {
            GGML_ASSERT(V->ne[0] == K->ne[0]);
            ggml_cuda_flash_attn_ext_tile_case<112, 112, type_K, type_V>(ctx, dst);
        } break;
        case 128: {
            GGML_ASSERT(V->ne[0] == K->ne[0]);
            ggml_cuda_flash_attn_ext_tile_case<128, 128, type_K, type_V>(ctx, dst);
        } break;
        case 192: {
            GGML_ASSERT(V->ne[0] == 128);
            ggml_cuda_flash_attn_ext_tile_case<192, 128, type_K, type_V>(ctx, dst);
        } break;
        case 256: {
            GGML_ASSERT(V->ne[0] == K->ne[0]);
            ggml_cuda_flash_attn_ext_tile_case<256, 256, type_K, type_V>(ctx, dst);
        } break;
        case 320: {
            GGML_ASSERT(V->ne[0] == 256);
            ggml_cuda_flash_attn_ext_tile_case<320, 256, type_K, type_V>(ctx, dst);
        } break;
        case 512: {
            GGML_ASSERT(V->ne[0] == K->ne[0]);
            ggml_cuda_flash_attn_ext_tile_case<512, 512, type_K, type_V>(ctx, dst);
        } break;
        case 576: {
            GGML_ASSERT(V->ne[0] == 512);
            ggml_cuda_flash_attn_ext_tile_case<576, 512, type_K, type_V>(ctx, dst);
        } break;
        default:
            GGML_ABORT("Unsupported head size");
    }
}

void ggml_cuda_flash_attn_ext_tile(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];


#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const ggml_tensor * Q = dst->src[0];
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const bool indexed_d128 = (cc == GGML_CUDA_CC_VOLTA || cc == GGML_CUDA_CC_TURING) &&
        ggml_flash_attn_ext_bias_is_indexed(dst) && Q->ne[0] == 128 && K->ne[0] == 128 && V->ne[0] == 128;
    if (indexed_d128) {
#ifdef GGML_CUDA_FA_FP32_ACC
        constexpr bool default_fp16 = false;
#else
        constexpr bool default_fp16 = true;
#endif
        // Initial runtime override is deliberately limited to this tested route.
        // Leave the build-time policy unchanged for other attention kernels.
        const char * precision = std::getenv("ACCUMULATION_FA_FP16");
        GGML_ASSERT(!precision || std::strcmp(precision, "0") == 0 || std::strcmp(precision, "1") == 0);
        const bool fp16 = precision ? std::strcmp(precision, "1") == 0 : default_fp16;
        const char * impl = std::getenv("GGML_CUDA_INKLING_FA_IMPL");
        GGML_ASSERT(!impl || std::strcmp(impl, "auto") == 0 || std::strcmp(impl, "tile") == 0 || std::strcmp(impl, "wmma") == 0 || std::strcmp(impl, "mma") == 0);
        float max_bias, softcap;
        memcpy(&max_bias, dst->op_params + 1, sizeof(float));
        memcpy(&softcap, dst->op_params + 2, sizeof(float));
        // Long, dense, single-head-mask prefill only. Other shapes (including
        // sliding window, decode, and row indirection) keep the TILE route.
        const bool eligible = !fp16 && !dst->src[5] && dst->src[3] && dst->src[3]->ne[2] == 1 &&
            Q->ne[1] >= 16 && K->ne[1] >= 8192 &&
            max_bias == 0.0f && softcap == 0.0f &&
            (K->type == GGML_TYPE_Q8_0 || K->type == GGML_TYPE_F16) &&
            (V->type == GGML_TYPE_Q8_0 || V->type == GGML_TYPE_F16);
        const bool automatic = !impl || std::strcmp(impl, "auto") == 0;
        const bool auto_mma = automatic && Q->ne[1] == 512 && K->ne[1] >= 65536 &&
            Q->ne[2] == 24 && K->ne[2] == 8 && V->ne[2] == 8 && Q->ne[3] == 1;
        if (eligible && cc == GGML_CUDA_CC_VOLTA && (auto_mma || (impl && std::strcmp(impl, "mma") == 0)) &&
                Q->ne[1] % 32 == 0 && K->ne[1] % 64 == 0 &&
                K->type == GGML_TYPE_Q8_0 && V->type == GGML_TYPE_Q8_0) {
            ggml_cuda_flash_attn_ext_mma_f16_indexed(ctx, dst);
            return;
        }
        if (eligible && impl && std::strcmp(impl, "wmma") == 0) {
            ggml_cuda_flash_attn_ext_indexed_wmma(ctx, dst);
            return;
        }
        if (fp16 != default_fp16) {
            ggml_cuda_flash_attn_ext_tile_indexed_alt(ctx, dst);
            return;
        }
    }
#endif

    if constexpr (GGML_CUDA_FA_F16_F16) {
        if (K->type == GGML_TYPE_F16 && V->type == GGML_TYPE_F16) {
            ggml_cuda_flash_attn_ext_tile_switch_head_size<GGML_TYPE_F16, GGML_TYPE_F16>(ctx, dst);
            return;
        }
    }

    // Fallback: convert K and V to F16.
    ggml_cuda_flash_attn_ext_tile_switch_head_size<GGML_TYPE_F16, GGML_TYPE_F16>(ctx, dst);
}
