#include "fattn-mma-f16.cuh"

// Experimental prefill-only kernels, currently for head dimension 128 and GQA 3.
// Preserve the old quantized-KV conversion path and FP32 bias addition.
void ggml_cuda_flash_attn_ext_mma_f16_indexed(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    GGML_ASSERT(ggml_flash_attn_ext_has_indexed_bias(dst) && dst->src[0]->ne[0] == 128);
    // SM120a compiler resource analysis shows heavy spills for the initial
    // grouped 64-column tile. Start with the ungrouped 32-column tile there.
    // These are provisional choices until measured on hardware.
    if (cc == GGML_CUDA_CC_VOLTA || cc >= GGML_CUDA_CC_BLACKWELL) {
        ggml_cuda_flash_attn_ext_mma_f16_case_impl<128, 128, 32, 1, GGML_TYPE_F16, GGML_TYPE_F16, true>(ctx, dst);
    } else if (ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_TURING) {
        ggml_cuda_flash_attn_ext_mma_f16_case_impl<128, 128, 8, 4, GGML_TYPE_F16, GGML_TYPE_F16, true>(ctx, dst);
    } else {
        ggml_cuda_flash_attn_ext_mma_f16_case_impl<128, 128, 16, 4, GGML_TYPE_F16, GGML_TYPE_F16, true>(ctx, dst);
    }
}
