# Inkling 2 Mini optimization experiment (SM70/SM75)

Experimental branch based on upstream f16e79da8. Not an integration into v100-optimized. Keep optional kernel changes opt-in until validated after porting to current upstream. In particular, BF16-to-FP16 conversion can alter logits; do not enable by default.

## December 5, 2026 validation

The Round 3 offline-linked backend from ae23c3efe was run on Tesla V100-SXM2-32GB and RTX 2080 Ti 22GB. Original test executable: 76/76 selected indexed-bias tests passed on each GPU. The ten new 31/32/33/65 query boundary, fully masked, multistream and quantized-KV fixtures were rebuilt from source. All ten passed on each GPU with the opt-in MMA dispatch both off and on. These tests compare to CPU within their declared numerical tolerance, not bitwise equivalence.

Full model: Inkling-2-Mini-UD-Q8_K_XL.gguf, full GPU offload, Q8_0 K/V, Flash Attention, 8192 cached tokens, PP512, TG64, batch 2048, two repetitions, compact bias enabled, NVFP4 tile J=32, BF16-to-FP16 opt-in disabled. Only LLAMA_INKLING_MMA_BIAS changed between modes.

| GPU | ubatch | PP base | PP MMA | TG base | TG MMA |
|---|---:|---:|---:|---:|---:|
| V100 | 512 | 841.75 | 834.66 | 46.58 | 46.68 |
| RTX 2080 Ti | 128 | 554.37 | 569.60 | 51.97 | 51.80 |

Rates in tokens/s. This small run did not show a clear V100 improvement. Turing prefill improved about 2.7%; generation was effectively unchanged. The backend was assembled offline from selected recompiled CUDA objects, not a fully rebuilt CUDA backend. No production acceptance or claim of current-upstream compatibility. Raw JSONL/test logs remain in the existing grammetry inkling-bench-20261128 directory.

## Porting notes

Current upstream has changes to the short-convolution fusion (111f42974), depth_mix vectorization (994cc45e3), and attention bias API (aa631e031). Reconcile against those implementations rather than blindly cherry-picking the original changes. The fork's custom GDN, attention, MMQ, and prompt cache changes need separate integration and regression testing.
