# Inkling 2 Mini: upstream port, 2026-12-05

Base: upstream master 4066b9d406ec1dd4f82809cd735f515adca607ce. First two experimental changes were cherry-picked from 43158e4c3 and 9bd77f2b1. The short-convolution exact alias is already supported upstream by 111f42974; upstream also vectorizes depth_mix (994cc45e3). No duplicate alias implementation is included. This is a standalone upstream-based integration candidate, not the full v100-optimized fork merge.

## Build and tests

CUDA 12.9, GCC/G++ 14, Release, SM70/75, CUDA graphs, dynamic backend, no NCCL. Full build of llama-bench, ggml-cuda, test-backend-ops, test-kv-cache succeeded. Both Tesla V100 and RTX 2080 Ti passed 89/89 selected LOOP_CTRL/SHORT_CONV cases and 6/6 routed BF16 matvec cases. CPU test-kv-cache passed, including clipped relative-position comparisons. Test-backend-ops checks numerical tolerances, not exact full-model logits.

## Performance

Inkling-2-Mini-UD-Q8_K_XL.gguf, Q8_0 K/V, Flash Attention, 99 GPU layers, batch 2048, 8192 cached tokens, PP512 and TG64, 2 repetitions after warmup. Each GPU is separately selected. Legacy is the same current binary with LLAMA_INKLING_LEGACY=1 and default NVFP4 tile; fast is the default patched path. Tuned adds LLAMA_INKLING_NVFP4_MMQ_J=32. The tile override stays opt-in. Compact bias, experimental BF16-to-FP16, and experimental relative-bias MMA are not ported in this branch.

| GPU | ubatch | Mode | PP (tok/s) | TG (tok/s) |
|---|---:|---|---:|---:|
| V100 | 512 | legacy | 822.19 | 42.35 |
| V100 | 512 | fast | 827.34 | 47.50 |
| V100 | 512 | tuned | 822.44 | 47.54 |
| RTX 2080 Ti | 128 | legacy | 479.76 | 47.98 |
| RTX 2080 Ti | 128 | fast | 479.01 | 52.87 |
| RTX 2080 Ti | 128 | tuned | 545.09 | 52.75 |

Default generation improves 12.2% (V100) and 10.2% (Turing). Tile J=32 improves Turing PP by 13.6% relative to the legacy mode, with no meaningful V100 PP improvement. These are matched short-context measurements; longer contexts and full-model quality still need validation.

```sh
export CUDA_VISIBLE_DEVICES=<one GPU UUID>
./build-cuda/bin/llama-bench -m ~/models/Inkling-2-Mini/Inkling-2-Mini-UD-Q8_K_XL.gguf -p 512 -n 64 -d 8192 -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -b 2048 -ub 512 -r 2 --progress -o jsonl
```

Use ubatch 128 on the 22 GB RTX 2080 Ti. Raw results are in the existing grammetry ~/programy/inkling-bench-20261128 directory (upstream-*.jsonl and upstream-*.log).

The full original experiment is preserved on experiment/inkling-universal-20261128, including the other experimental options and the Round 3 GPU test report. Reapply compact positions only after adapting the new upstream indexed/dense bias API and backend selection. Do not copy old MMA kernels wholesale over the current typed-stride implementation. The numerical differences of the FP16 experiment are documented in the historical reports.
