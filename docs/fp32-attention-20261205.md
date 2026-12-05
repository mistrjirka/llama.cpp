# FP32 attention accumulation: cost and accuracy

Measured on 2026-12-05. Code commit: `045dff3d8e7f26b8f4fea0dfa4931dbfc8eaf2cf`.

Follow-up: [V100 Inkling 100K tuning](inkling-v100-fp32-tuning-20261205.md) reduces the cached-prompt penalty to 12.32% in a new matched comparison. The measurements below describe the original implementation.

FP32 value accumulation adds 4.21% prompt-processing time for Inkling on V100 at 8K cached context, 1.66% on RTX 2080 Ti at 8K, and 13.35% on V100 at 100K. Generation speed is unchanged within the observed variation. Independent attention error falls by 3.71x to 11.68x. The strict Qwen output-equivalence gate still fails.

The option is experimental and defaults to OFF. The V100 D256 matrix-attention implementation has a large register-spill cost, so these results do not support enabling it globally without further work.

[Complete machine-readable measurements and provenance](benchmarks/fp32-attention-20261205.json).

## What changes

`-DGGML_CUDA_FA_FP32_ACC=ON` keeps NVIDIA FlashAttention value sums in FP32 through accumulation, online maximum rescaling, attention-sink rescaling and shared-memory/output combine.

- The MMA path retains half-precision inputs and tensor-core computation. Volta gets an F32 value-MMA overload.
- The TILE path retains its half-precision input and probability staging, but uses F32 value multiply-adds and sums.
- The MMA output-combine chunk is halved to retain the existing shared-memory allocation. TILE reserves enough shared scratch for its F32 combine.
- KV cache storage, model quantization and kernel routing are unchanged. Softmax probabilities can still be rounded to half precision.
- Inkling indexed-bias prompt processing uses TILE. Its one-query generation path uses VEC, which already accumulates value sums in float.

This is F32 value accumulation, not an entirely F32 attention operation. The default OFF branches retain the previous arithmetic. OFF behavior was checked by source review; the original compiled build supplies the baseline.

## Inkling timings

Model: `Inkling-2-Mini-UD-Q8_K_XL.gguf`. FlashAttention ON, Q8_0 K/V caches, 99 GPU layers, batch 2,048, 24 CPU threads. Microbatch is 512 on V100 and 128 on RTX 2080 Ti. No legacy or tile-routing environment override is set.

PP means prompt processing. TG means token generation. Each stage has three samples. Values after `+/-` are sample standard deviations. More time is `baseline tok/s / FP32 tok/s - 1`, not throughput loss.

| GPU and existing cache | Stage and tokens | Current tok/s | FP32 tok/s | More elapsed time |
|---|---|---:|---:|---:|
| V100, 8,192 cached | PP 512 | 837.13 +/- 8.98 | 803.30 +/- 9.05 | +4.21% |
| V100, 8,192 cached | TG 64 | 47.60 +/- 0.34 | 47.71 +/- 0.34 | -0.22% |
| RTX 2080 Ti, 8,192 cached | PP 512 | 484.85 +/- 1.23 | 476.94 +/- 1.21 | +1.66% |
| RTX 2080 Ti, 8,192 cached | TG 64 | 53.32 +/- 0.42 | 53.12 +/- 0.43 | +0.37% |
| V100, 100,000 cached | PP 1,024 | 432.53 +/- 0.99 | 381.58 +/- 1.86 | +13.35% |
| V100, 100,000 cached | TG 64 | 37.96 +/- 0.21 | 38.01 +/- 0.23 | -0.12% |

With 100,000 tokens already cached, processing another 1,024 tokens takes 2.367 -> 2.684 seconds, an increase of 0.316 seconds. The 64-token generation stage stays close to 38 tokens/s.

The complete 100K benchmark process, including model/setup work and initial cache construction, took 193.08 -> 210.91 seconds. That is one process-wall observation per variant, not a separately isolated cache-construction benchmark.

The three samples establish an observed cost, not a confidence interval. Generation differences are -0.22%, +0.37% and -0.12%, smaller than the observed run-to-run spread.

## Isolated D256 attention timings

These use synthetic inputs with identical shapes, with three process repetitions per shape and GPU. They measure attention operations, not full Qwen inference. The short F16 cases have 24 query heads and two KV heads. The long Q8 case has 12 query heads and two KV heads. Both the short generic fixtures and the built-in long-Q8 fixture use the test harness randomized block masks, including -INFINITY and zero blocks. These are not model-derived causal masks. Each process regenerates inputs, so these are matched shapes and configurations, not bit-identical random data. The earlier finite-mask description of the short fixtures was corrected after checking test_generic_op::initialize_tensors and init_tensor_kq_mask.

Dispatch labels follow the unchanged routing code for the recorded shapes and cleared environment. They were not captured with a runtime profiler.

| GPU | Shape | Inferred dispatch | Current | FP32 | More time |
|---|---|---|---:|---:|---:|
| V100 | 64 queries / 1,280 cache, F16 | MMA | 114.96 us | 342.53 us | +197.94% |
| V100 | 32 one-query streams / 256 cache, F16 | TILE | 52.27 us | 55.55 us | +6.26% |
| V100 | 1,000 queries / 101,120 cache, Q8 | MMA | 27.20 ms | 97.25 ms | +257.56% |
| RTX 2080 Ti | 64 queries / 1,280 cache, F16 | MMA | 103.48 us | 129.36 us | +25.01% |
| RTX 2080 Ti | 32 one-query streams / 256 cache, F16 | MMA | 59.19 us | 61.37 us | +3.68% |
| RTX 2080 Ti | 1,000 queries / 101,120 cache, Q8 | MMA | 33.86 ms | 36.18 ms | +6.85% |

### Why the V100 matrix path is expensive

The D256 Volta tile holds 256 FP32 value scalars per thread. The compiler reaches 255 allocated registers and spills substantial state to the per-thread stack. The original packed-half accumulator needs fewer registers.

| Selected kernel | Registers, current -> FP32 | Stack bytes/thread | Static local load/store instructions |
|---|---:|---:|---:|
| V100 PP64, 16x4 columns | 254 -> 255 | 48 -> 928 | 171 -> 2,250 |
| V100 long Q8 compact, 32x2 | 255 -> 255 | 48 -> 808 | 171 -> 1,948 |
| RTX 2080 Ti PP64, 4x8 | 255 -> 255 | 48 -> 152 | 52 -> 115 |
| RTX 2080 Ti long Q8 INT8-QK, 16x2 | 255 -> 255 | 16 -> 24 | 31 -> 11 |

These are compiler resources and static emitted-instruction counts. They directly show increased spills, but do not assign a measured fraction of runtime to each cause. Dynamic shared memory remains 67,584 bytes/block for V100 PP64 and 49,152 for the compact long-Q8 kernel. FP32 also doubles output-combine passes and increases Volta value-MMA instruction steps.

Selective disassembly of the same D256 16x2 F16 kernel confirms that candidate value MMA uses FP32 accumulation on both architectures: its FP16 HMMA accumulator instructions disappear. The full instruction and resource evidence is in the JSON report.

A proposed follow-up is to reduce the live value tile, for example to 128 output channels per pass. It would retain FP32 sums but could repeat score/softmax work. This was not implemented or timed. Its speedup is unknown.

## Attention accuracy

Each GPU passes six deterministic independent-reference probes and six selected existing backend-operator tests. All outputs are finite. The existing normalized mean-square error limit, `5e-4`, is unchanged.

The independent CPU reference uses binary64 dot products, exponentials, normalization and weighted sums. Both raw-input and effective-input comparisons are saved. The table uses effective inputs: the reference accounts for the half-precision staging that remains in each kernel. It does not imitate half probability rounding or the device reduction order.

| Probe | V100 relative L2, current -> FP32 | Reduction | RTX 2080 Ti relative L2, current -> FP32 | Reduction |
|---|---:|---:|---:|---:|
| `tile_q8_random7` | 0.00158196 -> 0.00019984 | 7.92x | 0.00172471 -> 0.00019976 | 8.63x |
| `tile_q8_rows7` | 0.00164194 -> 0.000204779 | 8.02x | 0.00175366 -> 0.000204416 | 8.58x |
| `tile_q8_uniform4` | 0.000523559 -> 0.000141297 | 3.71x | 0.00058932 -> 0.000141734 | 4.16x |
| `tile_q8_random64` | 0.00214074 -> 0.000198175 | 10.80x | 0.00234384 -> 0.000200757 | 11.68x |
| `mma_f16_normal64` | 0.0013151 -> 0.000200169 | 6.57x | 0.0012705 -> 0.000205848 | 6.17x |
| `mma_f16_gather64` | 0.00241007 -> 0.000210013 | 11.48x | 0.000919682 -> 0.000206827 | 4.45x |

The case named `mma_f16_gather64` dispatches to TILE on V100 and MMA on RTX 2080 Ti. Names identify fixtures, not a measured kernel trace.

Residual error is about `1.41e-4` to `2.10e-4`. The uniform case demonstrates one remaining mechanism: `exp(-FATTN_KQ_MAX_OFFSET) = 0.1250177026` rounds to half `0.125`. The numerator uses the rounded probability while the denominator retains F32 weights. This predicts fractional bias `-0.00014162`. Measured means are `-0.00014130` on V100 and `-0.00014173` on RTX 2080 Ti.

## Original Qwen limitation

The existing real-weight two-layer, 16-expert diagnostic was rerun in normal, gather, layer-first and layer-first-gather modes on both GPUs, using the candidate libraries. Each run uses the same 1,088-token prompt and one decode step, F16 KV storage and all 248,320 output logits.

All eight runs complete with finite logits and matching argmax at the two checked positions. The original comparison gates remain `max_abs <= 0.02` and `relative_l2 <= 0.001`.

| GPU | Normal versus gather | Previous relative L2 | FP32 relative L2 | FP32 max abs | Original gate |
|---|---|---:|---:|---:|---|
| V100 | prefill | 0.005684 | 0.005009 | 0.023615 | FAIL |
| V100 | decode | 0.009438 | 0.006663 | 0.024157 | FAIL |
| RTX 2080 Ti | prefill | 0.006962 | 0.005524 | 0.024586 | FAIL |
| RTX 2080 Ti | decode | 0.005843 | 0.007416 | 0.029975 | FAIL |

V100 normal versus layer-first remains bit-identical. All other candidate-versus-normal mode comparisons still fail the strict gate. Local attention accuracy improves, but final-logit parity does not improve monotonically. In particular, RTX 2080 Ti gather decode differs more after this change.

The candidate normal-output drift from the previous normal output is saved separately. The previous normal output is not an accuracy oracle. This truncated model and two output positions do not establish full-model quality, perplexity or long-generation equivalence. The earlier complete-K arithmetic difference and non-FlashAttention limitations were not changed.

## Build and reproduction

Both builds use CUDA 12.9, GCC 14, Release mode and SM70/SM75 targets. Relevant CMake cache entries match except for the new F32 accumulation option. Baseline binaries were frozen before the build. Loader resolution and hashes were checked for each timing variant. No GPU timing workload overlapped another.

The baseline binary embeds `2e827683e`. Source at the experiment parent `2feb0e07d` has no differences under `ggml`, `src`, `include`, `common`, `tools` or `tests`. The candidate embeds the parent version because it was built before committing the measured source. Its five source-file hashes match code commit `045dff3d8e7f26b8f4fea0dfa4931dbfc8eaf2cf`.

From the worktree:

```sh
cmake -S . -B build-cuda-fp32 -G Ninja \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES='70-real;75-real' \
  -DCMAKE_CUDA_COMPILER=/opt/cuda/bin/nvcc \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-14 \
  -DCMAKE_C_COMPILER=/usr/bin/gcc-14 -DCMAKE_CXX_COMPILER=/usr/bin/g++-14 \
  -DGGML_CUDA_FA_ALL_QUANTS=OFF -DGGML_CUDA_FA_FP32_ACC=ON \
  -DGGML_CUDA_NCCL=OFF -DGGML_BACKEND_DL=OFF -DGGML_NATIVE=ON \
  -DLLAMA_BUILD_UI=OFF -DLLAMA_BUILD_SERVER=OFF \
  -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_TOOLS=ON \
  -DLLAMA_BUILD_EXAMPLES=OFF -DCMAKE_BUILD_TYPE=Release
ninja -C build-cuda-fp32 -j24 llama-bench test-backend-ops
```

Candidate binaries are in `/home/jirka/programy/llama-v100-inkling-full-20261128/build-cuda-fp32/bin`. Set `LD_LIBRARY_PATH` to that same directory when using the external diagnostic drivers.

The exact benchmark commands, environments, per-sample times, hashes and source patch remain under:

`/home/jirka/programy/inkling-bench-20261128/fp32-accum-20261205`

Reusable files there are `benchmark-inkling.py`, `benchmark-attention.py`, `mma-shapes.ops`, `run-precision.py`, `targeted-ops.py`, `compare-precision.py` and `run-qwen-fixture.py`. The committed JSON embeds the result tables, input geometry, compiler resource evidence and provenance.

The production branch and default build option remain unchanged.
