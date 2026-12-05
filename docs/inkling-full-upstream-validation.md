# Full V100 fork upstream integration: 2026-12-05

Branch: `integration/inkling-v100-20261128`. Upstream `4066b9d406ec1dd4f82809cd735f515adca607ce` is included in its history. All 32 original conflict files and the two later MTP conflicts are resolved.

The main numerical tests and all Inkling measurements use `647ca8004acb4f03e2507e8256597f40d294363f`. The later fixes through `2e827683e` only change Qwen4 gathered attention when the value cache is transposed. The full build also passes with that fix.

This is the full fork integration. The separate `integration/inkling-upstream` branch contains upstream plus the first two Inkling optimizations. Production `v100-optimized` remains at `7be506e435a6ad1689d00f5e438546360a707a49`.

## Changes retained and adapted

- CUDA: V100/Turing attention kernels, normalization fusions, indexed attention, routed quantized matvec, streamed expert matmul and expert prefetch.
- Recurrent models: upstream GDN replay API alongside the fork's normalization, indexed-state and snapshot paths. The fork extension has a distinct API name to prevent argument reinterpretation.
- Context and cache: upstream batch APIs, per-layer rotations, cache geometry and new graph-result ownership.
- Server: prompt-cache pooling, request prefill, checkpoint policy, speculative/MTP support and layer-first prefill. Persistent files exclude device-only checkpoint envelopes and adapter entries whose identity the file format cannot represent.
- Qwen4: new upstream pooled-key cache and MTP handling alongside compact gathered attention and layer-first execution.
- Inkling: exact BF16 controller/routed matvec and clipped relative positions, plus an opt-in NVFP4 MMQ tile override. Other experimental approximation and relative-bias variants remain on the separate experimental branch.
- Validation fixes: corrected MMVQ host/kernel row arguments, an empty-group streamed-DMA slot race, a host-filled Qwen4 gather padding row, and contiguous value cells for gathered attention without Flash Attention.

No force push or production deployment is part of this integration.

## Build and focused checks

Release build with CUDA 12.9, GCC/G++14, SM70 and SM75, CUDA graphs, static backend registration and no NCCL. `llama-bench`, `llama-server`, backend operators, cache tests, recurrent rollback test binary, streamed-MoE test binary and selected server tests build successfully.

| Coverage | V100 passed | RTX 2080 Ti passed | Unsupported |
|---|---:|---:|---|
| Attention and normalization | 50 | 53 | Three V100 KV-row cases require upstream's SM75+ path |
| Recurrent, routing, top-k, short-conv, MMVQ, Inkling | 136 | 136 | Two GDN Q/K-stride layouts per GPU, also rejected upstream |
| Real-weight streamed-MoE probes | 5 | 5 | None |

There are 375 numerical operator passes, ten streamed-MoE probe passes and seven explicit unsupported operator cases. CPU `test-kv-cache`, `test-kv-indexed-remove`, `test-request-prefill`, `test-server-checkpoint-policy` and `test-mtp-draft-budget` pass 5/5. These CPU and V100 attention/norm checks used `5500a8895`; subsequent changes only update the Qwen4 graph and the QSA test fixture.

Both GPUs separately pass seven Inkling `LOOP_CTRL` cases and six routed BF16 cases. The QSA fixture checks valid top-k sets for both backends and the specified lowest-index tie order for CUDA. It does not impose an unspecified `std::partial_sort` tie order on CPU.

Streamed probes use real Q5_K gate/up and Q6_K down expert weights from Ornith-1.5-35B-A3B. They cover sparse pageable copies, pinned copies, trimmed and complete-K groups, and the empty-group slot-reuse case. Every probe recorded streamed calls. Worst maximum absolute/relative-L2 errors against resident execution were `1.49e-7 / 1.09e-7` on V100 and `2.98e-7 / 1.94e-7` on Turing.

These checks do not directly cover the dedicated Volta MTP shortlist, dense Turing PXQ SwiGLU, full-model quality or every server workflow.

## Inkling performance

Model: `Inkling-2-Mini-UD-Q8_K_XL.gguf`. Q8_0 K/V cache, Flash Attention, 99 GPU layers, batch2048 and 24 CPU threads. Ubatch512 on V100,128 on RTX2080Ti. Each entry is mean +/- sample standard deviation from two repetitions after warmup. Context means already cached tokens, followed by the measured prompt or generation workload.

Legacy uses the same merged binary with `LLAMA_INKLING_LEGACY=1`. Fast uses the default optimized path. Tuned adds `LLAMA_INKLING_NVFP4_MMQ_J=32`. Legacy is not a separate pristine upstream build.

| GPU | Cached tokens | Mode | Prompt tokens | Prompt tok/s | Generated tokens | Generation tok/s |
|---|---:|---|---:|---:|---:|---:|
| V100 | 8,192 | legacy | 512 | 824.18 +/- 15.77 | 64 | 42.35 +/- 0.26 |
| V100 | 8,192 | fast | 512 | 831.15 +/- 12.13 | 64 | 47.49 +/- 0.42 |
| V100 | 8,192 | tuned | 512 | 829.10 +/- 14.67 | 64 | 47.52 +/- 0.41 |
| RTX 2080 Ti | 8,192 | legacy | 512 | 481.06 +/- 0.05 | 64 | 47.87 +/- 0.30 |
| RTX 2080 Ti | 8,192 | fast | 512 | 481.07 +/- 1.52 | 64 | 52.96 +/- 0.55 |
| RTX 2080 Ti | 8,192 | tuned | 512 | 549.22 +/- 3.82 | 64 | 52.81 +/- 0.58 |
| V100 | 100,000 | fast | 1024 | 432.59 +/- 1.97 | 64 | 37.92 +/- 0.28 |

At 8K context, default generation improves 12.1% on V100 and 10.6% on Turing relative to legacy mode. The tile override improves Turing prompt processing by 14.2%, with no useful V100 gain in these measurements. Default generation differs from the earlier upstream-plus-two-optimizations candidate by -0.02% on V100 and +0.16% on Turing, both smaller than run variation.

The 100K-context measurement uses only the default path on V100. It has no matched legacy comparison, so it supports a measured speed and successful execution, not a long-context speedup claim.

[Machine-readable measurements, samples and commands](benchmarks/inkling-full-20261205.json)

```sh
export CUDA_VISIBLE_DEVICES=<one GPU UUID>
unset LLAMA_INKLING_LEGACY LLAMA_INKLING_NVFP4_MMQ_J
./build-cuda/bin/llama-bench \
  -m /path/to/Inkling-2-Mini-UD-Q8_K_XL.gguf \
  -p 512 -n 64 -d 8192 -ngl 99 -fa on \
  -ctk q8_0 -ctv q8_0 -b 2048 -ub 512 -t 24 -r 2 --progress -o jsonl
```

Use `-ub 128` on Turing. For V100 long context, use `-p 1024 -n 64 -d 100000`.

## Qwen4 model-level investigation

Follow-up: [causal numerical investigation](qwen4-numerical-investigation-20261205.md). Matching the expert reduction policy removes the layer-first difference exactly in this fixture. Attention has a real inherited F32-request/F16-accumulator contract mismatch. The rounding explanation below does not establish that the attention difference is harmless.

The real-weight fixture retains two layers, sixteen experts and the full output vocabulary. It omits the very large PLE embedding table and is a graph-path fixture, not a quality model. The driver uses 1,088 fixed prompt tokens, one decode token, F16 cache and a 64-token microbatch.

All four modes execute with finite logits and identical argmax: normal, gathered attention, layer-first and combined layer-first/gather. Gather is observed in prefill and decode. Both layer-first modes execute stage graphs. Repeated normal outputs are bit-identical.

The fixed output-equivalence gates are maximum absolute error <=0.02, relative L2 <=0.001, finite output and identical argmax. F16/Flash-Attention comparisons fail those gates: relative L2 is 0.00508-0.00696 and maximum absolute error is 0.01756-0.02838. These failures are preserved and are not counted as passes.

The gather trace has identical layer0 output, Q/K/V attention inputs and top-k indexer results. All 321 gathered query masks select the same 32-35 cache rows as normal. Its first difference occurs at attention output, with relative L2 `0.000293656` and maximum absolute error `0.0017737`. The following projection amplifies this difference.

Against an independent CPU FP64 attention reference at that location, normal has relative L2 `2.446e-4` and maximum absolute error `0.001703`; gather has relative L2 `2.053e-4` and maximum absolute error `0.000857`. Gather is slightly closer to reference. Normal and gathered attention use different CUDA FP16 reduction layouts, so this evidence supports precision/reduction drift rather than incorrect row selection.

Layer-first has bit-identical recurrent layer0 outputs in all 18 chunks. Expert inputs, router logits, top-k IDs and route weights also match bit-for-bit. Differences arise after grouped layer0 MoE processing. The first Q/K/V differences are around `8e-8` relative L2, while later chunks reach approximately `5.9e-4` before attention. QSA masks remain identical.

A separate real-weight expert probe isolates this effect. On V100, all 56 comparisons are bit-identical. On Turing, changing the reduction to the layer-first complete-K path introduces up/gate relative L2 up to `9.05e-8`, activation relative L2 up to `1.38e-7`, and down-projection relative L2 up to `5.254e-5` with maximum absolute error `0.000497717`. All eight down-projection controls using identical activation inputs are bit-identical. Forcing complete-K in the normal batch shape reproduces the layer-first error metrics. This supports reduction roundoff amplified by activation quantization, rather than a different recurrent state or expert selection.

With Flash Attention disabled and the cuBLAS F32 override enabled, the corrected normal/gather paths both execute with finite logits and matching argmax. Prefill outputs are bit-identical. Decode still fails the relative-L2 gate: maximum absolute error `0.0191917`, relative L2 `0.00529518`. The cuBLAS override does not force every single-token kernel to F32. After the cache-layout correction, FA-on normal/gather outputs remain bit-identical to their pre-fix outputs.

The strict Qwen4 output-equivalence gate remains unmet. The diagnostics identify precision mechanisms and fix the runtime crashes; they do not establish full-model quality or turn the failed comparisons into passes. This branch is an integration candidate, not a production promotion.

## Evidence on the development host

Raw results remain in `~/programy/inkling-bench-20261128`:

- `full-merge-build-validated.log`, `full-merge-build-qwen4-vaxes.log` and `full-cpu-tests.log`.
- `full-merge-{v100,turing}-focused-summary.json` and group logs.
- `focused-{volta,turing}-summary.json` and operator/streamed-MoE logs.
- `full-{v100,turing}-{legacy,fast,tuned}-r1.{jsonl,log,metadata.json}`.
- `full-v100-fast-100k-r1.{jsonl,log,metadata.json}`.
- `qwen4-smoke-20261205/`, including fixed comparison gates, logits and diagnostic traces.
- `qwen4-grouped-mmq-summary.json`, both GPU probe results and the external probe source.

## FP32 accumulation experiment, 2026-12-05

The opt-in FP32 value-accumulation variant is implemented and measured in [the FP32 attention report](fp32-attention-20261205.md). Inkling prompt-processing time increases by 4.21% on V100 at 8K cached context, 1.66% on RTX 2080 Ti at 8K, and 13.35% on V100 at 100K. Generation speed remains within the observed variation.

Independent attention error is 3.71x to 11.68x lower. The original Qwen strict output-equivalence gate still fails. V100 matrix-attention kernels have substantial register spills and need further tuning. The option defaults to OFF.
