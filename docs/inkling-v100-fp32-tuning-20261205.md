# V100 Inkling 100K: reducing FP32 attention cost

Measured on 2026-12-05. This follows the [original FP32 accumulation experiment](fp32-attention-20261205.md). The selected change reuses half-rounded attention probabilities in float shared memory, so each consuming lane no longer converts the same probability again. FP32 sums, input rounding, operation order, cache format and kernel geometry stay unchanged.

With 100,000 tokens already cached, processing another 1,024 tokens takes 2.69107 -> 2.65418 seconds. The selected change saves 1.37% of prompt-processing time, or 36.894 milliseconds. FP32's added time versus FP16 falls from 13.88% to 12.32%. Most of the penalty remains.

## Full-model results

All three variants were measured again in the same session. PP is prompt processing and TG is token generation. Each stage has three samples. Values after `+/-` are sample standard deviations. Elapsed-time comparisons use raw mean nanoseconds, not the mean token-rate ratio.

| Existing cache and stage | FP16 tok/s | Original FP32 tok/s | Selected FP32 tok/s |
|---|---:|---:|---:|
| 100K PP | 433.345 +/- 1.304 | 380.526 +/- 2.247 | 385.812 +/- 1.785 |
| 100K TG | 38.002 +/- 0.224 | 38.008 +/- 0.219 | 38.004 +/- 0.222 |
| 8K PP | 817.721 +/- 8.918 | 792.046 +/- 8.530 | 796.233 +/- 10.868 |
| 8K TG | 47.596 +/- 0.341 | 47.665 +/- 0.347 | 47.740 +/- 0.346 |

| 100K cached PP, 1,024 tokens | FP16 | Original FP32 | Selected FP32 |
|---|---:|---:|---:|
| Mean elapsed seconds | 2.36303 | 2.69107 | 2.65418 |
| Added time versus FP16 | 0% | +13.88% | +12.32% |

At 8K, the added PP time falls from 3.24% to 2.70%. The 3.369-millisecond difference is smaller than the sample variation. Generation differences are also smaller than sample variation. Three samples do not establish a general confidence interval. The older 13.35% 100K result belongs to the preceding experiment; the table here uses fresh matched controls.

There is no demonstrated whole-process speedup. The complete 100K benchmark process took 195.548 seconds with FP16, 210.685 seconds with original FP32 and 211.099 seconds with A. These are one process observation per variant, including loading, cache construction, warm-up and all PP/TG repetitions. They do not isolate initial cache construction.

The option remains experimental and defaults to OFF. Build with `-DGGML_CUDA_FA_FP32_ACC=ON` to use FP32 accumulation. The new staging optimization applies only to NVIDIA SM70, D128 indexed-bias attention, and the 32-query tile. It does not address the separate D256 matrix-attention spill problem or the previously failing strict Qwen output-equivalence gate.

[Machine-readable measurements, identities and evidence](benchmarks/inkling-v100-fp32-tuning-20261205.json).

## Why 100K was expensive

The real Inkling model uses the indexed-bias TILE attention kernel with 24 query heads, eight KV heads and 128 dimensions per head. The traced kernel launches 256 threads per block with a `(16, 2, 24)` grid. Original FP32 uses 128 registers per thread, the same count as the original FP16 path. It does not have the large register-spill problem found in the separate D256 MMA experiment.

A diagnostic Nsight Systems trace places the TILE attention kernel at 56.55% of summed GPU kernel time in the final cached prompt-processing window. The separate output-combine kernel adds 0.20%. The 96 TILE calls split into 16 long calls totaling 1.334 seconds and 80 short calls totaling 0.107 seconds. The full-context versus sliding-window attribution comes from model geometry and is an inference. The time window is approximate: it ends at the final GPU kernel and starts one benchmark-reported prompt duration earlier. There are no NVTX stage markers, and profiler timing is not used as the clean performance result.

Q8 cache dequantization accounts for 14.75 milliseconds, or 0.58% of that summed GPU kernel time. Cache storage is Q8_0, but this TILE implementation converts K/V to half before attention. The main additional cost is inside the value-sum loop: the compiled FP32 path uses two scalar value FMA instructions where FP16 used one packed half-pair instruction, plus repeated half-to-float conversions.

## Changes tested

Each candidate retains the same numerical operations and half probability rounding. All timings below are isolated attention graphs with synthetic activations and actual model relative-position weights. They are not full-model throughput or quality measurements.

Each duration below is the sum of the first and second 512-query graph times in milliseconds. Use each paired comparison, since the pairs ran at different times. CUDA events run on the actual backend stream. Initialization, uploads and output reads are outside the timed interval. The graphs include Q8-to-half device conversion.

| Paired comparison | Full attention, reference -> candidate | Time change | Sliding window, reference -> candidate | Time change |
|---|---:|---:|---:|---:|
| Original FP32 -> A | 161.436 -> 155.564 ms | -3.64% | 2.513 -> 2.378 ms | -5.37% |
| A -> A+B | 155.564 -> 164.404 ms | +5.68% | 2.378 -> 2.467 ms | +3.73% |
| A -> A+C | 155.513 -> 158.071 ms | +1.65% | 2.371 -> 2.378 ms | +0.29% |

A reduces isolated full-attention graph time by 3.64-4.02% across the repeated comparisons. The FP16 control took 132.749 milliseconds for the same two long graphs. Isolated attention gains do not translate one-for-one into the complete model.

Candidate A is retained. It explicitly rounds each probability to half as before, widens it once to float, and lets the consuming lanes reuse the float value. The denominator still sums the original unrounded probability. It keeps the original key-loading width and half V storage.

Candidate B doubled the key-loading width from 64 to 128. It reduced static barriers from 17 to nine, but measured shared-memory store bank conflicts rose from zero to 7,176,031 in the sampled warmed kernel. Its full-attention graph became 5.68% slower than A. This is diagnostic evidence for the regression, not a measured percentage attribution of runtime.

Candidate C widened already-half V values once for reuse in shared memory. It reduced conversion instructions further, but the measured full-attention graph was 1.65% slower than A. The larger float V staging also increases shared-memory traffic. We did not isolate a causal percentage for that tradeoff. B and C are absent from the final source, and their evidence remains saved.

## Compiled resources

The table is for the exact SM70 D128 indexed-bias 32-query kernel. Instruction counts are static emitted code, not dynamic work or a prediction of runtime.

| Resource | Original FP32 | A, retained | A+C, rejected |
|---|---:|---:|---:|
| Registers per thread | 128 | 128 | 128 |
| Stack bytes per thread | 32 | 48 | 32 |
| Shared bytes per block | 21,504 | 25,600 | 32,768 |
| Half-to-float instructions | 3,088 | 2,592 | 2,144 |
| Total static instructions | 10,215 | 9,797 | 9,389 |
| Static local loads/stores | 12 | 28 | 14 |
| FP32 FMA instructions | 2,076 | 2,076 | 2,076 |
| Barriers | 17 | 17 | 17 |

A removes 496 static conversion instructions while retaining the same arithmetic order. The selected SM75 kernel has an identical normalized instruction stream and resource row to original FP32. Source review confirms that FP32 OFF and non-target paths retain the previous types and operations. They were not given a new full hardware benchmark campaign.

## Accuracy and scope

The final selected A binary is bit-identical to frozen original FP32 for 3,247,104 output values across both long chunks and the Q33/KV1057 odd tail. All six earlier numerical probes also remain bit-identical. All seven selected existing operator cases pass the unchanged `5e-4` normalized mean-square error limit, including Q65 with shuffled cache rows and masked negative row entries. The final rebuild has the same CUDA-library SHA256 as the measured frozen A binary.

| Fixture | FP16 relative L2 error | Original FP32 and A relative L2 error | A exact-output match |
|---|---:|---:|---:|
| First 100K chunk | 0.030160435 | 0.000330501 | Yes |
| Second 100K chunk | 0.031369291 | 0.000329257 | Yes |
| Q33 / KV1057 tail | 0.001468231 | 0.000260809 | Yes |

On this long fixture, the original FP16 controls exceed the unchanged error gate: NMSE is `9.0965e-4` and `9.8403e-4`. Original FP32 and A pass at `1.0923e-7` and `1.0841e-7`. The failed FP16 controls remain reported separately. They do not change candidate acceptance or the threshold.

The long fixture uses deterministic synthetic activations, the actual layer-11 relative-position table, causal masking, model-derived position scaling, 1,025 relative-distance bins, zero sink inputs, and the interleaved tensor layout derived from source. Query-dependent synthetic sink projections are already subtracted from the bias bins. It includes Q8-to-half device conversion. The independent CPU reference uses binary64 arithmetic and accounts for effective half-staged inputs.

Output identity checks cover every output element. The long-fixture binary64 reference samples 12 query positions and five heads, with all 128 output dimensions. These are attention checks, not a new full-model accuracy or perplexity result. Existing acceptance thresholds stay unchanged.

The sliding-window control uses the actual layer-0 relative-position table, a 1,024-token window and 1,536 cache cells. Its ring rotation is a source-derived assumption, not a runtime recording. Both fixtures omit the surrounding model work. Repeated isolated graphs can have different GPU cache and clock behavior from the complete model, which is why the selected change is also measured in complete-model PP/TG stages.

## Remaining limit

A still emits 2,048 scalar value FMA instructions where FP16 used 1,024 packed half-pair value instructions. Its diagnostic kernel counters show 20.07% math-pipeline throttle, 3.17% barrier stalls and zero shared-store bank conflicts. These percentages measure stall cycles normalized by active warps and are not additive fractions of elapsed time. The source and measured counters support arithmetic throughput as the larger remaining constraint.

A possible next step is a tensor-core value computation with FP32 accumulators that supports Inkling indexed bias. That requires a different tile layout and changes the grouping of additions. Its accuracy and speed are unmeasured. This report does not assign an estimated speedup to it.

## Reproduction and identities

The persistent worktree is `/home/jirka/programy/llama-v100-inkling-full-20261128`. Evidence, frozen binaries, raw logs, fixture sources, references and saved outputs are in `/home/jirka/programy/inkling-bench-20261128/fp32-accum-20261205/inkling-tuning`. The JSON report records file hashes and exact commands. Embedded benchmark build-version strings can be stale from the existing CMake configuration. Source-file and loaded-library hashes identify the tested code.

For the 100K model comparison, each binary runs the same command with its own matching shared libraries and the V100 selected by UUID:

```sh
llama-bench -m /home/jirka/models/Inkling-2-Mini/Inkling-2-Mini-UD-Q8_K_XL.gguf \
  -p 1024 -n 64 -d 100000 -ngl 99 -fa on -ctk q8_0 -ctv q8_0 \
  -b 2048 -ub 512 -t 24 -r 3 --progress -o jsonl
```

The 8K control uses `-p 512 -n 64 -d 8192` with the same remaining settings. The benchmark produces separate prompt-processing and token-generation rows, each at the stated cache depth. It is not a single combined 1,024-then-64 request. The complete process also loads the model, constructs the cache and performs warm-up. Its wall time is recorded separately and is not an isolated cache-construction measurement. Candidate profiling, compilation and GPU validation do not overlap clean model timing.

All benchmark environment overrides for attention routing and Inkling experimental paths are cleared by the saved runner. No legacy attention override, precision relaxation, cache-format change or acceptance-threshold change supplies the improvement.
