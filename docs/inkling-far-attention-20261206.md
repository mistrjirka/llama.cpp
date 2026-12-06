# Constant-bias distant attention tiles on Volta

Base: 6cd9a69af. The existing compact-position representation stores actual key and query positions. For a group of keys whose largest nonnegative position is at least the relative extent below every query position, all corresponding bias bins are the final (clipped) bin. The new SM70 indexed MMA path checks this condition per warp, reuses the per-query final-bin value, and retains the original masks, score-addition order, online softmax, FP32 value accumulation and sink handling. The mixed near/far path reuses query positions and bias-table addresses. Negative/future positions and arbitrary reordered rows retain the existing bin semantics. Dense indices retain the original lookup. No keys are removed and no approximation is introduced by this change.

## Isolated V100 timings

Two 512-query fixtures with cached lengths 100000 and 100512, 24 query heads, 8 KV heads, D128, Q8_0 K/V, five timed samples per fixture, CUDA events. Mean of both fixture means.

| Candidate | ms | Result |
|---|---:|---|
| Baseline before/after | 70.342 / 70.132 | Control |
| Reuse query positions | 62.929 | Exact outputs |
| Constant-bias far tiles | 60.605 | Selected |
| Far tiles, repeated | 60.657 | Exact outputs |
| Far tiles with paired mask reads | 61.110 | Rejected: slower |
| 64-query MMA tile | N/A | Rejected: launch-resource check failed |

The selected variant reduces time by 13.71% versus the mean of the first round's two controls. The five timed samples per case and all tensor fingerprints are preserved in the JSON report and raw data. Round two stopped at the wide-tile failure; no completed round-two after-control is claimed.

## Full model

Inkling-2-Mini-Q8_0.gguf, 100000 cached tokens, PP1024 and TG64 timed separately, three repetitions, Q8_0 K/V, batch2048, microbatch512, 24 CPU threads, all layers offloaded. Compare earlier same-day measurements using the same model and corresponding settings.

| Configuration | Previous PP tok/s | New PP tok/s | Previous TG tok/s | New TG tok/s |
|---|---:|---:|---:|---:|
| V100 FP32 | 526.827 | 575.957 | 38.838 | 38.862 |
| V100 + 2080 Ti, physical split 60/40, FP32 | 575.136 | 600.396 | 36.527 | 36.516 |

Single-GPU prompt throughput rises by 9.33%; dual-GPU throughput rises by 4.39%. The selected single GPU run took 145.68 seconds including setup and prefix processing. The previous FP16 throughput was 564.291 tok/s on V100 and 621.437 tok/s on the two GPUs. The far path does not change FP16. These are separate full-model runs, not interleaved A/B trials. No new full-model numerical-equivalence claim is made.

## Validation and integration

The first two long fixtures produce bit-identical outputs versus original MMA (3,145,728 values). The selected candidate also matches the original MMA on shuffled keys, holes, future/extreme positions, nonzero masks, and fully masked rows, with 1,572,864 values at 100K and 98,304 at 8K. Dense-index fallback matches those edge fixtures. Sampled long FP64 relative L2 errors remain 0.00053336 and 0.00054081.

Integrated source was selectively compiled using the original SM70/75 compiler flags, replacing only the dedicated indexed MMA object when linking. Its complete decoded SM70 indexed-kernel instruction stream (20,912 lines) is identical to the measured candidate. The integrated library passes 59/59 indexed-attention tests on each GPU and reproduces the long and shuffled outputs exactly. A full clean rebuild of all objects was not repeated. The existing main build directory remains unchanged; the integrated runnable library set is in the experiment's integrated/bin directory.

The new path is automatic when the existing compact FP32 indexed MMA route is selected on V100. Other kernels and precision settings are unchanged. Physical multi-GPU splitting remains opt-in because the earlier mixed-device logit diagnostic was not exact. The production branch remains unchanged.

## Next experiment

The native wider MMA tile failed its launch-resource check. Investigate smaller accumulator tiles or an independent FA2-style schedule with grouped query-head reuse. The tested far-tile change keeps all existing attention computation and reduces bias lookup work; it does not yet separate distant attention into an independent kernel.

Raw evidence, variant source patches, compiler commands and binaries: ~/programy/inkling-bench-20261128/fp32-accum-20261205/inkling-tuning/far-attention-20261206/ on grammetry. Machine-readable evidence: docs/benchmarks/inkling-far-attention-20261206.json.
