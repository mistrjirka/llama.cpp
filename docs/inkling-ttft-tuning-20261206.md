# Volta indexed attention tuning and time to first token

Base: 2acd3ce6a. Selected: keep Q in shared storage, retain 64-key tiles and the original K loading width, load V in 64-value slices (32 half2). The configuration is enabled only in the dedicated indexed MMA translation unit. FP32 sums, key reduction order, masks, cache representation and all other kernels are unchanged.

## Measurements

Inkling-2-Mini-Q8_0.gguf, V100 32 GB, Q8_0 KV, FP32 accumulation, 100,000 cached tokens, 1,024-token append, batch 2048, microbatch 512, 24 CPU threads. TTFT starts before constructing the append batch and ends after processing, greedy sampling, and conversion of the first token to a text piece. Loading, restoring the prefix and HTTP/network/server scheduling are excluded. Five timed samples from the same saved prefix, after warmup. These are local inference measurements, not HTTP end-to-end latencies.

Initial 100K prefix processing in the previous run took 126.725 seconds. Initial fixed-append TTFT was 1.769 seconds.

### Operator sweep (512 queries)

Two synthetic faithful-shape attention fixtures, 100000 and 100512 cached tokens; five CUDA-event samples each.

| Configuration | Time (ms) | Exact vs existing kernel |
|---|---:|---|
| Baseline (round 3 control mean) | 60.712 | yes |
| Q in shared storage | 54.542 | yes |
| Larger 128-key tile | 53.478 | no |
| Shared Q, narrower K/V loads | 51.793 | no |
| Shared Q, narrower K loads only | 49.498 | no |
| Shared Q, narrower V loads only | 48.550 | yes |

Selected time decreases by 20.03% relative to the round 3 controls. The K-only and K/V changes produce the same small isolated error because they change the accumulation order of QK. The V-only change avoids that. Two wider tile configurations fail the launch-resource check. The optional 256-key tile compilation was stopped without a measured result. Slower or numerically different candidates remain outside the selected source.

### Actual TTFT, five distinct appends

| Configuration | Mean (ms) |
|---|---:|
| Baseline before | 1750.952 |
| Baseline after | 1759.052 |
| Shared Q | 1659.287 |
| Shared Q + narrow K/V | 1597.508 |
| Selected shared Q + narrow V | 1545.168 |

Selected latency is 11.96% lower than the average of both baseline runs, or approximately 663 appended tokens per second including first-token selection. This is not a separate llama-bench PP measurement. All 1,000,290 last-token logits across the five different appends match the original exactly. The K/V variant instead changes maximum probability total variation by up to 2.935 percentage points, despite matching the first-token choice.

The selected integrated library also gives 27.53 ms mean TTFT for a single appended token on V100 and 1.593 s for a fixed 1,024-token append on V100+2080 Ti (physical 60/40 layer split). Those are separate workloads. The dual result uses the restored single-device prefix and does not establish mixed-device numerical equivalence. Physical split remains opt-in.

### Exact-range Nsight Systems profiles

The captured NVTX cached_ttft range contains the measured append only. Time below is elapsed GPU kernel duration summed by short name, not a CPU call breakdown.

| Category | Before (ms) | After (ms) |
|---|---:|---:|
| Long attention, 16 calls | 1006.22 | 794.50 |
| Quantized matrix multiplication, 192 calls | 315.12 | 315.75 |
| Sliding-window attention, 80 calls | 91.80 | 92.04 |
| Entire captured request | 1778.33 | 1564.18 |

Long attention is still about half of request latency, with weight calculations the next largest measured bottleneck. A useful next experiment is grouped-query-head reuse of K/V reads with a different tensor-core schedule. That has not been implemented here.

## Validation and release scope

The winning source was selectively compiled using the original SM70/75 build flags and linked against the unchanged objects. Its indexed SM70 instruction stream matches the measured candidate exactly. The integrated library passes 59/59 indexed-attention tests on each GPU. The two long attention fixtures and shuffled-cache edge fixture reproduce previous output values exactly. The selected candidate's five full-model appended-prompt comparisons also pass bitwise. This does not constitute a comprehensive full-model accuracy or cold-prefix equivalence test.

The runtime library set is in the existing experiment directory under profile-ttft/selected-integrated/bin. The main build directory is not replaced and a complete clean build was not repeated. The production branch remains unchanged.

Raw evidence, saved prefix, probe source, compiler/link commands, timings and Nsight reports: ~/programy/inkling-bench-20261128/fp32-accum-20261205/inkling-tuning/far-attention-20261206/profile-ttft/. Machine-readable evidence: docs/benchmarks/inkling-ttft-tuning-20261206.json.
