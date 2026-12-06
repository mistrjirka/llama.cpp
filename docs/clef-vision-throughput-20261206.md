# Qwen3VL vision optimization and independent-image throughput

Two opt-in graph experiments for the BF16 Qwen3VL vision encoder, tested
with Clef 27B Q4_K_M on Tesla V100 32 GB. The language model, image resolution,
classification schema and original projector file are unchanged.

- `LLAMA_VISION_FA_PAD=80`: pad D72 Q/K/V with zeroes to D80, retain the
  original softmax scale, crop the attention output to D72 before the output
  projection. This selects existing Volta tensor-core Flash Attention.
  D96 is also available for experiments but slower.
- `LLAMA_VISION_BF16_AS_F16=1`: convert BF16 projector matrices to FP16 in
  the graph. The existing Volta FP16 cuBLAS path uses FP32 sums and output.
  This avoids the BF16-to-FP32 SGEMM fallback. This flag was tested only on
  Volta; the current Turing F16 GEMM precision policy differs.

Both flags are disabled by default. Scope: Qwen3VL projector only. The D72
padding path additionally requires unmasked F32 Q/K/V without attention sinks.
No changes to the text model or global CUDA precision settings.

## Latency

Five matched construction frames, 1024 image-token budget, warmed server,
one choice question, GPU projector. Mean local HTTP latency:

| Configuration | ms |
|---|---:|
| Original, mean of before/after controls | 1776.02 |
| D80 attention | 1641.73 |
| D96 attention | 1674.20 |
| FP16 projector matrices only | 1563.29 |
| D80 plus FP16 matrices | 1458.38 |

Combined latency reduction 17.89%. The BF16 weight audit covers 110
matrices and 455,897,088 values: 164,731 change on FP16 round-trip,
22,346 nonzero values round to zero, all remain finite, relative L2
error 2.61e-8. Activations and attention reduction order also change, so
this is not an exact numerical transformation.

Two matched Nsight requests before and after the combined change:

| Kernel category | Before (ms) | After (ms) |
|---|---:|---:|
| Vision attention | 248.84 | 113.94 |
| SGEMM | 287.52 | 8.57 |
| CUTLASS GEMM | 744.89 | 791.44 |
| Other named Volta tensor-core GEMM | 11.05 | 28.46 |
| Remaining kernels | 378.22 | 419.08 |
| HTTP request | 1784.11 | 1485.66 |

The categories are inferred from kernel names, within the client request
windows. They are summed GPU kernel durations, not independently timed
encoder/backbone phases. The remaining matrix calculations are the largest
aggregate target. A future narrow optimization can investigate converting
vision weights once at load instead of for each request.

## Many independent images

Same 16 image inputs and schema in every run. Model loading and warmup
excluded. Each independent request produces its own result, no shared
image/context cache. Dynamic queue distributes work to the available
workers. The dual configuration uses the optimized V100 path and the
original RTX 2080 Ti path, with a complete model resident on each GPU.

| Configuration | Total seconds | Images/s | Mean request seconds |
|---|---:|---:|---:|
| Original V100, one slot | 28.761 | 0.5563 | 1.797 |
| Optimized V100, one slot | 23.241 | 0.6884 | 1.452 |
| Optimized V100, four concurrent slots | 22.364 | 0.7154 | 5.066 |
| Independent V100 + 2080 Ti workers | 13.145 | 1.2172 | 1.606 |

Dual workers process 9 and 7 images respectively. Throughput is 1.77x
the optimized single GPU and 2.19x the original single GPU. Four slots
give only a 3.9% throughput increase over one optimized slot, with much
higher request latency.

All 16 chosen options agree with the original single-GPU run in all
three configurations. Maximum probability difference is 0.03332. This
is a small matched workload, not a labeled accuracy evaluation or proof
of native numerical parity. Therefore the new kernel paths remain opt-in.

The Qwen3VL encoder currently does not advertise batch support. Its
two-entry temporal input path handles video pairs, not independent
images. The Clef joint head also currently rejects multiple sequences.
Concurrent slots and independent GPU workers are not true tensor
batching. For true batching, the encoder needs separate attention
groups for same-size independent images, and the decision graph needs
per-sequence question/option isolation. Neither change is implemented
or benchmarked here. For several decisions about one image, use the
existing joint-schema API rather than duplicate image requests.

Raw evidence, worker harness and Nsight captures:
~/gigant/chatgpt-work/construction-activity-pilot/decision-perf-20261206
Machine-readable evidence: docs/benchmarks/clef-vision-throughput-20261206.json.
