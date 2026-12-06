# Vision and independent decision batching experiments

2026-12-06. V100-SXM2-32GB (SM70), RTX 2080 Ti 22GB (SM75), CUDA build.
Base commit: ab514dee0. Native D72 is already on v100-optimized.
All new paths are opt-in. This is a small workload experiment, not a
general model-quality evaluation.

## Projector conversion

`LLAMA_VISION_BF16_PRECONVERT=1` converts two-dimensional BF16 Qwen3VL
CUDA projector tensors at load time. The original GGUF is unchanged.
The existing graph cast is unnecessary for already converted tensors.
Clef 27B Q4_K_M, five image requests per run, native D72, FP16 graph path
in both controls, original projector. Measured mean image-request latency:

| Image tokens | Control before | Converted | Control after |
|---|---:|---:|---:|
| 256 | 596.33 ms | 584.22 ms | 584.65 ms |
| 1024 | 1431.61 ms | 1418.77 ms | 1440.18 ms |

All five answer objects for each token budget match the controls exactly.
Mean of the controls: 590.49 and 1435.89 ms. Improvement: 1.06% and 1.19%.
The conversion is validated for this projector, not arbitrary BF16 weights.
The loader change is released as opt-in.

## True still-image batching

Eight different construction frames, resized to square 512 or 1024 pixels
for this isolated encoder test. Three timed passes per batch size, median
time per image, one pass with reversed image order. Image embeddings
are compared against serial encoding. The language model is loaded but
not executed. Timings are encoder API timings, not decision latencies.
No accuracy claim for the square resize.

`LLAMA_VISION_BATCH=1` batches equal-shaped still images.
`LLAMA_VISION_BATCH_FLAT_GEMM=1` combines token rows into larger GEMMs.
`GGML_CUDA_VOLTA_D72_FA=2` enables the tested multi-sequence MMA path
on SM70; mode 1 retains the single-sequence path.
Native D72 keeps internal 80-wide tiles, without the external pad/crop.
V100 tests use preconverted FP16 projector weights. Turing tests use
the original BF16 projector. No cross-request server encoder batching
has been implemented.

| GPU and image tokens | Method | Batch 1 | Batch 2 | Batch 4 | Batch 8 |
|---|---|---:|---:|---:|---:|
| V100 256 | Strided | 35.70 | 35.61 | 35.76 | 35.20 |
| V100 256 | Flat MMA | 35.71 | 33.58 | 32.00 | 31.87 |
| V100 1024 | Strided | 199.85 | 212.10 | 214.77 | 218.24 |
| V100 1024 | Flat MMA | 200.00 | 200.01 | 200.62 | 204.45 |
| V100 1024 | Flat TILE fallback | 200.58 | 338.57 | 339.15 | 341.74 |
| 2080 Ti 256 | Strided | 98.51 | 142.26 | 162.25 | - |
| 2080 Ti 256 | Flat | 99.21 | 93.84 | 89.19 | - |

All values in milliseconds per image. Batch four is preferred at 256
tokens on V100: 11.6% throughput gain, maximum relative embedding L2
difference 9.47e-6. Batch eight increases that difference to 0.00102
for negligible additional gain. At 1024 tokens, use batch one:
the compute is already well utilized. TILE and batching conflict strongly
on Volta. Flat GEMMs are essential on Turing too.

Patch extraction reuse (`LLAMA_VISION_PATCH_FUSE=1`) preserves serial
embeddings exactly but adds negligible speedup. Summing the two temporal
projection weights (`=2`) also provides no useful gain and changes
rounding (serial relative embedding L2 about 0.00097 / 0.00154).
Neither is recommended. The existing convolution already lowers to
im2col plus matrix multiplication.

Graph reuse (`LLAMA_VISION_GRAPH_REUSE=1`) reuses a scheduled graph for
equal-shaped still-image batches, refilling inputs on each execution.
Initial comparisons show no material speedup for 1024-token images
(about 199 ms/image), and inconsistent small-image results. Keep off.
The extra failed concurrent probe is excluded from the comparison.

## Packed independent noncausal decisions

Perplexity Decider Q5_K_M-v4, F16 vision projector, V100.
Eight independent 345-token inputs (256 image + 89 text tokens).
Images are encoded once per input before timing. Timings cover
batch construction, language evaluation and synchronization; exclude
image encoding, HTTP overhead, and model loading. Median of three
passes through eight inputs, including reversed ordering.

| Batch | Original ms/decision | Packed ms/decision | Packed decisions/s |
|---:|---:|---:|---:|
| 1 | 424.675 | 423.429 | 2.362 |
| 2 | 427.835 | 351.888 | 2.842 |
| 4 | 427.972 | 304.138 | 3.288 |
| 8 | 427.774 | 289.890 | 3.450 |

The original runtime processes the complete noncausal sequences
separately. The opt-in `LLAMA_NONCAUSAL_PACK_EQUAL=1` allows a
single forward pass only for fresh, complete equal-length protocol-v4
Qwen35 hybrid sequences with independent IDs, one final readout each,
and enough ubatch capacity. The original behavior is retained for
other inputs. Batch eight improves throughput 46.1% against batch
one, reducing processing time per decision 31.5%. The runtime logs
confirm actual packed execution. All eight choices match in every
pass; the maximum probability difference at batch eight is 0.000310
(0.031 percentage points), maximum relative L2 over the 255 class logits
is 0.001526. Not bit-identical. Further state isolation, unequal-length
fallback, mixed-request server tests and larger evaluations are needed.
The ordinary /v1/systemone server still submits separate decision tasks.
The experimental packing is validated via the direct runtime API only.

## Selection

Release native D72 and load-time conversion as independent opt-ins.
Preserve small-image batching and packed decisions on the experimental
branch. Patch fusion and graph reuse are retained for reproducibility,
not recommended. Never enable numerically different paths automatically.
The next target is serving actual independent decisions in length buckets
with the tested packing path. Reusing the same image embeddings across
questions is another candidate, not measured here.

Aggregated timing data: [JSON](benchmarks/vision-decision-experiments-20261206.json).
Raw evidence and probe sources on grammetry:
`~/gigant/chatgpt-work/construction-activity-pilot/decision-perf-20261206/`.
