# Native D72 vision attention on Volta

The earlier Qwen3VL graph workaround padded 72 channels to 80 and cropped
the output. This change instead uses the existing MMA kernel's internal
padded tiles while keeping the actual Q/K/V and output tensors at D72.

Opt-in: GGML_CUDA_VOLTA_D72_FA=1 and LLAMA_VISION_FA_PAD=0.
The existing LLAMA_VISION_BF16_AS_F16=1 projector experiment is independent.
The new dispatcher accepts only aligned, unmasked, ordinary equal-length
F32-Q/F16-KV self-attention on SM70, no sinks/bias/softcap/GQA, one sequence,
at least 128 query tokens. Other cases retain the previous dispatch.
No change to the global accumulation setting.

## Validation

At 4300 patches, 16 heads, synthetic deterministic input: original TILE
9.1869 ms, padded MMA 3.5970 ms, native MMA 3.6094 ms. Sampled FP64
relative L2 errors: 0.007764, 0.003504, 0.003504 respectively. Native and
padded outputs match bitwise for all values at seven lengths from 129 to
6400. The final alignment guard and six new backend test cases passed on
both V100 and RTX 2080 Ti.

11 matched Clef 27B Q4_K_M image requests, fixed 1024 image-token budget,
FP16 projector experiment enabled for all runs, profiled with Nsight:

| Attention | Mean HTTP latency | Sum of vision attention kernels |
|---|---:|---:|
| D72 TILE | 1568.16 ms | 244.75 ms |
| External D80 padding | 1471.91 ms | 114.85 ms |
| Native D72 | 1451.91 ms | 115.24 ms |

All 11 full answers exactly match the external-padding path. All 11 choices
match TILE, but probabilities differ (maximum absolute 0.035806). These
are matched image inputs, not a labeled accuracy evaluation. The timing
run preceded the final alignment guard. The added guard preserves the
tested normal layouts. The globally FP32-accumulating build was not rebuilt.

An experimental direct 72-wide internal tile failed the initial numerical
test (nonfinite output) and was rejected. It is not part of this release.
The old padded path remains available as a control.

Machine-readable results: docs/benchmarks/vision-native-d72-20261206.json.
Raw operator outputs, candidate patch and Nsight captures:
~/gigant/chatgpt-work/construction-activity-pilot/decision-perf-20261206.
