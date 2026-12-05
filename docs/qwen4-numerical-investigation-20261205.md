# Qwen4 numerical differences: causal follow-up

Date: 2026-12-05. Code examined: `50dd3493be93bec96e71ae3021fd541e796f0000`. This investigation made no production source or runtime-default changes. Diagnostic drivers used the existing libraries and preserved the original output-equivalence gates.

## Result

The layer-first discrepancy is explained completely for the tested fixture by a different expert reduction policy. Attention has a separate, inherited precision-contract defect: the model requests F32 accumulation, but the selected CUDA MMA implementations retain the value-weighted running sum in F16. Non-Flash-Attention decode has additional dtype-dependent input-conversion and accumulation differences.

The previous explanation of 'rounding amplified by quantization' was incomplete. It described part of the mechanism but did not distinguish an ordinary arithmetic-order choice from failure to honor an explicit precision requirement.

| Path | Cause | New evidence |
|---|---|---|
| Layer-first on Turing | Ordinary experts may split the reduction across blocks; layer-first completes it in one block | Matching the policy makes all 248,320 logits bit-identical in both prefill and decode |
| Layer-first on V100 | No difference in this fixture | Unmodified ordinary and layer-first modes are bit-identical in both phases |
| Flash Attention gather | Different tiling/order with a running F16 value accumulator despite an F32 request | Current source and preserved pre-merge source show the same contract violation |
| Attention without FA | Normal and gathered inputs select different custom matrix kernels and internal precisions | FP64 references identify query rounding; an isolated F32-accumulator control reduces, but does not remove, local drift |

## 1. Layer-first: a decisive arithmetic control

The ordinary expert matmul can use Stream-K, which divides a dot-product reduction between GPU blocks and combines their partial sums. Layer-first marks the operation for complete-K, which completes that reduction within an output tile. These produce slightly different floating-point rounding on Turing. Quantizing the subsequent activation can amplify differences near quantization boundaries.

The new diagnostic applies the existing complete-K marker to both ordinary and layer-first quantized expert operations before execution. It does not replace logits, weights, routing, cache contents or recurrent state. It preserves all other operation parameters.

| Turing comparison | Prefill relative L2 | Decode relative L2 |
|---|---:|---:|
| Original ordinary vs original layer-first | 0.00528740 | 0.00687831 |
| Complete-K ordinary vs complete-K layer-first | **0** | **0** |
| Complete-K ordinary vs original layer-first | **0** | **0** |

Every output element matches byte-for-byte in the controlled comparisons. The intervention changes ordinary arithmetic to the existing layer-first arithmetic. The callback marked 108/108 ordinary and 546/546 layer-first expert-node observations.

The marker block is text-identical in pre-merge `7be506e4` and current `src/models/qwen4exp.cpp`. This behavior was not introduced by conflict resolution. A fresh V100 four-mode run also finds unmodified layer-first identical to normal, and layer-first+gather identical to gather.

A consistent complete-K option can retain layer-first grouping and streaming. It may change ordinary-mode performance by removing parallel work on small expert grids while avoiding partial-sum scratch traffic. Its net performance cost has not been measured. This is a reproducibility/performance choice, not a required correctness fix.

Evidence: `qwen4-lf-causal-summary.json`, `comparison-fullk-causal-r1.json`, `qwen4_kcontrol.cpp`, and `comparison-volta-r1.json` in the existing diagnostic directory.

## 2. Flash Attention: the explicit F32 request is not honored

The [precision API](../ggml/include/ggml.h) states that `GGML_PREC_F32` requires F32 accumulation. The [model graph](../src/llama-graph.cpp) makes that request for Flash Attention. The setter accepts it and stores it in the attention operation.

The selected Turing and Volta implementations in [fattn-mma-f16.cuh](../ggml/src/ggml-cuda/fattn-mma-f16.cuh) nevertheless declare `T_C_VKQ` as a `half2` tile. This is the running value-weighted accumulator. QK and normalization also use F32 calculations, so the defect does not mean that every attention calculation is F16.

Gather changes the layout, selected-row order and tile grouping. Keeping a running sum in F16 makes those changes numerically significant. The same issue exists in pre-merge `7be506e4`, upstream `4066b9d4` and this integration. It is an inherited implementation-contract mismatch, not a newly introduced index-selection bug.

Fresh V100 gather-versus-normal output differences are 0.00568413 relative L2 in prefill and 0.00943808 in decode. All output values are finite and the selected output token agrees at both measured positions. This does not certify full-model quality.

### Historical evidence, distinguished from fresh tests

The pre-existing [September numerical audit](../benches/moe-prefill-0916/NUMERICS.md) is byte-identical in the pre-merge production commit and current integration. It reports full 48-layer, 100K-context experiments: small initial attention differences changed later selected history entries, and substituting control attention outputs restored complete-model scores exactly. It explicitly documents the same F32-request/F16-accumulator problem.

Those results are historical reported evidence. The named raw capture directories were not found on the current host during the targeted search. This follow-up did not rerun that full-model campaign. The current source independently confirms that the precision-contract defect remains.

## 3. Non-FA decode: the same inputs take different precision paths

Normal attention reads the F16 cache directly. Gather uses GET_ROWS, which returns F32 values. Their different shapes and dtypes select different CUDA matrix kernels:

| Operation | Normal | Gather |
|---|---|---|
| KQ score calculation | F16 matrix kernel rounds the F32 query to F16 | F32 matrix-vector kernel retains the original query |
| KQV value accumulation | F16 values and undefined accumulator precision select half accumulation | Gathered F32 values select float accumulation |

The cuBLAS F32 environment setting cannot control these custom single-token kernels. Prefill uses cuBLAS, which explains why that earlier control matched exactly in prefill but not decode.

Selected K rows match exactly. At the 33 live decode rows, the independent FP64 comparison gives:

| KQ reference comparison | Relative L2 |
|---|---:|
| Normal vs reference using original Q | 9.887e-5 |
| Normal vs reference using half-rounded Q | 3.682e-7 |
| Gather vs reference using original Q | 5.443e-8 |

This identifies the query conversion directly. Forcing only the KQV accumulator to F32 reduces the local attention difference from `1.476e-4` to `6.460e-5`. It cannot remove the KQ input-conversion difference. Final decode logit L2 changes from `0.00529518` to `0.00613603`, which also demonstrates why a small local improvement need not monotonically improve a later quantized output comparison.

The conversion and accumulation mechanisms also predate the merge. No cache-row mismatch was found.

## 4. What the original gate does and does not establish

The 0.1% relative-L2 limit is a custom diagnostic cutoff in `compare_logits.py`. It is not an upstream model-quality requirement. No threshold was relaxed in this investigation.

The fixture changes 48 layers to 2, 512 experts to 16, and attention top-k from 2,048 to 32, removes PLE, and uses repetitive token IDs. It retains top-10 expert routing. Those changes affect both the learned distribution and GPU tile occupancy. The output comparison covers the final prompt token and one fixed decode token.

The original 0.51-0.70% logit difference therefore does not mean a 0.51-0.70% loss of model accuracy. At those two saved Turing positions, probability total-variation distance is 0.136-0.191%, the top-32 sets share 30 to 32 entries, and argmax agrees. The slice's output distribution is very flat. These measurements do not certify natural-language quality or longer generation.

Equally, the fixture caveat does not dismiss the attention defect. That defect is established by the explicit API contract and current kernel implementation, with stronger historical full-model evidence available in the preserved report.

## Recommended implementation

1. Make the requested F32 attention accumulation effective. F16 inputs can remain F16 while the running accumulator uses F32.
2. Use the existing NVIDIA vector attention implementation, which retains the value sum in `float2`, as a candidate reference or conservative fallback. Relevant D256/F16 and Q8 instances exist, but supported shapes and performance must be checked before using it as a production fallback.
3. Implement an F32-accumulating MMA variant if the vector fallback is too slow. Compare both ordinary and gathered paths with the same independent high-precision reference.
4. Treat consistent expert complete-K reduction as a separate optional reproducibility setting. Measure its effect on ordinary execution before changing a default.
5. Recheck full-model quality and speed after the precision fix. Keep the original failing evidence and the fresh causal controls.

These are proposed changes. This investigation did not implement the kernel fix, change production defaults, or measure its performance cost.

## Reproducible evidence

[Machine-readable fresh controls](benchmarks/qwen4-numerical-controls-20261205.json)

Raw commands, diagnostic source, outputs and traces remain in `~/programy/inkling-bench-20261128/qwen4-smoke-20261205/`:

- `attention-numerics-followup-20261205.{md,json}`.
- `nofa-kqv-precision-controls-r1.json`, `nofa-kq-query-precision-reference-r1.json` and `attention-precision-source-versions-r1.json`.
- `qwen4-lf-causal-summary.{md,json}`, `comparison-fullk-causal-r1.json` and `qwen4_kcontrol.cpp`.
- `qwen4-fixture-audit-20261205.md`, `comparison-volta-r1.json` and `fixture-volta-run-summary.json`.
- `qwen4-logit-impact-20261205.json`.

## FP32 accumulation experiment, 2026-12-05

The opt-in FP32 value-accumulation variant is implemented and measured in [the FP32 attention report](fp32-attention-20261205.md). Inkling prompt-processing time increases by 4.21% on V100 at 8K cached context, 1.66% on RTX 2080 Ti at 8K, and 13.35% on V100 at 100K. Generation speed remains within the observed variation.

Independent attention error is 3.71x to 11.68x lower. The original Qwen strict output-equivalence gate still fails. V100 matrix-attention kernels have substantial register spills and need further tuning. The option defaults to OFF.
