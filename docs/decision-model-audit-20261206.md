# Decision model inference audit and V100 image performance

The restored Perplexity v1.3 protocol and stateless-request changes are in
263ec08e5. Q5_K_M-v4 and Q6_K-v4 passed 14 runtime checks each (text and image,
combined versus separate questions, repeated inputs, marker handling, invalid
state) with the actual current server. See pplx-decider-v13-accuracy.md.

## Intended inference and compatibility

- Perplexity v1.3: default native separate mode uses one complete state/image
  and question sequence, noncausal full attention, causal recurrent layers,
  readout at the final suffix marker, valid-option softmax and calibrated
  temperature. The restored runtime uses that computation. Its optional
  isolated multiquestion mode and Locate are not implemented. The native API
  also accepts missing instructions and one-option choices; our v4 strict
  parser rejects them. Literal special-token neutralization uses a different
  spelling from the reference. Exact tokenization and native raw-logit parity
  remain unverified. Reference: https://huggingface.co/perplexity-ai/pplx-decider-v1.3
- D3: full attention is noncausal; one forward pass per question, output-code
  readout at the final token. The actual downloaded GGUF contains
  qwen35.attention.causal=false. The converter and template follow its
  reference prompt, and the server's noncausal prompt path evaluates the
  full mixed prompt in one ubatch. The 255 generated code/token-ID pairs
  exactly match the official decision_config.json. D3 cross-request and
  multi-slot numerical independence have not been comprehensively tested.
  Reference: https://huggingface.co/vllm-sr/d3/blob/main/d3_format.py
  and https://docs.vllm.ai/en/latest/serving/online_serving/structured_decisions/
- Clef and Clef Flash: a causal Qwen backbone provides full hidden states
  to a learned joint head. It pools question/option token spans, uses output
  embeddings for lexical features, routes evidence, mixes questions and
  scores options. Its converted head has two routing blocks, four joint
  blocks and 16 heads, matching the reference. Source review confirms the
  main computational structure, not numerical parity. The native
  implementation's choice/score confidence is maximum probability, whereas
  llama.cpp uses a margin or distance-based confidence. This changes that
  API field, not the underlying option probabilities. Native Clef also
  defaults absent/empty instructions to the question ID; the server's
  parser does not reproduce this default. Do not silently change existing
  confidence semantics without considering downstream thresholds.
  Reference: https://huggingface.co/Cloudflare/clef/blob/main/joint_schema_model.py

Both Perplexity and D3 answer-code maps were compared using the actual
llama.cpp tokenizer against all 255 entries in their reference configs;
255/255 match for each. Their downloaded projectors already carry the
reference 65,536-to-1,638,400-pixel limits. The benchmark overrides the
image budget. Current common_json preserves insertion order, unlike the
older parser caveat in the previous port notes. Jinja formatting and
actual image/token-position parity still need reference-tensor comparison.
The native reference is not equivalent to a generic causal chat model.

## Measured latency (V100)

Five identical construction frames, GPU image encoder, warm server,
one choice question with two options, Q4_K_M. Mean local HTTP latency.

| Model | Image-token budget | Mean ms |
|---|---:|---:|
| Clef 27B | 1024 | 1774.10 |
| Clef 27B | 256 | 646.58 |
| D3 27B | 1024 | 1734.88 |
| Clef Flash | 1024 | 1027.17 |

Legacy Perplexity Q4 was also measured, but used the old incorrect prompt
protocol and is excluded from a native model comparison. Corrected Q5 and Q6
v4 validation image questions take roughly 1.5 s each with the 1024 budget.
These are different quantizations and question schemas, not a matched
accuracy/speed comparison. Reducing the image budget can change predictions.

## Profile and head experiment

Nsight Systems capture of two Clef 27B 1024-budget image requests. Client
timestamps select request windows; no instrumented encoder/backbone
boundary. Mean HTTP latency 1784.11 ms. Mean GPU kernel durations:

- CUTLASS Kernel2 (mostly Volta FP16 tensor-core GEMM): 744.89 ms.
- volta_sgemm_128x64_tn: 279.42 ms.
- Vision D72 TILE attention, 27 calls: 248.84 ms.
- Gated delta net: 84.25 ms.
- Q4_K dequantization: 71.48 ms.
- Text D256 MMA attention, 16 calls: 25.20 ms.

Vision D72 attention is a concrete image-specific optimization target:
about 14% of request wall time. Investigate tensor-core scheduling or
appropriate padded-head layouts with numerical validation. Weight
matrix operations and the FP32 SGEMM path are larger aggregate targets.
The profile does not establish that all SGEMM time belongs to vision.

The Clef head allocates maximum potential question and option counts from
the prompt length. For 1246 tokens, a one-question/two-option request
computes head shapes of 624 questions and 1245 options. An experimental
compact shape retains two questions (one padding row) and two options.
Same-build bracketing controls average 1787.02 ms versus 1760.98 ms
for the candidate (+1.48% throughput, only 26.04 ms saved). All five
image choices agree; maximum probability difference is 0.00006244.
The limited test and small gain do not justify enabling it. The patch is
preserved in the experiment directory and the production source restored.

## Next actions

1. Profile D72 vision attention on Volta; compare exact-size TILE versus
   appropriate MMA paths with FP64 attention references.
2. Compare native reference processor token IDs, pixel tensors, position
   IDs, selected hidden states and raw class logits on a small matched
   fixture before claiming classifier parity.
3. Reuse image encoder results across independent questions without
   reusing noncausal language states. Measure exact output equivalence.
4. Replace sparse full-vocabulary readout heads with compact 255-row
   classification heads when the runtime contract supports it; benchmark
   before adoption.

Raw tests, code audit, Nsight captures and rejected compact-head patch:
~/gigant/chatgpt-work/construction-activity-pilot/decision-perf-20261206.
Machine-readable results: docs/benchmarks/decision-model-audit-20261206.json.
