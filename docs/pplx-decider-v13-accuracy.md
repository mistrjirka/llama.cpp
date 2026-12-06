# Perplexity Decider v1.3 accuracy fix

## Root cause

The previous GGUF implementation read the classification logits after a
conventional causal chat prompt. The original Perplexity checkpoint instead
requires joint-chunked-readout protocol v4. It evaluates full attention
noncausally and reads the decision head at the final <|fim_suffix|> marker
following a <|fim_middle|> context separator. Recurrent linear-attention
layers retain their causal behavior. The sparse trained readout weights
were already mapped to the appropriate token IDs.

This difference, not quantization or speculative decoding (MTP), is the
identified source of the local/API inference incompatibility.

## Changes

- conversion/pplx_decider_v4.py: validate the official protocol and build
  the matching Jinja systemone prompt.
- conversion/pplx_decider.py: choose v4 only for matching checkpoints,
  embed qwen35.attention.causal=false and protocol_version=4 metadata.
- tools/server/server-decision.{cpp,h}: recognize protocol v4, verify marker
  placement, neutralize user-supplied special-token text, and disable prompt
  prefix sharing and cross-question batching. Each question uses one complete
  sequence. Existing decision-model versions retain their previous path.
- tools/upgrade_pplx_decider_v13_gguf.py: convert existing quantized GGUF files
  by copying the tensor data *unchanged* and rewriting header metadata. Source
  file is never overwritten.

## Usage

Build llama-server with the ordinary CUDA settings. Upgrade a legacy GGUF:

    python tools/upgrade_pplx_decider_v13_gguf.py \
      /path/to/pplx-decider-v1.3-Q6_K.gguf \
      /path/to/pplx-decider-v1.3-Q6_K-v4.gguf

Serve the corrected artifact:

    ./build-cuda/bin/llama-server \
      --model /path/to/pplx-decider-v1.3-Q6_K-v4.gguf \
      --mmproj /path/to/mmproj-pplx-decider-v1.3-F16.gguf \
      --no-mmproj-offload \
      --ctx-size 8192 --batch-size 8192 --ubatch-size 8192 \
      --parallel 1 --gpu-layers all --flash-attn on \
      --image-min-tokens 1024 --jinja

POST to /v1/systemone with state, questions and optional images. This
endpoint *does not generate* assistant tokens. Its logits represent class
scores. Entire noncausal prompt must fit in --ubatch-size. Use a larger
physical batch for images or long state.

## Tests run on grammetry (2026-11-23)

- Three pure protocol-format regressions passed.
- Q5_K_M and Q6_K GGUF-v4 models created without modifying the originals.
- Q5 tensors: 755 names, shapes and types match, and sampled head and tail
  tensor-byte signatures match exactly.
- Q5: choice, noul and numeric score API returned valid scores.
- Q5: three questions in one request versus three individual requests yielded
  identical probabilities and labels for all three.
- Q6 with the original vision projector: construction photo scored through
  /v1/systemone in 2.18 seconds (441 input tokens).
- No measured local-vs-hosted Perplexity logits parity yet. The comparison
  data use different sample counts and cannot establish a delta in accuracy.
- Perplexity's vision reference may use a different image patch budget than
  default llama.cpp; for vision, use --image-min-tokens 1024 and compare
  image/token representations before claiming numerical parity.
- Non-string JSON states may be re-keyed by the server JSON parser, changing
  rendered prompt token order. Strict parity requires identical state text.

## Port onto v100-optimized (2026-12-06)

Original fix b87b8f912 was not included in the upstream integration. It is
now reapplied to the current server and converter. The current multimodal
batch path can evaluate the full noncausal image/text prompt together.

Additional runtime changes: verify the noncausal GGUF metadata and actual
context attention setting; mark v4 tasks stateless to avoid reusing
question-dependent context, disable their prompt caching and validate readout
markers in image-containing prompts as well as text-only prompts.

Validation on V100 using the full current CUDA server (SM70/75 build with
legacy global FA accumulation setting): all three original formatting tests
passed. Each corrected Q5_K_M-v4 and Q6_K-v4 model passed 14 runtime checks
with GPU vision offload, two parallel slots, 4096-token batch/ubatch and 1024
image-token budget. Choice, noul and score results match exactly for combined
and separate text questions. Two image cases and repeated requests also
match exactly. Literal readout markers in content are handled as text and
invalid numeric state returns a request error. The initial stateless and
media accessor issues were fixed before the passing runs.

The existing two corrected artifacts were checked against their legacy
counterparts: all 755 tensor descriptors and tensor-region lengths match,
and only the protocol version, causal-attention flag and systemone template
metadata differ. Full tensor bytes were not rehashed in this port.

The v4 projector already stores the reference 65,536-to-1,638,400-pixel
bounds. The forced 1024-token benchmark budget is a separate application
choice. The one-sequence-per-question path matches the native reference's
default separate mode, not its optional isolated multi-question mode.
This is not evidence of parity with the original BF16 model or hosted API.
Native optional instructions, one-option choices, all special-token escape
spellings and Locate are remaining compatibility details to review.

Evidence: docs/benchmarks/pplx-decider-v13-port-20261206.json.
Raw validation script and logs are in the existing construction-activity-pilot
decision-perf-20261206 directory on grammetry.
