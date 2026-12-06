# Automatic batching through the existing decision API

The opt-in equal-length Perplexity v1.3 packing path now accepts ordinary
independent requests through `POST /v1/systemone`. No new endpoint,
request field, response schema, or client protocol is required.

Enable the scheduler and decoder together:

```sh
LLAMA_NONCAUSAL_PACK_EQUAL=1 GGML_CUDA_VOLTA_D72_FA=1 \
llama-server -m MODEL-v4.gguf --mmproj PROJECTOR.gguf -ngl all \
  --flash-attn on --parallel 8 --ctx-size 16384 \
  --batch-size 4096 --ubatch-size 4096 --no-kv-unified \
  --image-min-tokens 256 --image-max-tokens 256
```

This is the tested small-image configuration on V100. Use the corrected
v4 checkpoint; the image-token budget is an application quality choice.
For larger images, allow the complete packed prompts to fit in the
physical batch, and measure available GPU capacity. The above settings
do not establish an eight-way 1024-image-token configuration.

Send normal independent HTTP requests concurrently. A backlog supplies
the existing continuous-batching scheduler. The number of compatible
requests in a pass is bounded by the slot count, total prompt tokens,
and GPU capacity. No artificial batching wait was added. A lone request
runs immediately; a burst that arrives at slightly different times may
start with a smaller group. More than eight slots is not prohibited but
has not been tested.

The server admits only independent, stateless v4 prompts with matching
lengths for the new path. The decoder independently checks complete
sequences, their positions, readouts, and IDs. Ineligible sequences
retain the original evaluation path. Prefix sharing and question-
dependent context reuse remain disabled. Multiple questions in the
same standard request may also be packed.

## Measured API throughput

Tesla V100, corrected Perplexity Q5_K_M-v4, F16 projector, 256 image
tokens, 346 total prompt tokens. Eight source frames, repeated to form
a queue of 32 ordinary HTTP requests, two timed passes with a warm
server. Separate contexts and `--no-kv-unified`.

| Configuration | Decisions/s | Gain vs disabled control |
|---|---:|---:|
| Four slots, packing off | 2.175 | baseline |
| Four slots, packing on | 2.820 | 29.6% |
| Eight slots, packing on | 2.949 | 35.6% |

Actual decoder logs confirm batches of four and eight independent
decisions. Both enabled configurations match the serial control on
64/64 queued classifications. Maximum absolute probability changes:
0.000961 (four slots), 0.000639 (eight). Unequal-length questions
match their separate evaluations exactly in this fixture. The
multiquestion request tests also passed their choice and probability
checks. Packed arithmetic is not bit-identical in general; this is
a small correctness fixture, not a comprehensive accuracy test.

The eight-slot result is compared to the four-slot disabled control;
an eight-slot disabled control was not measured. An earlier four-
request burst test with unified KV storage gave no throughput gain.
That is not a contradiction: the first request started before the
others had finished preprocessing and the queue was not kept full.

## Scope of the release

The independent vision batching, flattened GEMM, one-time projector
conversion, native D72, patch and graph experiments remain explicitly
opt-in. See vision-decision-experiments-20261206.md for their limitations.
Only the Perplexity v4 equal-length language packing is integrated
across independent HTTP requests here. Cross-request image-encoder
batching and repeated-image embedding reuse are separate work.
Clef's joint classification head still needs a sequence-aware head
before independent decision prompts can be combined in one forward.
Neither the patch-fusion nor explicit graph-reuse experiment is
recommended as a default. No existing decision defaults changed.

Machine-readable measurements:
docs/benchmarks/decision-api-queue-20261206.json.
