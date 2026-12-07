# Clef independent request batching experiment

Base: 9af35ec5a. The standard /v1/systemone API is unchanged. This
experiment is scoped to regular Clef, not Clef Omni.

Complete equal-length independent requests are grouped by the server.
The encoder validates that their sequences remain complete and equal
length. Gated DeltaNet convolution and recurrence use a separate
sequence dimension, the causal backbone mask preserves sequence
boundaries, head cross-attention and question self-attention are masked
by request, and the head reads the final token of each request rather
than the final token of the entire batch. Each server slot uses a
distinct span ID namespace. Requests of different length are not packed
together. Questions within a request retain joint semantics.

The head uses the actual counts of questions and options rather than
maximum token-derived counts. Graph reuse checks these shapes. The
reservation graph still uses the original upper bound.

Controls: LLAMA_CLEF_PACK_EQUAL=0 disables packing;
LLAMA_CLEF_COMPACT_HEAD=0 disables the compact head. Both optimizations
are enabled by default on the experiment branch. No other decision
model is intentionally enabled for this path.

## Initial measured results

Clef-27B Q4_K_M, original BF16 projector with existing automatic fast
paths, eight distinct construction frames resized to 672x672, 256
image tokens, 452 total input tokens, two choice questions per request,
four slots, 2048 batch and ubatch, 8192 context, all layers offloaded.
Each run first warmed the model, then submitted eight individual
requests and sixteen queued requests with sixteen HTTP workers.

| GPU | Padded head, no packing img/s | Compact head, no packing img/s | Compact head, packing img/s |
|---|---:|---:|---:|
| Tesla V100 | 1.85499 | 1.89157 | 2.13169 |
| RTX 2080 Ti | 1.45584 | 1.49006 | 1.75019 |

Single-request mean latency with padded versus compact head, packing
disabled: V100 573.21 -> 563.03 ms; RTX 2080 Ti 720.90 -> 702.25 ms.

The two packed image queues match 64/64 individual classifications.
Max absolute probability delta: V100 0.00032424; RTX 2080 Ti 0.00660528.
Mixed-length text requests also retained all tested choices. This is
not bit-identical execution or a comprehensive model-quality evaluation.
The V100 log confirms three four-request batches (1808 tokens), one
three-request batch, and one two-request text batch. The Turing run
used default log verbosity, so the detailed decoder packing log was
not collected; its server log shows simultaneous slot completion.
The first run was on Turing due to CUDA ordinal ordering; the second
run selected V100 by UUID. The GPU identity was verified with nvidia-smi.

The final build additionally scopes the compact head and multi-sequence
head support to regular Clef, preserving the previous Omni behavior.
The source builds. An API regression fixture was added, but the
local pytest environment lacks wget, so that fixture was not executed.
The real-model tests above used a standalone HTTP harness.

## Limits

Only four-slot, 256-image-token throughput has been measured. Larger
batches, larger image budgets, Clef Flash and broad model quality need
additional validation. The backbone currently uses a flat masked
attention matrix across the packed sequence set; per-sequence attention
streams and cross-request vision encoder scheduling are separate
optimization targets. Production is unchanged.

Raw results and the HTTP harness are preserved on grammetry under
~/programy/inkling-bench-20261128/clef-pack* and clef-batching-api.py.
