# Nanbeige4.3-3B on a 12 GB RTX 3060

## Reproduce the long-context test

Use the CUDA build of this branch. Start one profile at a time on an idle GPU.
The launcher expects the Q6_K model and its DFlash2 Q4_K_M draft in
`~/models/Nanbeige4.3-3B/`. Change `MODEL_STEM` to override the path up to
and including `Nanbeige4.3-3B`. Set `SERVER` to override `build/bin/llama-server`.

```sh
experiments/nanbeige/serve.sh mixed
```

From another shell, run the matching probe. Use a fresh server for each run.

```sh
python experiments/nanbeige/long_context.py 118784
```

| Profile | Context | Target keys and values | End of prompt |
| --- | ---: | --- | --- |
| `q4` | 128512 | Rotated Q4_0 | Standard page selection |
| `mixed` | 118784 | Rotated Q8_0 in logical layers 0 through 5, Q4_0 elsewhere | Standard page selection |
| `mixed-tail` | 118784 | Same mixed cache | Last 32 queries use full attention when eligible |

All three use Q4_0 draft KV, seven draft tokens, one slot, FlashAttention,
2048-token batches and 512-token microbatches. The selector retains the start,
recent positions and one of every eight pages in the middle for eligible prompt
microbatches. It reduces attention work. The cache keeps every token. Earlier
hidden states still reflect sparse attention even if a later query reads every key.

Set `LLAMA_NANBEIGE_Q8_LAYERS` to a comma-separated list of zero-based logical
layer IDs. This only changes a 44-layer Nanbeige Q4_0 cache with non-transposed
values. K and V are promoted together to use existing CUDA kernels. Both pass
through the standard rotation. The draft model stays unchanged. Each extra Q8
layer costs one additional KiB per cached token, or 116 MiB at 118784 positions.
The six layers add 696 MiB. Never reuse saved slots across different settings.

Set `LLAMA_NANBEIGE_DENSE_TAIL=1` with the page selector enabled to split the
last 32 input tokens off the last eligible microbatch for a single output.
The selector skips batches smaller than 128 tokens. This leaves generation and
small speculative verification batches alone. The goal is to let the question
at the end see all earlier records even when the first token of the batch
selects unrelated pages.

## Choosing the layers

The short calibration corpus concatenates `docs/function-calling.md`,
`src/models/nanbeige.cpp`, `docs/build.md` and `README.md` in that order from
the patched TurboQuant checkout in the [build notes](README.md).
SHA256 of the input is `a4221ac538e3d17c8e69533c2beb1dcccfd61c8bf3c5c50892487a58f66b0aee`.
Run `compare-layers.sh` from an empty directory with the environment variables
`PPL`, `MODEL` and `TEXT` set to the absolute paths of the native llama-perplexity
binary, Q6_K model and input text. The same native executable produced all
results below. DFlash and page selection were off.

The test compares next-token distributions with FP16 across four 2048-token
chunks. Lower mean KL divergence indicates a closer distribution. Agreement
counts how often the top token matched. This is a selection set, not a held-out
test of answer quality.

| Q8_0 layers, all others Q4_0 | Mean KL | Top token agreement |
| --- | ---: | ---: |
| None | 0.7431 | 83.92% |
| 0 through 5 | 0.5145 | 86.61% |
| 38 through 43 | 0.7340 | 84.46% |
| 0 through 2 and 41 through 43 | 0.6394 | 85.56% |
| 0 through 2 and 22 through 24 | 0.6488 | 85.80% |
| 19 through 24 | 0.7419 | 83.82% |
| All | 0.0932 | 95.43% |

Full Q8_0 alone uses 10,051 MiB for target KV at 110080 positions. The
model and draft would exceed this card's available memory.

## Local test without weights

```sh
c++ -O2 -std=c++17 -Iggml/include -Iinclude -Isrc experiments/nanbeige/test-mixed.cpp \
    -Lbuild/bin -Wl,-rpath,"$(realpath build/bin)" -lllama -lggml -lggml-base -o build/test-mixed
build/test-mixed
```

## RTX 3060 measurements on December 20, 2026

Nanbeige4.3-3B Q6_K and DFlash2 Q4_K_M ran on the 12 GB card in all three
tests. Each run first filled 110080 positions. The next request reused that
prefix, appended 2048 tokens and generated 144 tokens. Generation speed is
for that one answer. It is sensitive to draft acceptance. The VRAM column
shows the highest device usage sampled at request boundaries, not peak memory.

| Profile | Fill tokens/s | Append tokens/s | Generation tokens/s | VRAM MiB | List in order | Follow-ups |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| q4 | 779.93 | 559.84 | 31.95 | 11451 | 8/8 | 1/3 |
| mixed | 778.37 | 559.17 | 30.40 | 11577 | 8/8 | 2/3 |
| mixed-tail | 773.68 | 515.76 | 32.09 | 11577 | 8/8 | 3/3 |

The list check counts the first eight six-digit numbers in order. The three
follow-ups ask for G, C and F at increasing depths. Generated answers are
excluded from the next prompt. Plain Q4 also processed 2048 new tokens
after 126208 cached tokens at 514.33 tokens/s and returned B correctly.
The mixed runs stop at 118272 input tokens. These prompts are repetitive
synthetic records. A handful of retrieval checks cannot establish general
model accuracy. The runs used different context reservations.

### Same questions at the same depth

Use `--replay` on the mixed profile and `--single` on the mixed-tail profile.
Each of six questions starts with the same 110080-token prefix and adds 2048
tokens. The question and a short separator vary between probes. The prompt
for each letter is identical across modes.

* With standard sparse prefill the mixed cache returned 3/6 correctly.
* Rewinding to the last 32 positions and reading all keys for those tokens
  recovered 6/6. The rewind request itself processes one token. This diagnostic
  isolates the end of the prompt and adds extra round trips.
* With the last 32 queries handled automatically, 6/6 were correct in
  single requests. Average append speed across these six was 515.44 tokens/s
  versus 558.91 with standard sparse prefill. The final append after 116224
  cached positions in the growing prompt test measured 499.34 tokens/s.

[Per-request timings](long-context.csv) include the prefix length reported by
the server. The rows starting with `last32-` are diagnostic replays. Only the
`pair-` rows compare the 2048-token single requests directly.
