# Q8 keys and values on a 12 GB RTX 3060

Nanbeige4.3-3B Q6_K, one sequence, CUDA, FlashAttention, batch 2048,
microbatch 512 and no automatic fit. All 45 target layers including the
output and all six draft layers when enabled ran on the GPU. The host
still maps the input embeddings. The optional draft is DFlash2 Q4_K_M
with seven proposals. Draft weight precision stays fixed when changing
its cache precision. The target uses Q8_0 for both keys and values unless
marked mixed. Fitted scales and centered keys are disabled.

The same [sparse prefill and dense tail](long-context.md) apply to all
configurations. Eligible prompt batches keep the start, recent positions
and one of every eight middle pages. The final 32 queries can read all
keys. Sparse attention still stores every token. Results include any
effects of sparse attention.

## Capacity

One target token stores 44 layers × 2 × 1024 values. Every 32 Q8_0
values take 34 bytes including their scale. This amounts to 93.5 KiB
per token. At 110080 positions, target KV takes 10051.25 MiB. Add
3029.41 MiB of target weights on the GPU and the total already exceeds
12 GiB before scratch buffers or the draft. The 524288 positions in
the model metadata would require 46.75 GiB for target KV alone.

We checked capacity in steps of 512 for the specified settings. A
server that only reaches the ready state can still fail when allocating
the first request. The higher settings below failed with CUDA out of
memory during initialization or a 4802-token prompt and 16 output tokens.
For a passing run we required retrieval after a real fill, with no
truncation. These are limits on this system with this workload. Other
programs, batches, context shifting or longer outputs can change them.

| Profile | Target K/V | Draft K/V | Highest passed | First failure tested above it | Free MiB after run |
| --- | --- | --- | ---: | ---: | ---: |
| `q8` | Q8 | Q4 | 78848 | 79360 | 8 |
| `all8` | Q8 | Q8 | 75264 | 75776 | 4 |
| `solo` | Q8 | Off | 90112 | 90624 | 28 |

The device reports 12288 MiB total and approximately 11931 MiB usable.
Leave headroom for normal use. The launcher defaults to 75264 for
`q8`, 71680 for `all8` and 88064 for `solo`. These are conservative
settings, distinct from the measured limits above. At 75264 in `q8`
and 71680 in `all8`, the short sizing requests left 386 and 400 MiB free.
We tested `solo` at 89600 with a short request and 80 MiB free, then
chose a smaller default.

## Retrieval and throughput

Each profile ran once. Append speed is for 2087 new tokens after the
initial fill. List generation covers one 144-token answer. Pair speed
is the median generation rate across 48 short constrained responses.
These token rates exclude HTTP and tokenization. A short question has
much lower prompt throughput than the large append.

| Profile | Context | Single /24 | Pairs /48 | Codes in place /96 | List /8 | Fill tok/s | Append tok/s | List tok/s | Pair tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `q8` | 78848 | 24 | 42 | 90 | 8 | 873.67 | 623.19 | 29.36 | 29.03 |
| `mixed` | 78848 | 24 | 42 | 90 | 8 | 872.65 | 622.40 | 27.46 | 27.05 |
| `all8` | 75264 | 23 | 39 | 86 | 8 | 880.27 | 635.90 | 29.44 | 29.64 |
| `solo` | 90112 | 23 | 41 | 88 | 8 | 843.72 | 583.10 | 7.04 | 6.91 |

Only `q8` and `mixed` share identical inputs including all record
positions. The mixed target uses Q8 in layers 0 through 5 and Q4
elsewhere. At 78848 positions it uses 4273.5 MiB for target KV,
compared with 7199.5 MiB for Q8. They both use 433.12 MiB for draft KV.
The other runs move the records as context length changes. Their scores
cannot isolate draft precision or the effect of speculative generation.

Compared with mixed, Q8 recovered three pairs and lost three others.
The two caches missed the same three remaining pairs. Q8 used 2926 MiB
more memory. These data do not establish a general quality advantage for
either cache. For a 110k target, keep the [mixed-tail profile](long-context.md).

## Method and reproduction

Use a fresh server for each run. Set `SERVER` and `MODEL_STEM` as in
[the mixed-cache instructions](long-context.md) if needed. The example
uses the highest measured Q8 target context with the Q4 draft cache.
Choose a smaller context for normal use.

```sh
experiments/nanbeige/serve-q8.sh q8 78848
# In another terminal
python experiments/nanbeige/ceiling.py 78848
```

The optional context defaults leave extra room. Use the same context
argument for both scripts. The probe expects the local server on port
19245, a single NVIDIA GPU and the Nanbeige tokenizer. It generates
repetitive synthetic shipment records. For each context size C, it
shuffles 24 target records across the first C − 256 positions. It first
fills C − 2343 positions, then adds 2048 tokens of records and a 39-token
question. The 144-token list answer ends within 112 tokens of capacity.
We compare the first eight six-digit codes to the requested order.

Each paired query reuses the C − 256 prefix. The grammar allows any two
six-digit numbers in a fixed format. Both must match in order. The 48
queries reuse the 24 records, so these checks are correlated. The last
24 queries ask for each code individually, with no grammar. They score
the first six-digit number. Earlier answers are excluded from later
questions. See [the prompts and scores](ceiling.py) and [per-request
measurements](ceiling.csv). In the CSV, `pp` and `tg` are tokens/s,
`generated` lists the six-digit matches and `mib` records sampled device
memory. The first one-token generation has no timed decode steps.
