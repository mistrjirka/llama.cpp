# MiniCPM5 on the RTX 3060 with Q8 keys and values

> **Historical measurements.** This build double-counted the gate in a CUDA kernel.
> Use the [corrected retrieval and replay results](minicpm5-gate.md) for quality comparisons.

We tested the 15B-A2.5B Q4_K_XL GGUF on a 12 GB RTX 3060. The optional
DSpark Q4_K_M draft used Q4_0 keys and values and proposed up to seven
tokens per step, with the minimum confidence set to zero. The main model
always used Q8_0 keys and values. All 29 target layers including output
and all six draft layers ran on CUDA. The input embeddings were mapped
on the host. The server used one slot, FlashAttention and no automatic
fitting. We used the code at `e08d32bc5` for inference.

The target stores 28 layers × 2 KV heads × 128 components × 2 tensors.
Q8_0 takes 34 bytes per 32 values. This gives 14.875 KiB per token,
or 1666 MiB for 114688 positions. The draft added 157.5 MiB of KV.
A 524288-token cache would need 7616 MiB just for the target KV. That
exceeds the space left by the 8476 MiB of target weights on this card.

## Chat retrieval

We used [OpenBMB's llama.cpp instructions](https://github.com/OpenBMB/MiniCPM/blob/main/docs/deployment/minicpm5-15b-a2.5b/llama_cpp.md)
and [general-task settings](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B).
We set `enable_thinking` explicitly. The tokenized prompt matched the
single-user template, including one beginning-of-sequence token, the
user and assistant tags and an open or closed thinking block. We sent
these tokens to `/completion` with no grammar. We checked the server's
reported settings, prompt length and truncation status.

| Mode | Temperature | Top-p | Top-k | Min-p | Presence penalty | Repetition penalty |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct | 0.7 | 0.8 | 20 | 0 | 1.5 | 1 |
| Thinking | 1 | 0.95 | 40 | 0 | 0 | 1 |

OpenBMB leaves top-k unspecified for thinking. We used llama.cpp's
default of 40. We did not add the optional 1.05 repetition penalty.
We chose the 512-token output budget in the deployment example.
Thinking consumes that same budget. It is not a model limit.

We inserted 24 named shipments into repetitive shipping records and
verified that each name and number occurred together. Each run asked
for the same eight names or for the difficult pair frost and lime.
Seeds were 42, 137 and 901. We originally counted all six-digit codes in an answer.
That failed when an explanation repeated a correct result. After
inspecting the direct responses, we added two scores and applied both
to all runs. The first requires the right codes, in order, on the last
nonempty line. The stricter score requires the whole answer to contain
only the right comma-separated codes and whitespace. The CSV retains
the original score too. In thinking mode only text after `</think>`
counts. A missing final answer is an unsuccessful attempt within this
budget. It does not show whether a longer run would recover.

These are repeated samples of two questions on one document. They
cannot estimate general chat quality or compare different KV precisions.

| Setting | Eight codes | Two codes | Strict answers | Hit limit | Median output tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Solo, direct | 0/3 | 0/3 | 0/6 | 5/6 | 13.76 |
| DSpark, direct | 3/3 | 2/3 | 0/6 | 0/6 | 31.99 |
| Solo, thinking | 0/3 | 0/3 | 0/6 | 6/6 | 13.84 |
| DSpark, thinking | 0/3 | 3/3 | 3/6 | 3/6 | 28.66 |

The long tests used 110080 tokens of records. After rendering, prompts
contained 110114 to 110128 tokens. None were truncated. DSpark direct
gave the correct list three times but added explanations. For the pair
at seed 42, both direct runs returned 602443 and 185505. The second
number should have been 201248. DSpark thinking answered all three
pairs correctly. It ran out of budget on every list, including one
partial final answer. Solo thinking never closed the thinking block.
Median output speed compares different responses and lengths.

The shorter solo control kept the same names, codes and questions
with 8192 tokens of records. All three pair answers were exactly right.
All three lists reached the cap with no correct final line. Two of them
gave the eight correct numbers in order earlier in the response. This
distinguishes finding the information from finishing a usable answer.
The list problem can occur even at short context.

The DSpark implementation logged `has_markov_context=false` for this
draft. In `common/speculative.cpp` this path proposes its highest-scoring
tokens and supplies no draft distribution for rejection sampling. The
server samples the target normally and compares each candidate with
that target choice. This wastes work when the draft is wrong but still
requires a target match. The same seed alone cannot ensure the same
sample when the main model's probabilities change.

The two launches used 1024-token batches and 256-token microbatches.
The initial 108080 tokens ran at 675.16 tok/s solo and 668.05 with
DSpark. Appending 2048 tokens then ran at 387.49 and 384.83 tok/s.
This misses a 500 tok/s target for appends at this depth. Timing is
from the server, excluding HTTP and prompt tokenization. Each speed is
a single observation. Later requests reuse most of the same prefix.

## Greedy diagnostic

The earlier tests used raw completions at temperature zero. There was no
chat template, and a grammar forced the pair format. These tests are useful
for finding differences between implementations. The list score counts
matching positions among the first eight six-digit numbers, skipping malformed
numbers. A missing number can move every later answer one position. The
single test checks the first six-digit number. Do not compare these scores
directly with the sampled chat results.

| Profile | Prefix | Batch / microbatch | Singles | Ordered pairs | List positions | Cached input tok/s | List tok/s |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| DSpark | 110080 | 1024 / 256 | 24/24 | 47/48 | 7/8 | 386.77 | 21.15 |
| Solo, wide | 110080 | 2048 / 512 | 24/24 | 43/48 | 2/8 | 406.58 | 13.89 |
| Solo, wide | 194304 | 2048 / 512 | 21/24 | 28/48 | 3/8 | 242.77 | 8.31 |
| Solo, matched | 110080 | 1024 / 256 | 24/24 | 45/48 | 1/8 | 389.34 | 13.67 |
| DSpark, matched | 110080 | 1024 / 256 | 24/24 | 47/48 | 7/8 | 386.33 | 20.65 |

The wide runs reserved 194560 positions. Other runs reserved 114688.
Each cached prompt measurement appends 2048 tokens. The wide run extended
the same prefix with additional unrelated shipments. The original targets
stay within the first 110080 tokens. The 194304-token run left just 34 MiB
free. The 159744-token DSpark check only processed 4802 prompt tokens and
16 output tokens. These lengths are not recommendations for everyday use.

The matched pair of launches changed only the draft configuration. Both
requested the five highest pre-sampling probabilities for each list token.
These list timings include that overhead. DSpark accepted 53 of 622 proposals
on the first list, and only 5 of 2317 across its 48 grammar-constrained pairs.
The draft does not know which grammar limits the target output. These
acceptance rates do not describe unconstrained chat.

### Why the greedy answers diverged

In both matched runs every one of the 144 list tokens was the main model's
highest-scoring token for its actual history. The first difference was
output index 4, counting from zero. The first four tokens decoded to
` 315722.\n`. The two highest probabilities in the solo run were 20.89%
for `ment` and 20.39% for `Prior`. In the DSpark run, the target instead
assigned 79.21% to `Prior` and 7.39% to `ment`. At zero temperature,
`tools/server/server-context.cpp` uses the ordinary match verifier in
`common/sampling.cpp`. It returns the target token and stops accepting
the draft at the first mismatch. No lower-ranked choice was observed.

To separate proposal handling from target evaluation, we restored a saved
solo sequence with the target alone, removed all positions from 110083
onward and evaluated token 350 there. We changed how many input tokens
the GPU processed together. The logit gap is the score for token 490
(`ment`) minus the score for token 49201 (`Prior`). Later tokens were
changed from IDs starting at 101 to IDs starting at 30001. They were masked
by causal attention. The first output was identical for both suffixes at
each tested width.


| Tokens evaluated together | Default gap | Forced MMA gap | Forced vector gap | Highest in all three |
| ---: | ---: | ---: | ---: | --- |
| 1 | +0.0242 | +1.2209 | +0.0242 | `ment` |
| 2 | −1.9731 | −1.9731 | −2.1263 | `Prior` |
| 4 | −2.1208 | −2.1208 | −2.0969 | `Prior` |
| 8 | −2.0113 | −2.0113 | −2.2738 | `Prior` |

Repeating width 1 at the end recovered the original scores exactly.
The default CUDA path selects vector attention at width 1 and matrix
multiply-accumulate (MMA) attention for wider inputs here. The vector
path also quantizes the query to Q8_1. Forcing either kernel family
changed the margins but preserved the flip. This rules out the switch
between families as the sole explanation. Within-kernel arithmetic and
other batch-dependent operations remain possible sources. This test
does not identify the first divergent layer or establish which result
is closer to a high-precision reference. It shows a way for speculation
to change outputs even when verification uses the main model correctly.

### Additional direct replay

We restored the target part of the DSpark chat slot into a solo server
and forced MMA attention. Seed 137 on the list produced 512 tokens at
28.07 tok/s and still failed. The original solo run for that seed took
the full 512 tokens at 13.75 tok/s. The forced run at seed 42 on the
pair still gave 602443 and 185505. This is a useful speed lead only.
The saved prefix came from a different server configuration. No default
kernel or service settings were changed.

## Reproduce

Run from the root of a CUDA build on an idle GPU. Place both GGUFs in
`~/models/MiniCPM5-15B-A2.5B/` or set `MODEL_DIR`. The launcher also
accepts `SERVER` to override the llama-server executable. Use a fresh
server for each profile. Run clients from another shell.

```sh
experiments/nanbeige/serve-minicpm5.sh solo 114688 thinking
# Client runs both modes and explicitly sets sampling on every call.
python experiments/nanbeige/minicpm5-chat.py
```

Repeat with `dspark`. For the shorter control, start a fresh solo server
and use `python experiments/nanbeige/minicpm5-chat.py --short`. For
interactive use, select `direct` or `thinking` in the launcher.

For the matched greedy test, set `SLOT_DIR` to a writable, private
scratch directory with at least 2 GiB free. Stop the server after saving
the slot. Run `minicpm5.py --audit --step` on a fresh DSpark server
for the other half. For the wide test, use `solo-wide 194560` with
`minicpm5.py --extend 194304` on an otherwise empty card. The measured
VRAM margin was very small.

```sh
export SLOT_DIR="$(mktemp -d)"
experiments/nanbeige/serve-minicpm5.sh solo 114688 thinking
# Client
python experiments/nanbeige/minicpm5.py --audit --save greedy.bin
```

Back in the server shell, replay the anchor with the target alone.

```sh
MODEL="${MODEL_DIR:-$HOME/models/MiniCPM5-15B-A2.5B}/MiniCPM5-15B-A2.5B-Q4_K_XL.gguf"
c++ -O2 -std=c++17 -Iinclude -Iggml/include experiments/nanbeige/test-minicpm5-replay.cpp \
    -Lbuild/bin -Wl,-rpath,"$(realpath build/bin)" -lllama -lggml -lggml-base -o build/replay
build/replay "$MODEL" "$SLOT_DIR/greedy.bin" 110083 350 490 49201
```

For the attention comparison only, apply
`git apply experiments/nanbeige/minicpm5-attention-debug.patch` in an
isolated worktree, rebuild the CUDA backend and run the same replay
with `GGML_MINICPM_TEST_ATTN=M` and then `GGML_MINICPM_TEST_ATTN=V`.
Verify the corresponding `MiniCPM replay` line in stderr. The patch
is a diagnostic for this hardware and shape. It is excluded from
the normal build. To reproduce the additional chat check, enable
`SLOT_DIR`, run the DSpark chat probe with `--save official.bin`, then
start a patched solo server with the same slot directory and
`GGML_MINICPM_TEST_ATTN=M`. Run the chat probe with
`--restore official.bin`. The slot contains the prompt and the cache.
Keep it private and delete it when finished.

[Chat requests](minicpm5-chat.csv) · [Greedy requests](minicpm5-diagnostic.csv) · [Token choices](minicpm5-choices.csv)
