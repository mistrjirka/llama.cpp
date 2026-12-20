# MiniCPM5 on the RTX 3060 after the CUDA gate fix

The old build counted one input to the expert activation twice during
single-token decoding. This corrupted the target model even with DSpark
disabled. Discard the [old quality comparison](minicpm5.md). The Q8
cache sizes are unaffected.

## Cause and regression test

The fused CUDA matrix-vector kernel already had a separate pass for the
gate when the inner dimension was small. The main pass also added the
gate. In the affected bias-free SwiGLU operation, the result was
`SiLU(2 * gate) * up` instead of `SiLU(gate) * up`.
[The fix](https://github.com/mistrjirka/llama.cpp/commit/6314f0cc16182529b4ff6ba423da3048fcb63e22)
keeps the passes mutually exclusive and retains fusion.

We reproduced the error without a language model, sampling, attention or
a KV cache. The test compares Q4_K expert projections on CUDA against a
CPU reference using 2048 input columns, 512 rows and 16 experts.

| Backend | 1 token | 2 tokens | 8 tokens |
| --- | --- | --- | --- |
| Original CUDA | Failed | Passed | Passed |
| Original CUDA with fusion disabled | Passed | Passed | Passed |
| Fixed CUDA with fusion enabled | Passed | Passed | Passed |

The failing normalized mean square error was 0.250408 against a limit
of 0.0005. Two additional dense controls passed on the fixed build.

## Replaying identical histories

At the original failure at position 110083 we restored the same saved
state. The single-token choice changed from `ment` to `Prior`. All four
widths (1, 2, 4 and 8) now chose `Prior`. The largest absolute difference
in token scores between widths 1 and 8 fell from 8.093 to 0.454 there.

We also replayed 144 recorded input tokens from position 110080. At
each step we removed the suffix, scored the same input alone and as
the first of eight tokens, then kept the first batched entry as history.
Only the target ran. The batched winner and its reported score stayed
unchanged across builds at all 144 positions.

| Width 1 vs width 8 | Original | Fixed |
| --- | ---: | ---: |
| Identical top choices | 131/144 | 144/144 |
| Median of the per-position maximum absolute logit difference | 7.810 | 0.652 |
| Largest difference over the whole replay | 17.356 | 4.190 |

The remaining score differences can still affect sampling. The replay
tests the highest-scoring choice on one fixed history. It cannot prove
identical distributions or guarantee matching answers on other prompts.

## Sampled retrieval

We used MiniCPM5-15B-A2.5B Q4_K_XL, Q8_0 keys and values, FlashAttention,
a 114688-token context and an RTX 3060 with 12 GB. DSpark used Q4_K_M
weights, a Q4_0 draft cache and at most seven proposals. Both profiles
restored the same 108080-token warmup saved before the fix. Each then
processed the remainder of the chat prompt. We also ran short controls.

We used [the chat presets and scoring rules](minicpm5.md#chat-retrieval)
with seeds 42, 137 and 901, two questions per seed, no grammar and
a shared 512-token generation limit. Direct mode used temperature 0.7,
top-p 0.8, top-k 20 and presence penalty 1.5. Thinking used temperature
1, top-p 0.95 and the server default top-k of 40. These are repeated
samples from one synthetic document. A correct result requires all
requested codes in order on the last line.

| Records (tokens) | Mode | Solo correct | DSpark correct | Identical token streams | Solo tok/s | DSpark tok/s |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 8192 | direct | 5/6 | 5/6 | 6/6 | 67.5 | 75.3 |
| 110080 | direct | 3/6 | 3/6 | 6/6 | 14.1 | 23.1 |
| 110080 | thinking | 3/6 | 3/6 | 0/6 | 14.0 | 28.7 |

Speeds are median generated tokens per second. Direct responses were
only 6 to 31 tokens long. On the first 2048-token append after the
warmup we measured 387.4 prompt tokens/s solo and 380.7 with DSpark,
one observation each. Later requests reused more cached tokens.

Both profiles passed and failed exactly the same questions at each
seed. At 110080 tokens, direct mode missed the last two list entries
once and gave a wrong second code on two pair attempts. Thinking
returned the correct pair three times and hit the 512-token limit
on all three lists. One DSpark list had a partial answer at the limit.
The thinking streams diverged after 7 to 54 shared tokens.

In the CSV, `same_answer` compares the stripped final strings, including
internal whitespace, and stays empty when either answer is missing.
`same_tokens` compares all generated token IDs, including thinking.
`matching_prefix` counts identical IDs before the first difference.
The speeds in the CSV use tokens per second.

[Per-request results](minicpm5-gate-chat.csv) · [Per-position replay](minicpm5-gate-replay.csv)

## Reproduction

Build `llama-server` and `test-backend-ops` from this branch with CUDA.
Use the [model paths, server and replay setup](minicpm5.md#reproduce).
Keep both slots in a private directory with at least 4 GiB free.
Run the following client command once against a fresh server with
`SLOT_DIR` enabled, then stop that server.

```sh
python experiments/nanbeige/minicpm5-chat.py --save-prefix base.bin
```

Start separate fresh servers for `solo` and `dspark` in turn, using the
same slot directory. Run this command against each server.

```sh
python experiments/nanbeige/minicpm5-chat.py --load-prefix base.bin
```

For the short controls, run the client with `--short` on each profile.
For the target-only replay, save `greedy.bin` and compile `build/replay`
as in the linked instructions. Stop the server before running the replay.
Use exactly the same saved slot for both builds.

```sh
awk -F, '$1=="draft"{print $3}' experiments/nanbeige/minicpm5-choices.csv |
    build/replay "$MODEL" "$SLOT_DIR/greedy.bin" 110080
```

The replay writes position, input ID, two winning IDs, maximum absolute
score difference and the two winning scores. Remove the private slots
after the tests.
