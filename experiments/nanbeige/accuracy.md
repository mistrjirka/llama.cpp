# Testing Q4 cache accuracy on Nanbeige4.3-3B

This experiment starts with the [mixed-tail profile](long-context.md). The first six
logical layers use rotated Q8_0 and the other 38 use rotated Q4_0. DFlash2 keeps
its own Q4_0 cache. The two options below affect the target only and default to off.

## What changes

* `LLAMA_NANBEIGE_Q4_FIT=1` selects a CUDA writer for both keys and values.
  Use `k` or `v` for one side. Each warp handles 32 values. It tries both signs
  of the scale because Q4_0 represents integers from -8 through 7. It fits the
  scale by least squares and checks the actual squared error after storing it as
  FP16. The normal scale remains a candidate. The cache format, byte count and
  reader are unchanged. This costs computation when writing new positions.
* `LLAMA_NANBEIGE_K_CENTER=/path/to/slow.bin` subtracts a fixed vector for each
  layer and key head before writing the rotated key. For a fixed query q, every
  attention score changes by the same amount, −q·center. Softmax cancels that
  constant. The quantization grid can now represent smaller differences. Rounding
  and the approximate page selection can still change outputs. The table occupies
  176 KiB for 44 layers, 8 heads, 128 floats per head. It is independent of context
  length. It applies to both Q8 and Q4 target keys.

The centered variant disables context shifting. A shift would also rotate the
subtracted offset. Use a fresh slot if the context fills. Cache serialization
checks a tag derived from the table. Use the same model, rotation and table for
saved slots. The raw table format cannot detect a different model with matching
dimensions. The tested implementation assumes 128-wide keys and eight KV heads.

## Reproduction

Use the FP16 4096-token slot from the [calibration procedure](README.md) with
the Q6_K target and no draft. In a separate scratch directory containing
`svd/keys.bin`, run `python /path/to/experiments/nanbeige/centers.py` with NumPy
installed. The script assumes the exact slot layout in `kv_sample.py`. Do not
share user prompts or saved slots. For these tests the calibration input was
source code and documentation only.

* `short.bin` uses the observed means after positional rotation.
* `long.bin` removes the positional rotation before averaging and applies the
  mean rotation expected over positions 0 through 110079.
* `slow.bin` keeps only the last 20 pairs of dimensions per head before the
  Hadamard transform. Those pairs have the slowest positional rotation.
  All three files use little-endian float32 in layer, head and channel order.

For example, start the candidate and run the test from a second shell.

```sh
LLAMA_NANBEIGE_Q4_FIT=1 LLAMA_NANBEIGE_K_CENTER="$PWD/slow.bin" \
    /path/to/experiments/nanbeige/serve.sh mixed-tail
# In another shell
python /path/to/experiments/nanbeige/hard.py
```

For the baseline use a fresh server with both variables unset. Both tests
use a 12 GB RTX 3060, one slot with 118784 positions, Q6_K weights, DFlash2
Q4_K_M with seven proposals and one of every eight middle pages for eligible
prefill batches. The final 32 queries use full attention.

## Selecting a configuration

Run `compare-fit.sh screen` in an empty directory with `PPL`, `MODEL`, `TEXT`
and `CENTERS` set to absolute paths. The screen uses four 2048-token chunks.
The corpus concatenates `docs/development/HOWTO-add-model.md`,
`docs/multimodal.md`, `docs/speculative.md` and `src/llama-sampler.cpp`
from the TurboQuant source checkout at 61bb11f. Input SHA256
`1f5f248ef589549872cf00199e02c0d73c42115fa8ec5a906fc6d87c7e8fdfdf`.

Lower mean KL divergence means closer next-token distributions. Agreement is
the fraction of next-token predictions where the highest-scoring token matched
FP16. Both measures compare cache choices with the same Q6_K weights.
The screen uses neither speculative generation nor sparse attention.

| Fitted Q4 | Key offset | Mean KL | Top token agreement |
| --- | --- | ---: | ---: |
| Off | None | 0.3095 | 87.22% |
| Keys and values | None | 0.2811 | 87.24% |
| Off | Long | 0.2827 | 87.20% |
| Keys and values | Long | 0.2686 | 87.27% |
| Keys and values | Short | 0.2674 | 88.12% |
| Keys and values | Slow | 0.2667 | 87.51% |
| Keys | Long | 0.2713 | 87.63% |
| Values | Long | 0.3044 | 86.98% |
| Full Q8 reference | None | 0.0361 | 95.94% |

The three combined variants were close on this screen. The slow offset had
the lowest KL and excludes rapidly changing dimensions. We chose it before
the long-context and held-out comparisons. Full Q8 does not fit at 110k.

## Held-out predictions

Run `compare-fit.sh holdout` in a new directory. This uses three 4096-token
chunks from the concatenation of `docs/kv-stream.md`, `docs/docker.md`,
`docs/development/parsing.md` and `common/chat.cpp` from the same checkout.
Input SHA256 `9e24a532d01857b234abdf65b3fbe0b4074d2bfb0c1d4f8fdb5ac7aba6a0e48c`.

| Cache | Mean KL to FP16 ↓ | Top token agreement ↑ | Perplexity ↓ |
| --- | ---: | ---: | ---: |
| FP16 | 0 | 100% | 45.35 |
| Mixed | 0.8032 | 79.16% | 45.33 |
| Mixed + fitted Q4 + slow offset | 0.7248 | 79.99% | 46.32 |

The new cache reduced mean KL by 9.8% and raised agreement by 0.83 percentage
points. Perplexity measures how well the model predicts the actual text.
It went up by about 2%, with uncertainty of roughly one perplexity point in
each comparison to FP16. This sample supports closer reproduction of FP16
scores. It does not show better task accuracy.

## RTX 3060 retrieval and speed

See [per-request results](accuracy.csv). In the CSV, `control` is the original
mixed-tail configuration. `candidate` adds fitting and the slow key offset.
Each used a fresh server. Each first processed 110080 tokens with 24 priority
records shuffled among unrelated shipments. The list request appended 2048
tokens to that cached prefix. Each single lookup branched from the shared
prefix. All prompts used greedy decoding.

| Measurement | Control | Candidate |
| --- | ---: | ---: |
| Cold prompt, tokens/s | 777.14 | 769.92 |
| Cached append, tokens/s | 516.24 | 513.53 |
| Highest sampled GPU use, MiB | 11577 | 11577 |
| First eight codes in requested order | 8/8 | 8/8 |
| Independent single-code matches | 24/24 | 24/24 |
| Generation, one 144-token list, tokens/s | 25.41 | 21.58 |
| Median generation, 24 ten-token responses, tokens/s | 22.39 | 22.41 |

The list score checks the first eight codes and ignores extra text. DFlash
speed depends on the generated text. The slower list is a single sample. Draft acceptance fell from 119/163 (73%)
to 114/184 (62%) on that answer.
The eight unconstrained two-code questions at 110k got zero complete pairs
in both runs. Reasoning, whitespace and prose consumed the 32-token allowance. These responses
cannot separate recall errors from formatting and budget limits.

### Two-code retrieval with a fixed answer format

Start fresh servers for each test. Run `python experiments/nanbeige/ordered.py`
for the 32768-token prefix or append `--long` for the 110080-token prefix.
Set `-c 35072` instead of 118784 for the shorter run to match its reservation.
Both runs use the same mixed-tail settings as above. The grammar allows any two
six-digit numbers separated by a comma and space, with an optional leading
space. It does not contain any expected answers. The wording also differs from
the unconstrained test. Compare the two cache settings within a row only.

The short test asks for 12 disjoint pairs covering all 24 records. At 110k we
ask for the same pairs, then reverse their order, then ask for each record
paired with the record six indices later modulo 24. This balances how often a
record appears first or second. All questions at each length share a prefix,
so they are correlated. The long test reuses the records from the single
lookups but does not include any earlier answers.

| Prefix | Control, both correct | Candidate, both correct | Control, codes in place | Candidate, codes in place |
| --- | ---: | ---: | ---: | ---: |
| 32768 | 9/12 | 11/12 | 21/24 | 23/24 |
| 110080 | 41/48 | 39/48 | 89/96 | 87/96 |

At 110k the new cache fixed two answers and broke four. Both got the second
code right all 48 times. The median speeds for these 16-token responses were
20.99 and 20.95 tokens/s respectively. These small, correlated samples do not
establish an improvement or regression in general accuracy. Keep mixed-tail
as the preferred profile. The two optional changes remain experimental.

For independent lookups, asking for one field at a time was more reliable
here. Run `python experiments/nanbeige/score_pairs.py` to match the first
generated number from each of the 24 separate single queries to each requested
name, then concatenate the results in the requested order. This offline replay
scored 48/48 for both caches. It uses no expected answers to construct responses.
It reuses the same 24 records, so this is not a new inference run or independent
validation. Live use requires two requests for an unseen pair, and does not
solve tasks that require reasoning across records.

In the CSV, `pp` and `tg` are prompt and generation tokens/s. `mib` is sampled
GPU usage at request boundaries when available. `generated` contains only
six-digit matches. The ordered tests use the server log for speed and draft
counts. `draft_proposed` includes rejected tokens.

## Implementation checks

Run these from the root of a Linux checkout after building shared CUDA libraries.

```sh
c++ -O2 -std=c++17 -Iggml/include -Iinclude -Isrc experiments/nanbeige/test-key-center.cpp \
    -Lbuild/bin -Wl,-rpath,"$(realpath build/bin)" -lllama -lggml -lggml-base -o build/test-key-center
build/test-key-center
c++ -O2 -std=c++17 -Iggml/include experiments/nanbeige/test-q4-fit.cpp \
    -Lbuild/bin -Wl,-rpath,"$(realpath build/bin)" -lggml -lggml-cuda -lggml-base -o build/check-fit
build/check-fit 0
```

The CPU test checks state compatibility, invalid tables and shifting. The CUDA
test compares the reconstructed values from both writers for shuffled row
indices on batches of 1, 8 and 512. The V100 and RTX 2080 Ti passed with both
32-bit and 64-bit indices. On the synthetic 512-row input the new writer reduced
total squared error by 10.24%. This measures rounding error only.
