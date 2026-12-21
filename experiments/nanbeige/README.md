# Nanbeige4.3-3B on an RTX 3060

See [MiniCPM5, SenseNova and Nanbeige on the same RTX 3060](compare-chat.md) for maximum shared FP16 and Q8 KV tests.
See the [RTX 3060 Q8 limits and retrieval tests](q8-context.md) for Q8 keys and values with and without DFlash.
See [MiniCPM5 with Q8 cache](minicpm5-gate.md) for corrected solo and DSpark results after the CUDA gate fix.
See the [110k to 128k comparison](long-context.md) for mixed precision, launch profiles and retrieval checks.
See the [cache accuracy experiment](accuracy.md) for fitted Q4 scales and key offsets.

## How to interpret retrieval scores

The Nanbeige retrieval probes here use raw completions at temperature zero.
Some force the answer format with a grammar. Use them to check cache
behavior under fixed conditions. For chat, the [Nanbeige GGUF guide](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-GGUF)
recommends the chat template, temperature 0.6, top-p 0.95 and top-k 20.
For tools the recommended temperature is 1.0. The MiniCPM5 report
separates sampled chat tests from greedy diagnostics.

## Native CUDA prefill on v100-optimized

Build the regular CUDA server from this branch. No patch is needed for Q4_0 or Q8_0.
The native selector checks the Nanbeige model, single-sequence causal graph, tensor layout,
and available scratch space. It falls back to full attention if any check fails. For example,
Q8_0 with ratio 2 at 16k can exceed the conversion workspace. The selector keeps all
KV entries in memory and reduces how many it reads during prompt processing.
Leave the ratio unset for full attention. Use a fresh server for each setting.

From the repository root with MODEL and DRAFT pointing to Nanbeige4.3-3B Q6_K
and its DFlash2 Q4_K_M draft, run the following command.

```sh
GGML_CUDA_NANBEIGE_PAGE_RATIO=8 build/bin/llama-server \
    -m "$MODEL" -md "$DRAFT" --spec-type draft-dflash --spec-draft-n-max 7 \
    -ctkd q4_0 -ctvd q4_0 -ctk q4_0 -ctv q4_0 -c 100096 -np 1 -ngl 99 \
    -b 2048 -ub 512 -fa on --fit off --cache-ram 0 --jinja --host 127.0.0.1 --port 19245
```

Run `python experiments/nanbeige/cached.py --deep` in another shell. For the shorter
test omit `--deep` and use `-c 35072`. The probe primes the slot, then checks the
server reused the prefix and processed exactly 2048 new tokens.

Single RTX 3060 runs on December 20 with build 98ab79f1d. Speeds are tokens/s.
The last column measures generation of 128 tokens with DFlash2.

| KV | Middle pages | Cached tokens | Initial fill | Append | Generation |
| --- | --- | ---: | ---: | ---: | ---: |
| Q4_0 | All | 30053 | 762 | 456 | 63.1 |
| Q4_0 | 1 in 8 | 30053 | 1057 | 947 | 57.6 |
| Q8_0 | 1 in 8 | 30053 | 1041 | 939 | 62.9 |
| Q4_0 | 1 in 8 | 97553 | 813 | 598 | 31.3 |

The long run used 9753 MiB of GPU memory after the initial fill. No matched dense
long run was taken. The first four codes were correct in all four runs. All three sparse
answers later introduced a wrong code when repeating the list. This is a speed and
retrieval probe on synthetic shipping records. The selector remains opt-in.

Check page selection and mask handling with synthetic keys that force a known winner.
Run on a supported CUDA device, changing the device number as needed.

```sh
c++ -O2 -std=c++17 -Iggml/include tests/test-cuda-nanbeige-prefill.cpp \
    -Lbuild/bin -Wl,-rpath,"$(realpath build/bin)" -lggml -lggml-cuda -lggml-base \
    -o build/check-nan
build/check-nan 0
```

## TurboQuant fork

This directory contains a patch for [TheTom/llama-cpp-turboquant at 61bb11f](https://github.com/TheTom/llama-cpp-turboquant/tree/61bb11f5cbfa28e4f8a5d31ef014e16adfb7ef59). It is isolated from the main V100 build. It exposes the inputs of each logical layer for DFlash2 and adds an optional approximate prompt path. The default keeps full attention.

### Reproduce the TurboQuant build

Run from this directory. The test used Linux and CUDA 12.9.

```sh
git clone https://github.com/TheTom/llama-cpp-turboquant.git tq
git -C tq checkout 61bb11f5cbfa28e4f8a5d31ef014e16adfb7ef59
git -C tq apply ../turboquant.patch
cmake -S tq -B tq/build -G Ninja -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 \
    -DGGML_NATIVE=OFF -DGGML_CUDA_NCCL=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF
cmake --build tq/build --target llama-server llama-perplexity
```

Set MODEL and DRAFT to the official Q6_K and DFlash2 Q4_K_M GGUF files. Run one server at a time. Use a fresh server for each probe and each ratio. Use 0 for full attention.

```sh
GGML_CUDA_NANBEIGE_PAGE_RATIO=6 TURBO_AUTO_ASYMMETRIC=0 tq/build/bin/llama-server \
    -m "$MODEL" -md "$DRAFT" --spec-type draft-dflash --spec-draft-n-max 7 \
    -ctkd q4_0 -ctvd q4_0 -ctk turbo4 -ctv turbo3 -c 100096 -np 1 -ngl 99 \
    -b 2048 -ub 256 -fa on --fit off --cache-ram 0 --jinja --host 127.0.0.1 --port 19245
```

In another shell run one probe.

- `python weather.py 8192 32768 99000` extends a repetitive prompt. The code is in the protected prefix. Compare new prompt tokens per second separately from generation.
- `python recall.py` inserts four numbers among shipping records at 32k. Use context 35072 for this probe.
- `python deep.py` tests four numbers near 100k. Use ratio 8 and microbatch 512 to repeat the second configuration.

## What the prototype changes

With a ratio from 2 through 8, eligible 128 to 512 query batches with at least 16384 cache positions retain the first 1024 positions and at least the last 4096. From each group of middle pages the kernel picks a single page of 256 positions. It samples eight keys per page and one query head per KV head. It uses only the first query of the batch to avoid looking ahead. The selected pages are shared across the batch and the original mask is gathered with the compressed keys and values. The full cache remains resident. Draft verification and generation still read the full history, but the cached states already reflect the approximation.

The TurboQuant patch checks the CUDA tensor layout, not the model name. Only enable it for a single request stream on this model. Changing batch boundaries can change the selected pages and outputs. No guarantee of exact retrieval or unchanged model quality. Do not mix saved prompt caches between configurations.

## Compare cache formats

Use one fixed build and an FP16 reference. The following sample uses only repository documentation and code.

```sh
cat tq/docs/function-calling.md tq/src/models/nanbeige.cpp tq/docs/build.md tq/README.md >quality.txt
ppl() {
    tq/build/bin/llama-perplexity -m "$MODEL" -ngl 99 -fa on -c 2048 -b 2048 -ub 256 \
        --chunks 4 -f quality.txt --kl-divergence-base base.kld "$@"
}
export TURBO_AUTO_ASYMMETRIC=0
ppl -ctk f16 -ctv f16
ppl -ctk f16 -ctv f16 --kl-divergence
ppl -ctk turbo4 -ctv turbo4 --kl-divergence
ppl -ctk turbo4 -ctv turbo3 --kl-divergence
LLAMA_ATTN_ROT_K_OVERRIDE=1 LLAMA_ATTN_ROT_V_OVERRIDE=1 ppl -ctk q4_0 -ctv q4_0 --kl-divergence
```

For the rank probe, create an empty svd directory and launch the same server with FP16 keys and values, no draft, context 4608, and `--slot-save-path "$PWD/svd"`. Run `python save.py` followed by `python rank.py` with NumPy installed. The reader assumes the specific untransposed FP16 slot layout from this build. Fit the basis on the first half, evaluate on the second. Reconstruction error does not measure output accuracy.

## Results on 2026-12-20

These are single runs on a 12 GiB RTX 3060, Nanbeige4.3-3B Q6_K with DFlash2 Q4_K_M for generation. The weather prompt used 256-token microbatches. Dense and sparse runs used the same Turbo4/3 formats. The dense 99k run reserved 150016 positions and the sparse run reserved 100096.

| Prompt segment | Full attention, tokens/s | Ratio 6, tokens/s |
| --- | ---: | ---: |
| 8k to 32k | 522 | 722 |
| 32k to 99k | 226 | 552 |
| Last full 2048 tokens near 98k | 162 | 459 |
| 32101 shipping tokens, cold | 594 | 775 |

Both shipping runs returned the four numbers. The weather code sat in the protected prefix and both modes repeated part of the prompt. No broad accuracy claim follows from these examples.

With the draft disabled, the next-token comparison scored the last 1023 predictions of four 2048-token chunks. The FP16 self-check reproduced all top choices. Agreement is the fraction of top choices matching FP16, not task accuracy.

| Key / value | Agreement | Mean KL divergence |
| --- | ---: | ---: |
| Rotated Q8 | 95.06% | 0.078 |
| Rotated Q4 | 83.50% | 0.777 |
| Turbo4 / Turbo4 | 82.65% | 0.824 |
| Turbo4 / Turbo3 | 81.31% | 0.945 |
| Unrotated Q4 | 79.99% | 1.131 |
| Turbo3 / Turbo3 | 78.81% | 1.181 |

### Low-rank and offset experiments

After saving the FP16 slot, run `python basis.py`, `python hybrid.py` and `python offset.py` from the directory containing svd. These simulate compression offline using NumPy. They use 352 heads across 44 logical layers and aggregate by the median. Error is squared reconstruction error divided by squared signal norm. The rank probes use the eigenvectors of the centered feature covariance, equivalent to the right singular vectors. The Q4 simulation uses 32-value blocks with floating-point scales. A runtime implementation would also need to store scales, means and projection matrices.

| Method | Median key error |
| --- | ---: |
| Rotated Q4 after rotary position encoding | 0.695% |
| Subtract the first 512 tokens' mean before position encoding, then rotated Q4 | 0.247% |
| Same with 2048 tokens | 0.188% |
| Rank 96 after position encoding, floating point | 5.454% |
| Rank 96 before position encoding, floating point | 0.487% |
| Rank 96 before position encoding, Q4 coordinates | 0.674% |

For values, rotated Q4 measured 0.834% and rank 96 with Q4 coordinates measured 6.645%. These measurements only test reconstruction on a single short sample. Position-dependent mean correction must be restored in the attention scores. Performing a full reconstruction on every read could lose the speed benefit.

Run `basis.py` for per-head principal components, `hybrid.py` for Q4 coordinates and `offset.py` for subtraction before position encoding, followed by encoding and Q4. The last three probes assume exactly 4096 positions. They reverse adjacent-pair RoPE with base 120000000. The simulations ignore FP16 scale rounding.

### Larger microbatch

A separate cold shipping run used ratio 8 and microbatch 512. The 99601 prompt tokens took 147.64 seconds (674.63 tokens/s). The interval from 96256 to 98304 took 3.89 seconds (about 526 tokens/s). Generation of 128 tokens reached 27.55 tokens/s. All four requested numbers appeared in order, followed by repeated text. There is no matched dense 99601-token shipping measurement. The changed prompt, batch size and ratio prevent attributing the difference to any single change.

Related research includes [PRO-KV](https://arxiv.org/abs/2612.19709), [LoopDelta](https://arxiv.org/abs/2612.21564), [Looped Latent Attention](https://arxiv.org/abs/2607.15456) and [xKV](https://proceedings.mlr.press/v306/chang26d.html). The sparse page selector is an independent prototype.

### Cross-loop key prediction

Run `python delta.py` from the directory with the saved FP16 slot described above.
For each of 176 layer/head pairs, the first loop is stored as simulated rotated Q4.
The second loop can store the difference from this reconstructed key. On positions
2048 through 4095 the median relative squared error fell from 0.6954% to 0.2573%
for keys. For values it rose from 0.8057% to 0.9463%.

A more accurate predictor fits a scalar slope and a 128-element offset per head
before rotary position encoding, using only the first 2048 positions. It applies the
position rotation to the offset and adds it to the scaled, reconstructed first-loop key.
Both stored keys stay in the normal position-encoded basis.

| Second-loop key encoding | Median error | 90th percentile error | Estimated main KV saving |
| --- | ---: | ---: | ---: |
| Independent Q4 | 0.6954% | 0.7433% | 0% |
| Predicted, Q4 residual | 0.1503% | 0.2234% | 0% |
| Predicted, Q3 residual | 0.6187% | 0.9186% | 5.56% |
| Predicted, mixed Q3 and Q4 | 0.2884% | 0.5866% | 2.78% |

For the mixed version, fit on the first 1024 rows and use the next 1024 to select
Q3 where it beats direct Q4 by at least 10%. Refit on all 2048 calibration rows.
This selected 88 of 176 heads. All 176 had lower error on the held-out rows of this
one prompt. Other prompts can change the result. The savings assume packed uniform
three-bit codes, FP16 scales per 32 values, and unchanged Q4 values. They exclude
predictor metadata and padding. Only second-loop keys change, one quarter of KV.

This is an offline NumPy simulation. It measures neither language quality nor
latency. A runtime implementation would need a way to read the first-loop key
and restore the offset efficiently during attention. Q3 here is separate from Turbo3.
