# Neutrino-2 original format (experimental)

**[RTX 3060 quick start](../../README.md#neutrino-2-on-the-rtx-3060-12-gb)** covers the build, model download, local preparation and 321,536-token server.

Powered by Neutrino, Fermion Research.

**Current server defaults.** The [321,536-token command](../../README.md#start-the-openai-compatible-api)
needs no environment settings on a single visible SM86 card. The native loader
selects the optimized profile for one causal slot above 131,072 tokens with
GPU FlashAttention, standard cache options and no drafting. It enables 4-bit
global KV, position-based masking, packed transfers, full workspace reservation,
INT8 expert decoding and a 2,048-token expert buffer. The buffer fits the
1,536-token microbatch. The compact cache and INT8 path can affect model output.
Shorter contexts retain the previous defaults. Earlier benchmark commands
below pin their original settings for comparison. Explicit environment
overrides remain available for diagnostics.

The independent loader reads the unchanged FERMV510 checkpoint, verifies its
payload SHA-256 checksums, maps exact decoded backbone tensors into llama.cpp's
Inkling2 graph, and evaluates the original expert banks without requantization.
The native CUDA backend targets Ampere SM86. The CPU backend is a slow correctness
reference. Neither requires Python, Torch or Fermion during inference.

## Model files

Put these three files in the same directory:

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| neutrino-2-server.weights | 4,795,427,584 | 6829da9862772172c0b299a882e1529d4fbdf615f32700a428912c63bdeac7be |
| neutrino2-compact.meta.gguf | 11,973,536 | 190043b6fe44aa4948bf688f7a06c24ed9374835c6e24973ad6326e2bbf5a42c |
| native-numeric-data.pack | 2,785,473 | a67bec56fae513ffb4d74e57567842badac51b78ad73f5affe18e802be0c8533 |

The GGUF sidecar contains tokenizer/shape metadata, not model weights. The
numeric sidecar stores rotation/codebook coefficients and lossless corrections
for BF16 decode rounding. The loader independently verifies decoded reference
hashes. These model-derived numerical data are subject to the original model
license; neither sidecar is executable or contains proprietary runtime code.

Run [prepare-model.sh](prepare-model.sh) as shown in the quick start. It uses
the CPU reference loader once to produce both companion files and verifies
all three inputs against [SHA256SUMS](SHA256SUMS). If any digest differs,
check the pinned package versions and the input files before starting the server.
The scripts use the chat template corresponding to Fermion 0.3.29.
The reproduction test used Python 3.12.16, zlib 1.3.2, NumPy 2.5.5 and
the CPU build of PyTorch 2.7.1 on Linux x86-64. The final hashes cover
compressed bytes, so a change in compression can also affect the check.

## Build and run

Linux, ZLIB, OpenSSL, OpenMP CXX and CUDA toolkit (tested CUDA 12.9).
Expose exactly one compatible GPU.

```sh
cmake -S . -B build-neutrino -G Ninja -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON \
  -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=ON
cmake --build build-neutrino --target llama-server llama-neutrino2 -j 8
CUDA_VISIBLE_DEVICES=0 build-neutrino/bin/llama-server \
  -m /path/to/data/neutrino-2-server.weights -ngl 99 -c 131072 \
  -b 1024 -ub 512 -np 1 --host 127.0.0.1 --port 8080 \
  --jinja --fit off --no-warmup
```

The standard server recognizes the original file magic automatically, reads its
sibling sidecars, and exposes the usual OpenAI-compatible routes. No dense or
requantized GGUF is loaded. Use `-ngl 0` for the CPU path. Partial GPU offload,
multiple GPUs and the original proprietary Fermion-KV/draft head are not
implemented. The existing F16 KV cache is the validated default; longer-context
quantized KV options are separate experiments. The baseline above uses
131,072 tokens. The [long-context preset](#compute-causal-visibility-from-positions-on-the-rtx-3060)
uses a 4-bit global cache and one slot with 321,536 positions.

Standalone diagnostic tool:

```sh
CUDA_VISIBLE_DEVICES=0 build-neutrino/bin/llama-neutrino2 \
  --data-dir /path/to/data --prompt 'The capital of France is' --max-tokens 16
```

## Verified results (Dec 25, 2026)

The unchanged original checkpoint is 4.795 GB. The tokenizer/shape and numeric
sidecars add 14.76 MB, or approximately 0.31% of the checkpoint size. All decoded
backbone reference hashes, plus the 6,144 original packed expert matrices, were
verified. Inference is independent of the Fermion runtime; exact stored weights
do not imply bit-identical floating-point inference across implementations.

### Numerical agreement (RTX 3090, SM86)

| Test | Strict top-1 | Including exact reference ties |
| --- | ---: | ---: |
| 243-position initial same-GPU compact reference | 242/243 | 243/243 |
| 912-position held-out full-sequence compact reference | 889/912 | 899/912 |
| 912-position held-out cached compact reference | 886/912 | 896/912 |
| Official cached vs official full-sequence, same GPU | 895/912 | 900/912 |

The 912-position set has 19 distinct multilingual, code, math and structured
text prompts. Full-sequence reference mean log-probability absolute error was
0.10135; cached reference 0.10167. Four cached-reference disagreements had
a logit margin above 0.1 (largest 0.212). The original runtime also differs
between cached and full-sequence evaluation. These results rule out a blanket
100% numerical-equivalence claim, but demonstrate close agreement without
requantizing the checkpoint. All optimized kernel and graph changes retained
the same initial and held-out predictions and log probabilities.

### Standard OpenAI-compatible server (RTX 3090, SM86)

The final capture + exact grouped BF16-pair/vector-store implementation,
build `bf59c1b9a`, was tested at 131,072 allocated context,
`-b 1024 -ub 512 -np 1`. Every test retrieved the correct unique identifier
and rendered clean chat output. Generation here is the short eight-token
identifier workload.

| Prompt tokens | Previous graph prefill tok/s | Optimized prefill tok/s | Generation tok/s |
| ---: | ---: | ---: | ---: |
| 2,030 | 722 | 799 | 44.5 |
| 8,017 | 806 | 906 | 44.3 |
| 32,003 | 791 | 889 | 41.7 |
| 100,025 | 709 | 787 | 35.8 |

The first grouped configuration achieved 394 tokens/s at 100k. Before graph
capture, the optimized large-microbatch configuration reached 714 tokens/s
prefill and 32.7 generation at the same 100k point. Graph capture improved
single-token throughput while leaving prefill approximately unchanged; paired
BF16 storage/vector input and circular-window decoding then improved prefill
by 11.1% at 100k. At all 1,155 teacher-forced positions, the top-20 token IDs and normalized log
probabilities were exactly identical before and after the paired-store change.
Peak VRAM remained 11,990 MiB total, or 11,382 MiB (11.12 GiB) after subtracting
the 608 MiB desktop baseline. This is measured on the 3090, not proof of fit on
the actual 12 GiB RTX 3060.

Non-streaming/streaming text, separated reasoning and a structured required
tool call passed. Two concurrent requests returned independent correct
identifiers with either one queued slot or two parallel slots. The final
portable build also passed four simultaneous independent 3,361-token API
requests at a 32,768-token allocation, using either one queued slot or four
parallel slots. All four identifiers were correct in both configurations.
Last completion took 15.82 s with one slot versus 17.63 s with four slots.
There was no parallel speed benefit on this mixed prefill workload; one slot
remains the preferred default.

The earlier bridge test on Nate's actual RTX 3060 ran the original packed
expert kernels with the official model-data reader: 240/243 strict top-1,
4,733/4,860 top-20, mean log-probability MAE 0.06376; peak measured 6,829 MiB
at the short test context. See the RTX 3060 validation below for the native server.

### Matched streaming comparison

The final portable build `638650bec` was subsequently tested on the same RTX
3090. All 1,155 top-20 ID/log-probability arrays matched the optimized capture
candidate exactly; the four streaming API retrieval tests also passed. The
official Fermion 0.3.29 API was run on the same GPU, original model, same
synthetic user prompts, greedy decoding, no speculation, FP16 KV, 131,072
context and one slot. Their chat templates count one token differently, and
completion counts differ by one internal termination token; both emitted the
same exact identifier.

| Approx. prompt | Portable llama.cpp prefill tok/s | Portable time to first token | Fermion time to first token | Portable wall | Fermion wall |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2k | 792 | 2.565 s | 0.826 s | 2.723 s | 0.891 s |
| 8k | 895 | 8.998 s | 2.604 s | 9.157 s | 2.671 s |
| 32k | 878 | 36.577 s | 11.055 s | 36.747 s | 11.128 s |
| 100k | 781 | 128.697 s | 40.799 s | 128.894 s | 40.890 s |

The proprietary reference remains about 3.15x faster on the matched 100k
request. The portable peak GPU allocation was 11,990 MiB total (11,382 MiB
incremental), versus Fermion FP16 KV peak 15,002 MiB total (14,394 MiB
incremental); the independent runtime used about 21% less measured incremental
VRAM on this API workload. This does not compare the original proprietary
Compact KV configuration used in Nate's production API. The latter is not yet
implemented by this fork, nor is the proprietary speculative head.

### Final measured warp-ballot grouping optimization

After profiling the portable build, the group-list construction accounted for
5.2% of GPU kernel time in prefill (while grouped packed expert dots were
64%). A warp per expert compacts matching route indices in ascending order
using ballot/popcount, rather than a single thread scanning the batch. The
new final portable build `27c262d6b` matched all 1,155 top-20 ID/log-probability
arrays exactly and passed all four streaming retrieval requests. This is the
final staged build, retaining the earlier one as a fallback.

| Approx. prompt | Previous portable PP tok/s | Final PP tok/s | Final generation tok/s |
| ---: | ---: | ---: | ---: |
| 2k | 792 | 820 | 44.8 |
| 8k | 895 | 934 | 44.6 |
| 32k | 878 | 915 | 41.9 |
| 100k | 781 | 808 | 36.0 |

Final 100k TTFT 124.501 s and wall 124.697 s, 3.37% faster prefill than the
previous portable build and about 2.05x the initial grouped result. Relative
to the matched official FP16 run (40.890 s wall), the final independent build
is 3.05x slower. Peak VRAM did not change: 11,990 MiB total, 11,382 MiB
incremental. The earlier portable reasoning, concurrent API and microbatch
headroom diagnostics remain distinct from this final streaming/teacher-forced
validation.

The final build's Nsight profile demonstrated why the earlier CUDA graph work
mattered: the prior portable 64-token decode trace showed 12 device-wide
synchronizations and 7,556 host kernel launches versus 6,152 synchronizations
and 129,312 launches in the pre-graph reference trace. The packed expert dot
remains the main decode bottleneck (57.5% GPU kernel time), followed by BF16
backbone matrix-vector kernels (20.8%). This provides a concrete path for
future performance work without changing model precision.

### 12 GiB headroom and task-level smoke

The same final portable build also retrieved the 100k identifier at smaller
microbatches, with no change to the original weights or KV storage:

| Microbatch | Prefill tok/s | Incremental VRAM |
| ---: | ---: | ---: |
| 256 | 638 | 10.93 GiB |
| 384 | 687 | 11.03 GiB |
| 512 | 781 | 11.12 GiB |

The 512 default is substantially faster. The two smaller options are useful
only if the actual 3060 needs a little extra headroom.

A separate 15-question synthetic task smoke used the same prompts with
thinking disabled, greedy decoding and 128 generated-token limit. Twelve of
the 15 normalized responses were identical across the two runtimes, including
several of the same wrong answers. Strict answer-and-format score was 5/15
native versus 4/15 official. Both returned the correct arithmetic result with
extra text, so both failed the strict format check. These are small, intentionally
simple diagnostic cases, not a standardized capability benchmark or evidence
that the native implementation is better. They confirm that model weakness
must not be confused with differences in the port.

A separate targeted high-thinking retest on eight previously difficult cases
used explicit high reasoning effort and a 1,024-token generation limit.
Both runtimes returned exactly the same normalized answers on all eight:
seven correct, one empty final answer because both exhausted the reasoning
budget (finish reason length). Actual reasoning trajectories and token counts
differed for several examples. This is a task-level diagnostic on a selected
subset, not evidence of universal exact parity, but it confirms that the
reasoning control and separated final answers work in the native API.

### Reproducibility

Canonical source branch `experiment/v100-neutrino2-original`, merged runtime
commit `7e3c2e3b2`, plus exact paired-store optimization `638650bec` and final
warp-ballot grouping `27c262d6b`.
The earlier paired-store inference source was verified identical to tested
capture candidate `bf59c1b9a`; final portable binary `27c262d6b` itself passed
all 1,155 teacher-forced positions and the four retrieval benchmarks. The branch also retains standalone
diagnostic and benchmark tooling. The data-research repository is a separate
companion experiment, not a second production fork. Raw validation logs and
metrics remain under the experiment data directory, with full reference arrays
preserved on Homer.

The portable build uses CUDA 12.9, SM86 only, and explicit SSE4.2, AVX2, FMA,
F16C and BMI2 instead of compiling for Grammetry's AMD CPU. Nate's Intel N95
passed a CPU-only BF16 matrix multiply smoke (64/64 exact outputs) without
loading the model or touching the production GPU/API.

## Further measured ideas (not production changes)

- Exact BF16 exponent-dictionary compression of the vocabulary head decreased
  921,867,264 bytes to 720,218,016 bytes, a 21.87% reduction. The vectorized
  decode/matvec microbenchmark was bit-exact and ran at 0.957 ms versus 1.013 ms
  dense on the 3090. Integration into the multi-token/graph-captured model
  output is still unproven, so the existing dense BF16 head is retained.
  Across all 144 attention projection matrices plus the head, independently
  decoded reference hashes confirmed 2,210,042,880 BF16 bytes. The fixed 128-element
  dictionary/rare raw fallback layout estimates 1,726,643,360 bytes, a
  lossless potential saving of 483,399,520 bytes (21.87%, 461 MiB). This is
  a storage estimate, not measured end-to-end VRAM.
- A same-GPU observable trace of 48 physical layer visits found the baseline
  final hidden relative L2 0.01099 and raw logit MAE 0.0568 for one fixed
  five-token prefix. Applying blanket BF16 boundary casts actually worsened
  the final hidden/logits despite improving mean layer error; these casts
  remain diagnostic only.
- An aligned halfword circular-window decoder and vector input for the
  single-route packed expert path was bit-exact and 2–3% faster at eight
  routes; left as a benchmark, since the total decode improvement is small.
  Warp-ballot expert grouping preserved bit-exact results and improved the
  4,096-route gate/down microbench by 3.6%/7.3%; it was subsequently promoted
  following the measured end-to-end validation above.
- Experts, codebook and numerical sidecars have no further requantization.
  Compact/quantized KV or speculative heads require separate fidelity work.

## RTX 3060 validation (Dec 26, 2026)

The initial integration used 512-token expert groups by default and
allowed 1024 for full batches. The aligned path below supersedes those
settings for supported GPUs.

On a 12 GiB RTX 3060, single slot, 16k context, F16 cache, two retrieval
requests per configuration (0 and 30 tokens reused), both answers were correct.

| Configuration | Prompt tokens/s | Mean seconds to first token |
| --- | ---: | ---: |
| Previous warp build, microbatch 512 | 335 | 24.41 |
| Integrated build, microbatch 1024 and larger expert groups | 384 | 21.38 |

All top 20 token IDs and log probabilities matched the previous native build
at 1,155 teacher-forced positions. For four full batches the optimized path
also matched the 512-token expert path at all 1,028 positions. Both runs
used the same input IDs and batch boundaries within each comparison.
These checks measure changes to the native implementation. On 243 positions
with saved Fermion reference data the integrated build matched 241 first
choices, or 242 allowing tied scores. The two runtimes can disagree.

To compare builds, run the diagnostic below twice on the same GPU, using
the same cases and a different output file for each run. Include partial
and full batches. Each case contains `prefix`, `case`, `prompt`, `ids` and
`teacher_tokens`. A full batch has 1024 tokens including the prompt and
all but the last teacher token.

```sh
build-neutrino/bin/llama-neutrino2 --data-dir /path/to/data --gpu --ctx 2048 \
  --batch 1024 --cases cases.json --teacher-batch --results candidate.json
python3 tools/neutrino-native/check_parity.py cases.json reference.json candidate.json
```

Quantizing stored attention keys and values changes predictions. Against
F16, Q8_0 agreed at 1,133/1,155 positions and Q4_0 at 1,120/1,155. Neither
format implements Fermion compact KV. Separately, the llama.cpp server reused
2,538 prefix tokens across four different questions about the same system
message. A modified identifier in that message produced the updated answer.

### Aligned CUDA expert path

On SM86 the original-format backend now aligns each circular bit stream to
32-bit words once at load. It copies the final two bytes to the start of
each tile, preserving all bits. The model file is unchanged. The packed
banks grow by about 140 MiB. Smaller activation buffers and sharing one
rotated input across the eight selected experts offset part of that cost.

During prompt processing, a block reuses each decoded weight across up to
192 inputs. For large batches the GPU chooses 64, 128 or 192 inputs per
tile from the actual number routed to an expert. One block stages a
compressed 576-weight segment per row in shared memory, looks up the
next set of codes during multiplication and overlaps the input copy
with weight decoding. The output uses the same shared storage after a
barrier. No route lists or group sizes need to travel back to the CPU.

For one token a warp reuses one input vector across six output rows.
For two to five tokens it unpacks each common expert once, preserving
each token's accumulation order. Larger requests retain the 512-token router
calculation and preserve any final group of fewer than 16 tokens, where
the reference uses a different accumulation order.

Use `LLAMA_NEUTRINO_ALIGNED=0` for the previous path. Other GPU architectures
keep their previous default. Compare both paths with the same model, cache
type and batch boundaries. The test below runs the same inputs through
both implementations and compares complete layer outputs, including
repeated routes, tail sizes and tile boundaries.

```sh
cmake --build build-neutrino --target test-neutrino-experts
CUDA_VISIBLE_DEVICES=0 LLAMA_NEUTRINO_EXPERT_BATCH=2048 \
  build-neutrino/bin/test-neutrino-experts /path/to/data
```

Before adaptive tiling on the 12 GiB RTX 3060, two successful 8k retrieval prompts averaged
13.40 s to first token with `LLAMA_NEUTRINO_EXPERT_BATCH=1024` and `-b 1024 -ub 1024`
and a 16k context. The same prompts averaged 8.27 s on the local Fermion
API. The 128-token camera explanation ran at 21.6 tokens/s here and
53.4 tokens/s on Fermion with its draft chain active. The latter is a
comparison of serving configurations. The templates report one token of
difference, the cache codecs differ, and the explanations can diverge.
All 2,183 reference positions retained identical native top 20 IDs and
log probabilities, including 1,028 positions from full batches.

For short contexts on this card, use a 2048-token expert batch with the
previous-state checkpoint option. At 16k context the earlier kernels reached a mean
11.93 s to first token, 691 prompt tokens/s and 21.5 generation tokens/s.
Both 8k answers were correct. The second request shared 30 template
tokens in llama.cpp, while the reference service reported zero cached
tokens for both requests. Peak total GPU memory in this run was 8887 MiB.
A 4096-token experiment took 12.28 s and used more memory, so the largest
expert batch supported here is 2048. The 512 default leaves more space for
longer contexts. Changing microbatch and checkpoint boundaries can affect
rounding outside the expert kernels.

```sh
CUDA_VISIBLE_DEVICES=0 LLAMA_NEUTRINO_EXPERT_BATCH=2048 \
  build-neutrino/bin/llama-server -m /path/to/data/neutrino-2-server.weights \
  -ngl 99 -c 16384 -b 2048 -ub 2048 -np 1 --checkpoint-recurrent-prev \
  --jinja --fit off --no-warmup --host 127.0.0.1 --port 18490
```

The previous kernel passed 78 full-layer comparisons across three layers and 26 batch
sizes up to 2048 tokens. Compute Sanitizer memcheck reported zero errors
on the selected five-token and 768-token gate/up and down product tests.

A separate CUPTI trace of the 8k request attributed about 59% of GPU
kernel time during prompt processing to the packed expert products and
12% to attention. In a 50-token generation window, expert products took
65% and dense BF16 matrix-vector products took 25%. These are summed
kernel times, excluding host work. The server timing above used no profiler.

### System checkpoint reuse

When a request restores an existing system checkpoint, the server now
keeps that same immutable snapshot if it is still in the slot. The
identity check runs only at the restored token and position boundary,
without draft state or a device snapshot. This avoids saving 163.67 MiB
of sliding-window state again on the measured example. Matching still
depends on the serialized token prefix and the available checkpoints.
A repeated string later in a prompt is insufficient.

On the same RTX 3060, four different questions after an initial request
reused 2,538 tokens each. Mean wall time including short answers was 1.33 s
(previously 1.59 s). The local Fermion API reported zero cached tokens on
those four questions and averaged 2.86 s. It did reuse an exact full
request in a separate test (0.13 s). Changing the system identifier gave
the new answer on both servers. These observations describe the tested
requests and do not establish the other server's internal cache policy.

Before adaptive tiling the two fresh retrieval tests averaged 11.92 s against 8.27 s.
The 128-token generation test reached 21.48 against 53.4 tokens/s.
Of 243 teacher-forced predictions compared directly with saved Fermion
scores, 241 matched its first choice. One further choice tied for first.
The remaining pair differed by 0.044 log-probability units on Fermion.
Native regression checks and cross-runtime comparisons are separate.

### RTX 3060 adaptive tiling and indexed attention

The table uses the 16k launch above. Both retrieval requests gave the
expected identifier. They shared 30 template tokens in llama.cpp. Fermion
reported no cached tokens there. Prompt throughput comes from each
service's timings. Time to first token comes from the streaming client.
The generation request used 128 tokens. Fermion used its draft chain.

| Server | Mean time to first token, two 8k prompts | Prompt tokens/s | Generated tokens/s |
| --- | ---: | ---: | ---: |
| Local Fermion API | 8.27 s | 972 | 53.4 |
| llama.cpp with adaptive expert tiles | 10.30 s | 804 | 22.8 |
| Same with indexed attention mask scan | 10.12 s | 819 | 22.8 |

The scan finds the last visible key tile for each query block. It skips
fully masked suffixes for the SM86 FP16 cache path with 24 query heads,
eight KV heads and 128 values per head. The additive position bias leaves
masked scores at negative infinity. Across four batches with 1,535,
1,536, 1,984 and 2,048 inputs, the 192 attention launches took 671 ms
in total, down from 935 ms. The scan itself took an additional 2.6 ms.
These GPU timings come from separate CUPTI runs.

The same four batches matched the previous native build at 4,035
teacher-forced positions, comparing all top 20 token IDs and their log
probabilities. The native CLI accepts `--teacher-batch --batch 2048`
for this check. Four changed questions reused 2,538 system tokens each
and averaged 1.31 s. Editing the system identifier returned the new value.

The extended expert test matched 92 complete outputs against the
unaligned path, including repeated routes with groups just above and
below tile boundaries. Compute Sanitizer memcheck reported zero errors
on the gate/up and down products at eight and 12,288 routes. On SM86
the single-token kernel compiled to 44 registers per thread. The three
large prefill kernels used 69, 113 and 154 registers per thread in
increasing tile order. None spilled registers to local memory.

### RTX 3060 cache policy for single-token decode

The six-row kernel marks the compressed words as streaming loads and
requests later L1 eviction for the 1 KiB value table. It leaves the
256 KiB code table at its ordinary priority. With real first-layer
weights and three recorded eight-expert routes, every route referenced
all 8,192 sectors of that table. The busiest tenth accounted for only
10.9 to 11.4 percent of lookups. This measures address distribution.
The driver denied access to hardware hit counters.

Against the previous six-row kernel, the median paired speedup for
gate/up and down combined was 1.47 percent with repeated calls and
1.26 percent after sweeping an 8 MiB buffer before each call. L2 on
this card is 2.25 MiB. Both tests used 96 route sets, alternating the
order of the two shared libraries and comparing all outputs byte for
byte. The new kernel compiled to 42 registers per thread with no
spills. Compute Sanitizer found zero errors on the eight-route check.
These are kernel results. The server measurements below precede this
last change. The prefill cache policy is unchanged.

### Slow PCIe links on the RTX 3060

The test machine negotiated PCIe 3.0 x1 under load. For one text slot
with a 16k context on the 12 GiB card, use the following launch. It puts
the input embedding table on CUDA, adds about 879 MiB at load and uses
the existing backend sampler. Peak total GPU memory in the trace was
10,189 MiB. Omit the embedding override for tighter memory budgets.
Backend sampling remains experimental. The comparison used greedy
requests without log probabilities. Other samplers can request raw scores.

```sh
CUDA_VISIBLE_DEVICES=0 LLAMA_NEUTRINO_EXPERT_BATCH=2048 GGML_CUDA_PACK_KQ_MASK=1 \
  build-neutrino/bin/llama-server -m /path/to/data/neutrino-2-server.weights \
  -ngl 99 -c 16384 -b 2048 -ub 2048 -np 1 --checkpoint-recurrent-prev \
  --backend-sampling -ot 'token_embd.weight=CUDA0' \
  --jinja --fit off --no-warmup --host 127.0.0.1 --port 18490
```

CUPTI measured the following CUDA copies on the same inputs. The first
row excludes model loading. The last row counts only the return payload
for sampling, excluding any previous prompt saved before generation.

| Transfer | Before | With the launch above |
| --- | ---: | ---: |
| First 8k prompt, host to GPU | 194.91 MiB | 8.77 MiB |
| First 8k prompt, GPU to host | 333.42 MiB | 96 bytes |
| Four changed questions, both directions per question | about 496 MiB | 0.21 to 0.24 MiB |
| Sampling results, 128 generated tokens | 102,429,696 bytes | 1,536 bytes |

Across the first 8k request the sum of copy durations in both directions
fell from 676 ms to 12 ms. On the four changed questions it fell from a
mean of 642 ms to 0.44 ms. Device-to-device copies stay on the GPU.
These times measure explicit CUDA copies. They exclude CPU serialization
and do not represent total bus utilization.

Without profiling, the two 8k answers arrived at 9.33 and 9.89 s to
first token (9.61 s mean, 886 prompt tokens/s). Generation reached
23.51 tokens/s. Four changed questions averaged 0.62 s with 2,538 tokens
reused each. Changing the system identifier returned the new value.
Returning to the first 8k conversation reused 8,015 of 8,017 tokens
and produced the correct answer at 2.00 s to first token. The matching
local Fermion measurements were 8.27 s for the two fresh prompts,
53.4 tokens/s for generation with its draft chain and 2.86 s for the
four changed questions.

The original-format backend keeps immutable partial checkpoints on CUDA
for a single sliding-window slot without drafting. Full serialized sizes
still count toward the checkpoint cap. The fast path requires a finite
cap of at most 512 MiB and at least 1 GiB free after allocation. It falls
back to host storage for ineligible buffers or insufficient memory.
Set `LLAMA_NEUTRINO_GPU_CHECKPOINTS=full` for independent GPU snapshots,
`0` to disable GPU snapshots, or `check` to
compare each exported snapshot byte for byte with host serialization.

A switch to an unrelated conversation still exports the previous state
to the RAM prompt cache. After the first 8k request this moved about
750 MiB to the host in 0.93 s. This cost can move to the next request.
The slot and RAM cache use the same token matching and eviction policy.

On x86 with SSE2, the optional mask upload packs 16 half-precision
entries into one 16-bit word for large binary masks on SM86. It accepts
only positive zero and negative infinity. All other bit patterns and
unsupported layouts use the ordinary transfer. Check both synchronous
and asynchronous paths with the shared CUDA build.

```sh
python3 tools/neutrino-native/test_mask_upload.py build-neutrino/bin
```

### RTX 3060 at 100k

The test sends one inventory of 3,700 randomized records with a hidden
identifier, extends that user message by 1,048 tokens with a replacement
identifier, then returns to the original. Each answer requests 128 tokens
at temperature zero with thinking disabled. The two servers use their
own chat templates. Fermion counts 99,612 tokens and llama.cpp counts
99,613. The local Fermion server reports a 4-bit GPU cache and chain
drafting. The native server uses FP16 throughout the attention cache
and serial generation. Both read the original model weights.

The SM86 full-tile path starts copying values while computing attention
scores, then stages the next keys during value accumulation. Each warp
checks the smallest query position and largest real key position before
reusing the last distance bin for that query. It still applies every mask
entry. Physical slot order can change during reuse. The check never
assumes sorted positions. Generation assigns adjacent blocks to heads
reading the same K/V stripe. The output indexing and reduction order
are unchanged.

For one dedicated card, `LLAMA_NEUTRINO_GPU_CHECKPOINTS=compact` lowers
the free-space reserve after each snapshot from 1,024 to 512 MiB.
The checkpoint budget and fallback to host memory remain unchanged.
Leave the default reserve when sharing the GPU.

Build the standalone probe with a shared CUDA build and
`GGML_BACKEND_DL=OFF`. Run the same executable with each set of shared
libraries. The test covers monotonic and permuted positions, gaps,
masked keys, partial query tiles, short windows and 100,096 keys.

```sh
cmake --build build-neutrino --target test-neutrino-long-attn
probe=build-neutrino/bin/test-neutrino-long-attn
LD_LIBRARY_PATH=baseline/bin:$LD_LIBRARY_PATH "$probe" baseline.bin
LD_LIBRARY_PATH=build-neutrino/bin:$LD_LIBRARY_PATH "$probe" current.bin
cmp baseline.bin current.bin
```

Measured with CUDA activity tracing, one local HTTP slot, `-c 102400
-b 1024 -ub 1024`, `--checkpoint-recurrent-prev --backend-sampling`,
`LLAMA_NEUTRINO_EXPERT_BATCH=1024` and `GGML_CUDA_PACK_KQ_MASK=1`.
The first experiment used indexed prefetch for at least 8,192 keys,
the interleaved generation grid, and the compact checkpoint reserve.

| 100k trace | Fermion | d6e2a0900 | First experiment |
|---|---:|---:|---:|
| Seconds to first token | 127.06 | 175.03 | 144.02 |
| Prompt tokens/s | 785 | 570 | 692 |
| Prompt attention and KV kernels, s | 38.86 | 66.11 | 34.41 |
| Prompt expert products, s | 53.35 | 63.29 | 64.13 |
| Generation tokens/s | 34.55 | 16.53 | 17.82 |
| Generation attention and KV kernels, s | 1.00 | 2.10 | 1.52 |
| Generation expert products, s | 0.74 | 3.30 | 3.32 |

These groups use kernel names and include different fused operations.
They indicate where time goes. They cannot establish equality of
internal work, weights accessed per step or arithmetic. The independent
Fermion run without tracing took 126.65 seconds to first token and
generated 37.16 tokens/s. Its extension and return took 128.63 and
126.97 seconds with no cached tokens reported. This observation applies
to the tested requests and server configuration.

Both native 1024 runs reused 98,589 tokens for the extension and return.
The extension evaluated 2,072 tokens, 1,024 more than the added text.
The first experiment reduced extension time from 6.32 to 5.23 seconds
and return time from 3.42 to 2.71 seconds. Extension traffic across
PCIe fell from 555 MB to 219 MB. The fresh prompt still uploaded 1.60 GB
in 2.04 seconds. Each of the three 128-token answers matched the same
native baseline response byte for byte. All identifiers matched the
expected values. The continuation text differs between runtimes.

For the faster 100k configuration, use a dedicated RTX 3060 with
12 GiB free of other workloads. The measured peak was about 11.4 GiB
in the device monitor (11,705 MiB sampled every second on the
untraced run). Allow additional space for other server options.
The 512 MiB reserve option is unnecessary here because the remaining
space is already too small for device checkpoints.

```sh
CUDA_VISIBLE_DEVICES=0 LLAMA_NEUTRINO_EXPERT_BATCH=2048 GGML_CUDA_PACK_KQ_MASK=1 \\
  build-neutrino/bin/llama-server -m /path/to/data/neutrino-2-server.weights \\
  -ngl 99 -np 1 -c 101376 -b 2048 -ub 2048 --no-checkpoint-recurrent-prev \\
  --backend-sampling --jinja --fit off --no-warmup --host 127.0.0.1 --port 18490
# In another terminal, with an empty slot
python3 tools/neutrino-native/bench_long.py http://127.0.0.1:18490
```

With the attention threshold lowered to 2,048 keys, the untraced
2048 run reached 790.79 prompt tokens/s and 17.76 generated tokens/s.
First token times were 126.07, 4.02 and 1.03 seconds. Both follow-ups
reused 99,609 tokens. The extension processed 1,052 tokens and the
return processed four. The fresh request including all 128 output
tokens took 133.22 seconds versus 130.09 seconds on Fermion. The small
difference in fresh prefill is within plausible run variation.

With tracing, the 2048 run reached 789.22 prompt tokens/s and 17.67
generated tokens/s. First token time was 126.32 seconds. Prompt
attention took 35.33 seconds and expert products took 44.25 seconds.
Generation attention took 1.60 seconds and expert products took 3.32
seconds. Dense matrix products took 1.45 seconds. Both traces show
under 10 ms of overlapping operations in the first generation, and
essentially none during prompt processing. This measures overlap of
kernel and copy intervals, not overlap inside a kernel. The CUDA
activity trace measures transfer sizes and times, not L2 hit rates.

The standalone probe matched 25,976,832 FP32 outputs bit for bit
against d6e2a0900. On ordered keys, the 100,096-key attention call
took 56.7 ms instead of 137.1 ms for 1,024 queries and 1.32 ms instead
of 1.93 ms for one query. On the separate four-batch test (up to 2,048
tokens), all top-20 IDs and log probabilities matched the reference
native build at 4,035 positions. Changing prompt batch size changes
numerical rounding and can change generated text. No test establishes
score equality with Fermion.

#### Where generation time goes

The table sums kernel durations between the first streamed content and
the end of the first response. Activity tracing adds overhead, especially
to the faster server. Classifications come from kernel names. Each row
includes only the named operations. The two runtimes fuse different
work, and their token sequences and draft decisions differ.

| Traced generation, 128 tokens | Fermion | Native, batch 2048 |
|---|---:|---:|
| Elapsed time, seconds | 3.705 | 7.192 |
| Expert products, seconds | 0.744 | 3.319 |
| Attention and KV, seconds | 0.998 | 1.599 |
| Dense products, seconds | 1.367 | 1.453 |
| PCIe copy time, seconds | 0.0003 | 0.102 |
| Expert kernel launches | 11,904 | 12,192 |

The difference in expert kernel time accounts for 74% of the elapsed
gap in this trace. The common Fermion gate/up and down kernels averaged
76.9 and 40.4 microseconds each (5,712 calls apiece). They launched
72 by 8 blocks of 384 and 192 threads, respectively, and used 40
registers per thread. The other 480 expert calls took 74.7 ms combined.
The native kernel uses 24 by 8 blocks of 512 threads, 42 registers and
272.2 microseconds on average across both products. These measurements
favor testing separate work partitions for the two input widths before
reducing register counts. Launch counts alone cannot explain the gap.
The timing does not establish equivalence of numerical precision.

A native experiment that prefetched the next group of expert codes was
over 5% slower on 96 routing patterns and was dropped. Keep speculative
verification separate until it consistently beats serial decoding.
The native 2048 run still moved 2.12 GB over PCIe during the fresh prompt
(2.67 seconds). Two uploads of 399,360 and 199,680 bytes per generated
step accounted for 76.1 of 79.6 MB during generation.

#### Replay correctness

A single-slot native Neutrino restore places live sliding-window entries
back at their original positions modulo the ring size. After wrap it
keeps the original padded attention extent. Packing the rows at the
start of the cache changed floating-point reduction order. Before the
fix, the first 218 characters matched and then the text diverged.
After the fix the untraced 100k run reproduced all 128 generated tokens
on return, and the fresh text still matched the run before the fix.
It reached 791.98 prompt tokens/s and 17.75 generation tokens/s,
125.89 seconds to first token and 133.04 seconds total. Use
`--check-replay` with the benchmark above on the native server to
require reported cache hits and identical fresh and replayed text.

A single sliding-window slot can also keep the exact saved host snapshot
when the next checkpoint falls on the same restored replay boundary.
The server checks object identity, current slot membership, token count
and position before skipping an export. The change excludes speculative,
draft and device snapshots. This saves one 163.67 MiB GPU-to-host copy
on each of these follow-ups. No new cache format is required.

| Traced native batch 2048 | Fresh | Extension | Return |
|---|---:|---:|---:|
| Input tokens | 99,613 | 100,661 | 99,613 |
| Reused tokens | 0 | 99,609 | 99,609 |
| Earlier time to first token, s | 126.320 | 4.055 | 1.039 |
| Final time to first token, s | 126.307 | 3.820 | 0.781 |
| Earlier PCIe traffic to first token, MB | 2,123 | 712 | 516 |
| Final PCIe traffic to first token, MB | 2,123 | 540 | 345 |

All three final responses matched the corrected row-order run byte for
byte. The final trace measured 44.33 seconds of expert products and
35.30 seconds of attention during prefill. Generation spent 3.318
seconds on expert products and 1.601 seconds on attention. All three
identifiers were correct on both servers.

A separate 16k-context check with the same final batch settings and
GPU embeddings also reproduced the full 128-token answer on return
to an 8,066-token prompt (8,062 reused). A changed question after
a 2,546-token request reused 2,538 tokens. Repeating the question
reused 2,544 tokens. Changing the system identifier reused only 498
tokens and returned the new value. These tests check API behavior.
They do not require a particular checkpoint storage device.

### RTX 3060 single-token expert lookup

For the supported Neutrino 2 weights, the 65,536 four-value rows have
only 1,024 distinct sorted tuples of absolute values. Each group has
64 entries. Four cyclic rotations and 16 sign patterns reproduce all
of them, including the sign of zero. The compact table stores four
rotations to keep the lookup to one word and one sign adjustment.
This reduces the active index table from 256 KiB to 16 KiB, plus a
1 KiB table of exact FP32 values. The previous table remains allocated
for prompt processing. For exact decode and verification, each block
loads one 4 KiB rotation and the 1 KiB scalar table into shared memory.
The kernel rotates words in registers and reuses the coefficients for
up to three routes to the same expert.

The index calculation in `n2-index.cuh` comes from grouping equal
absolute tuples in the numeric model data and looking for an ordering
where the low 10 bits identify the group. The next four bits encode
sign changes and the top two bits select a rotation. At load, compare
every one of the 262,144 reconstructed FP32 coefficients to the model
bit for bit. A mismatch fails initialization for the selected compact mode.

The default SM86 single-token path keeps the original per-element
BF16 rounding, FP32 accumulation order and warp reduction. Set
`LLAMA_NEUTRINO_DECODE=legacy` to repeat the previous measurement.
The optional `LLAMA_NEUTRINO_DECODE=int8` mode uses signed byte
products with separate contributions from the rounded activation
and its residual. It scales the dot product after the integer sums,
so it does change rounding. Draft verification accepts either exact
or integer mode on SM86. The integer path packs one input per token
for the gate and up projections and one input per selected expert
for the down projection. It reserves scratch for up to nine tokens
with eight experts each. The verifier rejects legacy mode.

On the same 243 teacher-forced positions, the exact version retained
all top-20 token IDs and log probabilities from the previous native
build. Both matched 241 of Fermion's first choices. One of the two
differences was a tie. The other differed by 0.044 log-probability
units. The integer experiment matched 239 of Fermion's first choices,
with a maximum difference of 0.280 for the chosen token. These are
small local checks, not a general quality evaluation.

Run the score comparison one token at a time. The `--teacher-batch`
option would measure the prompt kernels instead. Use a case file with
the same keys as the reproducibility test above.

```sh
for mode in legacy exact; do
    LLAMA_NEUTRINO_DECODE="$mode" build-neutrino/bin/llama-neutrino2 \
        --gpu --ctx 1024 --batch 512 --threads 4 --data-dir /path/to/data \
        --cases cases.json --results "$mode.json"
done
python3 tools/neutrino-native/check_parity.py cases.json legacy.json exact.json
```

The 16k-context test with GPU embeddings, 2,048-token batches and
`--checkpoint-recurrent-prev` measured 32.36 generated tokens/s in
the exact version and 37.89 in the integer version after an 8,066-token
prompt. The original, extended and returning requests retrieved the
correct identifiers. Both modes reprocessed 1,000 tokens on return
and the continuation text differed from fresh generation. For exact
replay on the long-context setup use `--no-checkpoint-recurrent-prev`
as in the 100k command above.

The deployed exact server used FP16 KV, one slot, a 4,096 MiB host
prompt cache and the 101,376-token launch above. The first request
used the same inventory and 128-token completion as the 100k trial.

| Untraced 100k | Fermion | Previous native | Compact exact |
|---|---:|---:|---:|
| Prompt tokens/s | 787.60 | 791.98 | 792.53 |
| Seconds to first token | 126.645 | 125.885 | 125.787 |
| Generated tokens/s | 37.16 | 17.75 | 24.05 |
| Elapsed seconds | 130.090 | 133.042 | 131.071 |

The final release matched 92 complete expert-layer outputs, including
batch and route boundaries. The live extension reused 99,609 tokens,
processed 1,052 and generated at 24.10 tokens/s. Another client used
the slot between requests, so the extension took 30.25 seconds to
first token including queueing and prompt state transfers. The server
reported 3.68 seconds of prompt evaluation. Both fresh and extended
answers matched the previous native build byte for byte.
Returning to the first prompt after another slot switch reused 99,609
tokens, processed four and reproduced all 128 generated tokens. Time
to first token was 42.38 seconds including the other request. These
two follow-up latencies measure shared service behavior and cannot
be compared directly with the isolated benchmark.

### Draft verification experiment

The native HTTP server uses ordinary decoding. The separate greedy
verifier requires the installed Fermion draft head, PyTorch, a shared
CUDA build and one SM86 GPU. It aliases the target embedding and
output matrices on the GPU and reads four layers of hidden states.
For each step it checks the last emitted token and one to eight guesses
together. Only the matching prefix enters the draft history. Rejected
target states are rolled back. CUDA selects the lowest ID among ties
and returns one integer per prediction instead of all 200,058 scores.
The diagnostic interface still exposes all scores for tests.

The input JSON contains a list of objects with an `ids` array of prompt
token IDs. For one drafted pass with no benchmark checkpoint or serial
replay, use the following command.

```sh
cmake --build build-neutrino --target neutrino-verify
export LLAMA_NEUTRINO_KV4=1 GGML_CUDA_PACK_KQ_MASK=1
export LLAMA_NEUTRINO_EXPERT_BATCH=1024
CUDA_VISIBLE_DEVICES=0 python3 tools/neutrino-native/draft_verify.py \
  --lib build-neutrino/bin/libneutrino-verify.so \
  --model /path/to/data/neutrino-2-server.weights \
  --draft /path/to/neutrino-2-draft-server.weights \
  --inputs inputs.json --steps 1 --tokens 128 --capacity 101376 \
  --batch-size 1024 --warmup --draft-only
```

For validation, replace `--draft-only` with `--shared-prompt`. This
prefills once, saves a host snapshot, generates with drafting first and
restores the prompt for a serial check. The comparison reports both
outputs and fails on a mismatch. Snapshot and restore time are excluded
from both throughput figures. Use `--fault-test` instead for deliberate
rejection tests with separate prefills. Use `--steps 1 2 3` to compare
widths. The optional `--draft-shortlist` restricts guesses to 16,384
token IDs. The target always considers the full vocabulary.

For a separate check without a draft model, run the target with a
partially rejected batch and compare the raw float scores for all
200,058 tokens against serial results at each accepted position.

```sh
CUDA_VISIBLE_DEVICES=0 python3 tools/neutrino-native/test_verify.py \
  --lib build-neutrino/bin/libneutrino-verify.so \
  --model /path/to/data/neutrino-2-server.weights --inputs inputs.json
```

Three prompts, 16 positions each and verification widths 2 through 9
gave 384 bit-identical score vectors on the RTX 3060. The nine-token
case requires the fused loop controller to include the starting token
alongside eight guesses. Separate FP16 and packed KV4 runs passed this check. It does not
imply equality with another runtime or all inputs.

### Experimental 4-bit context cache on CUDA

Set `LLAMA_NEUTRINO_KV4=1` with the native Neutrino-2 weights, one
slot, Flash Attention, GPU offload and the default F16 cache options.
Keep `--no-checkpoint-recurrent-prev` for the replay test. The RTX 3060
test also used `-ot token_embd.weight=CUDA0` so token embeddings remained
on the GPU. This setting changes the context cache only. It leaves the
model weights and the 40 sliding-window attention passes unchanged.
Unset the variable to return to the F16 baseline.

Each of the eight global attention passes packs a 128-component head
into 64 bytes of codes and a two-byte RMS scale. The encoder applies a
signed Walsh-Hadamard transform before assigning nonuniform levels.
We measured the sign patterns with unit impulses and estimated the
levels and thresholds from synthetic BF16 vectors passed through the
installed Fermion 0.3.29 GPU runtime. This is an independent numerical
implementation. Our cache groups all eight heads into a 528-byte row
with the scales at the end. The storage layout is local to llama.cpp.
Do not exchange serialized caches between runtimes.

The full-context K and V allocation is 8.25 MiB per 1,024 tokens,
down from 32 MiB. At 101,376 cells and a batch of 2,048, the global
allocation is 816.75 MiB and the local window uses another 480 MiB.
The packed rows use opaque I8 tensors for state I/O. Context shifting
is disabled. Multi-stream, CPU and file-backed caches are unsupported.

Prefill expands the packed history on the GPU for the existing matrix
attention kernel. Decode and verification transform three query heads
together, read each shared key and value once per query token and apply the inverse
transform to the accumulated result. This avoids intermediate BF16
rounding, so the two paths can differ. Verification uses the same
reduction order as single-token decoding. Unsupported packed decode
graphs raise an error. Historical expanded-path results below predate
the removal of the expansion switch.

```sh
cmake --build build-neutrino --target test-neutrino-kv4
CUDA_VISIBLE_DEVICES=0 build-neutrino/bin/test-neutrino-kv4
```

The test exercises shuffled row writes, zero rows, all eight transforms,
both position layouts, masked keys, sinks and CPU reference attention
through 100,000 keys. On the RTX 3060, relative attention error was
0.19% at 100,000 keys. A separate set of 512 synthetic heads matched
32,768 of 32,768 packed bytes and 512 of 512 scales from Fermion.
Reconstruction differed by 0.013% in relative L2 norm. An earlier
larger Python comparison had 16 differing bytes in 4,194,304. Neither
check establishes bit parity. On 15 prompts with fixed continuation
tokens, top-choice agreement with the live compact reference was
238/243 for direct KV4, 237/243 for expanded KV4, 236/243 for stock
Q4_0 and 239/243 for F16. All five direct KV4 differences picked the second
choice of the reference. Four of those also differed with F16.

The 100k trial used the same inventory and 128 generated tokens as
the FP16 test above. These three runs had GPU activity tracing enabled.
The direct run also kept embeddings on the GPU. Use the untraced
Fermion / FP16 table above as context for these single runs.

| RTX 3060, 99,613 fresh tokens | Prompt tokens/s | Generated tokens/s | First token (s) |
|---|---:|---:|---:|
| Stock Q4_0 on all passes | 604.32 | 23.03 | 164.927 |
| KV4 expanded for every call | 790.75 | 15.73 | 126.066 |
| KV4 direct decode and GPU embeddings | 790.74 | 23.93 | 126.071 |

The expanded path spent 20.72 ms per generated token on unpacking
alone. The direct global attention kernels took 9.75 ms combined.
The direct configuration moved 1,034 MB over PCIe through the first
token and 78.4 MB during the remaining 127 tokens. These totals
include prompt state traffic. Peak usage was 10,889 MiB over the
combined 100k, 8k and system-prompt tests.

All six inventory requests returned the right identifier. After a
1,052-token extension, returning to the 100k prompt reused 99,609
tokens and reproduced the full answer with 0.79 s to first token.
The shorter run processed 8,036 tokens with 30 cached at 860.45
tokens/s, generated at 31.51 tokens/s and also replayed exactly.
Changing the question below a shared system prompt reused 2,538 of
2,546 tokens. Changing the system value itself returned the new value.

The packed CUDA backend requires compute capability 8.0 or later at runtime.
Building the branch for SM70 does not enable these kernels on a V100.
Rebuild clients against the updated `llama_model_params` header.

Powered by Neutrino, Fermion Research; derived from Inkling-2-Mini by Thinking
Machines Lab. Original model and derivative model data: Fermion Community
License 1.1. See https://huggingface.co/FermionResearch/Neutrino-2.
No proprietary runtime source or binaries are included.


### RTX 3060 verification and memory measurements

The native expert kernels combine activation and rotation, preserving
both BF16 rounding points. The rounded input, gate/up results and down
results reuse one buffer. The two rotated inputs reuse another. All
consumers finish on the same stream before the next write. At 1,024
tokens this saves 90 MiB of temporary space per workspace. The test
suite compared 109 expert outputs, including repeated expert routes.

With `GGML_CUDA_PACK_KQ_MASK=1`, decode sends the literal tail after
the first irregular position or mask value. The GPU reconstructs the
leading repeated mask words, clipped bins or consecutive positions.
The row tests included 18 large matrices, 24 individual rows and 16
multi-row cases, using both synchronous and asynchronous uploads.

In two traced server runs at 99,613 tokens, the original direct KV4
server and the optimized version both used GPU embeddings, batch 2,048
and no draft model. The first 128 generated tokens were identical.
The optimized run predates the final multi-row and attention changes.

| Traced native HTTP run | Before | After |
|---|---:|---:|
| Prompt tokens/s | 790.74 | 800.32 |
| Generated tokens/s | 23.93 | 25.54 |
| CPU to GPU during 127 decode intervals, MB | 78.425 | 2.993 |
| Expert projections, ms per generated token | 12.07 | 10.24 |
| First token after returning to the earlier 100k prompt, s | 0.790 | 0.502 |

The server reused 99,609 tokens on return and reproduced the response.
The system prompt test reused 2,538 of 2,546 tokens after a question
change and returned the updated value after the system text changed.

The separate verifier reserves at most nine output rows, even during
prefill. This reduced the 1,024-token compute reservation from 2,354
to 914 MiB and allowed the draft weights to fit. Prompt throughput
includes updating the draft history. Decode throughput counts tokens
after the first, including draft generation, checks and rejections.

| Single request, greedy, 128 tokens | Prompt tokens/s | Generated tokens/s | Accepted / proposed |
|---|---:|---:|---:|
| 99,613 tokens, draft only, one guess, batch 1,024 | 707.01 | 24.17 | 47 / 79 |
| 8,066 tokens, draft only, one guess, batch 1,024 | 812.74 | 33.74 | 49 / 78 |
| 99,613 tokens, validation run, one guess, batch 1,024 | 705.48 | 24.21 | 47 / 79 |
| Same validation prompt restored for serial | shared | 26.87 | none |
| 99,613 tokens, earlier 16k draft shortlist, batch 512 | 519.76 | 24.73 | 46 / 80 |
| Same earlier prompt restored for serial | shared | 26.78 | none |

Both validation runs matched all 128 serial token IDs. The final
100k draft-only run also matched the independent batch 1,024 serial
output. Different prefill batches produced different continuations
starting at token 16. All extracted the correct identifier. The
shortlist and full-vocabulary rows also differ in kernel revision and
batch size, so they cannot isolate a vocabulary effect.

The draft-only process used 10,711 MiB during 100k prefill and 10,729
MiB during generation. The observed startup peak was 11,277 MiB.
These are whole-device samples every 200 ms at 101,376 context
capacity, including PyTorch and CUDA overhead. The verifier exits
after the last request, so there is no idle server measurement for it.

### RTX 3060 base generation profile at 100k

Both servers ran with GPU activity tracing, one slot, greedy sampling,
128 output tokens and drafting off. The same fresh inventory text gave
99,612 tokens in Fermion compact mode and 99,613 in llama.cpp. Fermion
used a 327,680-token capacity. The native server used 101,376, GPU
embeddings, batch and microbatch 2,048, `LLAMA_NEUTRINO_KV4=1`,
`LLAMA_NEUTRINO_EXPERT_BATCH=2048` and `GGML_CUDA_PACK_KQ_MASK=1`.
These are individual measurements on the same card.

| Traced HTTP run | 100k prompt tokens/s | 100k generated tokens/s | 8k generated tokens/s |
|---|---:|---:|---:|
| Fermion compact, `--no-spec` | 925.69 | 35.82 | 44.93 |
| Native exact before | 798.15 | 25.65 | 33.35 |
| Native exact with attention changes | 799.04 | 27.27 | 34.72 |
| Native integer with attention changes | 798.54 | 29.50 | 38.29 |

These runs preceded the separate two-token cache read experiment.
The native 8k requests reused 30 template tokens. The exact build
reproduced the six previous inventory responses byte for byte,
including corrections and replays at both lengths. The optional
`LLAMA_NEUTRINO_DECODE=int8` mode changed continuations. Comparing
first choices against Fermion compact at 243 fixed input positions
gave 238 matches with exact experts and 239 with integer experts.
This small test does not establish equivalent model quality.

| GPU time per generated token at 100k, ms | Fermion | Native before | Native exact | Native integer |
|---|---:|---:|---:|---:|
| Expert products including input packing | 5.65 | 10.27 | 10.28 | 7.53 |
| Global attention and packed cache | 6.76 | 9.23 | 8.21 | 8.20 |
| Local attention | 0.77 | 2.16 | 1.01 | 1.01 |
| Other matrix products including output | 10.74 | 11.44 | 11.44 | 11.43 |

These groups use kernel names. Fused operations can include different
work in each runtime. The 100k native prompt took about 44 s in expert
products and 36 s in attention kernels. Changes to single-token
generation had little effect on that work.

The packed cache decodes two coefficients per lookup. A group of 32
visible keys in the last distance bin shares its bias. Local attention
skips groups whose entire mask is negative infinity. For even query
counts, each group of GPU threads reads packed keys and values once
for two tokens. Each token keeps a separate mask, bias and softmax
state. Odd counts use one token per group. These choices do not
change the number of bits in the cache.

With the RAM prompt cache enabled, going from 100k to an unrelated
8k request copied 1,538 MB from the GPU to the host in 1.87 seconds
to retain the old prompt. This is separate from the roughly 0.045 ms
per token spent on transfers during 100k generation. Returning to the
100k prompt immediately after an extension reused 99,609 tokens.
The changed question test reused 2,538 of 2,546 prompt tokens. Editing
the system value returned the new identifier.

### Fresh prompts and small expert batches

With the integer mode above, `--cache-ram 0` and `cache_prompt=false`,
each length started with zero cached tokens. The short-prompt change
stages compressed expert rows in shared memory and overlaps fetching
the next input with multiplication. It uses 16-input tiles below 128
tokens and 64-input tiles from 128 to 767 tokens.

| Prompt tokens | Prompt tokens/s before | Prompt tokens/s after | Generated tokens/s after | Attention ms/token | Expert products ms/token | Other matrix products ms/token |
|---:|---:|---:|---:|---:|---:|---:|
| 257 | 182.43 | 230.85 | 40.52 | 0.66 | 7.43 | 11.42 |
| 2,059 | 672.46 | 684.82 | 39.19 | 1.38 | 7.48 | 11.47 |
| 8,066 | 884.55 | 891.69 | 38.22 | 1.86 | 7.48 | 11.47 |
| 99,613 | 798.71 | 798.64 | 29.59 | 9.18 | 7.53 | 11.43 |

At 257 tokens the expert products took 0.692 s, down from 0.996 s.
Time to first token fell from 1.411 to 1.115 s. Repeating the same
uncached request took 1.026 s. The longer runs show that increasing
the prompt length mostly increased attention time during generation.
At 100k the wall time per token grew by 9.14 ms compared with the
257-token run. Attention and cache operations accounted for 8.52 ms
of that increase. Output projection alone took 2.71 ms at every length.

All five responses matched the preceding integer build byte for byte.
The expert test matched 127 full outputs, including both sides of
the 128-token boundary. Peak sampled GPU usage for the HTTP sweep
was 10,893 MiB.

### Draft verification by prompt length

The separate verifier used `LLAMA_NEUTRINO_DECODE=int8`, batch 1,024,
`--draft-shortlist --warmup --shared-prompt --steps 1 2` and 128
output tokens. The serial replay is the verifier's own control. This
run used paired cache reads and preceded the small-batch prefill change.

| Prompt tokens | Serial tokens/s | One guess tokens/s | Accepted / proposed | Two guesses tokens/s |
|---:|---:|---:|---:|---:|
| 257 | 42.06 | 38.81 | 44 / 82 | 31.87 |
| 2,059 | 40.69 | 36.31 | 43 / 83 | 31.41 |
| 8,066 | 39.66 | 36.30 | 44 / 82 | 31.87 |
| 99,613 | 30.57 | 27.89 | 45 / 81 | 21.56 |

All eight drafted responses matched all 128 serial token IDs. At 100k,
paired reads reduced target time per one-guess check from 51.24 to
48.81 ms. The acceptance count stayed the same. Drafting and managing
the results still cost more than the time saved. The separate score
test matched all 384 serial vectors across verification widths 2 to 9.

### RTX 3060 single-token generation with the packed cache

The integer expert kernel now reads three overlapping states from one
32-bit window. Each state spans 16 bits and the start advances by at
most eight bits. Grouping by three preserves the integer dot products.
The default expert kernel still rounds each coefficient to BF16.

Global attention reduces the three query heads that share a key in
one warp. It keeps the original addition order and uses nine warp
exchanges in place of fifteen. The SM86 controller also loads its
fixed-width rows directly during single-token generation.

The following CUDA traces isolate the first two changes, before the
controller change. The same RTX 3060 generated 128 tokens greedily
with drafting off. Each native run started with an empty prompt cache.

| 100k generation | Native integer before | Native integer after | Fermion compact |
|---|---:|---:|---:|
| Global attention, ms/token | 8.16 | 6.96 | 6.76 |
| Expert products, ms/token | 7.53 | 6.49 | 5.65 |
| Generated tokens/s | 29.59 | 31.76 | 35.82 |

The vendor trace groups projections and combines several operations
after them. Kernel timings include all work in each fused operation.
Host transfers took about 0.045 ms per token in the initial native run.
The separate 8k trace measured 1.16 to 1.08 ms per token for the
controller kernels.

To compare attention arithmetic across builds, run the same probe
with each build's shared libraries. Run the normal reference test too.
The dump covers 56 cases with one to nine queries, both position
layouts and up to 100,063 keys. All 835,584 floats matched bit for bit.

```sh
probe=build-neutrino/bin/test-neutrino-kv4
"$probe"
LD_LIBRARY_PATH="$old_bin:${LD_LIBRARY_PATH:-}" "$probe" --dump-attention > old.bin
LD_LIBRARY_PATH="$new_bin:${LD_LIBRARY_PATH:-}" "$probe" --dump-attention > new.bin
cmp old.bin new.bin
```

The SM86 version schedules six independent BF16 projections together
for a single token. The kernel assigns a block to each of 8,600 rows
and keeps the original 256-thread reduction order. It requires separate
input and output storage. The 8k trace grouped 29 of 48 sets. Other
sets kept their individual GPU launches. Projection time fell from
6.33 to 5.91 ms per token and launches fell from 2,037 to 1,892.
The trace of Fermion showed 48 grouped launches, including eight with
extra rows, and a separate kernel for several post-projection operations.

With tracing enabled, native integer generation changed from 40.52 to
43.02 tokens/s at 257 tokens, 39.19 to 41.76 at 2,059 and 38.22 to
40.65 at 8,066. Before grouping projections, the default exact mode
improved from 27.27 to 28.26 tokens/s at 99,613. All six exact answers
matched the previous build across fresh requests, edits and replays.
Changing the question reused 2,538 of 2,546 prompt tokens. Editing the
system identifier produced the new answer.

### Fresh API requests without profiling or drafting

Single runs with zero prefix hits, the same inventory text, greedy
sampling and 128 generated tokens. Native uses the optional integer
experts, the packed cache and grouped projections. Fermion uses compact
cache and `--no-spec`. Prompt rates use server timings. For generation,
divide 127 by the elapsed seconds from the first streamed content to
the last streamed content in both clients. This avoids differences in how
the servers count the first token.

| Prompt tokens, native / Fermion | Native prompt tokens/s | Fermion prompt tokens/s | Native generation tokens/s | Fermion generation tokens/s |
|---|---:|---:|---:|---:|
| 257 / 256 | 235.37 | 268.63 | 44.58 | 51.64 |
| 2,059 / 2,058 | 690.15 | 1,039.92 | 43.35 | 50.27 |
| 8,066 / 8,065 | 893.83 | 1,161.60 | 42.16 | 49.14 |
| 99,613 / 99,612 | 801.50 | 931.67 | 32.97 | 37.78 |

Peak sampled native GPU usage was 10,881 MiB. All five responses,
including a repeat at 257 tokens, matched the earlier native integer
build. At 243 fixed input positions, both modes preserved their own
earlier top-20 token IDs and log probabilities. Exact matched 238 of
Fermion compact's first choices and integer matched 239. Both reported
2,160 GPU expert calls and zero CPU expert calls. The integer verifier
matched all 384 serial score vectors across widths 2 to 9 and partial
rejection.

### Time outside evaluation

Subtracting both server timers from the untraced native client duration
left 2.1, 3.8, 9.7 and 144.1 ms respectively. At 100k the client waited
141.5 ms beyond prompt evaluation for the first token. The stream closed
2.6 ms after the last token. The whole request took 128.28 s. These
single-request measurements exclude loading the model.

A separate traced exact run with the RAM cache enabled showed a larger
delay when switching from 100k to an unrelated 8k prompt. The server
spent 2.377 s between slot selection and launch. The GPU trace showed
848 device-to-host copies larger than 100 bytes during this interval.
They took 1.879 s in total on this host's PCIe link.

| State saved | MB transferred | Copy time, ms |
|---|---:|---:|
| Four earlier checkpoints | 523.57 | 634 |
| Current global keys and values | 842.60 | 1,037 |
| Current sliding window and recurrent state | 171.61 | 208 |

The earlier checkpoints support rewinding after edits. They store
local state only. The global cache moves once. Two checkpoints near
the end of the prompt are only two tokens apart, so their local windows
cover many of the same positions. They still have different recurrent
states. The host block pool processes the current state after transfer.
Earlier checkpoints are exported separately. No checkpoints were
discarded by this optimization. The 100k extension and replay had
about 110 ms outside evaluation and no comparable GPU download.

### Fused attention preparation and expert packing on SM86

With a single query, the local attention kernel clips each query and
key, normalizes each value and stores the keys and values directly in
the selected cache rows. The relative bias kernel forms the 16 features
and projects them into the distance bins. Both require the original
Neutrino layouts. A value that depends on a computed key must wait
for that key. The integer expert path now packs each rotated vector
and its rounding residual while the vector is still in registers.
It keeps the BF16 rounding step and reuses the rotation buffer.

During prompt evaluation, each controller matrix product keeps its
original position in the graph. The subsequent kernel applies the gate
and updates the state. Scheduling both products first increased the
lifetime of a temporary buffer and triggered an extra 172 MB download
on this machine. The final implementation avoids that transfer.

The indexed attention kernel now prefetches complete key and value
blocks even if the last query block has fewer than 64 rows. With
16,384 keys and 2,044 queries, the GPU probe took 19.92 ms instead of
46.39 ms in position order and 29.29 ms instead of 50.68 ms with
shuffled slots. All 59,215,872 attention outputs matched bit for bit.

Build the probes once. Run the same executables with the old and new
CUDA libraries. The fusion probe covers separate key and value row
indices, a value that depends on the key, and strided controller inputs.

```sh
cmake --build build-neutrino --target test-neutrino-fusions test-neutrino-long-attn
for name in fusions long-attn; do
    probe="build-neutrino/bin/test-neutrino-$name"
    LD_LIBRARY_PATH="$old_bin:${LD_LIBRARY_PATH:-}" "$probe" "$name.old.bin"
    LD_LIBRARY_PATH="$new_bin:${LD_LIBRARY_PATH:-}" "$probe" "$name.new.bin"
    cmp "$name.old.bin" "$name.new.bin"
done
```

### Fresh requests after fusion

The same RTX 3060 served one request at a time with the packed 4-bit
global cache, a 101,376-token native context and 2,048-token native
batches. Both servers generated 128 greedy tokens without drafting or
profiling. Native used `LLAMA_NEUTRINO_DECODE=int8`. The table reuses
the Fermion compact runs above. Prompt speed uses each server's
evaluation time. Generation uses the client's 127 intervals after
the first token. Each cell reports tokens per second for one request.

| Native / Fermion prompt tokens | Native prompt | Fermion prompt | Native generation | Fermion generation |
|---|---:|---:|---:|---:|
| 257 / 256 | 234.14 | 268.63 | 45.40 | 51.64 |
| 2,059 / 2,058 | 730.88 | 1,039.92 | 44.05 | 50.27 |
| 8,066 / 8,065 | 960.44 | 1,161.60 | 43.06 | 49.14 |
| 99,613 / 99,612 | 831.74 | 931.67 | 33.40 | 37.78 |

All five answers, including a second uncached 257-token request,
matched the previous integer build. Native peak GPU usage stayed at
10,881 MiB. At 100k the first token arrived at 119.86 s, down from
124.43 s. The full request took 123.67 s, including 99 ms outside
the server's prompt and generation timers.

At 8k a separate trace recorded 1,596 CUDA kernels per generated
token, down from 1,892. Direct key and value writes and the relative
bias fusion saved 200 launches, and integer packing saved another 96.
During prompt processing, attention time fell from 1.384 s to 0.923 s.
The controller replaced 2,880 elementwise launches with 960.

In the separate default arithmetic trace, the 100k request reached
830.09 prompt and 28.73 generated tokens/s. The attention kernel
saved 2.04 s and the controller operations saved about 2.44 s.
The expert matrix products still cost 44.29 s during prompt evaluation
versus 41.75 s in the earlier Fermion compact trace. Attention and
cache kernels took 34.11 s versus 32.61 s. The two programs group
operations differently, so these sums only locate likely bottlenecks.

Adding 1,052 tokens to a cached 99,609-token prefix took 2.31 s to
first token. Replaying the original prompt took 0.31 s and evaluated
four tokens. Neither request moved a full checkpoint back to the CPU.
PCIe copies took about 0.044 ms per generated token at 100k.
Switching from the 100k conversation to an unrelated 8k prompt still
downloaded 1,538 MB to preserve the old conversation in RAM. The system
prompt test reused 2,538 of 2,546 tokens for a different question and
2,544 on replay. Editing the identifier returned the new value.

The fusion probe matched all 2,779,328 output bytes. The trace confirmed
that both controller branches and the relative bias kernel ran in both
cases. The combined query, key and value kernel ran only for independent
inputs. The verifier matched all 384 serial score vectors for widths
2 through 9, including partial rejection.

Each arithmetic mode preserved its previous top 20 token IDs and
scores at all 243 test positions. The integer mode matched Fermion
compact's first choice at 239 positions and the default mode at 238.
Each mode used 2,160 GPU expert calls and zero CPU expert calls.

The separate draft benchmark used the 8,066-token prompt, 1,024-token
batches, integer arithmetic, a 16,384-token draft shortlist and full
target verification. Serial generation reached 43.17 tokens/s. One
guess reached 39.27 tokens/s with 44 of 82 guesses accepted. Two
guesses reached 34.46 with 60 of 133 accepted. Both produced all
128 serial token IDs. At this acceptance rate a one-guess cycle must
take less than 35.44 ms to beat serial generation. It took 38.96 ms,
including 33.07 ms for target evaluation, 3.10 ms for drafting and
2.79 ms for other work. Removing the last 2.79 ms alone would still
leave the draft path slower.

### Short prompt batches on the RTX 3060

A checkpoint can split a large prompt into short batches. For example,
the 2,059-token test ran as 11, 19, 2,025, 2 and 2 tokens. Each token
selects eight experts. At two to five tokens, the existing kernel
shares weights across tokens that selected the same expert. At six
to fifteen tokens, it used one warp per row without sharing. Reuse
the single-token kernel there to evaluate six rows per warp. Keep
both the sequence of multiply-adds and the reduction order. The
tensor-core path still starts at sixteen tokens.

The 3060 ran with the 4-bit cache, integer single-token experts,
2,048-token batches, one slot and no drafting. A separate CUDA
module selected the test kernels in the running server. Checkpoint
boundaries stayed fixed. The following times cover only the two
expert products summed across the model for the 11-token batch.

| Batch | Original | Six rows per warp |
|---|---:|---:|
| 11 tokens in a 2,059-token request, traced | about 315 ms | about 282 ms |

A two-token batch loses weight sharing if forced through the six-row
kernel. The two final batches together then took about 103 ms instead
of 91 ms. This is why the selection uses both a lower and upper bound.
Other prompt lengths may have no eligible batch. Single-token
generation is unchanged.

For kernel comparisons, rotate through real layers and both distinct
and repeated routes. Check each timed interval in the CUDA trace.
Changing a dispatcher setting between HTTP requests can leave a
previously captured CUDA graph in use. Alternate prompt lengths on
opposite sides of a cache size boundary, then verify the actual kernel
names and launch counts. Use an untraced run for user-visible timing.
Compare replay with identical request histories and cached token counts.

In a matched traced sequence, the first token arrived in 2,779.0 ms
before the change and 2,746.5 ms afterward. The next four requests
reused 2,057, 30, 199 and 2,057 tokens respectively in both runs.
The five pairs of 32-token responses matched. The expanded
test-neutrino-experts check matched all 148 complete outputs.

A separate experiment used six rows and sixteen warps for the
1,152-column integer product. It saved about 0.05 ms of GPU work per
token but the median traced client rate was 42.624 versus 42.626
tokens/s across four runs per configuration. Fetching the next group
of coefficients ahead of time measured 42.195 tokens/s. Neither
change is enabled. Reusing the GPU buffers for checkpoint snapshots
reduced the median large allocation from 0.164 to 0.005 ms while
retaining GPU memory. The normal allocation and release policy stays
in place.

### Single-token CUDA changes on the RTX 3060

For a single token, the four-tap convolution reads three stored values
and the current value. It writes the last three back to the same state
layout. Independent key and value convolutions share a launch after
checking both sets of memory ranges. When V reuses K input storage,
the first three projections finish on the same stream before the last
three start. The extended fusion probe exercises that reuse and a
weighted normalization of 2,304 values.

On SM86 the four-tap kernels used 24 to 28 registers per thread, down
from 50 to 54. Mixing up to four stored rows used 56 instead of 72.
The projections used 26. The integer expert kernel still used 40.
It now copies 4 KiB of coefficients into shared memory per block and
rotates each tuple in registers. Larger batches keep the previous
lookup. The compiler reported zero spill loads and stores for the
new specializations. The weighted normalization uses 576 threads on
CUDA for one aligned F32 row of width 2,304 with no add or conversion.
Only the RTX 3060 was measured.

In matched traces at 8,066 tokens, generation used 1,480 CUDA launches
per token, down from 1,596. During the 127 generation intervals both
runs copied 2,917,076 bytes to the GPU and 1,524 bytes back. The
original prompt through first token moved 8,625,880 bytes to the GPU
and 12 back in both runs. These are CUDA copy counts. They exclude
unrelated traffic on the bus.

The expert change reduced GPU time from 6.31 to 6.20 ms per token
in the integrated trace. Earlier tests of a different block shape
alone did not improve client throughput. A separate attention test
reduced registers from 151 to 116 but changed the 8k completion in
the combined run. The attention change is excluded.

Using the same 101,376-token server configuration as the fresh request
table, the tests loaded the rebuilt CUDA translation units over the
existing server libraries. The test disabled programmatic dependent
launches for compatibility with the mixed CUDA runtime versions.
Drafting, profiling and the host prompt store were off. The server
kept its in-slot checkpoints. Rates below are tokens per second for
one request per size. The short baselines were rerun. The 100k baseline
and Fermion compact figures come from the earlier untraced runs.

| Native prompt length | Previous generation | New generation | Fermion generation | New prompt |
|---:|---:|---:|---:|---:|
| 257 | 45.37 | 47.00 | 51.64 | 236.83 |
| 2,059 | 44.17 | 45.65 | 50.27 | 742.71 |
| 8,066 | 43.07 | 44.36 | 49.14 | 966.05 |
| 99,613 | 33.40 | 34.28 | 37.78 | 834.18 |

All four 128-token responses matched the earlier native responses.
The 100k request reached first token in 119.51 s. An edit reused
99,609 tokens and processed 1,052 in 2.33 s to first token. Returning
to the original reused 99,609 and processed four in 0.34 s. The
original response matched byte for byte. The extended CUDA probe
matched all 2,866,560 bytes against the previous library. Serial
and batched evaluation agreed for 384 complete score vectors after
partial rollback at widths two through nine.

With profiling and a 2,048 MiB host prompt cache enabled, going from
8k to a different 257-token request downloaded 592.78 MB. The 544
downloads over 100 bytes used 718 ms of the 1.608 s to first token.
Returning to 8k downloaded 160.89 MB and uploaded 412.45 MB, reused
8,064 tokens and evaluated two. The response again matched the fresh
one. Time to first token was 0.925 s. A same-slot replay after an
extension took 0.198 s and downloaded only 12 bytes before first token.

The upstream port at 00:1c.6 advertised 8 GT/s x1 as its maximum
and negotiated that rate under load. The GPU advertised x16. The
trace shows the save and restore phases running in sequence. A future
overlap test must protect the old GPU state until its copy completes
and count any extra buffers in peak memory. This change keeps the
existing checkpoint policy and transfer order.

### Reusing expert sign masks on SM86

Each coefficient tuple has four independent signs. The single-token
integer kernel expands all 16 combinations into byte masks once per
block. The existing barrier for staging the coefficient table also
protects these masks. The table grows by 64 bytes to 4,160 bytes per
block. Register use went from 40 to 39 for gate/up and stayed at 40 for
down. No new GPU allocations or host transfers are needed.

Across 24 real layers all nine experimental variants matched the
previous single-token outputs. Over eight alternating passes of 96
expert calls, median elapsed time fell from 15.869 to 15.138 ms.
Also staging the inputs took 15.126 ms and required another 2,304 or
4,608 bytes per block. The server uses only the sign masks.

The weighted 2,304-element normalization now loads the weights with
the input before the reduction. It uses 20 registers instead of 26
and matched all 512 test vectors byte for byte. The controller uses
constant strides for contiguous single-token inputs and four warps
per block for its output. Its output kernel uses 27 registers instead
of 34. These kernels and the expert kernels had no compiler spills.

| GPU time per generated token at 8k, ms | Previous | Updated | Earlier Fermion compact trace |
|---|---:|---:|---:|
| Integer expert products | 6.202 | 5.845 | 5.653 |
| Controller | 1.086 | 1.059 | 0.861 |
| Preparation, normalization and convolution | 0.923 | 0.824 | 0.512 |
| Local attention | 1.041 | 1.040 | 0.767 |
| PCIe copies | 0.045 | 0.044 | 0.002 |

The groupings are approximate because the kernels combine different
operations. The native runs moved identical numbers of bytes in both
directions for all three traced lengths (257, 2,059 and 8,066).

An attention experiment reduced registers from 151 to 116. That
changed the automatically selected split count from seven to nine
at 8k. Restoring seven still changed the response. The isolated
attention comparison also differed at 512 keys. The extended
test-neutrino-long-attn probe covers eight single-query window
sizes from 512 to 8,448 in both key orders. The attention kernel
and its split selection remain unchanged.

The untraced sequence used the same server settings and CUDA module
loading method as the previous single-token test. No draft head or
host prompt store was active. Each row is one fresh 128-token request.
Fermion used one fewer prompt token in the earlier compact runs.

| Prompt length | Previous generation | Updated generation | Fermion generation | Updated prompt |
|---:|---:|---:|---:|---:|
| 257 | 47.00 | 48.06 | 51.64 | 235.80 |
| 2,059 | 45.65 | 46.49 | 50.27 | 740.55 |
| 8,066 | 44.36 | 45.45 | 49.14 | 966.82 |
| 99,613 | 34.28 | 34.90 | 37.78 | 834.49 |

The 100k first token arrived at 119.47 s. Editing the end reused
99,609 tokens and evaluated 1,052 in 2.305 s to first token. Returning
to the original reused 99,609 and evaluated four in 0.329 s. Both
builds evicted the checkpoint at 100,657 for the one at 100,659.
Peak sampled GPU use was 10,861 MiB in both runs. All six responses
matched the previous build, and the verification test matched all
384 serial score vectors after partial rollback.

### Prompt expert lookup and relative bias on SM86

Use the verified 1,024 tuples for prompt products too. Each GPU block
loads one 4 KiB copy into shared memory. The original state selects a
tuple, a byte rotation and four sign bits. Keep the signs on zero and
the original BF16 conversion. Integer decode now retains an extra
4 KiB of sign-magnitude data on the GPU, uploaded once at model load.
The default exact path already has this table. The legacy path keeps
the full lookup. Rebuild both native_gpu.cu and packed_dot.cu together
because the internal n2_aligned_dot call now passes the layout flag.

For fewer than 16 prompt tokens, the exact kernel shares coefficients
across up to three routes. The group builder now handles up to 120
routes. This leaves integer single-token decoding and serial verification
dispatch in place. Larger prompts keep the tensor-core accumulation
order. A group of 32 routes or fewer now uses a smaller tile when
the maximum is 64 or more. At 8k this added 384 launches during
prompt evaluation. Generation stayed at 1,480 launches per token.

For 2,048 input tokens the original expert test took 120.5 ms for
six layers. Staging the table took 105.1 ms. Reducing the largest
kernel from 163 registers to 119 or 94 by halving the tile height
took 114.8 and 117.8 ms respectively. The selected kernel uses 163
registers per thread, up from 154, and 23,584 bytes of shared memory
per block. The 128-route kernel dropped from 122 to 116 registers.
The new specializations had zero spill loads and stores.

For the 1,025 relative-position bias rows, 128 threads process 16
columns at a time. The first block writes the padded row. The original
kernel handles incomplete tiles and other shapes. The new path uses
54 registers per thread versus 46. The extended fusion test compared
15,560,160 bytes, including both paths. The expert test matched 151
full outputs including repeated routes around the 32-route boundary.

| Traced prompt work, ms | Previous | Compact lookup | With updated bias |
|---|---:|---:|---:|
| 257 tokens, expert products | 784 | 482 | 481 |
| 2,059 tokens, expert products | 1,512 | 1,000 | 1,002 |
| 8,066 tokens, expert products | 3,990 | 3,194 | 3,193 |
| 8,066 tokens, relative bias | 262 | 259 | 138 |
| 8,066 tokens, client time to first token | 8,372 | 7,546 | 7,426 |

With the new build the 8k trace still spent 327 ms on conversion,
copies and concatenation kernels. FP32 to BF16 casts cost 124 ms and
two noncontiguous concatenation kernels cost 153 ms together. The
trace recorded 167 ms in gaps longer than 1 ms. Gaps near GPU copies
include host scheduling and dependencies. They do not measure the
time that asynchronous checkpointing could save. Request PCIe byte
counts matched the previous traces at all three prompt lengths.

The same RTX 3060 served the untraced sequence with the rebuilt
native GPU, packed product, normalization and Inkling CUDA modules
loaded over the existing server libraries. The 101,376-token context,
2,048-token batches, GPU embeddings, integer decode, 4-bit global cache,
one slot and checkpoint settings were unchanged. Drafting and the RAM
prompt store were off. The table uses tokens per second. Each result
is one fresh request. The earlier Fermion compact run used the same
text and one fewer token. First requests include runtime setup, so the
short result does not establish a steady-state lead.

| Prompt length | Previous prompt | New prompt | Fermion prompt | New generation | Fermion generation |
|---:|---:|---:|---:|---:|---:|
| 257 | 235.80 | 327.58 | 268.63 | 48.12 | 51.64 |
| 2,059 | 740.55 | 914.30 | 1,039.92 | 46.56 | 50.27 |
| 8,066 | 966.82 | 1,091.15 | 1,161.60 | 45.56 | 49.14 |
| 99,613 | 834.49 | 908.48 | 931.67 | 34.94 | 37.78 |

At 100k the first token arrived at 109.745 s, down from 119.474 s.
Fermion took 107.117 s. Editing the end reused 99,609 tokens and
evaluated 1,052 with 2.034 s to first token. Returning to the original
evaluated four with 0.284 s to first token. Both builds replaced the
same checkpoint at 100,657. The six completions matched byte for byte.
All 384 rollback score vectors matched serial execution. Peak sampled
VRAM stayed at 10,861 MiB.

### Avoiding full prompt copies on the RTX 3060

The four-tap convolution can read the original token rows directly.
Before any block overwrites its input or the recurrent state, a separate
launch saves the preceding three inputs per 16-token tile. These use
part of the existing concatenation buffer. Its allocation is unchanged.
The second launch computes the convolution, adds the input, applies the
scale and optionally adds the residual. Only the last tile updates
state. The fast path checks buffer overlap and handles one sequence,
one state slot and 1,024 or 2,304 channels with static weights. Other
cases retain the previous dispatch.

The controller now reads two strided rows and normalizes them directly
into the input to the matrix multiplication. The SM86 test exposed a
rounding difference when the compiler chose the first square to round.
The reference rounds y first and accumulates x, z and w with fused
multiply-adds. The new kernel explicitly uses that order. The extended
fusion probe checks the strided rows, in-place outputs, complete and
partial tiles and saved recurrent state. All 22,050,272 bytes matched.

| 8,066-token prompt, traced | Before | Updated |
|---|---:|---:|
| Client time to first token, seconds | 7.396 | 7.034 |
| GPU busy time, seconds | 7.184 | 6.805 |
| Kernel launches | 25,533 | 22,589 |
| Conversion and concatenation kernels, ms | 327 | 175 |
| GPU gaps, ms | 180 | 196 |

Of 768 long convolutions, 704 took the tiled path. Saving edges used
22 registers per thread and the convolutions used 28 or 32. The
controller normalization used 18 and the four-row depth mix used 56
instead of 72. No compiler spills were reported for these paths.
The 257, 2,059 and 8,066-token traces matched the earlier PCIe byte
counts for both prompt processing and generation. No asynchronous
checkpoint transfer or extra persistent conversion cache was added.

The untraced sequence used the same staged server setup as the previous
prompt experiment, replacing the Inkling CUDA module. Each row is a
single uncached prompt and a 128-token completion. The earlier Fermion
compact measurements used one fewer prompt token. Rates are tokens/s.

| Prompt length | Previous prompt | New prompt | Fermion prompt | New generation | Fermion generation |
|---:|---:|---:|---:|---:|---:|
| 257 | 327.58 | 334.05 | 268.63 | 48.06 | 51.64 |
| 2,059 | 914.30 | 963.22 | 1,039.92 | 46.56 | 50.27 |
| 8,066 | 1,091.15 | 1,152.01 | 1,161.60 | 45.46 | 49.14 |
| 99,613 | 908.48 | 946.52 | 931.67 | 34.90 | 37.78 |

At 100k the first token arrived at 105.340 s versus 109.745 s before
and 107.117 s in the earlier Fermion run. Repeat paired runs before
assuming the small differences at 8k or 100k will persist. The shortest
request includes setup. Generation changed by less than 0.1 token/s
at every size. A prompt edit reused 99,609 tokens and processed 1,052
with 1.957 s to first token. Returning to the original reused 99,609
and processed four in 0.268 s to first token. All six answers matched
the previous build. The rollback test matched 384 full score vectors.
Peak sampled GPU use remained 10,861 MiB.

### Single-token attention and depth mixing on SM86

With a single query, 24 heads of width 128 and either three or seven
splits, each thread reads the partial attention outputs and softmax
statistics directly. This removes a shared memory barrier and retains
the original order of the sums. The two kernels used 21 and 32 registers
per thread versus 65 for the general kernel. The long attention probe
matched all 236,986,368 bytes including shuffled keys.

For a single 2,304-element token, the depth mixing kernel specializes
the number of stored rows from one to three. It uses 48, 56 and 56
registers respectively. Four rows keep the previous 56-register
kernel because specializing that case used 66. The selected kernels
had no compiler spills. The extended fusion probe covered one and
two queries with one through four stored rows and matched all
22,160,864 bytes against f80ba22.

| Traced GPU time per generated token at 8,066 tokens, ms | f80ba22 | Updated |
|---|---:|---:|
| Combine partial attention results | 0.1392 | 0.0870 |
| Mix stored rows with current row | 0.4096 | 0.3462 |
| Main local attention kernel | 0.8990 | 0.9001 |

The server still launched 1,480 kernels per token at 8k. PCIe copy
volumes matched in both directions during prompt processing and
generation at 257, 2,059 and 8,066 tokens. Using 64 threads instead
of 128 for the single-token convolutions did not improve their total
time at 8k (0.2301 vs 0.2300 ms), so their launch sizes are unchanged.

The untraced server comparison used staged CUDA modules, no draft,
no host prompt store, 2,048-token batches, int8 decode and KV4. The
table uses server rates in tokens/s. The 8k row gives medians of
three uncached requests per build. Other rows are single measurements.
The 100k baseline comes from the earlier prompt experiment.

| Tokens | Previous prompt | Updated prompt | Previous generation | Updated generation |
|---:|---:|---:|---:|---:|
| 257 | 332.55 | 331.48 | 48.08 | 48.20 |
| 2,059 | 965.02 | 956.01 | 46.66 | 46.76 |
| 8,066 | 1,153.66 | 1,150.77 | 45.45 | 45.68 |
| 99,613 | 946.52 | 947.02 | 34.90 | 35.06 |

At 8k the median time for the complete 128-token request was 9.795 s
before and 9.799 s after. The small generation saving was offset by
18 ms more time to first token. Both builds peaked at 10,861 MiB
through the first 8k request and 10,877 MiB after repeating it.
At 100k the first token arrived in 105.294 s. The edit and replay
both reused 99,609 tokens and processed 1,052 and four respectively
(1.962 and 0.278 s to first token). All six distinct saved responses
matched the previous build. All 384 rollback comparisons passed.

### Expert inputs and single-token mask preparation on RTX 3060

The compact expert callback needs contiguous F32 input. The original
graph converted F32 to F32 and made the contiguous result contiguous
again. Passing compatible rows directly removed two 9,216-byte GPU
copies per layer. At 8k the trace went from 97 to one device copy per
generated token (0.096 to 0.003 ms). The remaining copy contains the
unpadded vocabulary. The trace with the direct input and position scan
matched the previous PCIe counts for both stages at 257, 2,059 and
8,066 tokens. No rounding boundary was removed.

For a single causal query, the number of cells belonging to the
sequence can prove that all occupied slots belong to it. This lets
the CPU skip each slot's sequence bitset. If a global prefix has no
holes and no future keys, fill the visible prefix and masked suffix
directly. Otherwise compare positions, including empty slots and the
lower bound of a standard sliding window. Indirect rows, mixed cache
ownership, 2D positions and ALiBi retain the previous path. This mask
optimization is in the shared KV cache. Only Neutrino was benchmarked.
The extended test-kv-indexed-remove covers holes, shared cells, wrap,
future positions and fallback. A differential test of 15,360 F16/F32
masks matched the previous implementation.

With the direct input and position scan, setting GGML_CUDA_GRAPH_CHUNK_SIZE
to zero reduced CPU graph launch time at 8k from about 54 to 11 us per
generated token. Server generation medians over three fresh requests
were 46.01 tokens/s at the default and 45.97 for one graph. The default
was retained. CUDA activity profiling increased measured launch time
substantially, so these CPU times use only host timing around calls.

Final staged server test against 36a42e6, integer decode and KV4,
drafting and the host prompt store off, in-slot checkpoints retained.
The table reports server tokens/s for 128-token completions. The 8k
row uses the median of three uncached requests. Others are single runs.

| Tokens | Previous prompt | Updated prompt | Previous generation | Updated generation |
|---:|---:|---:|---:|---:|
| 257 | 331.48 | 333.92 | 48.20 | 48.58 |
| 2,059 | 956.01 | 965.73 | 46.76 | 47.17 |
| 8,066 | 1,150.77 | 1,158.42 | 45.68 | 45.96 |
| 99,613 | 947.02 | 951.49 | 35.06 | 35.62 |

Median complete 8k request time fell from 9.799 to 9.739 s. At 100k
the first token arrived in 104.797 s and the request took 108.365 s.
A separate baseline with the same CPU timers measured 35.06 tokens/s
at 100k. Mask preparation fell from 329 to 15 us per token there.
Peak sampled memory for the repeated sequence was 10,859 MiB versus
10,877 MiB previously. The edit and replay reused 99,609 tokens,
processed 1,052 and four, and took 1.952 and 0.269 s to first token.
All saved responses matched and the rollback verifier passed 384
full score comparisons.

### Local attention scheduling and preparation on SM86

A single-token trace at 8,066 prompt tokens localized two costs. The
main local attention kernel took 0.903 ms per token against 0.654 ms
in the earlier Fermion compact trace. Combining partial results was
already faster here (0.087 versus 0.113 ms). Before attention, short
convolution, relative bias and Q/K/V preparation together took 0.260
ms. Fermion's post-QKV kernel took 0.092 ms. Its operation boundaries
can differ, so the latter comparison is approximate.

The previous short-cache order scheduled all splits of a query head
before the next head. Three query heads read the same keys and values.
Scheduling the same stripe across twelve heads at a time puts these
reads close together. This preserves the split count and the reduction
order. A separate experiment limiting unrolling in the value loop
reduced register use from 151 to 144 but changed 12,352 of 64,512
output values in a window probe even with fixed split counts. It was
discarded. The selected schedule uses 151 registers as before.

Distance bias and Q/K/V preparation can run independently when their
inputs and outputs do not overlap across groups. Ten four-warp blocks
prepare 40 rows and 192 additional blocks compute the bias. The
combined kernel uses 33 registers, matching the larger separate kernel.
Neither changed kernel spilled. The graph took this path for 34 of
40 local layers and retained separate launches for six. Convolutions
still complete before this step.

| GPU ms per generated token at 8k | 92fe33e | Reordered | Reordered and fused |
|---|---:|---:|---:|
| Short K/V convolution | 0.0644 | 0.0644 | 0.0642 |
| Relative bias and Q/K/V preparation | 0.1957 | 0.1970 | 0.1477 |
| Local attention dot products and weighted sums | 0.9026 | 0.8352 | 0.8431 |
| Combine partial results | 0.0869 | 0.0871 | 0.0872 |
| Total for these operations | 1.2496 | 1.1837 | 1.1422 |

The server launched 1,446 kernels per generated token instead of
1,480. PCIe copy volumes matched at 257, 2,059 and 8,066 tokens.
The extended tests matched 237,084,672 attention bytes and 22,160,864
fusion bytes, including precomputed distance indices, attention sinks
and a dependent value row that requires the fallback.

Untraced RTX 3060 server rates in tokens/s, staged CUDA modules, one
slot, 2,048-token batches, KV4 and integer decode. Drafting and the host
prompt store were disabled. In-slot checkpoints stayed enabled.
The 8k results are medians of three fresh requests with 128-token
completions. Other sizes are single runs. The 100k baseline comes
from the preceding experiment.

| Tokens | Previous prompt | Updated prompt | Previous generation | Updated generation |
|---|---:|---:|---:|---:|
| 257 | 334.86 | 334.53 | 48.60 | 48.66 |
| 2,059 | 974.75 | 964.06 | 47.19 | 47.37 |
| 8,066 | 1,163.81 | 1,162.63 | 46.01 | 46.25 |
| 99,613 | 951.49 | 950.84 | 35.62 | 35.65 |

At 8k the median full request fell from 9.708 to 9.693 seconds.
At 2k the request took 4.822 versus 4.807 seconds. At 100k it took
108.454 versus 108.365 seconds, so there is no demonstrated gain
for the complete long request. Peak sampled GPU use remained
10,859 MiB. The edit and replay reused 99,609 tokens, processing
1,052 and four respectively with first-token times of 1.954 and
0.274 seconds. All saved answers matched. The verifier matched all
384 full score vectors including partial rollbacks.

### Fresh request latency against Fermion on the RTX 3060

Use `bench_long.py URL --fresh-only 8000` for one fresh request. Use --help for the other lengths and sampler options. The client asks the server to disable prompt reuse and checks the reported cache count. Two repeated 8k Fermion requests reused all 8,065 input tokens even with `cache_prompt=false`. Both are excluded. The default extension and return sequence still requests normal cache behavior.

The table uses the native modules at 1815cf4, one slot, a 101,376-token capacity in both servers, compact 4-bit global KV and no drafting. Native used integer expert decoding, GPU embeddings, 2,048-token batches, backend sampling, in-slot checkpoints and no separate host prompt store. All fresh requests returned the requested identifier and 128 tokens. Native tokenization counted one extra prompt token. At 8k the native numbers are medians of three fresh requests. The other figures are single measurements. The first short request includes first-use setup.

| Approximate prompt | Native prompt tokens/s | Fermion prompt tokens/s | Native generation tokens/s | Fermion generation tokens/s | Native request s | Fermion request s |
|---|---:|---:|---:|---:|---:|---:|
| 256 | 286 | 272 | 48.70 | 51.54 | 3.506 | 3.405 |
| 2k | 974 | 1020 | 47.40 | 50.11 | 4.793 | 4.551 |
| 8k | 1161 | 1159 | 46.11 | 49.15 | 9.700 | 9.546 |
| 100k | 951 | 931 | 35.62 | 37.81 | 108.314 | 110.323 |

Prompt rate divides the input count by client time to first content. Generation measures 127 intervals from first to last content. Request time also includes closing the stream. At 100k the first token arrived 2.218 s sooner on native. Generation subsequently took 0.206 s longer. This comparison excludes model loading and switching conversations through the host prompt store.

The following differences are native minus Fermion in milliseconds per generated token. Positive values cost time on native. The client rows use unprofiled runs. The kernel estimates compare a separate native trace with earlier no-draft Fermion traces at the same prompt lengths and a 327,680-token capacity. Kernel boundaries differ across implementations. Count simultaneous GPU work once when calculating total active time.

| Component | 8k | 100k |
|---|---:|---:|
| Expert products, rotation, routing and reduction | 0.360 | 0.465 |
| Local attention | 0.132 | 0.157 |
| Global attention and KV store | 0.065 | 0.237 |
| Loop controller | 0.196 | 0.204 |
| Projections and vocabulary | 0.109 | 0.117 |
| Preparation and depth mixing | -0.030 | -0.006 |
| Copies including device copies | 0.036 | 0.037 |
| Other operations and overlap adjustment | 0.087 | 0.089 |
| Total active GPU difference | 0.955 | 1.300 |
| Client difference | 1.341 | 1.622 |
| Difference outside the active GPU estimate | 0.386 | 0.322 |

The residual includes measurement bias. For example, at 8k the traced native and Fermion intervals were 22.454 and 22.070 ms. Without tracing they were 21.687 and 20.346 ms. Even Fermion active GPU time alone measured 0.042 ms above its unprofiled client interval. Adding raw CPU timings or profiler gaps to GPU durations would overstate the actual request time.

A second trace recorded whole CUDA graphs at the matched 101,376-token capacity. At 8k the 16 native graphs took 21.136 ms combined per steady step versus 20.184 ms for one Fermion graph. The 0.952 ms difference agrees with the active GPU estimate. Gaps between native graphs took 0.056 ms. These measurements exclude the first and last native steps, which ran outside the captured graphs. On the untraced native server the first and last intervals together added about 0.14 ms per step averaged over this request. The last interval crossed 8,192 tokens. This overhead depends on request length and position.

The graph-traced client difference was 1.116 ms, including the two unusual steps. It was 0.225 ms smaller than the untraced client difference. The graph trace also changes CPU scheduling costs. Do not assign this entire difference to launch overhead or count graph time on top of individual kernels.

| Live tensor group | Native | Fermion |
|---|---|---|
| Embedding and output | Two BF16 matrices of 200058 by 2304 | Same shape and type |
| 48 controller input matrices | F32, 54 MiB | BF16, 27 MiB |
| 96 controller gain and forget matrices | F32, 54 MiB | Same shape and type |
| Main rolling KV allocation | F16, 3072 positions, 480 MiB | BF16, 1024 positions, 160 MiB |
| Main global KV allocation | 528 bytes per position per K or V layer, 816.75 MiB | Packed bytes 792 MiB plus F16 scales 24.75 MiB |

These figures compare the named allocations only. The Fermion tensor snapshot also contained 256-position local arrays and prompt-sized global arrays. It did not enumerate all allocations owned by compiled code. The native rolling allocation includes a 2,048-token microbatch in addition to the 1,024-token window. The SM86 decode kernel skips groups of 32 masked keys. The reserved size alone cannot predict reads per token.

### Controller storage experiment

The native loader expands 48 tensors of 64 by 4,608 BF16 values to F32. Retaining those original BF16 values saved 27 MiB in the model buffer (3104.16 to 3077.16 MiB). Each matrix participates twice during generation, reducing logical weight reads by 54 MiB per token. This does not measure physical DRAM traffic. Gain and forget weights stayed F32.

The first experimental kernel accepted BF16 input weights and F32 gain and forget weights. The single-token input kernel still used 40 registers with zero compiler spills. Traced controller time fell from 1.057 to 0.902 ms per generated token at 8k. All five responses and 384 rollback comparisons passed. However, the separate cross-build test caught 32 different score vectors out of 48, all following the 11- and 12-token prompts. Request text and internal rollback checks alone would have missed this change.

A second version explicitly converted the weights to F32 on the GPU before matrix multiplication for batches above nine tokens. This restored all 48 original score vectors and passed 384 rollback checks. Five complete responses matched. The comparison uses the staged native server with the same settings as above.

| Metric at 8k, median of three fresh requests | Baseline | Explicit conversion |
|---|---:|---:|
| Time to first content, s | 6.9454 | 6.9640 |
| Generation, tokens/s | 46.11 | 46.57 |
| Mean interval within a request, ms | 21.687 | 21.472 |
| Median interval within a request, ms | 21.485 | 21.325 |
| Complete request, s | 9.7002 | 9.6914 |

The change reduced the median request time by 9 ms. Paired differences ranged from 14 ms faster to 11 ms slower. At 2k the request took 3 ms longer. The 8k improvement in the median token interval was 0.160 ms. The difference in the mean also includes occasional slow steps. The experiment remains outside the default model path. It needs a separate long-context comparison and coverage of nine-token prompt batches before promotion.

### Single-token INT8 experts on the RTX 3060

The router ranks 128 experts while the gate transform prepares the same input for any selection. These operations now run in two independent thread blocks in one launch. The expert products follow on the same stream. The single-token kernels also copy all four existing coefficient rotations to shared memory and unroll the three or six iterations of their inner loop. This removes a byte rotation from each lookup. Multi-token batches still use separate launches and the original product loop.

The following figures cover 48 expert calls per generated token at 8k. They come from separate GPU traces of the staged native server with the settings above.

| Work, ms per generated token | Before | After |
|---|---:|---:|
| Select experts and transform input | 0.3431 | 0.1747 |
| Gate and up products | 3.8021 | 3.6843 |
| Down product | 2.0170 | 1.9308 |
| Whole expert path including router matrix, activation and sum | 6.8380 | 6.4664 |

The earlier Fermion trace measured 6.4779 ms for the corresponding group at a different capacity. The 0.012 ms difference is too small to rank the implementations. Native launches fell from 1,446 to 1,398 per token. The measured transfer counts in bytes were unchanged in both directions. Each product block uses 16,448 bytes of shared memory, up from 4,160. Gate and up use 40 registers per thread, up from 39. Down still uses 40. The compiler reported zero spill loads and stores. Other GPUs may schedule fewer blocks concurrently.

The staged expert change reproduced all 48 original score vectors and passed 384 rollback checks. The comparison keeps the controller weights in F32 and preserves the existing in-slot checkpoints.

| Prompt | Generation before, tokens/s | Experts changed | Experts and experimental controller | Fermion |
|---|---:|---:|---:|---:|
| 257 | 48.24 | 49.09 | 49.91 | 51.54 |
| 2k | 47.08 | 47.77 | 48.59 | 50.11 |
| 8k | 46.30 | 47.09 | 47.38 | 49.15 |
| 100k | 35.62 | 36.03 | 36.17 | 37.81 |

These runs used separate server processes. The native baseline was repeated for the three smaller prompts. The 100k baseline and Fermion results are from the comparison above. At 8k the median full request took 9.674, 9.691, 9.660 and 9.546 s respectively. At 100k it took 108.314, 108.312, 108.375 and 110.323 s. The combined experiment matched all six baseline responses. Its long prompt took 115 ms longer to reach the first token than the baseline, outweighing the 54 ms generation saving. This is a single sample. The experimental controller remains separate.

After the expert change, the 8k generation difference was 0.890 ms per token. Active GPU time accounts for an estimated 0.600 ms, including 0.206 for the controller, 0.191 for attention and 0.110 for projections. The remaining 0.291 ms includes trace bias. In the unprofiled runs the first and last token intervals increased native mean latency by 0.134 ms compared with the inner 125 intervals. Fermion showed less than 0.001 ms of equivalent overhead. These intervals include GPU work, so their cost can overlap the GPU estimate.

A separate timed run covered 125 steady 8k intervals with graph replay. From completion of the previous long synchronization to entry into the next graph launch, the native path averaged 288 microseconds.

| Consecutive phase | Mean microseconds |
|---|---:|
| Server and sampling until decode entry | 72.5 |
| Decode entry to input preparation | 56.2 |
| Input preparation to scheduler entry | 12.9 |
| Scheduler entry to backend dispatch | 112.5 |
| Backend dispatch to first graph launch | 34.3 |

The scheduler made 11 tensor writes and three stream synchronizations per interval. Time spent in transfer calls and waits is included in the rows above. Asynchronous operations can overlap host work. These are native timings with instrumentation. They cannot be treated as savings relative to Fermion without an equivalent host trace.

### Alternating the expert change in one process

One warmup preceded eight fresh 8,066-token prompts in the order ABBA BAAB. A used the previous selector, rotation and integer products. B used the updated source modules. Both used the F32 controller and identical prompt code. The harness selected the version during prompt processing and logged the choice on graph construction. Each adjacent pair used both versions. All nine answers matched byte for byte and the eight measured requests each reported zero cached tokens and generated 128 tokens.

| Median over four requests per version | A | B |
|---|---:|---:|
| Prompt tokens/s to first content | 1154.57 | 1155.19 |
| Generation tokens/s | 46.25 | 47.00 |
| Generation interval, ms | 21.620 | 21.277 |
| Complete request, s | 9.731 | 9.686 |

The complete request improved in all four pairs by 37, 44, 54 and 46 ms. Mean time to first content differed by only 0.2 ms across versions. The earlier 17 ms regression in separate processes did not repeat under this control. The change removed about 27% of the 8k generation latency difference to the earlier fresh Fermion request. This test does not establish a prompt speedup.

The rebuilt expert test matched 151 existing reference outputs. With serial routing enabled, it also matched every single-token INT8 result against batch sizes 2 through 9 for all 24 layers, including repeated inputs and a zero input.

### Comparing per-token CPU work with Fermion

On the RTX 3060, a CUDA driver callback recorded the entry and exit times of copies, waits and graph launches in both servers. The timer starts when the previous token result is available. Fermion blocked inside its four-byte result copy. Native blocked in the stream synchronization after queuing its result copies. Both waits include GPU execution time. It stops at entry into the first graph launch for the next token. The measured interval includes server work and input preparation. It excludes execution of the graph itself. Use uninstrumented requests for throughput. Enabling the callbacks raised Fermion's 8k median stream interval from about 20.35 to 20.83 ms. A native 8k trace overlapped a build on the four-core host and was discarded for latency comparison.

Fermion used one four-byte upload, one graph replay, one four-byte readback and one stream synchronization in each of 126 steady steps at all four lengths. Its median time before graph launch was 115, 117, 111 and 109 microseconds at 256, 2k, 8k and 32k. The previous native path made 11 uploads, 16 graph launches, three readbacks and five stream synchronizations in a typical step. These counts include the final result wait. The graph count alone is a poor estimate of overhead because the GPU can execute earlier graphs while the CPU submits later ones.

### Controller and input changes

For the compact CUDA model, keep the 48 controller input matrices in their original BF16 representation and leave the gain and forget matrices in F32. This reduced the model buffer from 3,104.16 to 3,077.16 MiB. CPU loads and runs with CUDA fusion explicitly disabled retain the previous storage. The on-disk files stay unchanged. Ordinary batches larger than eight tokens explicitly expand the weight to F32 on device before multiplication. A nine-token verifier batch with one output per token uses the same arithmetic as single-token decoding. This resolves the nine-token boundary left open in the controller experiment above.

With `GGML_CUDA_PACK_KQ_MASK=1`, the SM86 backend can pass single-token attention masks, relative positions and small input values as kernel arguments. A sequence of 32-bit words is represented by its starting word, increment and length. The CPU verifies each word and the GPU writes the original bits into the existing tensors. A successful launch owns the argument values and needs no synchronization to protect the old host inputs. The launch still transfers arguments over PCIe. No per-token allocation, extra controller cache or change to checkpointing is needed.

This path requires one graph split, one copy slot, disjoint destinations and at most 24 ranges. Unsupported shapes, irregular inputs beyond the range limit, device inputs and graph capture use the existing copies. The new kernel compiled to 16 registers with no spills on SM86. The mask upload test checks immediate reuse of the host buffers, negative zero, a hole in the positions, descending ranges and rejection without partial writes.

One warmup and eight fresh 8k prompts alternated the old and new input path in the order ABBA BAAB in a single process. Both versions used the compact controller. Each response contained 128 tokens. All answers matched, with no reported cache reuse.

| 8k metric | Individual copies | Inputs passed by value |
|---|---:|---:|
| Unprofiled prompt tokens/s | 1158.17 | 1158.15 |
| Unprofiled generation tokens/s | 47.457 | 47.626 |
| Unprofiled mean token interval, median request in ms | 21.072 | 20.997 |
| Unprofiled complete request, median in s | 9.641 | 9.631 |
| Traced median time to first graph launch each step, microseconds | 375 | 289 |
| Explicit uploads per steady step | 11 | 0 |
| Stream waits per steady step | 5 | 2 |

The four paired request savings were 10.4, 10.4, 11.9 and 9.1 ms. The two traces ran after the unprofiled comparisons and each covered 125 steady steps. The number of graph launches and result copies remained 16 and three. The new path saved 86 microseconds before graph launch under tracing and 75 microseconds per generated token without tracing. The remaining traced difference of 178 microseconds relative to Fermion includes the new input kernel launch and some instrumentation overhead. It is not a direct estimate of recoverable time. Native also spent about 0.137 ms per token on the two slow boundary intervals in this request, averaged over 127 intervals.

To compare builds, use `test_verify.py --score-digests` on both with the same inputs and compare the lines beginning with `digest`. The expanded cases use prompts of 5, 11, 12, 1, 8, 9, 10 and 16 tokens, with 12 generated tokens each. This checks the full score vectors, including cases where the selected token stays unchanged despite different scores.

### Integrated comparison after both fixes

The rebuilt base library, CUDA backend entry points, compact model loader, graph builder and kernels ran in the staged server. All six responses matched the reference native answers byte for byte. Generation uses 127 intervals per response and prompt throughput uses time to first content. Drafting and the separate RAM prompt store were off. In-slot checkpoints remained on. Context capacity was 101,376 on both sides. The previous native and Fermion columns use their earlier unprofiled results. The 8k native values are medians of three fresh requests. Each other measurement was a single request.

| Prompt | Previous native generation | New native generation | Fermion generation | New native prompt | Fermion prompt | New native request in s | Fermion request in s |
|---|---:|---:|---:|---:|---:|---:|---:|
| 257 | 49.09 | 50.08 | 51.54 | 323 | 272 | 3.332 | 3.405 |
| 2k | 47.77 | 48.76 | 50.11 | 979 | 1020 | 4.709 | 4.551 |
| 8k | 47.09 | 47.53 | 49.15 | 1162 | 1159 | 9.605 | 9.546 |
| 32k | | 44.08 | | 1139 | | 31.126 | |

Throughput is in tokens per second. The short case includes first-use setup. Only traced Fermion data was collected at 32k, so there is no clean comparison there. At 8k the mean latency difference from Fermion fell from 0.890 to 0.692 ms per generated token. The first and last native intervals added 0.138 ms on average, leaving a steady difference of about 0.554 ms. The last interval crossed position 8,192. This is specific to prompt and response length. The 178 microseconds of traced host difference above cannot be added to GPU estimates as an independent cost.

The initial mixed-library test process crashed during teardown. The existing CUDA library created cuBLAS handles with version 12 and the first rebuilt module referenced version 13 for destruction. Relinking the module against cuBLAS 12 and cuBLASLt 12 resolved the crash. The verifier then exited normally under the debugger, with 96 identical reference score vectors and 768 successful rollback comparisons. The earlier failed process was excluded from performance results. For staged builds, match the cuBLAS major version across all modules sharing handles.

### Where the remaining time goes on RTX 3060

The comparison uses fresh inventory prompts, one slot, a 101,376-token capacity, 4-bit global KV, temperature zero, no thinking and no drafting. Native uses the staged compact controller, integer experts, packed inputs, GPU sampling and in-slot checkpoints. The separate host prompt store was off. The two servers count the prompt differently by one token. All twelve replies returned the requested identifier with zero reported prefix hits. The generated explanations differ. The measurements below are individual client runs without CUDA tracing.

| Prompt lengths, native / Fermion | Output limit | Prompt tokens/s, native / Fermion | Generated tokens/s, native / Fermion | Total seconds, native / Fermion |
|---|---:|---:|---:|---:|
| 257 / 256 | 128 | 311 / 267 | 49.82 / 51.64 | 3.377 / 3.420 |
| 8066 / 8065 | 128 | 1158 / 1153 | 47.42 / 49.24 | 9.647 / 9.572 |
| 8176 / 8175 | 128 | 1163 / 1165 | 47.52 / 49.24 | 9.702 / 9.597 |
| 7854 / 7853 | 512 | 1155 / 1155 | 47.70 / 49.36 | 17.512 / 17.171 |
| 8368 / 8367 | 128 | 1144 / 1143 | 47.51 / 49.25 | 9.988 / 9.898 |
| 32163 / 32162 | 256 | 1138 / 1091 | 44.07 / 45.64 | 34.044 / 35.055 |

Prompt rate includes time to first content. Generation uses the reported completion count minus one divided by time from first to last content. In the 512-token case Fermion stopped at 511 reported tokens with 510 content events. The interval comparison uses the first 509 intervals common to both streams. The shortest prompt includes first use. At 32k native reached first content 1.210 s earlier and returned the complete request 1.010 s earlier.

| Native excess, ms per streamed interval | Overall | Ordinary steps | First step and cache size changes | Following steps |
|---|---:|---:|---:|---:|
| 8066 | 0.780 | 0.649 | 0.126 | 0.004 |
| 8176 | 0.738 | 0.595 | 0.133 | 0.010 |
| 7854 | 0.667 | 0.615 | 0.048 | 0.004 |
| 8368 | 0.742 | 0.604 | 0.127 | 0.011 |
| 32163 | 0.779 | 0.704 | 0.070 | 0.006 |

For the last two columns, subtract the mean ordinary difference from each affected interval and divide the sum by the full comparison length. A separate native run recorded CUDA events and CPU timers. At 8066 it measured 124 replays, two direct steps and one capture with 16 executable updates. The first step and position 8192 took 29.15 ms each on average against 20.88 ms for a replay. Time before submission rose from 0.196 to 7.144 ms. Of the latter, 1.55 ms elapsed from decode entry to scheduler allocation, 4.04 ms inside graph splitting and allocation, and 1.38 ms inside the CUDA backend before issue. The GPU span rose from 20.66 to 21.97 ms. Host submission overlaps that span. A 5.33 ms capture submission on the following step increased the interval by only 0.75 ms.

The global cache rounds the used length up to 256. The mask and relative position shapes participate in the graph reuse check. At 7854 the native run switched to direct execution at the beginning and again at positions 7936 and 8192. The local attention length stayed at 3072. Reusing the graph requires valid shapes and addresses for every input. Enlarging the padded length can change the reduction order and the visible cache after restore.

**Steady GPU comparison.** Whole-graph traces at the same capacity cover the interval from first graph start to completion of the final result copy. The native trace uses 123 interior replays and the earlier Fermion trace uses 125. This includes token selection even though Fermion does it outside the graph.

| Time per step in ms | Native | Fermion | Difference |
|---|---:|---:|---:|
| Inside the execution graphs | 20.627 | 20.184 | +0.442 |
| Between graphs | 0.055 | 0 | +0.055 |
| End of last graph through last result copy | 0.013 | 0.027 | -0.014 |
| Full span | 20.694 | 20.211 | +0.483 |

For the 8066 case, the 0.780 ms gap includes about 0.130 ms for unusual steps and an estimated 0.483 ms in this GPU span. That leaves about 0.166 ms outside the estimate. The residual includes host scheduling, run variation and profiler bias. The native event run measured an ordinary interval of 20.875 ms against 20.958 ms in the untraced run. That variation alone is half the residual. Native timers measured 70 microseconds before decode, 57 for graph preparation, 12 for inputs, 25 for scheduling and 33 for dispatch. Dispatch included 28 microseconds scanning for custom capture resources, even on replay. The 64 microseconds submitting graphs overlap GPU work.

Individual kernel traces are a second view of the same work. The Fermion kernel trace used a larger capacity, so use the differences to rank targets. The native trace counted 1397 kernel calls per token against 1059. Differences in operation grouping make individual labels approximate.

| Active GPU work in ms per token | Native | Fermion | Difference |
|---|---:|---:|---:|
| Local attention | 0.896 | 0.767 | +0.130 |
| Global attention and cache writes | 0.716 | 0.654 | +0.062 |
| Projections and vocabulary | 10.602 | 10.494 | +0.108 |
| Controller | 0.914 | 0.861 | +0.053 |
| Experts and routing | 6.472 | 6.478 | -0.006 |
| Preparation and depth mixing | 1.110 | 1.130 | -0.020 |
| Explicit copies including device copies | 0.008 | 0.011 | -0.003 |
| Other operations and overlap adjustment | 0.085 | -0.006 | +0.091 |
| Active time after removing overlap | 20.804 | 20.388 | +0.416 |

**PCIe and power.** Both servers ran at Gen3 x1. The native 8k trace had no explicit host uploads during generation, three four-byte result copies per step and one 800,232-byte copy within GPU memory. Fermion transferred four bytes in each direction per step. The native GPU still receives commands and by-value inputs. During eight repeated 8k requests, median device receive and transmit rates were about 18 to 19 and 7 MB/s respectively during generation. The first 8k prompt after startup peaked above 830 MB/s received. The next eight fresh requests averaged 18 to 20 MB/s received during prompt processing. Only 8.63 MB of explicit CUDA uploads taking 11 ms appeared in the first 8k prompt trace. Link counters include all device traffic. They cannot identify what caused the initial bursts or how much time overlapped other work.

At 8066 and 8065, generation power averaged 162 and 137 W. The memory controller reported busy time of 81.6% and 82.0%. Memory clocks were both 7301 MHz. At 32k the corresponding power was 169 and 139 W and the core clocks averaged 1816 and 1845 MHz. Across eight additional 8k generation runs, 2 of 106 samples flagged the software power cap. None flagged thermal throttling or hardware slowdown. These readings were taken about 200 ms apart and can miss brief events. Memory busy time does not measure bytes moved. No hardware counters for DRAM bytes, cache hit rates or warp stalls were available to this user.

**Two checks against misleading improvements.** Reducing the sampler list to temperature alone saved about 35 microseconds of traced work after the vocabulary projection. The full vocabulary maximum uses one CUDA block per row. The two maximum searches together cost 43 microseconds. The complete default and shortened paths took about 103 and 68 microseconds after the projection, including copies. One warmup followed by eight fresh requests in ABBA BAAB order returned identical text. Mean generation was 47.40 versus 47.32 tokens/s. The shorter chain also bypasses filters, so these results do not justify a default change.

The main local attention kernel took 0.838 ms across 40 layers against 0.654 ms in Fermion. Its combine step saved 0.055 ms relative to Fermion. Both main kernels used 128 threads per block. Native used 151 registers per thread against 128 in Fermion. An isolated build requesting four resident blocks per multiprocessor compiled to 128 registers with zero spills. The scheduler then used 4, 9 and 9 cache splits instead of 3, 7 and 7 for 512, 2048 and 3072 keys. This changed 43,147 of 64,512 values, with maximum absolute error 2.98e-8. Keeping the original split counts restored all bytes. A 96-register version spilled 12 bytes of stores and 8 bytes of loads per thread according to the compiler.

| Keys | Original 151 registers, microseconds | 128 registers with original splits, microseconds |
|---|---:|---:|
| 512 | 11.33 | 11.50 |
| 2048 | 21.13 | 19.94 |
| 3072 | 21.31 | 20.72 |

Each entry is the median of six window medians, with 100 timed launches per window. The separate fully masked case was included in correctness checks. The 3072-key difference projects to about 0.024 ms across 40 layers. This is a standalone estimate. The smaller case slowed down. These experiments left the server defaults and checkpoint behavior unchanged.

### CUDA graph replay and capture on RTX 3060

The earlier one-graph result combined two different costs. In the original three 8k runs per configuration, the median of the per-request mean CPU launch times dropped from 55 to 11 microseconds with one graph. The corresponding time from the final launch returning to synchronization completing rose from 21.251 to 21.275 ms. Median steady periods were 21.594 and 21.580 ms. The capture step rose from 22.131 to 26.752 ms. With one graph, all capture and update work must finish before the GPU can start. Most of the extra CPU launches with 16 graphs run while the GPU is busy.

A second experiment used the compact controller and packed inputs above. The server changed policy only between fresh requests. CUDA events measured the span from just before replay or capture to the end of execution. Host timers measured how long submission took within that span. The table uses medians at 8176 prompt tokens with 128 generated tokens. It excludes warmup, requests overlapping compilation, and new graph instantiations for the update measurements. Each remaining policy has at least 123 replays but only one to four updates. Treat small differences as estimates.

| Policy | CPU submission, us | GPU replay, ms | First launch submitted during update, ms | Update through GPU completion, ms |
|---|---:|---:|---:|---:|
| 16 graphs, target 512 nodes each | 65.1 | 20.666 | 0.534 | 21.315 |
| One whole graph | 17.8 | 20.638 | 5.393 | 26.019 |
| Four graphs, target 2048 nodes each | 27.3 | 20.630 | 1.523 | 22.164 |
| Three graphs, target 512 then 1536 then the remaining nodes | 24.4 | 20.631 | 0.528 | 21.155 |

With 7854 prompt tokens and 512 generated tokens, two alternating pairs gave 47.60 tokens/s for 16 graphs and 47.51 for one. The median GPU replay difference favored one graph by 0.012 ms. Its update took 4.90 ms longer. In these requests the server captured three times, including after crossing positions 7936 and 8192. The single graph would need about 400 ordinary replays per update to cover that cost at the observed rate, while a cache size change occurs every 256 positions. This estimate depends on context, driver and host.

**Integrated comparison.** A separate server ran without CUDA events or activity tracing. Every request used the same staged modules and a fresh prompt, with no draft and no prefix hits. A test selector changed policy before capture. The candidate kept the first 512-node chunk, aimed for 1536 more nodes in the second and captured the remainder together. Existing limits on cuts through fused nodes, concurrent streams and asynchronous operations still apply. The other change skips a search for custom callbacks when replaying an existing graph. That search cost about 26 microseconds on the 7891-node graph. During capture or direct evaluation it can stop after finding a callback with a release handler.

One warmup preceded eight requests in ABBA BAAB order. Each request had 8066 prompt tokens and 128 generated tokens. These are arithmetic means.

| Metric | Original 16 graphs | Three graphs and scan skipped |
|---|---:|---:|
| Prompt tokens/s | 1160.75 | 1161.66 |
| Generated tokens/s | 47.425 | 47.660 |
| Mean interval in ms | 21.086 | 20.982 |
| Median interval within each request in ms | 20.897 | 20.820 |
| Complete request in seconds | 9.6273 | 9.6087 |

The four paired request savings were 12.1, 35.9, 6.4 and 20.1 ms. The two largest gains included more CPU scheduling delays on the baseline. The other two pairs saved 58 and 67 microseconds per generated token. The median interval within each request fell by 69 to 81 microseconds in all pairs. The sample is small. A change of policy can also force graph instantiation on the first step after a switch.

At 8176 prompt tokens, the first generated step and position 8192 both have a following capture. Repeating the original comparison in ABBA order on this prompt gave 47.408 tokens/s for 16 graphs versus 47.204 for one. The one-graph version had a 16 microsecond advantage in the mean of within-request median intervals, yet increased mean request time by 8.4 ms.

Keeping the scan optimization in both builds isolated the remaining difference. In two further pairs at 8176, 16 graphs averaged 47.572 tokens/s and three averaged 47.557. The three-graph schedule reduced the median content interval by 19 and 15 microseconds, but that did not produce a repeatable full-request gain. The principal reason to use three here is lower CPU submission time while preserving early GPU execution. Fewer launches alone do not account for the overall 8k gain.

The three-chunk default is limited to SM86 with a capture-capable custom callback processing one row of width 2304. An explicit `GGML_CUDA_GRAPH_CHUNK_SIZE` overrides it. Set it to 512 to keep the previous chunk size with the scan optimization, or 0 to capture the whole graph. Replay skips the callback scan regardless of chunk size. No cache lengths, input buffers, checkpoints or arithmetic changed.

For a new timing comparison, use `bench_long.py URL --fresh-only 8100 --intervals`. Compare with `--fresh-only 8000`. The latter reaches the cache boundary at the final interval and misses the following capture cost. The new `content_intervals_ms` array reports gaps between streamed content events. Check its length against the reported completion count minus one before assigning events to individual tokens. Stream buffering can distort an individual interval.

**Tracing bias.** A separate CUDA activity trace counted 16, 1, 3, 1 and 16 graphs in successive fresh requests. The median time between completion of the last result copy and the next graph start was 0.367 and 0.377 ms in the two 16-graph runs, 0.724 and 0.755 ms in the one-graph runs, and 0.368 ms with three graphs. The gap between graphs within one step was 0.060 to 0.067 ms with 16 and 0.005 ms with three. These are measurements under tracing. Without tracing, the ordinary step means were 20.930 ms for 16 graphs and 20.935 ms for one in the 8176 comparison. Adding the profiled spaces between graphs to the measured host launch time would overstate what fewer launches can save.

**Correctness.** All 41 streamed responses across the event, timing and tracing runs matched the earlier native text byte for byte. The separately compiled default implementation reproduced the 96 original serial score vectors and passed 960 batched prediction and rollback comparisons with widths 2 through 9. Two extra prompts of lengths 249 and 505 crossed cache boundaries during the 12 generated steps. The extra cases compare against serial execution within the new build.

### Decode power and cache experiments on the RTX 3060

Set `GGML_CUDA_INKLING_LOW_POWER=1` before starting the process to use one warp per output row instead of eight for selected single-token BF16 products on SM86. The default retains the faster schedule. The alternative reads eight weights at once per lane, keeps the same summation order and removes the barrier between warps. It requires contiguous tensors and 16-byte aligned inputs. The grouped projections use 44 registers per thread instead of 26. The vocabulary and output products use 44 and 43 respectively. The compiler reported no spills. No precision, cache, checkpoint or transfer settings change.

**Fresh requests.** These runs used the three-graph schedule, one slot at capacity 101376, no drafting, no separate host prompt store and in-slot checkpoints enabled. A test selector changed kernels in the same process. Each number is the mean for that variant, excluding the warmup. The 8k tests bracketed the changes with baseline requests. The 32k comparison used one request per variant. Prompt rate includes time to first content.

| Prompt + output | Schedule | Runs | Prompt tokens/s | Generated tokens/s | GPU W during generation | Request s |
|---|---|---:|---:|---:|---:|---:|
| 8066 + 128 | Default | 4 | 1159.4 | 47.710 | 166.9 | 9.619 |
| 8066 + 128 | Low power | 3 | 1158.7 | 47.552 | 151.8 | 9.632 |
| 7854 + 512 | Default | 2 | 1154.5 | 47.798 | 168.0 | 17.494 |
| 7854 + 512 | Low power | 2 | 1154.3 | 47.687 | 152.1 | 17.520 |
| 32163 + 256 | Default | 1 | 1136.9 | 44.283 | 169.0 | 34.051 |
| 32163 + 256 | Low power | 1 | 1136.5 | 44.235 | 157.4 | 34.065 |

NVML power samples taken about 100 ms apart exclude the first 1.04 s and last 80 ms of generation. For the 512-token runs the independent cumulative energy reading gave lower absolute values, equivalent to 149.5 and 136.5 W. Both methods show about 9% savings. These are GPU estimates. Earlier Fermion results used the sampled power method and a separate process. The closest long run was 7853 + 511 at 49.36 tokens/s and 137.2 W. The 32k run was 45.64 tokens/s and 141.5 W.

In the 512-token runs the power cap flag appeared in 35% of default samples and none of the low-power samples. Both averaged 1837 MHz core and 7301 MHz memory. At 32k the flag dropped from 100% to zero and the core rose from 1829 to 1837 MHz. Removing this limit did not speed up generation. Prompt power was about 160 W in both 512-token configurations.

In separate 8066-token tests, switching only grouped projections, only vocabulary or only output products gave 159.9, 162.1 and 163.8 W respectively. A CUDA activity trace confirmed all three switches. Total time in the projection and matrix-vector kernels rose from 10.600 to 10.649 ms per token. The 48 output products accounted for 0.018 ms of that increase. The 512-token client measurement also increased by 0.049 ms per interval. The trace has its own overhead.

**Cache controls.** A synthetic 65536 by 2304 BF16 matrix streamed 340.8 and 340.5 GB/s of useful weights with the two schedules at the same clock. A separate 8600-row test took about 117.6 microseconds with either schedule. Bypassing the first-level cache did not improve it. Reusing only 128 unique rows (576 KiB) reduced the times to 54.3 and 40.6 microseconds. The real 37.8 MiB matrix exceeds the 2.25 MiB second-level cache. These are useful bytes divided by time. Hardware counters for DRAM traffic and cache hits were restricted.

The global attention test ran the single-token kernel on synthetic data with 1025 bias bins. The current row contains 512 bytes of indices and 16 bytes of scales. Every second row starts 16 bytes into a 32-byte sector. The repeat run below reports medians of four timing windows in microseconds per layer. Each alternative produced identical partial sums.

| Positions | Current | Separate scales by token | Separate scales by head | Both arrays by head |
|---:|---:|---:|---:|---:|
| 8192 | 82.29 | 83.13 | 82.27 | 81.13 |
| 32768 | 279.76 | 276.00 | 272.76 | 272.93 |
| 99840 | 818.90 | 806.67 | 798.23 | 797.62 |

Across eight layers the scale-by-head difference projects to less than 0.001, 0.056 and 0.165 ms per token. The first run gave 0.008, 0.055 and 0.160 ms. These estimates omit cache writes, restores and all other kernels. Repeating identical data over just 128 physical rows instead of the full 8192 rows cut the same arithmetic from 81.89 to 76.46 microseconds in a separate control. Three alternative lookup methods using scalar shared memory or warp shuffles were slower. The cache format is unchanged.

**Checks.** All 27 fresh requests including warmup and tracing reproduced the earlier native text. The separately compiled opt-in path matched 96 reference score vectors byte for byte and passed 960 batched prediction and rollback checks. The two extra boundary cases used the new serial path as their reference.

**Where the remaining time goes.** The 7854 and 7853 prompts had 509 comparable streamed intervals. Dividing by the same event count gives 20.922 ms native and 20.299 ms Fermion. Of the 0.622 ms difference, 0.565 ms came from ordinary intervals and 0.057 ms from the first interval, cache boundaries and their immediate successors. This partitions the client times by position. The earlier 49.36 Fermion figure uses the reported completion count, one more than its number of streamed events. The matched rate is 49.26 tokens/s.

The default native trace spent 5.772 ms per token on input projections against 5.696 ms in the earlier larger-capacity Fermion trace. Native used 29 full groups averaging 118.78 microseconds, 19 split groups averaging 120.35 microseconds and 16 small 32-row products totaling 40.75 microseconds. Fermion used 40 groups of 8600 rows averaging 118.58 microseconds and eight of 8664 rows averaging 119.14 microseconds. The two full groups have almost identical time per row. The excess is concentrated in the splits and small products. Pooling them requires keeping the input to each product alive until its last read. A split currently prevents overwriting a key input. Output projection time was 2.123 vs 2.091 ms and vocabulary time 2.705 vs 2.706 ms. These are parts of the steady GPU work and must not be added to the client gap.

**Input width control.** The one-warp test used identical BF16-representable values stored as either F32 or BF16. It did not time packing. Across two runs per width in ABBA order, the 8600-row product took 117.65 vs 117.64 microseconds and the 65536-row stream reached 340.5 vs 340.7 GB/s of useful weights. For 2304 rows of width 3072 the time fell from 43.85 to 43.44 microseconds. Across 48 products that projects to 0.019 ms per token before packing costs. All test rows matched. This does not establish that rounding arbitrary native F32 activations is safe.

### Projection lifetimes and local attention on the RTX 3060

An address trace found 19 cases where the V output reused part of the K input. In 15 cases they started at the same address. In four the output started 256 bytes before the input. The original split kept the two products in order. The CUDA allocator now holds the input vectors through the final output of the group. The launch still checks the allocated ranges and can split or fall back. The two 32-row convolution products use the K and V inputs of full attention. They now follow the other six projections in the single-token graph so the CUDA backend can compute all eight in one launch. No tensor copies or host transfers are needed.

For indexed FP16 attention on SM86, the single-query kernel with 24 query heads, eight KV heads and 2048 to 3072 keys now requests four resident blocks per multiprocessor. It still uses the occupancy of the original kernel to choose the number of splits. This preserves the summation order. The compiler used 128 registers instead of 151 and reported no spills. The grouped projections still use 26 registers in the default path and 44 with the optional low-power schedule.

**Traces.** The previous trace had 29 whole groups, 19 split groups and 16 small products per token. The new trace had 40 groups of 8600 rows and eight of 8664 rows. Kernel launches fell from 1397 to 1362. Input projections went from 5.772 to 5.698 ms per token. The earlier Fermion trace gave 5.696 ms at a different context capacity. Local attention alone fell from 0.830 to 0.784 ms within the new trace, while its combine step rose from 0.058 to 0.082 ms. The two steps together saved about 0.021 ms. Tracing affects latency.

**Untraced measurements.** The same process alternated settings before each fresh prompt. The baseline uses the new graph order with storage reuse, separate 32-row products and the original attention kernel. In a separate baseline process with the previous graph order, two 8066-token requests averaged 47.78 tokens/s. All runs used the three-graph schedule, no prefix hits, no draft, no separate host prompt store and the existing in-slot checkpoints.

| Prompt + output | Variant | Runs | Prompt tokens/s | Generated tokens/s | GPU W during generation | Request s |
|---|---|---:|---:|---:|---:|---:|
| 8066 + 128 | Baseline | 4 | 1159.0 | 47.782 | 167.0 | 9.6176 |
| 8066 + 128 | Hold inputs | 2 | 1157.9 | 47.797 | 166.3 | 9.6236 |
| 8066 + 128 | Hold inputs and group all products | 2 | 1157.8 | 47.794 | 166.7 | 9.6244 |
| 8066 + 128 | Both changes plus local attention | 4 | 1157.5 | 48.013 | 167.8 | 9.6138 |
| 7854 + 512 | Baseline | 2 | 1152.8 | 47.860 | 168.4 | 17.4904 |
| 7854 + 512 | All changes | 2 | 1150.9 | 48.058 | 168.6 | 17.4578 |

The mean of median ordinary intervals in the first four rows was 20.782, 20.757, 20.729 and 20.679 ms. The two projection-only variants had larger outliers. On the longer requests, generation saved 44 ms but time to first content increased by 11 ms. The two pairs saved 22.8 and 42.4 ms overall. The first 509 intervals common to both servers left a gap of 0.509 ms per token to Fermion, including 0.061 ms from the first step, cache boundaries and their immediate successors.

**Checks and remaining differences.** All 32 fresh native responses across the baseline, trace, alternating tests and separately compiled final modules matched the previous native text byte for byte. The final modules reproduced all 96 reference score vectors and passed 960 prediction and rollback checks. The verifier still used 163.1722 MiB of GPU compute buffers and 10.0489 MiB on the host. A standalone test of 21 local windows reproduced 64512 floats exactly, including masked, wrapped and shuffled cases. The extended fusion test compared both normal and low-power modes against the previous backend. All 22161120 output bytes matched for each. The low-power option remains off by default.

The separately compiled modules reached 48.08 generated tokens/s at 7854 + 512. A single 32163 + 256 request reached 1137 prompt and 44.33 generated tokens/s in 34.035 s. Earlier Fermion results were 1091 and 45.64 tokens/s in 35.055 s. The prompt processing advantage already existed before these changes. Neither single run isolates the effect at 32k.

In a separate diagnostic at 8066 + 128, the client requested only the temperature sampler at temperature zero. In two pairs the mean of the median ordinary intervals fell from 20.694 to 20.664 ms. The average including all intervals fell by only 0.012 ms. One simplified run had an interior interval of 24.994 ms. Removing other samplers could affect token selection when penalties or filters matter. The sampler configuration is unchanged.

With the new kernels, traced local attention including its merge still cost about 0.100 ms per token more than the earlier Fermion trace. Global attention and cache writes cost about 0.060 ms more. Active GPU time after removing overlap was 20.660 versus 20.388 ms. The two traces used different capacities. They cannot explain every part of the untraced gap or measure host time by subtraction.

### Grouping Q, K and V controllers and preparing local attention on SM86

With a single token, the three independent controllers each compute a rank-64 gate, apply the gate and normalize 2304 values. One grid dimension now selects the branch at each of those three stages. The original graph reuses a single gate address and can overwrite an input with the last result. The grouped kernels instead use 28,416 bytes of temporary GPU pool storage for all gates and rows. They finish reading all inputs before writing any normalized result. The single feed-forward controller retains its own path.

The local attention kernel updates the four-tap histories and writes normalized keys and values directly into the existing FP16 cache. One block loads all 128 channels of each head, then one warp reduces them in the original order. Each position weight load serves four heads. An earlier version that had one warp load a whole head took 4.64 microseconds per layer in a standalone test, versus 4.48 for the original two kernels. A block per head took 3.39 and sharing weights brought it to 2.72. The final controller and local kernels used at most 40 registers per thread, with no compiler-reported spills.

**Integrated tests on the RTX 3060.** The server used the existing three-graph policy, one slot at capacity 101376, 4-bit global KV, integer expert products, temperature zero, ordinary in-slot checkpoints and no separate host prompt cache. Drafting was off. The test switched paths before each fresh prompt. Prompt speed uses client time to first content. Generation uses all 127 intervals for the shorter responses and the first 509 intervals common to both servers for the longer ones. Each native entry averages two requests, ordered ABCCBA for 128 outputs and ACCA for 512. The Fermion measurements came from a separate earlier run with one fewer input token and 510 content events on the longer request.

| Prompt + requested output | Path | Prompt tokens/s | Generated tokens/s | Request s |
|---|---|---:|---:|---:|
| 8066 + 128 | A, previous build | 1163.1 | 48.05 | 9.579 |
| 8066 + 128 | B, group controllers | 1163.6 | 48.53 | 9.549 |
| 8066 + 128 | C, both changes | 1163.9 | 48.67 | 9.540 |
| 8065 + 128 | Fermion | 1153.3 | 49.24 | 9.572 |
| 7854 + 512 | A, previous build | 1159.7 | 47.98 | 17.423 |
| 7854 + 512 | C, both changes | 1161.2 | 48.73 | 17.250 |
| 7853 + 512 | Fermion | 1155.3 | 49.26 | 17.170 |

For the longer responses, the baseline interval means were 20.766 and 20.918 ms, versus 20.495 and 20.545 ms with both changes. The remaining gap to the earlier Fermion run was 0.221 ms per token. Mean sampled board power during generation after the first 0.3 s was 164.6 versus 167.2 W. Both runs peaked at 11186 MiB in that window. Temperature and clock changes can affect this small sample.

In separate 8066-token traces, the kernel count fell from 1362 to 1218 to 1184 per token. Controller work plus weighted normalization fell from 1.109 to 0.886 ms. Local preparation fell from 0.196 to 0.135 ms. The union of active GPU intervals fell from 20.630 to 20.384 ms. Explicit host transfers remained three 4-byte result copies per token. Transfers embedded in graph commands are outside this count.

**All 40 local layers.** The trace above still used the fallback in six layers. An earlier address dump showed six cases where the 3072-element query output overlapped the 384 position features. The last change keeps the feature projection live through the query store. The runtime still checks addresses before fusion. A separate ABBA test with the controller grouping always active measured 48.53 generated tokens/s with original local preparation and 48.77 with the fused preparation plus the allocation dependency. All local pairs took the fused path in the latter setting. The two comparisons ran at different clocks and do not isolate the small incremental effect of the allocation dependency.

**Cache behavior.** The extension request reused 8062 tokens from an 8066-token inventory prompt and changed the requested identifier. Time to first content was 1.180 s before and 1.179 s after the changes. Recomputing the whole extended prompt took 7.897 and 7.876 s. Both modes returned the new identifier. The explanation differed between cached and freshly processed prompts after 186 characters, including on the previous build. For each mode the previous and optimized text matched byte for byte.

**Final modules.** Removing the test switches and enabling both changes with the allocation dependency gave 48.86 and 48.73 generated tokens/s for 7854 + 512. The mean interval across the first 509 intervals in each run was 20.495 ms, versus 20.299 ms in Fermion. The remaining difference was 0.195 ms per token. Mean prompt speed was 1157.4 tokens/s, with 166.0 W of sampled board power during generation and a sampled peak of 11184 MiB. The two requests finished in 17.249 and 17.269 s. A separate 8066 + 128 request took 9.522 s and generated 48.69 tokens/s. These final numbers are a separate process check, so the alternating tests above are preferable for attributing gains.

Both versions of the allocation policy passed 960 prediction and partial rollback checks and reproduced all 120 previous serial score digests. The expanded standalone test compared 44,426,944 bytes per run against the previous backend, with identical results in normal and low-power modes. All 27 fresh inventory responses at the three original prompt lengths matched the previous native text, excluding the extension requests described above.

### Attention output and history update on the RTX 3060

For one token, the attention output matrix produces 2304 values. Two warps compute each value from 3072 input elements and preserve the original summation order. One thread combines the value with its three previous samples, writes the result and shifts the history. This removes one launch in each of 48 layers. The SM86 path requires contiguous aligned inputs and a single history slot. The original operations still run for batched inputs, extra consumers, exposed intermediates or unsafe memory overlap. Checkpoint storage and the position of the state update are unchanged.

**Matched measurements.** The server used 7854 prompt tokens, 512 requested outputs, no drafting, 4-bit global KV, a capacity of 101376 and normal in-slot checkpoints. A was the previous build. B used two warps per output. D used one. Two processes tested ABDDBA and BAAB after a warmup. Generation uses the first 509 intervals common to the earlier Fermion run. Board power uses samples from 1.04 seconds after first content to 80 ms before last content. Prompt speed includes time to first content.

| Path | Requests | Prompt tokens/s | Generated tokens/s | GPU W | J/generated token | Request s |
|---|---:|---:|---:|---:|---:|---:|
| A | 4 | 1147.5 | 48.78 | 167.9 | 3.44 | 17.320 |
| B | 4 | 1147.1 | 48.89 | 165.7 | 3.39 | 17.299 |
| D | 2 | 1148.2 | 48.66 | 165.6 | 3.40 | 17.343 |

B saved 1, 58, 77 and 47 microseconds per token in the four paired comparisons. Clock and temperature varied. Average core clocks were 1833 MHz for A and 1838 MHz for B. Sampled peak usage during generation was 11184 MiB in both. The small timing difference includes the effects of power limits.

**Following operation.** In separate 8066-token traces, the projection and history update took 2205, 2143 and 2139 microseconds per token for A, B and D. Including the next operation gave 2341, 2287 and 2317. D gave up about 41 microseconds of its gain in the next operation. A synthetic test that alternated the consumer input between the projection result and an independent vector did not reproduce the earlier 0.7 microsecond penalty per layer. Bypassing L1 for the weights also had little effect on consumer time. These controls do not establish the cause. The trace showed three explicit four-byte device-to-host copies per step as before.

**Expert power.** Four isolated runs with real weights and synthetic inputs replayed 48 expert calls in 6.50 to 6.57 ms. Power averaged 169 W and the power limit was active throughout the steady samples. This is a separate workload. It does not measure the expert share of the difference from Fermion.

**Validation.** The final kernels used 44 registers per thread, 64 bytes of shared memory per block and no compiler-reported spills. Both residual variants compiled to the same GPU instructions as B. The standalone subgraph tests compared results and history byte for byte with the previous build. The final module matched all 120 reference score vectors and passed 960 prediction and partial rollback checks.

### Matched Fermion traces on the RTX 3060

These historical runs requested temperature zero. For normal sampling see [Fermion server defaults](#fermion-server-defaults).

**Scope.** Both servers used one slot, capacity 101376, 4-bit global KV, a fresh inventory prompt, temperature zero and no drafting. Native used the staged SM86 libraries with the output kernel from `757f3f7`, 2048-token batches, backend sampling, packed masks and in-slot checkpoints. The separate host prompt cache was off. No checkpoint format or sampling defaults changed. The tokenizer or template produced one additional native input token. Both engines returned the requested identifier, but their generated text differed. This affects expert selection. These results do not describe the V100.

**Client timing without tracing.** The 7854-token native test ran the default sampler, temperature alone twice, then the default again after one warmup. All four responses matched byte for byte and reported zero cached tokens. Fermion is the earlier single 7853-token request at the same capacity. Use the first 509 intervals common to all runs. Power is the mean sampled board power from 1.04 seconds after first content until 80 ms before last content.

| Path | Prompt tokens/s | Generated tokens/s | Mean interval, ms | GPU W |
|---|---:|---:|---:|---:|
| Native default | 1155.9 | 48.95 | 20.429 | 164.5 |
| Native temperature only | 1158.3 | 49.01 | 20.403 | 165.3 |
| Fermion | 1155.3 | 49.26 | 20.299 | 137.2 |

The default gap was 130 microseconds per token. The difference on ordinary steps was 77. The first two intervals contributed another 19 and the intervals at positions 7936 and 8192 plus their successors contributed 35, rounded independently. This is a partition by position. It does not isolate checkpoint cost. The previous four native runs averaged 48.89 tokens/s. The two paired sampler savings were 19 and 34 microseconds. Removing filters can change results with penalties or other sampling settings.

**GPU work.** Separate CUDA activity traces recorded all three grid dimensions, threads, registers and shared memory. One short warmup preceded 8066 + 128 and 32163 + 256 on native, 8065 + 128 and 32162 + 256 on Fermion. Times below are summed microseconds per generated token across all layers after the first token. The two 8k runs used 1845 MHz core and 7301 MHz memory. At 32k the core averaged 1837 and 1845 MHz respectively.

| Work | Native 8k | Fermion 8k | Native 32k | Fermion 32k |
|---|---:|---:|---:|---:|
| Local preparation, scan and merge | 984 | 856 | 1039 | 857 |
| Global preparation including cache writes | 125 | 66 | 126 | 66 |
| Global scan | 652 | 611 | 2198 | 2209 |
| Global merge | 38 | 41 | 101 | 44 |
| Expert activation, rotation and packing | 280 | 208 | 281 | 208 |
| Router and expert input preparation | 517 | 604 | 518 | 604 |
| Expert reduction and output history | 126 | 120 | 127 | 120 |
| Controllers, normalization and depth mixing | 1269 | 1588 | 1272 | 1588 |
| Sampling after vocabulary projection through result copies | 103 | 26 | 103 | 26 |
| All GPU work including unlisted operations, overlap removed | 20359 | 20352 | 22029 | 21953 |

The profiled GPU totals differ by only 7 and 76 microseconds. Tracing changed the time between GPU operations differently in each engine. Subtracting these totals from untraced client timings cannot measure the CPU gap.

**Where to test next.**

1. Local attention has the largest measured loss. Both scan kernels use 128 threads and 128 registers per thread. Native schedules seven splits for each of 24 query heads. Fermion schedules 14 by eight blocks with 6240 shared bytes per block. That fits exactly three heads times four warps times 130 floats. This suggests sharing each key and value load across three heads. The trace cannot prove the indexing. Native currently schedules related heads near each other in separate blocks. Its scan took 786 and 867 microseconds, versus 653 and 654. Its faster merge recovered part of the difference. Test sharing loads while retaining the original seven-way sum order. Compare wrapped windows, masked keys, output bytes and the next kernel.
2. Global preparation has the clearest fusion opportunity. Fermion runs five kernels per layer including one `k_kv_post_store`. Native runs nine. Clipping keys, normalizing values and making two packed writes cost 51 microseconds per token together, versus 17 for the single Fermion operation. Preserve the intermediate rounding and existing 528-byte row. Fermion passes two byte pointers and two half pointers to the scan. The signatures alone cannot establish physical layout.
3. Global merging grows with context. Native writes one 520-byte partial per query head per 128 cache positions. At 32k this is 252 or 254 partials per head, about 25 MB per token across eight layers before rereading them. Fermion keeps 14 by eight scan blocks at both lengths. Test the merge separately. Changing split count can change floating-point results.
4. Both engines already combine activation, rotation and packing. Fermion uses 288 threads, 39 registers per thread and 4608 shared bytes per block. Native uses 128, 40 and 4624. Test a wider block before adding more fusion. Fermion combines expert reduction with history in 40 layers and uses extra steps in eight. It makes 32 fewer launches overall here, but the measured difference for that whole region is only 6 to 7 microseconds.
5. Fermion selects a vocabulary maximum in about 18 microseconds. Native default also runs top-k and probability filters. Using only temperature reduced native work after projection from 43 to 10 activities and 103 to 69 microseconds. It still copied 800232 bytes on device, padded the scores and ran a 1024-thread maximum taking about 41 microseconds. A direct path needs guards for filters, probabilities and ties.

**Power.** At 8k the grouped input products took 5.697 ms per token in both engines. Native used 8600 blocks of 256 threads for a local layer. Fermion used 2150 blocks of 128. Vocabulary projection likewise took 2.705 and 2.706 ms with 200058 by 256 and 50015 by 128 respectively. That gives native about eight times as many launched threads for similar work. It does not imply eight times the memory traffic. The earlier one-warp control reduced power at a small speed cost. These traces cannot attribute the full 27 W board difference to a kernel.

**Prompt processing.** At 32k the traced time to first content was 28.339 s native versus 29.346 s Fermion. Native expert products took 12.08 versus 13.74 s. Native issued 5984 F32 to BF16 conversions totaling 496 ms. The model feeds the same input to the query, relative feature, sink and gate projections. Test retaining one BF16 conversion through those reads. The trace cannot identify how many conversions have identical inputs. Explicit host uploads were 79.58 MiB in 107 ms versus 0.245 MiB in 0.024 ms. Native ran 32 mask expansions, and the 32 largest uploads totaled 77.90 MiB. Test generating regular causal masks on device with a fallback for irregular rows. During generation the default native trace instead showed three four-byte result copies and no explicit upload. Fermion had one four-byte upload and one four-byte result. Kernel arguments and embedded transfers are outside those copy counts.

### Fermion server defaults

Fermion Neutrino-2 0.3.29 uses temperature 0.6 and top-p 0.95 when the request omits both fields. The running server confirmed 0.6 and drafting off. At zero temperature its generation loop can use the best token directly. At positive temperature it requests scores. Its Python sampler can take a shortlist and filters scores below the maximum minus 18 times temperature before applying top-p. At 0.6 that cutoff is 10.8. The runtime can also accept a token sampled upstream. The untraced tests do not establish which path each step used.

The benchmark leaves sampling up to the server by default. For a comparison use an empty slot on each server and the following options. Native means the llama-server filter order with explicit temperature and top-p. Matched means temperature followed by top-p, with no top-k cap or minimum probability filter. It approximates the Fermion policy. The cutoff, random generators and results can differ. The replay check defaults to greedy sampling and accepts an explicit sampling policy with a fixed seed. Use `--sampling greedy` only to reproduce older timings.

```sh
python3 tools/neutrino-native/bench_long.py "$FERMION_URL" --fresh-only 7800 --max-tokens 512 --seed 20261227 --intervals
python3 tools/neutrino-native/bench_long.py "$NATIVE_URL" --fresh-only 7800 --max-tokens 512 --seed 20261227 --intervals --sampling native
python3 tools/neutrino-native/bench_long.py "$NATIVE_URL" --fresh-only 7800 --max-tokens 512 --seed 20261227 --intervals --sampling matched
```

**Untraced RTX 3060.** The same capacities, staged modules, in-slot checkpoints and 4-bit global cache as above were used. All prompts were fresh and all retrieved the identifier. Generation uses all 511 or 255 intervals. Usage counts matched nonempty stream event counts. Each 8k row averages seeds 20261227 and 20261228. The second prompt changes a number in the introductory line to prevent reuse. Within native, order was usual, matched, matched, usual. The single 32k runs used the first seed. No runs used a draft.

| Input + output | Sampler | Prompt tokens/s | Generated tokens/s | GPU W | J/generated token | Request s |
|---|---|---:|---:|---:|---:|---:|
| 7853 + 512 | Fermion defaults | 1152.1 | 47.92 | 133.6 | 2.79 | 17.480 |
| 7854 + 512 | Native usual filters at 0.6 | 1153.8 | 48.85 | 164.4 | 3.37 | 17.267 |
| 7854 + 512 | Native matched | 1155.0 | 38.94 | 146.4 | 3.76 | 19.922 |
| 32162 + 256 | Fermion defaults | 1098.8 | 44.39 | 138.0 | 3.11 | 35.014 |
| 32163 + 256 | Native matched | 1136.9 | 36.43 | 152.3 | 4.18 | 35.291 |

On the 509 intervals common to the historical zero-temperature comparison, Fermion went from 20.299 to 20.868 ms. Native with its usual filters went from 20.429 to 20.469 ms. The two temperatures were measured in different processes. At 0.6 the usual native filters keep at most 40 entries before top-p, apply min-p 0.05 and apply temperature last. The uncapped native comparison took 25.678 ms. At 32k the 0.979 s advantage to first content was smaller than the additional time spent generating 256 tokens.

**Baseline cost of uncapped sampling.** A separate native CUDA trace used 8066 input tokens and 128 outputs with seed 20261227. The table gives mean milliseconds for the 126 complete intervals from the end of one vocabulary projection to the end of the next. The result copy span includes gaps between copies. The next input is the first GPU input preparation kernel. The last column covers the remaining model work through the next vocabulary projection.

| Filters at 0.6 | GPU sampling before copies | Result copy span | Until next input | Model |
|---|---:|---:|---:|---:|
| Usual | 0.110 | 0.011 | 0.303 | 20.486 |
| Temperature then top-p | 2.143 | 2.934 | 0.669 | 20.488 |
| Keep 40 first, temperature then top-p | 0.102 | 0.011 | 0.306 | 20.436 |
| Keep 1024 first, temperature then top-p | 0.163 | 0.020 | 0.317 | 20.464 |

All four produced identical text on this prompt. A fixed cap can change the probability distribution on other prompts. The uncapped trace added 5.325 ms per step versus usual filters. The separate untraced 512-token difference was 5.209 ms. Two operations deserve attention before further layer fusion.

* The GPU chooses a token, then `copy_tensor_async_rows` copies the ID and three arrays to the host. Each of the 200058 candidates has a score, probability and token ID. That is 2400700 bytes per step including the chosen token, versus 484 bytes with 40 candidates. The three large transfers took 2.916 ms combined over PCIe Gen3 x1. The host also builds candidate records in `common_sampler::set_logits` before checking the GPU token. Test returning only the chosen token when callers do not require candidates, logits or probabilities. Preserve full output for consumers that need those arrays.
* To put scores in sorted order, the top-p sampler reshapes a vector into rows of width one. The general CUDA gather launched 200058 blocks of 256 threads. Only one thread per block writes a value. The gather took 1.966 ms. The four main radix sorting passes took 0.061 ms together. A standalone experiment on the same GPU compared the existing F32 kernel with 782 blocks assigning one thread per value. Shuffled indices took 1.88 to 1.97 ms versus 0.0114 to 0.0117 ms across two runs with two timing windows each. Ordered, shuffled and repeated indices matched the CPU reference byte for byte. The prototype used 10 registers versus 40 with no spills in either build. This test isolated contiguous single-value rows. This baseline used the original kernel.

These are native costs. Fermion's positive-temperature run was untraced. Its exact GPU and host sampling times remain unmeasured.

### Returning one token after GPU sampling

When the GPU selects the token and the server needs no candidate probabilities or speculative verification, the server now requests only the chosen ID. The public sampler chain retains full results by default. Incomplete GPU chains still return inputs for CPU sampling. The CUDA gather now assigns one thread per score for at least 256 contiguous single-value F32 rows. Padded rows and other shapes use the existing path.

On the same RTX 3060, a second 8066 + 128 trace showed one 4-byte result transfer per step instead of 2400700 bytes. This counts sampling results only. The two large device-to-device copies remain. Gathering all 200058 scores took 0.011 ms. The kernel compiled with 10 registers per thread and no spills. Two uncapped requests around a usual-filter request gave the following mean times per step in milliseconds.

| Run | GPU sampling | Result copy | Until next input | Model |
|---|---:|---:|---:|---:|
| Uncapped before | 2.143 | 2.934 | 0.669 | 20.488 |
| Uncapped after, first | 0.188 | 0.002 | 0.292 | 20.436 |
| Uncapped after, second | 0.189 | 0.002 | 0.295 | 20.486 |

**Integrated runs without tracing.** The server used staged SM86 modules and the settings in the preceding section. All native rows below use temperature 0.6 then top-p 0.95 across the full vocabulary. For the individual changes, one 7854 + 512 request with seed 20261227 took 25.647 ms/token on the control, 23.734 with only the gather and 22.385 with only the token return. Together they took 20.511 ms/token. This accounts for 5.136 ms saved versus 5.175 ms predicted by adding the individual savings.

The table compares the two-seed 8k and single-seed 32k baselines above with the same prompts and seeds after both changes. Fermion uses its own defaults and receives one fewer prompt token. Prompt rate divides input tokens by time to first content. Power averages GPU readings during generation, excluding the first 1.04 s and last 0.08 s. The energy estimate multiplies that average by the mean token interval.

| Prompt | Server | Prompt tokens/s | Generated tokens/s | GPU W | J/generated token | Request s |
|---|---|---:|---:|---:|---:|---:|
| 8k | Fermion | 1152.1 | 47.92 | 133.6 | 2.79 | 17.480 |
| 8k | Native before | 1155.0 | 38.94 | 146.4 | 3.76 | 19.922 |
| 8k | Native after | 1155.6 | 48.74 | 165.2 | 3.39 | 17.282 |
| 32k | Fermion | 1098.8 | 44.39 | 138.0 | 3.11 | 35.014 |
| 32k | Native before | 1136.9 | 36.43 | 152.3 | 4.18 | 35.291 |
| 32k | Native after | 1138.6 | 44.82 | 169.5 | 3.78 | 33.937 |

Generation now spends less time waiting on the CPU and PCIe. Average GPU power increased and estimated energy per token fell about 10%. A cross-check using differences of the GPU energy counter over the full generation window gave lower absolute readings but similar relative changes. It went from 3.49 to 3.16 J/token at 8k and from 3.86 to 3.50 at 32k. Fermion still used about 18% less energy per generated token. At 8k, peak sampled GPU memory during generation was unchanged at 11192 MiB for native versus 8550 MiB for Fermion. No clock or link settings changed.

Each of the five timed native outputs matched the corresponding pre-change text. With the usual filters generation went from 48.85 to 48.93 tokens/s. Seven interleaved API probes matched the control for text, token count and probability responses, including pre-filter and post-filter scores. Requests for probabilities keep the original result transfers. With different samplers and generated sequences across engines, these small speed leads apply only to the tested prompts.

The sampling test covers the normal chain, a cloned token-only chain and a chain that leaves the final choice to the CPU. The Neutrino verifier preserved 120 serial score digests and passed all 960 token and score comparisons after partial rollback with batch widths 2 through 9. The timed server kept in-slot checkpoints enabled and the separate host prompt cache disabled.

The staged server used `GGML_CUDA_PDL=0` throughout for the mixed CUDA runtime setup. A separate GPU graph test built the gather and its launch check together and used the default launch settings. Contiguous and padded sources matched the CPU reference exactly for 1, 255, 256, 257, 1025 and 200058 indices.

### Sizing KV4 prompt workspace on the RTX 3060

The server used to reserve temporary memory for a batch of 2048 tokens attending to all 101376 positions, even at startup. The measured GPU compute buffer was 1416.68 MiB. The global half-precision attention mask alone has a worst-case size of 396 MiB. Expanding one layer's packed keys and values for prompt attention takes another 396 MiB at full length. These are temporary tensors in the graph, separate from the persistent 816.75 MiB packed cache.

The server now reports the prompt length before the first batch. For native Neutrino KV4 with a single slot and one output, the reservation graph uses the largest prompt seen so far, rounded up to 256 positions. It starts at 256 before the first request. With less than one microbatch of capacity left, it reserves for the full context. The live cache, checkpoint contents, attention extent and microbatch limit are unchanged. The scheduler can grow beyond the estimate. A shorter prompt after a long one reuses the larger allocation. Less free memory at growth time can cause an allocation failure later than startup. Set `LLAMA_NEUTRINO_FULL_RESERVE=1` before launch to reserve for the entire context up front.

**Measurements.** All native runs used the staged SM86 libraries, GPU embeddings, one slot at capacity 101376, batch and microbatch 2048, full-vocabulary sampling at temperature 0.6 then top-p 0.95 and no drafting. In-slot checkpoints stayed enabled. The separate host prompt cache was disabled. The table shows total sampled GPU memory during generation, including the same 358 MiB starting usage. The 8k results average the peaks of two 512-token runs. The 32k case is one 256-token run. Fermion uses its own defaults as above.

| Prompt | Before MiB | After MiB | Saved MiB | Fermion MiB | Native prompt tokens/s before → after | Native generation tokens/s before → after |
|---|---:|---:|---:|---:|---:|---:|
| 257 | 10770 | 9510 | 1260 | 8130 | 331 → 328 | 51.27 → 51.28 |
| 7854 | 11192 | 10430 | 762 | 8550 | 1156 → 1144 | 48.74 → 48.77 |
| 32163 | 11192 | 10588 | 604 | 9082 | 1139 → 1134 | 44.82 → 44.84 |

The compute buffer alone measured 78.17 MiB at initialization and 156.58, 655.32 and 813.42 MiB on the three prompt sizes. The corresponding pinned host buffer at 8k went from 426.49 to 61.14 MiB. The global and local cache allocations remained 816.75 and 480 MiB. First content took 6.865 versus 6.797 s at 8k and 28.362 versus 28.247 s at 32k. These runs show a small prompt cost and no material change in generation speed. In a separate edit test, short requests ran after the 32k prompt and retained the 813.42 MiB compute allocation.

**Alternatives.** Deferring all prompt allocations until each individual batch needed them reduced workspace but required repeated growth. The 32k prompt took 29.370 s to first content. Moving the 879.16 MiB BF16 input table to the host in this version reduced usage another 878 MiB to 9552 MiB at 8k and 9708 MiB at 32k. Prompt rates fell from 1130 to 1107 and from 1095 to 1074 tokens/s respectively on PCIe Gen3 x1. The host placement test used the per-batch version, so those numbers do not predict the combined result with the final reservation policy. The embedding placement default is unchanged.

**Remaining memory.** At 8k the in-slot snapshots used 499.36 MiB for one short and three full checkpoints. The two latest snapshots were two tokens apart. They are separate restore points. The rolling cache reserves 320 MiB more than Fermion’s main local array to allow for a 2048-token prompt batch. The aligned expert streams occupy 4041.74 MiB by calculation from each expert’s actual bit rate, including 140.37 MiB for alignment and wraparound data. These components do not explain the entire difference. The Fermion tensor inventory does not include every compiled allocation.

**Replay.** In the edit test before the near-capacity adjustment, seven responses matched the control text byte for byte, including both 8k seeds and separate fresh and cached runs of the edited prompt. The cached edit reused 8062 tokens on both builds. It took 1.222 s to first content versus 1.194 s before the change. On both builds the cached and fresh versions of the edited answer differed after 155 characters. Each version matched its respective control and retrieved the updated identifier. This test checks for a change in behavior across builds.

The final build reproduced all four short benchmark responses. A 99613-token prompt reused 30 tokens and grew the GPU compute buffer to 1416.68 MiB. Total sampled usage reached 11192 MiB. Extending to 100661 tokens and returning to the original prompt each restored 99609 tokens. The original 128-token answer returned byte for byte. All three responses matched the earlier version that reserved only to the next 256 positions. With that version the extension grew the workspace by just 8.01 MiB but took 253.73 ms to reserve. Planning the last microbatch up front reduced this to 16.67 ms and time to first content from 2.209 s to 1.959 s in one paired run. Returning to the original took 0.279 s.

The long replay check now accepts an explicit nonzero sampling policy with a fixed seed. It still checks that both follow-ups reuse cached tokens and that returning to the original prompt reproduces the initial answer.

```sh
python3 tools/neutrino-native/bench_long.py "$NATIVE_URL" --check-replay --sampling matched --seed 20261227 --max-tokens 128
```

### Sharing unchanged sliding-window rows between GPU checkpoints

At 7854 tokens the server saves checkpoints at 7850 and 7852. Each includes the 1024 most recent local keys and values across 40 layers. Each row uses 2048 bytes for the key and another 2048 for the value per layer. Only two new rows per layer are needed in the second checkpoint. The 1022 unchanged rows account for 159.6875 MiB.

A single-stream Neutrino cache now records which physical rows have received writes since the last full GPU checkpoint. A later checkpoint can reference untouched ranges in that immutable allocation. New rows and the recurrent state always get private storage. A restore discards the old index. Restoring a full GPU checkpoint rebuilds it from the actual destination rows. Clearing, shifting and stream copying invalidate the index. Tentative writes also mark the rows as changed. Neither sequence length nor a token match suffices to share a row.

Both restore points retain their own metadata. Export reconstructs the original byte layout and a restore can target different physical ranges. The second checkpoint owns a reference to the first allocation, so evicting the first checkpoint leaves the second usable. A shared checkpoint cannot be the source of another shared checkpoint. The original memory stays allocated until both references are gone. The code only shares when the private payload fits in a quarter of the logical size and the source allocation is no larger than the new checkpoint. The host budget and eviction policy still use the full size.

Set `LLAMA_NEUTRINO_GPU_CHECKPOINTS=full` to keep independent GPU allocations. The existing `check` mode compares each export with CPU serialization and deliberately transfers data over PCIe. Exclude that mode from timings. In a diagnostic run before adding reuse after restore, 17 exports matched across 2,013,740,324 bytes.

The standalone test checks a growing window, a pair that straddles the end of a 1536-cell ring, and a wrapped pair. It compares each exported and restored snapshot to the original bytes, then restores the original prefix and writes two different tokens to the same rows. It frees the original checkpoint, clears the live state and verifies both branches again.

```sh
cmake --build build-neutrino --target test-neutrino-snapshots
LLAMA_NEUTRINO_KV4=1 build-neutrino/bin/test-neutrino-snapshots "$MODEL"
```

The test passed at 253, 1535 and 1920 tokens. Each two-token branch allocation measured 3.969 MiB in each case. Its logical size was 43.505 MiB for the first pair and 163.670 MiB for the other two.

**RTX 3060 measurements.** The server used the staged SM86 libraries and the same settings as the previous workspace test, including temperature 0.6, top-p 0.95, GPU embeddings, one slot at capacity 101376, in-slot checkpoints enabled, host prompt cache disabled and no draft. The default comparison uses batch and microbatch 2048. The 8k result averages two seeded requests of 512 generated tokens. The 32k result uses one 256-token response. Memory is total sampled GPU usage during generation in MiB. Prompt rate uses time to first content.

| Prompt | Before MiB | Shared MiB | Fermion MiB | Prompt tokens/s before → shared | Generated tokens/s before → shared |
|---|---:|---:|---:|---:|---:|
| 257 | 9510 | 9470 | 8130 | 328 → 328 | 51.28 → 51.04 |
| 7854 | 10430 | 10270 | 8550 | 1144 → 1147 | 48.77 → 48.80 |
| 32163 | 10588 | 10428 | 9082 | 1134 → 1134 | 44.84 → 44.96 |

All seven short and medium outputs matched the control, including the cached and fresh versions of an edited question. An exact repeat of the 9114-token prompt restored the shared checkpoint at 9112 and reproduced the answer in 0.078 s to first content. A different edit reused 8062 tokens and briefly reached 10588 MiB before settling at 10428 MiB.

With a 99613-token request, extending to 100661 and returning to the original, all three outputs matched the prior implementation. The two follow-ups each restored 99609 tokens. An early version saved 160 MiB during the first response but lost the saving on return because it did not rebuild the row index after restore. The final implementation used 11032 MiB during the first and returning responses. The extension still reached 11192 MiB. Its checkpoint at 100657 was evicted before the capture at 100659. The two surviving older windows did not overlap enough to share. Time to first content was 104.456, 1.959 and 0.280 s respectively.

**Smaller sliding windows.** The server must retain 1024 preceding tokens while processing a complete microbatch. The standard ring stores 3072 positions across 40 layers. The following experiments used the initial sharing implementation before tracking the rows of restored checkpoints. Each row for a smaller batch is a single seeded run.

| Batch / microbatch | Window MiB | 8k workspace MiB | 8k total MiB | 32k total MiB | 8k prompt tokens/s | 32k prompt tokens/s |
|---|---:|---:|---:|---:|---:|---:|
| 2048 / 2048 | 480 | 655 | 10270 | 10428 | 1147 | 1134 |
| 1536 / 1536 | 400 | 490 | 10024 | 10220 | 1095 | 1110 |
| 2048 / 1024 | 320 | 326 | 9774 | 9948 | 1041 | 1043 |

Both smaller configurations returned the required identifiers but changed the sampled text. They changed the order of attention reductions, prompt segmentation and intermediate checkpoint positions. The default batch settings remain unchanged.

**Why the smaller batch slowed down.** A separate CUDA trace used the same 8066-token prompt on all three runs. The last row is a diagnostic build that retains the large local ring at a smaller microbatch. Times cover request submission to first content. GPU busy time counts overlapping activities once. Kernel columns sum the activity durations. These traces had no reported dropped records.

| Microbatch | Local positions | First content ms | GPU busy ms | Packed experts ms | FP16 attention ms | Dense products ms | Host uploads ms |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2048 | 3072 | 7081 | 6738 | 3219 | 906 | 1152 | 11 |
| 1024 | 2048 | 7693 | 7398 | 3940 | 770 | 1204 | 9 |
| 1024 | 3072 | 7799 | 7487 | 3945 | 850 | 1205 | 11 |

With half as many tokens per batch, fewer tokens share each expert’s weights. The largest group drops from 192 to 128 routes and the 32-route kernels alone increase from 527 to 1121 ms. The packed expert family adds 721 ms. FP16 attention saves 136 ms. Restoring the large ring at fixed microbatch adds 80 ms of attention and only 5 ms of expert work. All three retrieved the identifier. The two normal configurations matched their respective untraced answers. The forced ring changed the sampled text. This control isolates the cost of smaller batches at 8k and does not measure the 300k split.

### Neutrino-2 at 321536 positions on a 12 GiB RTX 3060

The server used to allocate the requested cache and then cap the slot at the training length of 131072. The first 299867-token request returned HTTP 400. An explicit larger context now works on a single native Neutrino target slot without speculative decoding. Limits from the actual allocation and an explicit per-slot cap still apply. The model metadata stays unchanged. Successful retrieval in this test does not establish accuracy on arbitrary inputs beyond 131072 positions.

The Fermion 0.3.29 comparison server reported 321536 positions, temperature 0.6, one slot and drafting off. In the comparison process the command used `--ctx 321536 --kv compact --parallel 1 --no-spec`. Its status endpoint reported 2884108288 bytes of KV. The tensor inventory accounts for exactly 2750.50 MiB. Both implementations reserve the same global cache of 2590.50 MiB. Each token uses 8 layers × 2 tensors × 8 heads × (64 packed bytes + 2 scale bytes) = 8448 bytes. For the local layers Fermion has 160 MiB of BF16 tensors. Native uses 240 MiB of FP16 at microbatch 512 and 480 MiB at 2048. These are main arrays. Fermion also has allocations outside the tensor inventory.

One of Fermion’s two BF16 vocabulary tables (200058 × 2304, 879.16 MiB each) is mapped host memory according to the CUDA driver, although both are visible to CUDA. The long native test likewise kept the input table on the host. At startup Fermion had 48 GPU allocations whose sizes exactly matched the 48 expert payloads calculated from the weight file, totaling 3901.37 MiB. The aligned native format uses 4041.74 MiB. At 8k with the smaller 101376-token capacity, GPU embedding placement, expert layout and main local arrays account for 879.16 + 140.37 + 320 MiB of the 1720 MiB difference. The remaining 380 MiB is a net difference including temporary buffers, checkpoints and allocator overhead. These figures cannot be applied directly to a 300k request.

For the long native run, keep the input embeddings on the host, reserve the entire workspace at startup to avoid a late allocation failure, and limit expert scratch to the physical batch size. The separate host prompt cache is off. In-slot checkpoints remain enabled with the normal fallback to host memory. The staged build also set `GGML_CUDA_PDL=0` for the installed CUDA runtimes.

```sh
LLAMA_NEUTRINO_KV4=1 LLAMA_NEUTRINO_DECODE=int8 LLAMA_NEUTRINO_FULL_RESERVE=1 \
LLAMA_NEUTRINO_EXPERT_BATCH=512 GGML_CUDA_PACK_KQ_MASK=1 GGML_CUDA_PDL=0 \
llama-server -m "$MODEL" --alias neutrino-2 -ngl 99 -np 1 -c 321536 -b 2048 -ub 512 \
    --cache-ram 0 --no-checkpoint-recurrent-prev --backend-sampling \
    --no-context-shift --timeout 2500 --jinja --fit off --no-warmup --no-ui
python3 tools/neutrino-native/bench_long.py "$NATIVE_URL" --replay-length 300000 \
    --cold-start --check-replay --sampling matched --seed 20261227 --max-tokens 64
```

**Measured on the same GPU.** Each server processed short requests and a 32k prompt before the three requests below. The first long request reported zero cached tokens on both. The benchmark inserted one identifier 18% of the way through the records, then appended a correction inside the same user message and finally sent the original message again. Both returned the right identifier in all three cases and each reproduced its own original 64-token answer. Native used temperature 0.6 followed by top-p 0.95 and Fermion used its defaults. The inputs were identical text. Chat formatting added one token on native.

| Request | Native / Fermion prompt tokens | Native / Fermion reused tokens | Native / Fermion seconds to first content | Native / Fermion output tokens/s |
|---|---:|---:|---:|---:|
| Original | 299867 / 299866 | 0 / 0 | 579.65 / 470.57 | 23.96 / 24.37 |
| Edited | 300918 / 300917 | 299863 / 0 | 5.09 / 471.46 | 23.92 / 24.28 |
| Original again | 299867 / 299866 | 299863 / 0 | 1.12 / 469.06 | 23.97 / 24.33 |

Fermion reported a cold cache on both follow-ups, failing the replay check for this edit pattern. This says little about appending a new chat turn. The server still had 32162-position packed tensors after the last request. The inventory does not establish a general reuse limit. Native restored the same 163.67 MiB checkpoint twice. With less than 1 GiB free, the existing memory guard kept these checkpoints in host memory. The two restores took about 230 ms each on PCIe Gen3 ×1. Sharing GPU checkpoints did not produce the 300k result.

| Total sampled GPU memory | Native MiB | Fermion MiB | Native minus Fermion MiB |
|---|---:|---:|---:|
| Peak during first 300k prompt | 11536 | 12018 | −482 |
| Generating after that prompt | 11528 | 10478 | +1050 |

The starting usage was 358 MiB. GPU samples were about 145 ms apart and can miss shorter peaks. Fermion released 1540 MiB between peak and generation. Native retained its 1725.80 MiB compute allocation. At full capacity, expanding one layer of packed keys and values to FP16 takes 1256 MiB and the 512-row FP16 attention mask takes 314 MiB. Single-token decode reads packed keys and values directly. Reducing the reserved prompt buffers could improve generation memory, but shrinking and growing them on edits could cost latency.

Prompt processing averaged 517 versus 637 tokens/s. Within the first and last 50k tokens, native prompt throughput fell from about 772 to 381 tokens/s. GPU activity stayed above 98% and the memory controller busy fraction rose from 37% to 62%. The next measurement should separate long attention from unpacking and mask preparation. These counters alone cannot attribute the 109 s difference. This was a single run per engine with GPU memory polling and CUDA allocation tracing on Fermion. It cannot resolve a small generation speed difference reliably.

### Compute causal visibility from positions on the RTX 3060

In the long-context profile, eligible global prompt layers use the existing
list of key and query positions. Empty cells and cells owned by another
sequence have position -1. A key contributes only if its position is nonnegative
and no greater than the query position. This also handles holes and out-of-order
physical slots after a restore. A complete tile can use the final relative-bias
bin without individual comparisons only if it has no empty cells and all its
keys are sufficiently far behind every query in that warp.

This avoids allocating and transferring the dense global attention mask.
The local window, cache representation and single-token generation path are
unchanged. The optimization requires a single visible SM86 CUDA GPU, a
single causal Neutrino-2 slot, KV4, compact relative positions, FlashAttention
and no draft taps. The standard path remains available for other shapes,
including batches below 64 queries. Set `LLAMA_NEUTRINO_CAUSAL=0` for a dense-mask comparison.

Build and run the standalone comparison on the supported device. It checks
14 shapes and layouts against the explicit mask, including partial tiles,
shuffled positions and missing cells. The outputs must be bitwise identical.

```sh
cmake --build build-neutrino --target test-neutrino-long-attn
build-neutrino/bin/test-neutrino-long-attn --causal
```

To repeat the large-context measurement, start the server with the
[README command](../../README.md#start-the-openai-compatible-api) and run
the following in a second terminal.

```sh
NATIVE_URL=http://127.0.0.1:8080
python3 tools/neutrino-native/bench_long.py "$NATIVE_URL" --replay-length 300000 \
    --cold-start --check-replay --sampling matched --seed 20261227 --max-tokens 64
```

The expert buffer accepts limits of 512, 1024 or 2048 tokens. The last
option handles a 1536-token batch without splitting the work. Changing the
batch can change the order of reductions, sampled text and checkpoint positions.

**Measured on the RTX 3060 12 GB, 321536 positions.** The server used
the staged SM86 libraries. Rates divide fresh prompt tokens by seconds
to first content. Peak includes other GPU usage (358 MiB at startup).
These are individual runs, with about 145 ms between GPU samples. The
previous Fermion 0.3.29 comparison also had allocation tracing enabled.

| Prompt configuration | 8k prompt (tokens/s) | 32k prompt (tokens/s) | 300k prompt (tokens/s) | Peak MiB in tested requests |
|---|---:|---:|---:|---:|
| Dense mask, 512 | 732 | 777 | 517 | 11536 |
| Positions, 512 | 728 | untested | untested | 11238 |
| Positions, 1024 | 933 | 1003 | untested | 11508 |
| Positions, 1536 | 978 | 1073 | 704 | 11844 |
| Fermion | 1149 | 1098 | 637 | 12018 |

The shorter native prompts contained 7854 and 32163 input
tokens. Fermion counted one fewer input token. The 512 and 1024 trials
used batch 2048 and an expert limit equal to the microbatch size.

At fixed microbatch 512, the GPU compute reservation fell from 1725.80 to
1411.80 MiB. The 257- and 7854-token responses matched the reference
byte for byte. The smaller mask alone did not improve the 8k timing.
With microbatch 1536, the compute reservation was 1723.95 MiB, the local
window grew from 240 to 400 MiB, and the expert buffers grew. The dense
global mask would have occupied 942 MiB at that size.

The 299867-token cold prompt took 425.95 seconds to first content
(previously 579.65, Fermion 470.57). Generation reached 24.01 tokens/s
and used 11830 MiB, versus 23.96 and 11528 before, and 24.37 and 10478
for Fermion. The two follow-ups restored 299863 tokens and took 3.94
and 1.06 seconds to first content. All three identifier checks passed.
Returning to the original prompt reproduced its 64-token answer byte for
byte. The explanations differed across batch sizes. This test covers one
edit pattern and does not establish accuracy on arbitrary long prompts.
