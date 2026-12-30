# Glimmer mixed prompt and streaming tests

## What blocked the stream

The server puts sampled and draft rows in a logical batch first. The original loop then lets the first eligible prompt take all remaining rows. The client waits for the entire batch to run before it gets the verified output. Four verification rows plus 2,044 new prompt rows reproduced the multi-second stalls. Running smaller physical chunks alone would still leave the client waiting. A second issue is the fixed traversal order. A prompt in a later slot can get no rows for several iterations. Reversing arrival order reproduced that effect.

Short suffixes also have to cross checkpoint boundaries. In the late-arrival test the first pass ended four tokens before the end. Adding a large neighboring prompt to each pass charged nearly a full batch twice. The original incident also showed a two-token split. User-message boundaries, prefix boundaries and explicit anchors can all stop the text loop. The counters from the incident do not identify which one applied. All live checks used service health and numeric slot status only.

## Fix and scope

Set `LLAMA_SERVER_PREFILL_BUDGET=128` at server startup to try the measured compromise. Zero or unset keeps the previous admission policy. The setting controls prompt rows per logical batch, not elapsed time.

- `tools/server/server-context.cpp` counts compatible, independent, splittable causal text prompts after the server adds the actual draft and generation rows. A single prompt without generation keeps the full batch. Special packing, preemption, dependent prompts, media and adapter cases retain the old path.
- `tools/server/server-prefill-plan.h` divides the available prompt rows and rotates the remainder. With two prompts and four verification rows, a 128-row budget gives each prompt 64 rows. A one-row budget alternates between them.
- With no decoder, two long prompts normally get 1,024 rows each. If a new request arrives or a short tail is waiting, long competitors get at most the configured budget each. Cache lookup precedes the final length check. The original checkpoint offsets and batch settings remain intact.
- A separate response fix fills in the assigned slot on partial events. It previously defaulted to `-1` while the final event had the correct number.

This policy cannot interrupt a batch already executing. It may leave unused capacity when a prompt stops at a boundary. A large number of slots, incompatible tasks or a saturated generation batch needs separate evaluation. The tests do not establish numerical equivalence across different batch shapes.

## Measurements

The first suite used one trial per case on the same V100 and RTX 2080 Ti, tensor split 1:1, three 524,288-token slots, shared Q8 cache, 2,048 logical and physical rows, DFlash up to three drafts. Baseline source `e44515e78`. A private instrumented build switched policies between trials. All requests used generated token IDs or synthetic Python code, seed 42, temperature 1 and fixed output lengths. No request text was retained in the measurements.

The streaming request generated 96 tokens. The cold 8,192-token request started after at least eight output tokens. Rates below cover the overlapping verification rounds only. End-to-end time counts both requests from the first submission. The alternate probe inserts a generation-only round between mixed batches. It is an experiment outside the shipped policy.

| Context / budget | Output tok/s | Input tok/s | SSE p50 / p95 / p99 / max gap, ms | Mixed rounds | Both done, s |
|---|---:|---:|---:|---:|---:|
| 77.7k / original | 2.98 | 1018 | 0.06 / 1957.98 / 2086.13 / 2086.13 | 6 | 8.98 |
| 77.7k / 128 | 15.85 | 513 | 0.05 / 246.86 / 270.74 / 270.74 | 21 | 11.11 |
| 77.7k / 64 | 18.37 | 297 | 0.06 / 228.95 / 235.11 / 235.11 | 21 | 11.76 |
| 77.7k / 256 | 9.75 | 632 | 0.06 / 409.26 / 411.42 / 411.42 | 21 | 11.97 |
| 77.7k / 512 | 6.59 | 794 | 0.06 / 705.23 / 721.13 / 721.13 | 17 | 10.92 |
| 77.7k / 128 + alternate | 23.71 | 402 | 0.05 / 265.15 / 274.01 / 274.01 | 11 | 10.65 |
| triple 0 | 2.60 | 998 | 0.04 / 2096.27 / 2117.05 / 2117.05 | 8 | 13.22 |
| triple 128 | 15.35 | 497 | 0.06 / 269.63 / 278.26 / 278.26 | 21 | 15.76 |
| 200k / 128 | 12.57 | 407 | 0.06 / 315.92 / 336.34 / 336.34 | 21 | 14.24 |
| 200k / original | 2.48 | 847 | 0.05 / 2298.56 / 2958.34 / 2958.34 | 6 | 10.77 |
| 200k / 64 | 15.46 | 250 | 0.06 / 255.39 / 280.14 / 280.14 | 21 | 14.28 |

The very small median event gap reflects several tokens released together. The maximum and p95 show the pauses between bursts. The baseline has few mixed iterations, so these percentiles describe this run only. The generated code is unusually predictable. Actual output rates will depend on draft acceptance and context length.

| Case | Output rows | Mixed batch call median / p95, ms | Between calls median / p95, ms | Draft acceptance, full request |
|---|---:|---:|---:|---:|
| 77.7k / original | 24 | 1818.85 / 1990.07 | 8.61 / 97.08 | 71 / 71 |
| 77.7k / 128 | 83 | 236.79 / 259.94 | 6.63 / 8.07 | 71 / 71 |
| 77.7k / 64 | 83 | 199.92 / 221.67 | 6.67 / 6.69 | 71 / 71 |
| 77.7k / 256 | 83 | 397.38 / 402.67 | 6.67 / 6.8 | 71 / 71 |
| 77.7k / 512 | 68 | 600.18 / 615.88 | 6.78 / 122.87 | 71 / 71 |
| 77.7k / 128 + alternate | 83 | 256.88 / 258.5 | 6.63 / 6.7 | 71 / 71 |
| triple 0 | 32 | 1859.58 / 2022.94 | 92.71 / 106.91 | 71 / 71 |
| triple 128 | 83 | 238.41 / 261.76 | 6.68 / 8.15 | 71 / 71 |
| 200k / 128 | 83 | 303.76 / 322.87 | 7.08 / 7.23 | 71 / 71 |
| 200k / original | 24 | 1991.14 / 2856.63 | 7.85 / 102.04 | 71 / 71 |
| 200k / 64 | 83 | 246.52 / 258.47 | 7.13 / 7.24 | 71 / 71 |

Times cover the host call to decode, including any waits inside it. The gap runs from post-processing completion to the next decode call. These are wall times, not GPU kernel timings. The alternate probe includes generation-only calls in its gaps.

## Per-request results

Queue includes transport, scheduling and cache preparation up to first row admission. First progress ends after the first batch completes. Worst step measures the longest time from submission or previous progress to a completed prompt batch. TTFT is time to first streamed token. Input rate includes all waiting. Output rate spans the first to last token of the entire response. A single output token has no measurable generation interval.

| Trial | Slot | Cached | New | Queue s | First progress s | Worst step s | TTFT s | Input tok/s | Output tok/s | Trial total s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| prime | 0 | 0 | 77683 | 0.037 | 8.620 | 8.620 | 70.180 | 1106.9 | - | 70.19 |
| cold | 2 | 0 | 8192 | 0.013 | 1.883 | 2.055 | 7.972 | 1027.5 | - | 7.97 |
| suffix | 0 | 77683 | 548 | 0.056 | 0.766 | 0.766 | 0.919 | 596.2 | 28.96 | 1.45 |
| solo | 0 | 77678 | 5 | 0.070 | 0.204 | 0.204 | 0.355 | 14.1 | 101.76 | 1.29 |
| 77.7k / original | 0 | 77682 | 1 | 0.029 | 0.178 | 0.178 | 0.178 | 5.6 | 10.81 | 8.98 |
| 77.7k / original | 2 | 0 | 8192 | 0.048 | 1.868 | 2.086 | 8.086 | 1013.2 | - | 8.98 |
| 77.7k / 128 | 0 | 77681 | 2 | 0.074 | 0.225 | 0.225 | 0.225 | 8.9 | 17.67 | 11.11 |
| 77.7k / 128 | 2 | 0 | 8192 | 0.046 | 0.306 | 2.063 | 10.779 | 760.0 | - | 11.11 |
| 77.7k / 64 | 0 | 77681 | 2 | 0.097 | 0.269 | 0.269 | 0.269 | 7.4 | 20.39 | 11.76 |
| 77.7k / 64 | 2 | 0 | 8192 | 0.048 | 0.271 | 2.059 | 11.386 | 719.5 | - | 11.76 |
| 77.7k / 256 | 0 | 77681 | 2 | 0.099 | 0.273 | 0.273 | 0.273 | 7.3 | 10.98 | 11.97 |
| 77.7k / 256 | 2 | 0 | 8192 | 0.048 | 0.443 | 2.066 | 11.592 | 706.7 | - | 11.97 |
| 77.7k / 512 | 0 | 77681 | 2 | 0.094 | 0.264 | 0.264 | 0.265 | 7.6 | 8.92 | 10.92 |
| 77.7k / 512 | 2 | 0 | 8192 | 0.048 | 0.630 | 0.721 | 10.358 | 790.9 | - | 10.92 |
| 77.7k / 128 + alternate | 0 | 77681 | 2 | 0.096 | 0.268 | 0.268 | 0.268 | 7.5 | 26.11 | 10.65 |
| 77.7k / 128 + alternate | 2 | 0 | 8192 | 0.050 | 0.310 | 2.070 | 10.280 | 796.9 | - | 10.65 |
| late 0 | 2 | 0 | 8192 | 0.017 | 1.842 | 2.065 | 8.857 | 924.9 | - | 8.97 |
| late 0 | 0 | 77681 | 550 | 1.580 | 3.599 | 3.599 | 5.661 | 97.2 | 2.34 | 8.97 |
| late 128 | 2 | 0 | 8192 | 0.022 | 1.857 | 2.072 | 9.530 | 859.6 | - | 9.53 |
| late 128 | 0 | 77683 | 548 | 1.551 | 2.385 | 2.385 | 2.749 | 199.4 | 6.57 | 9.53 |
| pair 1 0 | 1 | 0 | 6144 | 0.012 | 1.955 | 2.058 | 8.034 | 764.8 | - | 12.24 |
| pair 1 0 | 2 | 0 | 6144 | 3.797 | 5.764 | 5.764 | 11.991 | 512.4 | - | 12.24 |
| pair 2 0 | 2 | 0 | 6144 | 0.019 | 1.914 | 5.864 | 12.112 | 507.3 | - | 12.11 |
| pair 2 0 | 1 | 0 | 6144 | 1.667 | 3.498 | 3.498 | 9.614 | 639.1 | - | 12.11 |
| triple 0 | 0 | 77682 | 1 | 0.069 | 0.218 | 0.218 | 0.219 | 4.6 | 7.31 | 13.22 |
| triple 0 | 1 | 0 | 6144 | 0.048 | 1.894 | 2.096 | 9.940 | 618.1 | - | 13.22 |
| triple 0 | 2 | 0 | 6144 | 3.742 | 5.604 | 5.604 | 12.198 | 503.7 | - | 13.22 |
| pair 1 128 | 1 | 0 | 6144 | 0.015 | 1.905 | 2.077 | 9.695 | 633.7 | - | 12.64 |
| pair 1 128 | 2 | 0 | 6144 | 1.659 | 2.019 | 2.107 | 12.386 | 496.0 | - | 12.64 |
| pair 2 128 | 2 | 0 | 6144 | 0.017 | 1.904 | 2.100 | 9.686 | 634.3 | - | 12.64 |
| pair 2 128 | 1 | 0 | 6144 | 1.658 | 2.017 | 2.122 | 12.392 | 495.8 | - | 12.64 |
| triple 128 | 0 | 77682 | 1 | 0.071 | 0.227 | 0.227 | 0.227 | 4.4 | 17.12 | 15.76 |
| triple 128 | 1 | 0 | 6144 | 0.048 | 0.315 | 2.218 | 15.428 | 398.2 | - | 15.76 |
| triple 128 | 2 | 0 | 6144 | 0.176 | 0.439 | 2.218 | 15.277 | 402.2 | - | 15.76 |
| longprime | 0 | 77778 | 122222 | 0.098 | 2.107 | 3.009 | 148.824 | 821.2 | - | 148.84 |
| longsolo | 0 | 199999 | 1 | 0.088 | 0.300 | 0.300 | 0.301 | 3.3 | 92.71 | 1.34 |
| 200k / 128 | 0 | 199999 | 1 | 0.091 | 0.303 | 0.303 | 0.304 | 3.3 | 14.06 | 14.24 |
| 200k / 128 | 2 | 0 | 8192 | 0.052 | 0.376 | 3.008 | 13.823 | 592.6 | - | 14.24 |
| 200k / original | 0 | 199998 | 2 | 0.102 | 0.276 | 0.276 | 0.276 | 7.2 | 9.07 | 10.77 |
| 200k / original | 2 | 0 | 8192 | 0.053 | 2.045 | 2.958 | 9.712 | 843.5 | - | 10.77 |
| 200k / 64 | 0 | 199998 | 2 | 0.115 | 0.292 | 0.292 | 0.292 | 6.8 | 17.22 | 14.28 |
| 200k / 64 | 2 | 0 | 8192 | 0.052 | 0.312 | 2.977 | 13.884 | 590.0 | - | 14.28 |

Pair names give the first slot and the budget. The second prompt arrived 250 ms later. With a decoder, the two cold prompts arrived 150 ms apart. Late suffixes arrived 300 ms after the cold prompt. The baseline reprocessed two extra tokens on the late suffix, so the comparison is approximate. In the 77.7k stream tests, cache reuse differed by one token before overlap began.

| Late suffix | Prompt splits | First batch completion to first output, s |
|---|---|---:|
| late 0 | 546 + 4 | 2.062 |
| late 128 | 544 + 4 | 0.364 |

## GPU samples

Approximate one-second sampling during the synthetic workload. Values are observed peaks, not allocation limits. Clock and power vary with the two GPUs' division of work.

| GPU | Peak allocation MiB | Peak watts | Median clock MHz | Peak temperature °C |
|---|---:|---:|---:|---:|
| RTX 2080 Ti | 21514 | 279.3 | 1755 | 62 |
| V100 | 29891 | 303.5 | 1410 | 84 |

## Checks and next validation

The component suite passed 1,775 assertions. A separate quota check exercised 2,048 count and budget combinations. Synthetic CPU tests verified slot IDs, three simultaneous requests and a one-row budget. Trace checks reconciled per-slot prompt totals with the server and checked mixed limits on every observed round.

Before making this a default, repeat each policy in shuffled order with the same cache snapshot and less predictable synthetic inputs. Include a cold prompt that grows beyond 200k while the decoder is already at 200k. Measure a long continuous overlap and repeated arrivals, then test checkpoint restoration and task cancellation. Use a GPU timeline to separate target and draft computation, transfers and synchronization if the short-batch cost remains high.

## Which operations can two slots share?

A second, separate synthetic test used 32,768 tokens per warm slot. Both slots used distinct sections of the same generated code fixture. Each decoder returned 256 tokens with 191 accepted drafts. All seven two-decoder trials had identical output token sequences per slot. The single-decoder comparison left the second prefix resident.

The server already batches compatible requests in the target forward pass. DFlash2 also builds one batch for drafting in `common/speculative.cpp`. The two independent histories still need separate attention masks, sampling, random state and rollback. Do not copy a cache between slots based on length. Exact shared prefixes are a different optimization. They require a matching token prefix and compatible model state.

### Two generators

The original mask builder took a shortcut only if one sequence owned the entire dense prefix. The new path expands the existing per-sequence bitmap once per contiguous group of query rows, then masks future positions for each query independently. It covers ordinary causal batches of up to eight rows. It retains the full scan for unsupported layouts and deep edits. This avoids scanning all other slots without assuming that their keys are adjacent. The single-sequence dense path still fills each row directly.

| Variant | Median 8-row iteration, ms | Median dense mask build, µs | Median draft update, µs | Combined output during overlap, tok/s |
|---|---:|---:|---:|---:|
| Original | 67.14 / 67.26 | 355 / 356 | 1,234 / 1,256 | 117.8 / 118.0 |
| Bitmap masks | 66.89 / 67.03 | 87 / 89 | 1,207 / 1,195 | 118.6 / 118.1 |
| Bitmap masks and combined draft update | 66.62 / 66.72 | 86 / 86 | 963 / 968 | 119.2 / 119.0 |

The single decoder generated 106.6 tok/s over its steady interval. Two decoders increased total throughput by about 11%, with about 59 tok/s each. The two small CPU and submission savings do not explain why a 36.6 ms single-slot round grows to roughly 67 ms. The target call accounts for most of the elapsed time. The table shows two trials per variant. Differences under 1% need more repetitions.

An independent comparison against full mask construction at 200,000 total cached positions reduced the median for eight half-precision rows from 743 to 97 µs. A single dense four-row call measured 32.5 vs 32.7 µs after retaining direct fills for dense histories. These are isolated CPU times. GPU trials used the same multi-slot path before that single-slot refinement. The final clean build passed 85 server tests and the indexed cache differential test, including shared, partial, missing and reordered keys.

### Prompt processing with generation, and two prompts

The draft model receives target features after each target batch. The current implementation submits those rows separately per slot. A test-only change grouped them into one device-side submission while retaining row indices and slot IDs.

| Traffic | Original update | Combined update | Both requests done, original / combined |
|---|---:|---:|---:|
| 128 input and four verification rows | 5.58 ms | 4.50 ms | 9.19 / 9.24 s |
| Two prompts, full 2,048-row rounds | 55.58 ms | 50.74 ms | 10.95 / 10.80 s |

The mixed trial used a cold 6,144-token input alongside 96 output tokens. The two-prompt trial used 6,144 new tokens each. The first pair started together but the second pair started staggered, so the latter comparison cannot isolate submission cost. One sampled output differed on the cold request in both types of test. The mixed request had the same prompt splits, but a sampled token alone cannot identify the cause. The combined draft update was excluded. Validate deterministic logits, cache positions and rejection paths before reconsidering it.

### Largest remaining opportunity

The startup probe disabled Flash Attention over selected K/V rows for both target and draft. The CUDA dispatch in `ggml/src/ggml-cuda/fattn.cu` requires Turing or later for that route. The V100 is Volta. In the two-generator trace, each dense mask spanned about 66,000 columns for two independent 32k histories. Equal-length query groups could use separate lists of roughly 33,000 keys each. This would reduce the mask width, but the timing benefit is unknown. A masked GPU kernel may already skip some blocks.

The smallest next experiment is to time just the dense attention layers at four and eight query rows with one versus two disjoint histories. Compare the current mask with exact per-slot key lists, holding visible keys and generated logits fixed. Measure gather and communication cost as well as the attention call. Unequal prompt and generation groups require separate handling. Simply forcing the unsupported kernel is unsafe.

## Direct Q8 attention for parallel generation

A four-row verification used a fast kernel that converted cached keys and values as it read each tile. Adding a second four-row decoder sent the eight-row batch down a path that converted the whole prefix to FP16 first. The revised dispatch in `ggml/src/ggml-cuda/fattn-mma-f16.cuh` keeps the fast path for 4 through 16 rows. It retains the existing four-row tile on Turing and four- or eight-row tile on Volta. Using four-row tiles on Volta for eight queries changed the numerical results, so that variant was rejected.

The new cases require CUDA sm70 or sm75 with matching compiled code, 128-wide keys and values, 16 local query heads per single K/V head, the existing Q8 layout, at least 65,536 aligned cached positions, and the original mask and bias restrictions. No additional setting is required. The scheduler budget described above is independent. Large prompt batches and four-row decoding retain their prior dispatch.

### Operation timings

Median microseconds per attention call on a single tensor-parallel shard with 200,192 cache positions. Each four-query group could read its own contiguous range. The two GPU timings overlap and should not be added.

| Queries | V100 original | V100 revised | 2080 Ti original | 2080 Ti revised |
|---:|---:|---:|---:|---:|
| 4 | 250.00 | 250.07 | 229.55 | 229.82 |
| 8 | 541.30 | 372.27 | 708.99 | 437.79 |
| 12 | 828.93 | 688.07 | 879.58 | 660.59 |
| 16 | 831.72 | 689.00 | 1,045.06 | 870.28 |

The isolated comparison checked 3 through 17 queries, 65,280, 65,536 and 200,192 cache positions, and three mask layouts on each GPU. All 270 outputs were byte-identical to the previous implementation. The layouts covered dense causal prefixes, separate ranges and interleaved chunks. The growth in repeated conversions per tile made larger batches slower in a separate sweep, so the change stops at 16 rows.

### Two simultaneous responses

The benchmark used two distinct synthetic code prefixes and 256 output tokens per slot. The comparison used the same loaded server, temperature 1, seed 42, and three runs per variant in order A B B A B A. A diagnostic switch chose the original or revised attention dispatch between requests. The server had three available slots and two were active. The reported medians cover aggregate output within the overlapping interval after trimming 200 ms at each end. Burst gaps exclude intervals under 5 ms within a burst. Wall time includes admission and both full responses.

| Cached context per slot | Original tok/s | Revised tok/s | Gain | Median burst gap, ms | Wall time, s |
|---:|---:|---:|---:|---:|---:|
| 32,768 | 119.79 | 122.04 | 1.9% | 66.69 → 65.61 | 4.668 → 4.595 |
| 100,000 | 106.72 | 112.22 | 5.1% | 73.90 → 70.56 | 5.242 → 5.005 |

This is a two-decoder measurement. A 100k prefix in each slot means about 200k positions in the combined cache. It does not measure two 200k requests or a simultaneous long prompt and decoder. Only the 13 full-attention layers in this model cross the cache threshold. The 39 sliding-window layers use a smaller cache. The test code produces high draft acceptance. Other inputs can change absolute throughput.

All six trials at each length returned identical output tokens for each slot, including 191 accepted draft tokens per response. One revised 100k trial reprocessed one extra input token before overlap began. Synthetic fixtures were used throughout. The end-to-end runs used a switchable test build. The separate byte comparisons used the release dispatch without that switch.

Seven targeted backend tests per GPU passed, including partial tiles and the 17-row fallback. A separate prototype checked entire mask tiles before loading keys. At 200,192 positions with 512 prompt rows split evenly between two histories, the isolated attention time fell about 41% on the V100 and 39% on the 2080 Ti. Dense prompts regressed by up to 19% across the sweep, so the prototype is excluded. A future implementation could use slot information to decide when to do that extra work.
