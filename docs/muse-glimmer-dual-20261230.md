# Muse Glimmer 1.5 30B on a V100 and an RTX 2080 Ti

## Configuration

Use the INT4 Q4_K target and its matching DFlash2 assistant. Set `CUDA_VISIBLE_DEVICES` so that the V100 is CUDA0 and the RTX 2080 Ti is CUDA1. Use the same order when comparing results. This machine has a 22 GiB 2080 Ti. The stock 11 GiB card was not tested.

```bash
# Set MODEL, DRAFT and VISION to the three GGUF files.
llama-server -m "$MODEL" --model-draft "$DRAFT" --mmproj "$VISION" \
    --alias muse-glimmer-1.5-30b --image-max-tokens 4096 \
    --host 127.0.0.1 --port 8082 -ngl 999 -ngld 999 \
    -sm tensor -ts 1,1 --spec-draft-device CUDA0 \
    --spec-type draft-dflash --spec-draft-n-max 3 --spec-draft-sampling probabilistic \
    -c 1048576 -np 1 -b 2048 -ub 2048 -t 12 -fa on -ctk q8_0 -ctv q8_0 \
    --cache-ram 32768 --fit off --no-context-shift --jinja \
    --temp 1 --top-p .95 --top-k 64 --min-p 0
```

The two cards split the main model evenly. The assistant stays on the V100. Use the internal two-device reduction for this pair. If the build includes NCCL, set `GGML_CUDA_ALLREDUCE=internal` to reproduce the measurements. The maximum configured context was 1,048,576 tokens. The longest prefix tested here was 100,000 tokens.

## Measurement

Each text run starts with a short warm-up, ingests a shared prefix once, then appends about 1,024 tokens of C++ or Python to the cached prefix. Each code request generates 256 tokens. The table combines both tasks across seeds 42, 43 and 44 at temperature 1. Decode excludes the first token. Wall time includes the append and generation. The recall request is separate. Single-card runs use the previous server at `7116fe9dc` with a 256-token microbatch. The comparison includes hardware, software and configuration changes.

| Setup | Fill tok/s | Append tok/s | Decode tok/s | Accepted | Seconds/request |
|---|---:|---:|---:|---:|---:|
| V100, prior build, greedy draft | 618.1 | 487.0 | 44.17 | 50.4% | 7.974 |
| Two GPUs, original tile, greedy draft | 1159.4 | 767.8 | 68.43 | 53.8% | 5.134 |
| Two GPUs, wider tile, greedy draft | 1191.9 | 779.5 | 64.35 | 51.9% | 5.359 |
| Two GPUs, original tile, sampled draft | 1151.9 | 759.8 | 64.67 | 54.8% | 5.384 |
| Two GPUs, wider tile, sampled draft | 1197.1 | 787.6 | 68.14 | 57.9% | 5.131 |

All five 100k runs recalled both markers. The wider tile increased fill speed by 2.8% with greedy drafting and 3.9% with sampled drafting. Generation varied with the sampled text and how many proposed tokens the target accepted. The two fastest combinations took about 5.13 seconds per cached code request. Treat the difference between them as noise.

The isolated Turing attention test with 1,024 queries and 100,096 keys fell from about 22.1 ms to 17.0 ms. Six further launch configurations took 19.5 to 25.1 ms. The fastest used 238 registers per thread with no spills. Reducing the count to 168 introduced spills and took 20.4 ms.

For the 26,624-element verification exchange, the internal reduction took 33 microseconds and NCCL took 54 microseconds. The internal path also won at the 2,048-token prompt size. These measurements apply to this GPU pair and interconnect.

Draft sampling changes the generated sequence for a fixed seed. The target model verifies proposals by rejection sampling. Use `--spec-draft-sampling greedy` for the older drafting behavior. At a 16,384-token prefix, three probabilistic drafts gave 80.49 tokens/s versus 73.89 for three greedy drafts and 61.95 for seven probabilistic drafts. These figures depend on the prompts and the target sampling settings.

The new attention path uses an 8 by 8 tile on Turing for long batches with 16 query heads, one local key/value head and head width 128. It uses the existing 4 by 8 path for small batches that previously selected it. The tiling changes the order of floating-point operations. Equal seeds can yield different text. Check the attention comparison against the CPU reference at 255, 256 and 257 queries on both cards.

Use `scripts/bench-muse-sync.py` for the shorter single-seed test with code, image recognition, tool use and recall. Its default sampling temperature is zero. Pass `--temperature 1` for this configuration.

The 32,768-token launcher test used the vision projector and seed 42. The single V100 reached 733.2 prompt and 51.19 decode tokens/s. The dual setup reached 1,346.6 and 72.38. Both answered the code question, identified the two colored shapes, selected the requested tool with the correct city and recalled both markers.

## Cached code requests at 200k and 300k

These runs loaded the projector and used the command above with text inputs. We appended 1,024 tokens to a cached C++ prefix and generated 256 tokens for each request. Each row combines a C++ and a Python task with seeds 42, 43 and 44. Time per round is estimated from the generated count minus accepted draft tokens. Seconds per request includes the append and generation over local HTTP.

| Cached tokens | Verification | Append tok/s | Decode tok/s | ms/round | Seconds/request |
|---:|---|---:|---:|---:|---:|
| 200k | V100 only, microbatch 512 | 422.1 | 45.21 | 60.65 | 8.236 |
| 200k | Dual, original | 613.7 | 60.83 | 43.59 | 6.018 |
| 200k | Dual, direct Q8 | 614.7 | 65.20 | 40.67 | 5.730 |
| 300k | Dual, original | 492.9 | 56.09 | 48.02 | 6.824 |
| 300k | Dual, direct Q8 prototype | 482.4 | 60.39 | 44.60 | 6.546 |

On SM70 and SM75, four-query verification now reads Q8 keys and values directly into attention tiles. This avoids converting the full prefix on every round. The change applies to dense, masked attention with one local KV head of width 128, 16 query heads and at least 65,536 keys. Other shapes use the existing paths. No extra flags are needed.

The 300k run extended the cached 200k prompt. It measured an isolated version of the same approach while a CPU build was running. The 200k repeat used the integrated build after compilation. The prototype and the integrated code use different implementations of the Turing tile load. The single V100 also used the projector and the same nine 200k requests, with a microbatch of 512. The 200k initial load on this card partly overlapped a CPU build. Timings include run-to-run variation.

The two dual-GPU runs at each length produced the same six code completions token for token. Both test markers at positions 50k and 150k were retrieved in each run. This checks two locations and these particular completions only.
