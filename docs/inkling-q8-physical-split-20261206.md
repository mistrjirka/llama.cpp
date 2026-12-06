# Inkling Q8_0, 100K context, and physical-layer placement

## Measurements

Tesla V100 32 GB and RTX 2080 Ti 22 GB on grammetry. Inkling-2-Mini-Q8_0.gguf, Q8_0 K/V, Flash Attention, 99 GPU layers, batch 2048, 24 CPU threads, 3 timed samples per stage. 100,000 tokens already cached, PP1024 and TG64 measured separately.

| Mode | Microbatch | PP tok/s | TG tok/s |
|---|---:|---:|---:|
| V100 FP16 compact | 512 | 564.291 | 38.891 |
| V100 FP32 compact | 512 | 526.827 | 38.838 |
| V100 FP32 repeat | 512 | 527.423 | 38.861 |
| V100 FP32 | 1024 | 501.957 | 38.851 |
| V100 FP32 | 256 | 446.320 | 38.828 |
| Standard layer 60/40 FP32 | 512 | 346.192 | 6.432 |
| Standard layer 60/40 FP32 | 1024 | 351.628 | 6.431 |
| Standard layer 60/40 FP32 | 256 | 289.296 | 6.428 |
| Physical layer 50/50 FP32 | 512 | 571.603 | 37.427 |
| Physical layer 60/40 FP32 | 512 | 575.136 | 36.527 |
| Physical layer 60/40 FP16 | 512 | 621.437 | 36.862 |

The V100-only Q8_0 model loaded all 49 layers (including output) at 100K. Q8_0 at 8K: FP16 PP 1276.271 / TG47.667, FP32 PP1210.879 / TG47.512. At 100K the compact Q8_0 FP32 PP is 21.17% faster than the earlier same-configuration UD-Q8_K_XL result of 434.785 tok/s. That comparison is between separately measured model files, not a simultaneous A/B.

## Placement fix

The fixed Inkling Mini runs 48 visits of 24 stored layers. The original loader divided the 48 logical slots. With a 60/40 split almost all weights stayed on V100, while some loop-pass states were assigned to Turing. Pipeline allocation fell back and transfer overhead dominated. Row split was rejected with "device CUDA0 does not support split buffers"; this architecture rejects tensor split.

Opt-in `LLAMA_INKLING_PHYSICAL_SPLIT=1` for fully offloaded Inkling 2 Loop in layer mode distributes physical weight layers instead, assigning the repeated slots to the device of their shared weights. Their attention and convolution states remain separate. The 60/40 run placed 16001.79 MiB of weights on V100 and 10048.87 MiB on Turing, and enabled pipeline parallelism.

Commands: use CUDA_VISIBLE_DEVICES in V100, Turing order, set ACCUMULATION_FA_FP16=0 or 1, LLAMA_INKLING_COMPACT_BIAS=1, GGML_CUDA_INKLING_FA_IMPL=auto, LLAMA_INKLING_PHYSICAL_SPLIT=1; run llama-bench -m MODEL -p 1024 -n 64 -d 100000 -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -b 2048 -ub 512 -t 24 -r 3 -sm layer -ts 60/40 -mg 0 --progress --verbose -o jsonl.

The short real-weight diagnostic compared single V100 and physical 60/40 using FP32 TILE, a fixed 512-token input and 32 forced decode tokens. All 33 positions were finite for both; top token agreed at 30/33, aggregate relative L2 0.00705943, largest positional relative L2 0.01600697, maximum probability total variation 0.04927637. This does not establish model-quality equivalence. The new placement remains opt-in. No production default change.

## External implementations and next experiments

- SGLang (Nov 20 update): group Q/K/V loop controllers, pad narrow expert dimensions for fused MoE kernels. The reported benefits target newer hardware and different quantizations. https://www.sglang.io/blog/inkling-2-small-day0-support
- vLLM: batch all four message reads and controller GEMMs, fuse sublayer normalization and short convolution. https://vllm.ai/blog/2026-11-20-inkling2-mini
- prototux/llamacpp-inkling2mini: independently implements indexed MMA and compact positions, adds native Q8 KV tile reads, maskless position-derived attention, grouped-head decode, and more decode fusions. The existing compact-position and MMA changes already address its first two prefill ideas. Port only measured missing pieces; its kernels target Ampere/Ada. https://github.com/prototux/llamacpp-inkling2mini/blob/main/patches/README.md
- RightNow-AI/inkling-turbo: tile-aligned sheared bias on Hopper, reported global prefill improvement of 1.44x on original Inkling, but slower local-window prefill. Not directly portable to SM70. https://github.com/RightNow-AI/inkling-turbo
- Vizuara's smaller training reproduction explicitly separates near and far attention. https://inkling-2-mini-from-scratch.vercel.app/tutorial

Our model graph pads the learned relative-bias table with a zero far row, then subtracts the query-dependent sink logit. Therefore far scores all have the same per-query/head bias. For a 100K prefix and extent 1024, about 99% of visible scores are far. Prioritize a tile-level constant-bias path for these scores or ordinary far-attention plus exact log-sum-exp merge of the near range and sink. Must preserve causal/sequence masks, empty and reordered cache cells, and all FP32 sums. No dropping old keys or sharing loop-pass states. Benchmark the isolated fixture against the existing FP64 oracle first. Neither external code nor the far/near proposal has been implemented in this commit.

Raw results and probe sources: ~/programy/inkling-bench-20261128/fp32-accum-20261205/inkling-tuning/. Machine-readable timing records: docs/benchmarks/inkling-q8-physical-split-20261206.json.
