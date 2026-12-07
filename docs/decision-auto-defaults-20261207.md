# Automatic decision and vision fast paths

Compatible optimizations no longer require enabling environment variables.
The existing overrides remain available for diagnosis.

- SM70 D72 MMA attention is enabled automatically in the tested accumulation build. Explicit `GGML_CUDA_VOLTA_D72_FA=0` disables it. The separate FP32 accumulation build retains its previous default.
- On SM70, compatible Qwen3VL D72/16-head BF16 projector matrices are converted once at startup after checking finite values and relative conversion error. Newer architectures retain their original format. `LLAMA_VISION_BF16_PRECONVERT=0` disables conversion.
- Compatible small-image encoder batches use flattened GEMMs automatically on the tested SM70/75 paths, up to four images and 256 image tokens each. This is batching within the encoder API, not automatic cross-request encoder scheduling. `LLAMA_VISION_BATCH=0` disables it.
- Complete independent equal-length Perplexity v1.3 and D3 Qwen35 decisions are packed automatically through the existing API. `LLAMA_NONCAUSAL_PACK_EQUAL=0` disables packing. The decoder guards remain. Both models retain independent noncausal evaluation. Explicit incompatible settings retain the existing safe path.

Image resolution, slot count, and batch capacity remain application choices.
Clef joint-head cross-request packing is not implemented. Graph reuse,
patch fusion and external padding remain nondefault.

## Measured automatic mode

V100, Clef-27B Q4_K_M: 11 matched images per budget, unchanged inputs.
1024 image tokens: 1785.86 -> 1432.95 ms.
256 image tokens: 659.06 -> 590.99 ms.
All 22 classifications agree; max probability differences are 0.033845
and 0.010038 respectively. The fast paths are not bit-identical to the
original TILE/BF16 execution.

V100 D3 Q4_K_M: 1.916 -> 2.373 decisions/s, eight slots, 256 image
tokens, 16 queued requests per run. Perplexity Q5_K_M-v4 automatic:
2.912 decisions/s with eight slots. Unified four-slot configuration:
2.730 decisions/s. RTX2080Ti D3 automatic four-slot: 2.095 decisions/s.
All API checks passed, including independent unequal-length questions.
Encoder batch-four small-image throughput: V100 27.84 -> 30.93 img/s;
RTX2080Ti 10.16 -> 11.31 img/s. These are isolated encoder timings.

This is targeted validation, not broad model-quality testing or a full
regression run. The ordinary CUDA server and backend-test build succeeded.
Details: docs/benchmarks/decision-auto-defaults-20261207.json.
