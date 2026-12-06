# Compact relative-position bias and automatic Inkling attention selection

This follow-up replaces the dense I32 relative-distance matrix with key and query positions in each logical stream. The kernel calculates the same clipped bin. Negative positions, future keys, and distances outside the learned table use its final bin. Cache row order is preserved.

For 512 queries and 100608 cache rows the index allocation falls from 196.5 MiB to 0.386 MiB (509.4x reduction). This does not shrink the separate causal mask, bias table, or persistent K/V cache.

## Default selection and controls

- Compact positions are enabled for supported Inkling prefill on CPU/CUDA with flash attention. Set `LLAMA_INKLING_COMPACT_BIAS=0` to retain dense bins. Other backends and non-FA paths retain the original layout.
- `ACCUMULATION_FA_FP16=1` selects legacy FP16 TILE accumulation on the D128 indexed CUDA TILE path, and `0` selects FP32. Unset retains the build's existing precision policy.
- Unset `GGML_CUDA_INKLING_FA_IMPL`, or set it to `auto`, to select FP32 MMA for the validated V100 geometry (512 queries, D128, 24/8 heads, one stream, aligned Q8_0 K/V, at least 65536 cache rows, ordinary dense cache columns, zero ALiBi/softcap). Other geometries retain TILE.
- Explicit `tile`, `mma` or `wmma` can select an eligible experimental implementation. WMMA remains opt-in because it was slower. These options are not global precision overrides for every model.

The dedicated indexed MMA translation unit compiles FP32 accumulation independently of the global build option. The full build and measurements here use `GGML_CUDA_FA_FP32_ACC=ON`.

## Isolated attention measurements

Two matched 512-query fixtures at cached lengths 100000 and 100512, 24 Q heads, 8 KV heads, D128, Q8_0 K/V. Three timed samples per fixture. Mean of both fixture means. All five dense/compact pairs produce bit-identical output for each fixture.

| GPU / kernel | Dense ms | Compact ms | Time saved |
|---|---:|---:|---:|
| V100 FP16 TILE | 64.476 | 63.529 | 1.47% |
| V100 FP32 TILE | 77.753 | 76.452 | 1.67% |
| V100 FP32 MMA | 77.313 | 70.154 | 9.26% |
| 2080 Ti FP16 TILE | 69.832 | 68.821 | 1.45% |
| 2080 Ti FP32 TILE | 80.418 | 79.857 | 0.70% |

## Full model

Inkling-2-Mini-UD-Q8_K_XL.gguf, Q8_0 K/V, all layers offloaded, batch 2048, 24 threads, three repetitions, V100 ubatch 512 / RTX 2080 Ti ubatch 128. Prompt and generation measured separately after constructing the same prefix. Same rebuilt binary, different runtime settings.

| GPU / context / configuration | PP tok/s | TG tok/s | Whole process seconds |
|---|---:|---:|---:|
| V100 100K, dense FP32 TILE | 391.092 | 39.024 | 207.200 |
| V100 100K, compact FP32 automatic | 434.785 | 39.047 | 197.959 |
| V100 100K, compact FP16 TILE | 458.176 | 39.103 | 185.974 |
| 2080 Ti 8K, dense FP32 TILE | 476.051 | 53.012 | 31.983 |
| 2080 Ti 8K, compact FP32 TILE | 474.574 | 52.810 | 31.226 |

V100 prompt throughput improves by 11.17%, with elapsed append time 2.61831 -> 2.35519 seconds (10.05% less time). The whole process is 4.46% shorter in these individual runs. The 8K Turing differences are small. The V100 comparison changes both the representation and the selected FP32 kernel, so it does not isolate the full-model contribution of either change.

The same-build compact FP16 control is fastest in absolute prompt throughput. FP32 automatic adds 5.38% prompt time relative to that control. The original FP16 accumulation failed the previous long-fixture numerical gate on V100, so the precision setting remains an explicit tradeoff rather than evidence of equivalent accuracy.

## Correctness

Full FP32 build passed. Five compact-index operator cases passed on each of CPU, V100, and RTX 2080 Ti, covering holes, reordered positions, future positions, fully masked queries, multiple streams, and indirect K/V rows. The V100 and 2080 Ti indexed-bias suites each passed 59/59 (including the five compact cases).

Actual model graph test on RTX 2080 Ti, 512 fixed input token IDs, ubatch 128, FP32 TILE: all 192 attention nodes use dense indices with compact disabled and compact positions with it enabled. The last-token output logits match bit-for-bit across all 200058 entries. This validates the representation change, not full-model equivalence between TILE and MMA or between FP16 and FP32.

Machine-readable data: `docs/benchmarks/inkling-compact-20261206.json`. Raw measurements and standalone probe sources: `~/programy/inkling-bench-20261128/fp32-accum-20261205/inkling-tuning/` on grammetry. The tested build is based on fb0616b2b with these source changes. A full build with the global FP32 option OFF was not repeated, and the automatic MMA route is intentionally restricted to the measured geometry. The production branch remains unchanged.
