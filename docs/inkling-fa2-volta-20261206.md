# Experimental indexed-bias Flash Attention on Volta and Turing

Base: 97a5e3c52 (tuned FP32 TILE). Experimental branch, no production default change.

## Runtime selection

In the CUDA D128 indexed-bias TILE route on SM70/75:
- ACCUMULATION_FA_FP16=1 selects FP16 accumulation.
- ACCUMULATION_FA_FP16=0 selects FP32 accumulation.
- Unset preserves the existing CMake precision policy.
- GGML_CUDA_INKLING_FA_IMPL=tile (or unset) preserves TILE.
- GGML_CUDA_INKLING_FA_IMPL=mma opts into the indexed tensor-core MMA route on SM70, FP32 build, aligned dense prefill, Q8_0 K/V.
- GGML_CUDA_INKLING_FA_IMPL=wmma opts into the prototype FP32 WMMA route for eligible SM70/75 dense prefill.

Both tensor paths fall back to TILE when geometry is ineligible. This is not a global precision switch for all CUDA attention kernels. Single-token VEC is outside this switch.

## Results

Faithful-shape 512-query fixture, 24 Q heads, 8 KV heads, D128, Q8_0 K/V, two chunks at cached lengths 100000 and 100512. CUDA-event times including the existing staging/conversion path, average of the two shape means, three samples each.

| Mode | V100 ms | RTX 2080 Ti ms |
|---|---:|---:|
| FP16 TILE | 66.969 | 70.565 |
| FP32 TILE | 78.017 | 81.256 |
| FP32 MMA | 73.251 | not implemented |
| FP32 WMMA | 121.067 | 146.491 |

MMA reduces FP32 TILE latency by 6.1% (43% of the original FP32 excess over FP16). WMMA is not competitive and is retained only as an explicit experimental route. V100 MMA sampled relative L2 error is 0.000533-0.000541; FP32 TILE 0.000329-0.000331; WMMA 0.000198-0.000200; FP16 TILE 0.03016-0.03137. Both FP32 tensor paths meet the previous 5e-4 NMSE gate on these fixtures. Full-model quality not measured.

Runtime FP16 and FP32 outputs match frozen prior V100 fixtures bitwise for both chunks. RTX 2080 Ti sliding-window requests with mma/wmma selectors match FP32 TILE bitwise. All matched inputs verified with fingerprints. Full FP32 build succeeded. Full-model throughput, FP32-OFF build, wider geometry, and regression tests remain unvalidated.

Astra 6.2 through Codex reviewed the design and implemented the indexed MMA route in fattn-mma-f16.cuh and fattn-mma-indexed.cu. Other changes implement the runtime flag, dispatch and separate WMMA prototype.

## Further work

1. Port the compact position representation to the current indexed-bias interface. A dense I32 index matrix for 512 x 100608 scores is 196.5 MiB. A separate I32 position for each query and cache row would be ~0.386 MiB, but only if semantics for holes and reordered KV positions are preserved. For sequential causal positions, >98% of valid pairs are in the clipped far-distance bin. Do not equate this storage reduction to a measured speedup.
2. Tune native MMA launch bounds, Q tile sizes and GQA reuse with FP32 accumulators, retaining exact mask and sink handling.
3. Compare external Volta FA2 implementations only on matched plain attention. Their public APIs lack the Inkling indexed-bias/sink contract; performance on plain attention is not full-model Inkling throughput.
4. Benchmark full Inkling PP1024/TG64 at 100K before enabling MMA by default.

Raw fixture/agent/external experiment artifacts on grammetry: ~/programy/inkling-bench-20261128/fp32-accum-20261205/inkling-tuning/. Machine-readable matched results: docs/benchmarks/inkling-fa2-volta-20261206.json.

## External baseline and plain attention controls

V100, 512 queries, D128, 24 query heads and 8 KV heads, same two cache lengths. Average of two shape means.

| Implementation / workload | ms |
|---|---:|
| xormal FA2 SM70, plain F16 | 20.934 |
| PyTorch 2.6.0+cu126 SDPA efficient, plain F16 | 22.634 |
| llama.cpp generic FP32 build, plain F16 KV | 45.113 |
| llama.cpp generic FP32 build, causal mask only, F16 KV | 50.835 |
| llama.cpp experimental FP32 MMA, indexed Inkling bias and Q8 KV | 73.251 |

External uses F16 Q/K/V, F16 output and no mask or sink. PyTorch SDPA K/V heads are expanded outside timing. llama plain controls use F32 Q, F16 KV from the synthetic fixture and F32 output. Shapes are matched, values/layouts/precision and kernels are not identical. The roughly 2.15x gap between our plain control and external FA2 means the gap cannot be explained solely by Inkling indexed bias. It does not establish a 2.15x Inkling speedup. The control and external benchmark sources and logs are preserved in the same benchmark directory. The external library was built with cached CUDA PyTorch in an isolated environment, without changing global packages.
