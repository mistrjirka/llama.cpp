# Neutrino-2 original format (experimental)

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

Artifact-generation and validation scripts are retained in the companion
`neutrino2-gguf-conversion` experiment repository. They use exposed official
model-data interfaces as a one-time numeric oracle, not as an inference runtime.

## Build and run

Linux, ZLIB, OpenSSL, OpenMP CXX and CUDA toolkit (tested CUDA 12.9).
Expose exactly one compatible GPU.

```sh
cmake -S . -B build-neutrino -G Ninja -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 \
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
quantized KV options are separate experiments. The test target is 131,072
context tokens, not the longer context allocation offered by Fermion's runtime.

Standalone diagnostic tool:

```sh
CUDA_VISIBLE_DEVICES=0 build-neutrino/bin/llama-neutrino2 \
  --data-dir /path/to/data --prompt 'The capital of France is' --max-tokens 16
```

## Verified results (Dec 25, 2026)

- Exact original model file and packed expert byte slices; decoded backbone
  tensor hashes matched reference data. Inference logits are not guaranteed
  bit-identical across implementations.
- 243 teacher-forced predictions on RTX 3090 (SM86): 242 exact top-1 matches
  against the official same-device compact runtime; the remaining prediction
  was an exact tie in that reference. Top-20 overlap 4735/4860, mean log
  probability absolute error 0.065859. Against the separate CPU compact oracle
  two predictions had genuine small margins. These are sample tests, not a
  universal numerical equivalence proof.
- 100,025-token retrieval matched the exact identifier, with approximately
  714 tokens/s prefill and 32.7 tokens/s generation at 131,072 allocated
  context. The same test with the initial grouped microbatch configuration
  reached 394 tokens/s prefill. Peak incremental VRAM on the 3090 was
  11.09 GiB (subtracting desktop baseline); actual final native build has not
  yet been run on a 12 GiB RTX 3060. Earlier 3060 tests used the reference data
  reader plus independent expert computation.
- Non-streaming and streaming chat text, separated reasoning and a structured
  required tool call passed. Two concurrent requests returned independent
  correct identifiers with one queued slot or two parallel slots.
- The official runtime remains faster: its own same-device no-spec FP16
  benchmark reported 2538 tokens/s prefill and 110.5 tokens/s decode, a different
  benchmark workload. The independent implementation is not a substitute for
  the proprietary KV memory or performance optimizations yet.

Powered by Neutrino, Fermion Research; derived from Inkling-2-Mini by Thinking
Machines Lab. Original model and derivative model data: Fermion Community
License 1.1. See https://huggingface.co/FermionResearch/Neutrino-2.
No proprietary runtime source or binaries are included.
