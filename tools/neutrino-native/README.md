# Native Neutrino-2 original format (experimental)
This tool uses the original FERMV510 checkpoint, not a second quantization.
The independent loader reads the file's own compressed JSON directory, verifies
every payload SHA-256, maps exact backbone tensors into llama.cpp's Inkling2
graph, and keeps expert banks packed. The GPU path is native CUDA, currently
targeted at SM86, with independently written routing, rotation and trellis dots.
The CPU path is a correctness reference. There is no Python, Torch or Fermion
runtime dependency at inference.

Required files in a data directory:
- Original `neutrino-2-server.weights` (4,795,427,584 bytes, published SHA-256
  6829da9862772172c0b299a882e1529d4fbdf615f32700a428912c63bdeac7be).
- `neutrino2-compact.meta.gguf` with the exact tokenizer and tensor descriptors (no weights).
- `native-numeric-data.pack`, a ~2.8 MB compressed numeric-data sidecar containing
  exact rotation/codebook coefficients and lossless corrections for BF16 decode
  rounding. The independent loader verifies base and reference tensor hashes.
  No original weight bits are changed. This model-derived data is subject to
  the original model license; it is not executable or a copy of the proprietary runtime.

The reproducible artifact generation/validation scripts are in the companion
`neutrino2-gguf-conversion` experiment repository. They use exposed official
model-data interfaces only as a one-time reference, not at inference.

Build on Linux with ZLIB, OpenSSL, OpenMP CXX, and CUDA toolkit for GPU.
```sh
cmake -S . -B build-neutrino -G Ninja -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=OFF
cmake --build build-neutrino --target llama-neutrino2 -j 8
CUDA_VISIBLE_DEVICES=0 build-neutrino/bin/llama-neutrino2 \
  --data-dir /path/to/data --prompt 'The capital of France is' --max-tokens 16
```
CUDA build defaults to GPU; `--cpu` runs the slow independent CPU reference.
Only the original 4.8GB checkpoint plus numeric metadata sidecars are required;
do not load the oversized dense/requantized GGUF conversions. Standard
`llama-server` integration and native Fermion-KV/draft are not implemented here.

Powered by Neutrino, Fermion Research; derived from Inkling-2-Mini by Thinking
Machines Lab. Original model and derivative model data: Fermion Community
License 1.1. See https://huggingface.co/FermionResearch/Neutrino-2.
No proprietary runtime source or binaries are included.
