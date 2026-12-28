
I highly recommend bit better project for most people the https://github.com/poisonxa16/pxa it has much more advanced features and ported lot of the optimizations that are here.
















# llama.cpp for NVIDIA SM70 and SM75 GPUs

**RTX 3060 12 GB** · [Download and serve Neutrino-2 with a 321,536-token context](#neutrino-2-on-the-rtx-3060-12-gb).

This repository is a fork of [llama.cpp](https://github.com/ggml-org/llama.cpp), a C/C++ project for running language models locally from **GGUF** model files. It includes the normal llama.cpp command-line tools and OpenAI-compatible HTTP server; this is a complete llama.cpp source tree, not an extension that must be installed on top of another copy.

The `v100-optimized` branch focuses on NVIDIA **compute capability 7.0 (SM70 / Volta)** and **7.5 (SM75 / Turing)**. The main tested cards are a Tesla V100 32 GB and an RTX 2080 Ti with 22 GB, separately and together. Other SM70/SM75 GPUs can use the same architecture builds, but model/context presets depend on VRAM and were not measured on every card.

The fork primarily targets faster long-prompt processing, lower time to the first generated token, better use of older CUDA hardware, and mixed SM70+SM75 systems. Most optimizations are automatic once the correct CUDA architecture is built; a few model-specific or experimental paths are documented separately.

## Choose your hardware

Start here. **The first build choice is the GPU architecture, not the model.**

| Hardware in the machine | Examples | Build guide |
|---|---|---|
| **SM86, Neutrino-2** | RTX 3060 12 GB | [Build and run Neutrino-2](#neutrino-2-on-the-rtx-3060-12-gb) |
| **SM70 only** | Tesla V100, Titan V | [Build for SM70](docs/build-sm70.md) |
| **SM75 only** | RTX 20-series, T4, Titan RTX | [Build for SM75](docs/build-sm75.md) |
| **SM70 + SM75 together** | V100 + RTX 2080 Ti | [Build for both architectures](docs/build-sm70-sm75.md) |

`SM70` and `SM75` are CUDA architecture targets. They do **not** describe VRAM capacity. On recent NVIDIA drivers you can check both the GPU name and compute capability directly:

```bash
nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv,noheader
```

Choose the SM70 guide when it reports `7.0`, the SM75 guide when it reports `7.5`, and the mixed guide when both appear. For example, the RTX benchmarks in this repository use a 22 GB RTX 2080 Ti; their largest memory presets do not automatically fit an ordinary 11 GB card.

If terms such as GGUF, context/KV cache, batch/ubatch, MoE, MMQ, or MTP are unfamiliar, read [Terms used in this fork](docs/fork-concepts.md). It is intentionally short.

## Then choose your model

After building for the hardware, use the guide for the model family. This is where model-specific memory layouts and tuning belong.

| Model family | What matters here | Guide |
|---|---|---|
| **Neutrino-2** | Original weights, one SM86 GPU, 4-bit global attention cache | [Download and serve](#neutrino-2-on-the-rtx-3060-12-gb) |
| **Qwen3.8-27B** | Dense model; simple single-GPU presets and an advanced mixed-GPU long-context preset | [Qwen3.8-27B](docs/qwen38-27b.md) |
| **Qwen3.8-Flash-Next** | Very large MoE; experimental expert streaming from system RAM (tested on a 256 GB host); model-defined sparse attention | [Qwen3.8-Flash-Next](docs/moe-prefill.md) |
| **Ornith 1.5 35B-A3B** | MoE; selective MMQ, mixed-GPU placement, optional MTP and multi-slot serving | [Ornith](docs/gpu-tuning.md) |
| **Gemma 4** | Dense and routed-expert variants; generic MoE router fusion where eligible | [Gemma 4](docs/gemma4.md) |
| **Other GGUF models** | Start with normal llama.cpp options; compatible fork kernels/fusions are selected automatically | [Upstream model documentation](docs/models.md) |

A flag used for one row in the benchmark graph is **not** necessarily a good global setting. In particular, globally forcing MMQ helps some measured MoE configurations but hurts dense Qwen3.8.

## Neutrino-2 on the RTX 3060 12 GB

**Powered by Neutrino, Fermion Research.** This preset runs the [original Neutrino-2 checkpoint](https://huggingface.co/FermionResearch/Neutrino-2) on one SM86 GPU. It gives one request **321,536 tokens shared between the prompt and the reply**. Leave room for chat formatting and the reply. The model metadata specifies a training context of 131,072 tokens. Retrieval tests beyond that length do not establish general accuracy.

### Get the source and build the server

Use x86-64 Linux, an AVX2 CPU with FMA, F16C and BMI2, CMake, Ninja, CUDA, OpenMP and the development packages for OpenSSL and zlib. The tested build used CUDA 12.9 and GCC 14. Adjust the compiler names if needed.

```bash
git clone --branch v100-optimized --single-branch https://github.com/mistrjirka/llama.cpp.git
cd llama.cpp
cmake -S . -B build-neutrino -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=gcc-14 -DCMAKE_CXX_COMPILER=g++-14 \
  -DCMAKE_CUDA_HOST_COMPILER="$(command -v g++-14)" \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON \
  -DLLAMA_BUILD_UI=OFF -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=ON
cmake --build build-neutrino --target llama-server test-neutrino-long-attn -j 4
build-neutrino/bin/test-neutrino-long-attn --causal
```

### Download and prepare the model once

Review the [Fermion Community License](https://huggingface.co/FermionResearch/Neutrino-2/blob/1c3d929300a9c4629a469b33ca6c247f81939990/LICENSE.md) and the [Fermion package terms](https://pypi.org/project/fermion-research/0.3.29/) before proceeding. The model and the two files derived from it retain the model license.

Run these commands from the repository root with `uv`, `curl` and GNU coreutils. The helper downloads the 4.80 GB weights, tokenizer, chat template and notices from pinned revisions. It uses the official loader on CPU to generate two small files locally. Allow at least 14 GiB of **free system RAM** for preparation. You can do this on a larger CPU machine and copy the resulting directory to the GPU machine. Both machines need the same source revision.

```bash
MODEL_DIR="$HOME/models/neutrino-2"
uv venv --python 3.12 .venv-neutrino
source .venv-neutrino/bin/activate
uv pip install --index https://download.pytorch.org/whl/cpu \
  'torch==2.7.1+cpu' 'numpy==2.5.5' pyyaml tqdm requests
uv pip install --no-deps 'fermion-research==0.3.29'
tools/neutrino-native/prepare-model.sh "$MODEL_DIR"
deactivate
```

If you already have `neutrino-2-server.weights`, put it in `$MODEL_DIR` before running the helper. It checks existing files and resumes partial downloads. Keep `neutrino2-compact.meta.gguf` (tokenizer and tensor shapes) and `native-numeric-data.pack` (decode coefficients and rounding corrections) beside the weights. The GGUF alone cannot run the model. The server needs neither Python nor the Fermion package.

### Start the OpenAI-compatible API

**No tuning environment variables are required.** Use one visible RTX 3060 12 GB. The native Neutrino-2 server selects the optimized settings automatically on SM86 when you request more than 131,072 tokens with one slot, GPU FlashAttention, default cache types and no drafting. Shorter contexts keep their previous defaults.

The server stores global attention keys and values in four bits and calculates which earlier tokens each query can read from their positions. The preset also uses INT8 expert decoding, which can change the generated text. It reserves the full workspace at startup, packs attention inputs for transfer and processes a batch of 1,536 tokens in one expert group. Keep the explicit context and batch sizes below.

```bash
MODEL_DIR="$HOME/models/neutrino-2"
CHECKSUMS="$PWD/tools/neutrino-native/SHA256SUMS"
(cd "$MODEL_DIR" && sha256sum -c "$CHECKSUMS") &&
build-neutrino/bin/llama-server -m "$MODEL_DIR/neutrino-2-server.weights" \
  --alias neutrino-2 -ngl 99 -np 1 -c 321536 -b 1536 -ub 1536 \
  --no-checkpoint-recurrent-prev --backend-sampling --cache-ram 0 \
  --no-context-shift --timeout 2500 --jinja --fit off --no-warmup \
  --samplers 'temperature;top_p' --temp 0.6 --top-p 0.95 --top-k 0 --min-p 0 --repeat-penalty 1 \
  --no-ui --no-slots --host 127.0.0.1 --port 8080
```

Neutrino-2 chat requests automatically check for repeated passages inside generated reasoning. If the check detects a loop, the server closes that reasoning block and lets the model answer or choose an allowed tool. This needs no extra flags. It leaves normal reasoning length, visible answers and tool arguments alone. Highly repetitive reasoning can trigger an early exit.

Wait for `n_ctx_slot = 321536` and `model loaded` in the log. From another terminal, try a short request.

```bash
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"neutrino-2","messages":[{"role":"user","content":"Reply with exactly READY"}],"max_tokens":20,"chat_template_kwargs":{"enable_thinking":false}}'
```

If GPU memory runs out, close other GPU applications or reduce `-c`. Keep `-np 1`. See the [long-context measurements and replay test](tools/neutrino-native/README.md#compute-causal-visibility-from-positions-on-the-rtx-3060) for prompt speeds, peak VRAM and test limits.

## Performance

A model first reads the new input and then writes the answer. **Prompt processing (PP)** measures the reading phase; **token generation (TG)** measures the answer-generation phase. Higher tokens per second is faster.

![Prompt-processing speed by model and GPU, comparing matched upstream llama.cpp with this fork, including Qwen3.8 Flash-Next](docs/benchmarks/long-context-prompt-processing.svg)

![Qwen3.8 27B token-generation speed on a single V100 at 100k cached context, comparing upstream llama.cpp with v100-optimized with MTP off and MTP3](docs/benchmarks/qwen38-v100-token-generation.svg)

The Qwen3.8 generation comparison uses a single V100, Q8_0 K/V, 100k cached tokens and TG512. MTP3 acceptance was **94.97%** on both engines. The validated Volta MTP verifier attention and Q5_K/Q6_K four-token kernels used here are enabled automatically; set `GGML_CUDA_VOLTA_Q8_FATTN_TC=0`, `GGML_CUDA_VOLTA_Q5_X4=0`, or `GGML_CUDA_VOLTA_Q6_W4R4=0` to roll back an individual path.

Most rows add about 1,000 new tokens to an already-computed long history. A label such as **100k cached + 1k input** does not mean the benchmark rereads 101,000 tokens from zero. See [the short terminology guide](docs/fork-concepts.md#prompt-processing-generation-and-first-token-time) if that distinction is unclear.

The September 12 rows compare against upstream `3057bb66`. The Qwen3.8-Flash-Next row is a later September 16 matched run against upstream `83078fec0`. Exact commands, revisions, model files, and caveats are kept with the benchmark evidence rather than on this landing page: [September 12 comparison](docs/benchmarks/upstream-table.md) · [Flash-Next September 16 comparison](benches/moe-prefill-0916/UPSTREAM-RUNTIME-0916.md).

## What is automatic, and what is experimental?

The normal build already contains the SM70/SM75 kernel work. You should not have to discover a long list of hidden environment variables before the fork is useful.

| Feature | Default | Scope |
|---|---|---|
| CUDA attention/quantization/kernel selection for supported shapes | automatic | General SM70/SM75 paths |
| `--moe-router-fusion` | **on** | Compatible MoE routing graphs; falls back when ineligible |
| `--selected-attn` | **on** | Currently qualified for Qwen3.8-Flash-Next sparse-history attention; ineligible graphs fall back |
| `--moe-layer-first` | off | Experimental request-wide host-expert scheduling; currently qualified for Flash-Next |
| `--exact-set-top-k` | off | Experimental Flash-Next exact-set selector optimization; intended to generalize to compatible selectors |

Selected-entry attention does **not** make an ordinary dense-attention model approximately sparse. It only changes how an already-selected sparse history is calculated. The Flash-Next numerical/quality caveats are documented in its model guide.

## What this fork changes

At a high level, the branch contains:

- SM70/SM75 FlashAttention and other CUDA kernel work for long-context prompt processing;
- faster quantized-weight conversion and matrix paths on the tested older GPUs;
- mixed V100/Turing execution and internal GPU-to-GPU reduction work;
- long-context cache/checkpoint and multi-slot serving improvements;
- generic MoE routing optimizations that can help models beyond Qwen;
- an experimental request-wide MoE path for models whose expert weights live partly in system RAM.

Not every item applies to every model. The model guides say which special settings were actually used.

## First run after building

Whichever hardware guide you use, first confirm the devices llama.cpp sees:

```bash
./build/bin/llama-server --list-devices
```

Then follow the relevant model guide rather than copying a command for a different architecture/model from a benchmark report.

The server exposes an OpenAI-compatible API. For general server endpoints, authentication, networking, and options, use the [llama.cpp server documentation](tools/server/README.md).

## Benchmarks and validation

The graph is a summary, not the source of truth for every setting. Detailed evidence is split by topic:

- [Published upstream comparison and exact settings](docs/benchmarks/upstream-table.md)
- [Qwen3.8-Flash-Next current-upstream comparison](benches/moe-prefill-0916/UPSTREAM-RUNTIME-0916.md)
- [Flash-Next hardware/placement checks](benches/moe-prefill-0916/HARDWARE.md)
- [Flash-Next numerical audit](benches/moe-prefill-0916/NUMERICS.md)
- [MoE router-fusion cross-model check](benches/moe-prefill-0916/ROUTER-CROSSMODEL-0916.md)
- [Quantization-kernel checks](benches/volta-kquant-0912/ADDITIONAL_FORMATS.md)
- [Saved-state correctness checks](benches/correctness-0912/nondeterminism/REPORT.md)

The branch is benchmarked on Linux with CUDA 12.9. Performance depends on model quantization, prompt shape, context length, GPU memory, and device placement.

## Upstream and help

The base project is maintained by [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp). General llama.cpp build/platform documentation remains under [`docs/`](docs/). Use this fork's hardware/model guides for settings that differ from upstream.

For a fork-specific issue, include the commit, GPU model, VRAM, CUDA version, GGUF filename/quantization, and launch command. Remove credentials and private prompts from logs before sharing them.

See [LICENSE](LICENSE) and [CONTRIBUTING.md](CONTRIBUTING.md).

## Third-party libraries

- [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) - Single-header HTTP server and client, used by `llama-server`, `llama-cli` and model downloading - MIT License
- [google/wuffs](https://github.com/google/wuffs) - Single-file image format decoder, used by multimodal subsystem - Apache 2.0 or MIT License
- [nlohmann/json](https://github.com/nlohmann/json) - Single-header JSON library, used by various tools/examples - MIT License
- [mackron/miniaudio](https://github.com/mackron/miniaudio) - Single-header audio format decoder, used by multimodal subsystem - Public domain or MIT-0
- [sheredom/subprocess.h](https://github.com/sheredom/subprocess.h) - Single-header process launching solution for C and C++, used by `llama-server`, `llama service` and the multimodal subsystem - Public domain
- [Cyan4973/xxHash](https://github.com/Cyan4973/xxHash) - Fast non-cryptographic hash algorithm, used by `llama-gguf-hash` - BSD 2-Clause License
- [clibs/sha1](https://github.com/clibs/sha1) - SHA-1 implementation in C, used by `llama-gguf-hash` - Public domain
- [jb55/sha256.c](https://github.com/jb55/sha256.c) - SHA-256 implementation in C, used by `llama-server`, multimodal subsystem and `llama-gguf-hash` - Public domain
- [jb55/rotate-bits.h](https://github.com/jb55/rotate-bits.h) - Single-header bit rotation helpers, used by `sha256.c` - MIT License
- [google/shaderc](https://github.com/google/shaderc) - Shader compilation library, used by Vulkan backend - Apache 2.0 License
