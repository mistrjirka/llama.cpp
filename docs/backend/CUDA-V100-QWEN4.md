# CUDA tuning for Qwen 4 Q8_0

The switches select paths by tensor geometry and GPU architecture. Unsupported settings are ignored.

- `GGML_CUDA_QWEN4_SM75_SPARSE=narrow` is the default for narrow sparse
  attention kernel on Turing for D256, 16 query heads, 2 KV heads, F16 KV,
  and more than four queries. The usual sparsity eligibility still applies.
  Set `GGML_CUDA_QWEN4_SM75_SPARSE=off` to restore the previous dispatch.
  This preserves the model-selected mask. Floating-point reduction order can change.
- `LLAMA_QWEN4_Q8_MMQ_J=32` selects a 32-column routed matmul tile for
  the Q8_0 256-expert/top-8 geometry tested on Volta and Turing, only during
  multi-token work and only when a compatible kernel and enough shared memory
  are available. Dense matmuls do not use this switch.
- `GGML_CUDA_TURING_CUBLAS_MIN_BATCH=2048` is an existing crossover control.
  It favors direct quantized matmul for eligible dense operations in this
  test. Treat it as a per-process benchmark option, not a global recommendation;
  it can affect other eligible operations and their numerical results.

Example comparison on V100 + RTX 2080 Ti, with the V100 listed first in CUDA
device order. The command measures appending 1,024 tokens to an existing
100,000-token context, not loading 100,000 fresh tokens.

~~~sh
bin=./build/bin
model=/path/to/Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf
args=(-m "$model" -ngl 99 -sm layer -ts 60/40 -fa on -lzm off \
  -b 1024 -ub 512 -d 100000 -p 1024 -n 0 -r 4)

env -u LLAMA_QWEN4_Q8_MMQ_J \
    -u GGML_CUDA_TURING_CUBLAS_MIN_BATCH GGML_CUDA_QWEN4_SM75_SPARSE=off "$bin/llama-bench" "${args[@]}"

GGML_CUDA_QWEN4_SM75_SPARSE=narrow LLAMA_QWEN4_Q8_MMQ_J=32 \
  GGML_CUDA_TURING_CUBLAS_MIN_BATCH=2048 "$bin/llama-bench" "${args[@]}"
~~~

Use a matching unmodified baseline, keep KV storage in FP16 for this check, and
validate the application outputs that matter to you. Some previously tested
prompts changed generated wording or log probabilities even when a requested
answer was the same. These switches do not alter model files. MTP is independent:
the three-token setting benefited some code prompts but not all prose.

## CUDA attention regression check

The stand-alone reference uses uneven finite mask weights and 32,768 KV positions.
Build CUDA for both architectures (70-real and 75-real), then, from the repository
root, build and run it against the same shared libraries. Select the CUDA ordinal
of the Turing device explicitly as `CUDA_DEVICE_INDEX`.

~~~sh
c++ -O2 -std=c++17 -Iggml/include tests/test-cuda-sparse-prefill-reference.cpp \
    -L "$bin" -Wl,-rpath,"$(realpath "$bin")" -lggml -lggml-cuda -lggml-base \
    -o ./build/test-cuda-sparse-prefill-reference
GGML_CUDA_QWEN4_SM75_SPARSE=off \
   ./build/test-cuda-sparse-prefill-reference "$CUDA_DEVICE_INDEX"
env -u GGML_CUDA_QWEN4_SM75_SPARSE \
   ./build/test-cuda-sparse-prefill-reference "$CUDA_DEVICE_INDEX"
~~~

The test checks finite output against an independent double-precision
calculation. It does not replace full-model quality or timing tests.

## Multi-token expert projections

Both grouped projections are enabled by default on the supported shapes below.
Set either variable to 0 before startup to disable that projection. Leave it
unset or set it to 1 to use the default.

~~~sh
export LLAMA_QWEN4_Q8_GROUPED_DOWN=0
export LLAMA_QWEN4_Q8_GROUPED_UP=0
~~~

On Volta and Turing, these switches apply to Q8_0 weights with 256 experts,
eight selected experts, FP32 output and 2 to 8 tokens in the matrix-vector
kernel. DOWN groups tokens within a 64-row tile for the 512 to 2048 projection.
UP visits expert slots for the same row pair together in the fused 2048 to 512
gate and up projection. Both layouts aim to reuse weights in cache when tokens
share experts. Single-token decoding keeps the original path.

Compare the default run (both variables unset) with both variables set to 0.
Keep all other settings the same. For example, use the V100 first in CUDA device order.

~~~sh
"$bin/llama-batched-bench" -m "$model" -ngl all -fit off -fa on -lzm off \
  -c 12288 -b 1024 -ub 512 -npp 128 -ntg 128 -npl 2,3,4,8 -t 12 -ts 60/40
~~~

Check speculative decoding separately. Verification batches can exceed eight
tokens, and the eight-stream MTP test showed no reliable speedup.
