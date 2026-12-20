# CUDA tuning for Qwen 4 Q8_0

The switches select paths by tensor geometry and GPU architecture. Unsupported settings are ignored.

- `GGML_CUDA_QWEN4_SM75_SPARSE=narrow` is the default for narrow sparse
  attention kernel on Turing for D256, 16 query heads, 2 KV heads, F16 KV,
  and more than four queries. The usual sparsity eligibility still applies.
  Set `GGML_CUDA_QWEN4_SM75_SPARSE=off` to restore the previous dispatch.
  This preserves the model-selected mask. Floating-point reduction order can change.
- The 32-column routed matmul tile is the default on Volta and Turing for
  Q8_0, 256 experts, top 8, 2048 to 512 or 512 to 2048, and 32 to 1024 tokens.
  The kernel and shared memory checks still apply. Set `LLAMA_QWEN4_Q8_MMQ_J=0`
  to restore automatic selection or `32` to explicitly request the new default.
- On Turing the dense Q8_0 projections marked by Qwen4 35B-A3B now use direct
  quantized matmul below 2048 columns. Other unmarked Turing operations keep
  the 256-column cutoff. An explicit `GGML_CUDA_TURING_CUBLAS_MIN_BATCH`
  overrides the cutoff process-wide. Set it to 256 to restore the previous policy.

The December 19 matched release benchmark measured 1790.92 vs 2346.56 tokens/s
with the three switches set explicitly. The current defaults scope the higher
cutoff to the model above. Remeasure when changing model, batch or GPU split.

Example comparison on V100 + RTX 2080 Ti, with the V100 listed first in CUDA
device order. The command measures appending 1,024 tokens to an existing
100,000-token context, not loading 100,000 fresh tokens.

~~~sh
bin=./build/bin
model=/path/to/Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf
args=(-m "$model" -ngl 99 -sm layer -ts 60/40 -fa on -lzm off \
  -b 1024 -ub 512 -d 100000 -p 1024 -n 0 -r 4)

GGML_CUDA_QWEN4_SM75_SPARSE=off LLAMA_QWEN4_Q8_MMQ_J=0 \
  GGML_CUDA_TURING_CUBLAS_MIN_BATCH=256 "$bin/llama-bench" "${args[@]}"

env -u LLAMA_QWEN4_Q8_MMQ_J -u GGML_CUDA_QWEN4_SM75_SPARSE \
    -u GGML_CUDA_TURING_CUBLAS_MIN_BATCH "$bin/llama-bench" "${args[@]}"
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
