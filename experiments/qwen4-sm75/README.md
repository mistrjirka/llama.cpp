# Qwen4 SM75 sparse path experiment

Base e6220de82. Prototype only, opt-in. The 100k attention shape has 16 Q heads, 2 KV heads, D256, and F16 K/V. Baseline Turing dispatch has a 32-column cap but assumes a wide sparse template will be selected; it picks neither sparse variant for the long-prefill shape. Both variants retain the existing CUDA sparsity compatibility gate:
- unset or off: dispatch unchanged;
- narrow: existing 1 query by 8 heads sparse route;
- wide: existing 8 queries by 8 heads route, tested only for this shape.

Full builds can use the normal CMake SM70/75 build instructions. rebuild-one.py is the local fast rebuild after the verified e6220de82 build: compiles only fattn.cu with the original build command, relinks a copied-library set, and leaves original binaries unchanged. bench.sh expects the sharded non-XL Q8_0 and the named Grammetry GPU UUIDs; captures 8k/32k/100k cached PP and uses the idle gate. retrieval.py opens a temporary loopback-only process and records the output and top probabilities on the same archived token IDs. It is a smoke test, not a quality certificate. No production service should use either opt-in setting without a broader correctness gate.
