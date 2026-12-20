#!/usr/bin/env bash
# Single-stream Q6_K + DFlash2 presets for the 12 GB RTX 3060.
set -euo pipefail

root=$(cd "$(dirname "$0")/../.." && pwd)
server=${SERVER:-"$root/build/bin/llama-server"}
stem=${MODEL_STEM:-"$HOME/models/Nanbeige4.3-3B/Nanbeige4.3-3B"}
export GGML_CUDA_NANBEIGE_PAGE_RATIO=8
export LLAMA_NANBEIGE_DENSE_TAIL=0
export LLAMA_NANBEIGE_Q8_LAYERS=''
case "${1:-}" in
    q4)
        ctx=128512 ;;
    mixed|mixed-tail)
        ctx=118784
        export LLAMA_NANBEIGE_Q8_LAYERS=0,1,2,3,4,5
        if [[ $1 == mixed-tail ]]; then
            export LLAMA_NANBEIGE_DENSE_TAIL=1
        fi ;;
    *)
        echo "Usage: $0 q4|mixed|mixed-tail" >&2
        exit 2 ;;
esac
exec "$server" -m "$stem-Q6_K.gguf" -md "$stem-Dflash2-Q4_K_M.gguf" \
    --spec-type draft-dflash --spec-draft-n-max 7 -ctkd q4_0 -ctvd q4_0 \
    -ctk q4_0 -ctv q4_0 -c "$ctx" -np 1 -ngl 99 -b 2048 -ub 512 -fa on \
    --fit off --cache-ram 0 --jinja --host 127.0.0.1 --port "${PORT:-19245}" -lv 4
