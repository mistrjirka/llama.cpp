#!/usr/bin/env bash
# Launch a single Nanbeige context for the Q8 retrieval comparison.
set -euo pipefail

root=$(cd "$(dirname "$0")/../.." && pwd)
server=${SERVER:-"$root/build/bin/llama-server"}
stem=${MODEL_STEM:-"$HOME/models/Nanbeige4.3-3B/Nanbeige4.3-3B"}
export GGML_CUDA_NANBEIGE_PAGE_RATIO=8
export LLAMA_NANBEIGE_DENSE_TAIL=1
export LLAMA_NANBEIGE_Q8_LAYERS=''
export LLAMA_NANBEIGE_Q4_FIT=0
export LLAMA_NANBEIGE_K_CENTER=''
type=q8_0
draft=q4_0
case "${1:-}" in
    q8) ctx=75264 ;;
    all8) ctx=71680; draft=q8_0 ;;
    solo) ctx=88064 ;;
    mixed)
        ctx=75264
        type=q4_0
        export LLAMA_NANBEIGE_Q8_LAYERS=0,1,2,3,4,5 ;;
    *)
        echo "Usage: $0 q8|all8|solo|mixed [context]" >&2
        exit 2 ;;
esac
ctx=${2:-$ctx}
if [[ ! $ctx =~ ^[1-9][0-9]{0,5}$ ]] || (( ctx > 524288 || ctx % 256 != 0 )); then
    echo "Use a context size divisible by 256, up to 524288." >&2
    exit 2
fi
args=()
if [[ $1 != solo ]]; then
    args=(-md "$stem-Dflash2-Q4_K_M.gguf" --spec-type draft-dflash --spec-draft-n-max 7
          -ctkd "$draft" -ctvd "$draft")
fi
exec "$server" -m "$stem-Q6_K.gguf" --host 127.0.0.1 --port 19245 -ngl 99 -fa on \
    -c "$ctx" -np 1 -ctk "$type" -ctv "$type" -b 2048 -ub 512 --cache-ram 0 \
    --fit off --jinja "${args[@]}" -lv 4
