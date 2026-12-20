#!/usr/bin/env bash
# Run in a new directory. All offsets are calibrated separately using centers.py.
set -euo pipefail

: "${MODEL:?Set MODEL to Nanbeige4.3-3B Q6_K GGUF}"
: "${TEXT:?Set TEXT to the evaluation corpus}"
: "${PPL:?Set PPL to the built llama-perplexity executable}"
: "${CENTERS:?Set CENTERS to the directory containing the offset tables}"
mode=${1:-screen}
case "$mode" in
    screen)  ctx=2048; chunks=4 ;;
    holdout) ctx=4096; chunks=3 ;;
    *) echo "Usage: $0 screen|holdout" >&2; exit 2 ;;
esac
if [[ -e reference.kld ]]; then
    echo 'reference.kld already exists. Use a fresh directory.' >&2
    exit 1
fi

export GGML_CUDA_NANBEIGE_PAGE_RATIO=0 LLAMA_NANBEIGE_DENSE_TAIL=0
export LLAMA_NANBEIGE_Q8_LAYERS=0,1,2,3,4,5
compare() {
    local label=$1 type=$2 fit=$3 center=$4
    local options=(--kl-divergence)
    if [[ $label == ref ]]; then
        options=()
    fi
    if [[ -n $center ]]; then
        center=$CENTERS/$center.bin
    fi
    printf '%s %s %s %s\n' "$label" "$type" "$fit" "$center"
    LLAMA_NANBEIGE_Q4_FIT="$fit" LLAMA_NANBEIGE_K_CENTER="$center" \
        "$PPL" -lv 4 -m "$MODEL" -ngl 99 -fa on -c "$ctx" -b 2048 -ub 256 \
        -ctk "$type" -ctv "$type" --chunks "$chunks" -f "$TEXT" \
        --kl-divergence-base reference.kld "${options[@]}" >"$label.log" 2>&1
    if [[ $type == q4_0 ]]; then
        grep -Fq 'Nanbeige Q8_0 logical layers' "$label.log"
    fi
    if [[ $fit != 0 ]]; then
        grep -Fq 'fitted Q4_0 cache writes enabled' "$label.log"
    fi
    if [[ -n $center ]]; then
        grep -Fq 'Nanbeige centered keys' "$label.log"
    fi
    if [[ $label != ref ]]; then
        grep -E 'Mean +KLD:|Same top p:|Mean PPL\(Q\) ' "$label.log"
    fi
}
compare ref f16 0 ''
compare baseline q4_0 0 ''
if [[ $mode == screen ]]; then
    compare fit q4_0 1 ''
    compare mean q4_0 0 long
    compare both q4_0 1 long
    compare short q4_0 1 short
    compare konly q4_0 k long
    compare vonly q4_0 v long
    compare q8 q8_0 0 ''
fi
compare slow q4_0 1 slow
