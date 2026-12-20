#!/usr/bin/env bash
# Run in a new directory with ~1.4 GB free for the FP16 reference logits.
set -euo pipefail

: "${MODEL:?Set MODEL to Nanbeige4.3-3B Q6_K GGUF}"
: "${TEXT:?Set TEXT to the evaluation corpus}"
: "${PPL:?Set PPL to the built llama-perplexity executable}"
if [[ -e reference.kld ]]; then
    echo 'reference.kld already exists. Use a fresh directory.' >&2
    exit 1
fi

export GGML_CUDA_NANBEIGE_PAGE_RATIO=0 LLAMA_NANBEIGE_DENSE_TAIL=0
compare() {
    local label=$1 type=$2 layers=$3
    local options=(--kl-divergence)
    if [[ $label == ref ]]; then
        options=()
    fi
    printf '%s %s %s\n' "$label" "$type" "$layers"
    LLAMA_NANBEIGE_Q8_LAYERS="$layers" "$PPL" -lv 4 -m "$MODEL" -ngl 99 -fa on \
        -c 2048 -b 2048 -ub 256 -ctk "$type" -ctv "$type" --chunks 4 -f "$TEXT" \
        --kl-divergence-base reference.kld "${options[@]}" >"$label.log" 2>&1
    if [[ -n $layers ]]; then
        grep -Fq "Nanbeige Q8_0 logical layers = $layers," "$label.log"
    fi
    if [[ $label != ref ]]; then
        grep -E 'Mean +KLD:|Same top p:|Mean PPL\(Q\) ' "$label.log"
    fi
}

compare ref    f16  ''
compare q4     q4_0 ''
compare early  q4_0 0,1,2,3,4,5
compare late   q4_0 38,39,40,41,42,43
compare edges  q4_0 0,1,2,41,42,43
compare loops  q4_0 0,1,2,22,23,24
compare center q4_0 19,20,21,22,23,24
compare q8     q8_0 ''
