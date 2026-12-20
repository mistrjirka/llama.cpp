#!/usr/bin/env bash
# RTX 3060, MiniCPM5-15B-A2.5B Q4_K_XL. Both target cache tensors use Q8_0.
set -euo pipefail

root=$(cd "$(dirname "$0")/../.." && pwd)
server=${SERVER:-"$root/build/bin/llama-server"}
dir=${MODEL_DIR:-"$HOME/models/MiniCPM5-15B-A2.5B"}
extra=()
case "${1:-}" in
    solo)
        ctx=114688
        batch=1024
        micro=256 ;;
    solo-wide)
        ctx=114688
        batch=2048
        micro=512 ;;
    dspark)
        ctx=114688
        batch=1024
        micro=256
        extra=(-md "$dir/MiniCPM5-DSpark-Q4_K_M.gguf" --spec-type draft-dspark
               --spec-draft-n-max 7 --spec-draft-p-min 0 -ngld 99 -ctkd q4_0 -ctvd q4_0) ;;
    *)
        echo "Usage: $0 solo|solo-wide|dspark [context] [thinking|direct]" >&2
        exit 2 ;;
esac
ctx=${2:-$ctx}
if [[ ! $ctx =~ ^[1-9][0-9]{0,5}$ ]] || (( ctx > 524288 || ctx % 256 != 0 )); then
    echo "Use a context size divisible by 256, up to 524288." >&2
    exit 2
fi
case "${3:-thinking}" in
    thinking)
        sampling=(--temp 1 --top-p 0.95 --min-p 0 --chat-template-kwargs '{"enable_thinking":true}') ;;
    direct)
        sampling=(--temp 0.7 --top-p 0.8 --top-k 20 --min-p 0 --presence-penalty 1.5
                  --repeat-penalty 1 --chat-template-kwargs '{"enable_thinking":false}') ;;
    *)
        echo "Choose thinking or direct." >&2
        exit 2 ;;
esac
if [[ -n ${SLOT_DIR:-} ]]; then
    extra+=(--slot-save-path "$SLOT_DIR")
fi
exec "$server" -m "$dir/MiniCPM5-15B-A2.5B-Q4_K_XL.gguf" \
    --host 127.0.0.1 --port 19245 -ngl 99 -fa on -c "$ctx" -np 1 \
    -ctk q8_0 -ctv q8_0 -b "$batch" -ub "$micro" --cache-ram 0 \
    --fit off --jinja "${sampling[@]}" "${extra[@]}" -lv 4
