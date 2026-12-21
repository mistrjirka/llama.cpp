#!/usr/bin/env bash
# One profile per process. Never manage a running service here.
set -euo pipefail
name=$1
model=$2
length=$3
root=$(cd "$(dirname "$0")" && pwd)
dir=${MODEL_DIR:-"$HOME/models"}
type=${KV:-f16}
[[ $type == f16 || $type == q8_0 ]] || exit 2
if [[ $length == 32768 ]]; then
    ctx=33792
    client=(--common)
else
    [[ $length =~ ^[1-9][0-9]+$ ]] && (( length >= 8192 && length <= 125000 && (length + 640) % 256 == 0 )) || exit 2
    ctx=$((length + 640))
    client=(--records "$length")
fi
client+=(--pairs --thinking-seeds 0)
case "$model" in
    mini)
        weights="$dir/MiniCPM5-15B-A2.5B/MiniCPM5-15B-A2.5B-Q4_K_XL.gguf" ;;
    sense)
        weights="$dir/SenseNova-Loop-9B/SenseNova-Loop-9B-native-Q6_K.gguf" ;;
    nan)
        weights="$dir/Nanbeige4.3-3B/Nanbeige4.3-3B-Q6_K.gguf" ;;
    *) exit 2 ;;
esac
if [[ $model == sense ]]; then
    server=${SENSE_SERVER:?set SENSE_SERVER to the SenseNova-enabled llama-server}
else
    server=${SERVER:?set SERVER to llama-server}
fi
unset GGML_CUDA_NANBEIGE_PAGE_RATIO LLAMA_NANBEIGE_K_CENTER LLAMA_NANBEIGE_Q4_FIT
unset LLAMA_NANBEIGE_Q8_LAYERS LLAMA_NANBEIGE_DENSE_TAIL
if curl -s --max-time 2 http://127.0.0.1:19245/health >/dev/null; then
    echo "Port 19245 is busy" >&2
    exit 1
fi
echo "$(date -Iseconds) start $name"
"$server" -m "$weights" --host 127.0.0.1 --port 19245 -ngl 99 -fa on \
    -c "$ctx" -np 1 -ctk "$type" -ctv "$type" -b 1024 -ub 256 \
    --cache-ram 0 --min-p 0 --fit off --jinja -lv 4 >"$name.log" 2>&1 &
pid=$!
trap 'kill -TERM "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true' EXIT
trap 'exit 1' INT TERM
for i in {1..360}; do
    if ! kill -0 "$pid" 2>/dev/null; then tail -6 "$name.log"; exit 1; fi
    if curl -sf --max-time 2 http://127.0.0.1:19245/health >/dev/null; then
        echo "ready $name $(nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader,nounits)"
        python -u "$root/minicpm5-chat.py" --model "$model" "${client[@]}" >"$name.jsonl" 2>"$name.err"
        echo "$(date -Iseconds) end $name $(nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader,nounits)"
        exit 0
    fi
    sleep 0.4
done
exit 1
