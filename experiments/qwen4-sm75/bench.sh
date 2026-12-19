#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
RESULTS="$ROOT/../qwen4-v100-100k-20261219"
cd "$RESULTS"
export CUDA_VISIBLE_DEVICES=GPU-1d64d3a4-4aea-87ec-9048-33a5217efd79,GPU-30acbf2b-a41a-8b88-e298-fe66c4138b29
export LD_LIBRARY_PATH="${QWEN_TEST_BIN_DIR:-$ROOT/local-bin}"
BIN="$LD_LIBRARY_PATH/llama-bench"
WEIGHTS="$HOME/models/Qwen4-35B-A3B/Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf"
gate() {
  local ok=0
  for i in {1..20}; do
    if nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits |
      awk -F, '($1==0 && $2>1024)||($1==1 && $2>3584)||$3>25{bad=1} END{exit bad || NR!=2}'; then
      ok=$((ok+1)); [[ $ok -ge 2 ]] && return 0
    else
      ok=0
    fi
    sleep 2
  done
  echo 'GPU busy; leave unrelated jobs alone' >&2
  return 75
}
run() {
  local mode="$1" depth="$2" split="$3" suffix="$4"
  gate || return "$?"
  local name="sm75-${mode}-d${depth//,/-}-${split//\//-}-$suffix"
  if [[ -s "$name.json" ]] && jq -e 'length > 0' "$name.json" >/dev/null 2>&1; then echo "Already complete: $name"; return 0; fi
  echo "Starting $name: $(date -Is)"
  if GGML_CUDA_QWEN4_SM75_SPARSE="$mode" timeout 260s "$BIN" -m "$WEIGHTS" -ngl 99 -sm layer -ts "$split" -fa on -lzm off -t 12 -o json -b 1024 -ub 512 -d "$depth" -p 1024 -n 0 -r 4 --progress >"$name.json" 2>"$name.log"; then
    jq -r '.[]|[.n_depth,.avg_ts,.stddev_ts,.samples_ts]|@json' "$name.json"
  else
    printf "Run failed: %s\n" "$name"; tail -12 "$name.log"; return 1
  fi
}
for _ in {1..180}; do
 [[ -x "$BIN" ]] && break
 sleep 3
done
[[ -x "$BIN" ]]
ldd "$BIN" | grep 'libggml-cuda' || true
if [[ $# -eq 4 ]]; then run "$@"; exit; fi
run off 8000,32000,100000 60/40 A || test "$?" -ne 75
run narrow 8000,32000,100000 60/40 B || test "$?" -ne 75
run wide 8000,32000,100000 60/40 C || test "$?" -ne 75
run narrow 100000 60/40 B2 || test "$?" -ne 75
run off 100000 60/40 A2 || test "$?" -ne 75
