#!/usr/bin/env bash
# Isolated test launcher. Never stops/reconfigures the production service.
set -euo pipefail
d="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
context="${1:-131072}"
ubatch="${2:-512}"
if [[ ! "$context" =~ ^[0-9]+$ ]] || (( context < 1024 || context > 131072 )); then
  echo "Usage: $0 [context tokens (1024..131072)] [microbatch (256/384/512)]" >&2; exit 2
fi
case "$ubatch" in 256|384|512) ;; *) echo "Microbatch must be 256, 384, or 512" >&2; exit 2;; esac
if systemctl --user is-active --quiet neutrino2-server.service || curl -sS --max-time 2 http://127.0.0.1:2345/v1/models -o /dev/null 2>/dev/null; then
  echo "Original API is active. This experiment cannot coexist with it on a 12 GiB GPU." >&2
  echo "Arrange a separate maintenance window; this script never stops it." >&2; exit 3
fi
apps="$(nvidia-smi --id=0 --query-compute-apps=process_name --format=csv,noheader,nounits)"
if [[ -n "$apps" ]]; then echo "GPU has active compute processes; refusing to allocate." >&2; exit 4; fi
export CUDA_VISIBLE_DEVICES=0
export LD_LIBRARY_PATH="$d/native-server-portable:$d/cuda12-runtime/nvidia/cuda_runtime/lib:$d/cuda12-runtime/nvidia/cublas/lib"
exec "$d/native-server-portable/llama-server" -m "$d/neutrino-2-server.weights" -ngl 99 -c "$context" -b 1024 -ub "$ubatch" -np 1 --host 127.0.0.1 --port 18490 --jinja --fit off --no-warmup
