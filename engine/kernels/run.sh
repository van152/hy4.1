#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export LD_LIBRARY_PATH="/mnt/z/aiproject/qwen4-infra2/rocm102/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-12} OMP_PLACES=${OMP_PLACES:-cores} OMP_PROC_BIND=close

source ./guard.sh
if [[ $1 == cpu ]]; then
    exec timeout 30s build/bench "$@"
fi
guard preflight
export -f guard
exec python3 /mnt/z/aiproject/qwen4-infra2/cache/gpu_lock.py --owner L2-core-kernels -- \
    timeout 30s bash -c 'set -eu; guard locked; exec build/bench "$@"' _ "$@"
