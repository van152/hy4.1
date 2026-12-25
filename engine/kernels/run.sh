#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export LD_LIBRARY_PATH="/mnt/z/aiproject/qwen4-infra2/rocm102/lib:${LD_LIBRARY_PATH:-}"
taskset -pc 0-8,10,12-20,22 "$BASHPID" >&2
export OMP_NUM_THREADS=10 OMP_PLACES='{0,12},{1,13},{2,14},{3,15},{4,16},{5,17},{6,18},{7,19},{8,20},{10,22}' OMP_PROC_BIND=close

source ./guard.sh
if [[ $1 == cpu ]]; then
    exec timeout 30s build/bench "$@"
fi
guard preflight
export -f guard
exec python3 /mnt/z/aiproject/qwen4-infra2/cache/gpu_lock.py --owner L13-grand-unification-v1 -- \
    timeout 30s bash -c 'set -eu; guard locked; exec build/bench "$@"' _ "$@"
