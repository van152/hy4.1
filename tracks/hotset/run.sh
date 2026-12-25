#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PATH="/mnt/z/aiproject/qwen4-infra2/rocm102/bin:$PATH"
export LD_LIBRARY_PATH="/mnt/z/aiproject/qwen4-infra2/rocm102/lib:${LD_LIBRARY_PATH:-}"
export CCACHE_DIR="/mnt/z/aiproject/hy4-infra/cache/ccache"
export OMP_NUM_THREADS=12 OMP_PLACES=cores OMP_PROC_BIND=close
source ../../engine/kernels/guard.sh
guard preflight
export -f guard
exec python3 /mnt/z/aiproject/qwen4-infra2/cache/gpu_lock.py --owner L5-expert-trace-and-hotset -- \
    timeout 30s bash -c 'set -eu; guard locked; exec build/replay "$@"' _ "$@"
