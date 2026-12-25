#!/usr/bin/env bash
# Run one layer interval. bench.py owns input/output files and boundary checks.
set -euo pipefail
cd "$(dirname "$0")"
q=/mnt/z/aiproject/qwen4-infra2
export PATH="$q/rocm102/bin:$PATH"
export LD_LIBRARY_PATH="$q/rocm102/lib:${LD_LIBRARY_PATH:-}"
export CCACHE_DIR=/mnt/z/aiproject/hy4-infra/cache/ccache
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-11} OMP_PLACES=cores OMP_PROC_BIND=close
source ../core/gpu_idle.sh
idle || exit 75
python3 "$q/cache/gpu_lock.py" --owner L9-fast-prefill-and-longctx -- timeout 30s \
    bash -c 'set -eu; source ../core/gpu_idle.sh; idle || exit 75; exec build/prefill "$@"' _ "$@"
