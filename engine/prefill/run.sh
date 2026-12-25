#!/usr/bin/env bash
# Run one layer interval. bench.py owns input/output files and boundary checks.
set -euo pipefail
cd "$(dirname "$0")"
q=/mnt/z/aiproject/qwen4-infra2
export PATH="$q/rocm102/bin:$PATH"
export LD_LIBRARY_PATH="$q/rocm102/lib:${LD_LIBRARY_PATH:-}"
export CCACHE_DIR=/mnt/z/aiproject/hy4-infra/cache/ccache
taskset -pc 0-8,10,12-20,22 "$BASHPID" >&2
export OMP_NUM_THREADS=10 OMP_PLACES='{0,12},{1,13},{2,14},{3,15},{4,16},{5,17},{6,18},{7,19},{8,20},{10,22}' OMP_PROC_BIND=close
source ../core/gpu_idle.sh
idle || exit 75
python3 "$q/cache/gpu_lock.py" --owner L13-grand-unification-v1 -- timeout 30s \
    bash -c 'set -eu; source ../core/gpu_idle.sh; idle || exit 75; exec build/prefill "$@"' _ "$@"
