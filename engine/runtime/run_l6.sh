#!/usr/bin/env bash
# From the oak-direct NVMe lane. Run reference immediately after each GPU.
set -euo pipefail
cd "$(dirname "$0")"
q=/mnt/z/aiproject/qwen4-infra2
export PATH="$q/rocm102/bin:$PATH"
export LD_LIBRARY_PATH="$q/rocm102/lib:${LD_LIBRARY_PATH:-}"
export CCACHE_DIR=/mnt/z/aiproject/hy4-infra/cache/ccache
model=${MODEL:-/mnt/z/llmmodel/hy4.1/Hy4.1-flash-INT4}
case ${1:-} in
    hybrid) make -s build/bench_hybrid; exec ./build/bench_hybrid ;;
    reference)
        export OPENBLAS_NUM_THREADS=6
        exec uv run --offline --no-project --with numpy python reference.py "$model" dfly ;;
    0) args=() ;;
    1) args=(1) ;;
    *) echo "usage: bash run_l6.sh 0|1|reference|hybrid" >&2; exit 2 ;;
esac
make -s -j4
source ../core/gpu_idle.sh
idle || { echo "GPU preflight refused" >&2; exit 1; }
export -f idle
exec python3 "$q/cache/gpu_lock.py" --owner L6-dfly-sub3ms -- timeout 30s \
    bash -ec 'idle || exit 1; exec ./build/measure dfly "$@"' _ "$model" "${args[@]}"
