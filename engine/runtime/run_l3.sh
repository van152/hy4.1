#!/usr/bin/env bash
# From the oak-direct NVMe lane. CPU-only reference runs outside the GPU lock.
# MAX_CTX=32768 overrides the plan sweep or load's default of 131072.
# Run engram and dfly before reference to produce the local comparison data.
set -euo pipefail
cd "$(dirname "$0")"
q=/mnt/z/aiproject/qwen4-infra2
export PATH="$q/rocm102/bin:$PATH"
export LD_LIBRARY_PATH="$q/rocm102/lib:${LD_LIBRARY_PATH:-}"
export CCACHE_DIR=/mnt/z/aiproject/hy4-infra/cache/ccache
model=${MODEL:-/mnt/z/llmmodel/hy4.1/Hy4.1-flash-INT4}
case ${1:-} in
    reference)
        export OPENBLAS_NUM_THREADS=6
        exec uv run --offline --no-project --with numpy python reference.py "$model" ;;
    cache|plan|load|engram|dfly) ;;
    *) echo "usage: bash run_l3.sh cache|plan|load|engram|dfly|reference" >&2; exit 2 ;;
esac
make -s -j4
if [[ $1 == cache ]]; then exec ./build/measure cache; fi
source ../core/gpu_idle.sh
idle || { echo "GPU preflight refused" >&2; exit 1; }
export -f idle
exec python3 "$q/cache/gpu_lock.py" --owner L3-kv-engram-dfly -- timeout 30s \
    bash -ec 'idle || exit 1; exec ./build/measure "$@"' _ "$1" "$model"
