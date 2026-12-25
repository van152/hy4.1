#!/usr/bin/env bash
# Short, locked oak smokes. Run from the checkout; PYTHON must have the
# vision/bench dependencies (and server dependencies for the serve mode).
set -euo pipefail
cd "$(dirname "$0")/../.."
if [[ $# != 2 || ! $1 =~ ^[01]$ || ! $2 =~ ^(small|rect|full|serve)$ ]]; then
    echo 'usage: bash engine/vision/run.sh 0|1 small|rect|full|serve' >&2
    exit 2
fi
q=/mnt/z/aiproject/qwen4-infra2
export PATH="$q/rocm102/bin:$PATH"
export LD_LIBRARY_PATH="$q/rocm102/lib:${LD_LIBRARY_PATH:-}"
export CCACHE_DIR=/mnt/z/aiproject/hy4-infra/cache/ccache
export HY4_VIT="${MODEL:-/mnt/z/llmmodel/hy4.1/Hy4.1-flash-INT4}"
export HY4_VIT_DEVICE="$1"
if [[ $2 == serve ]]; then
    make -s -j4 -C engine/target >&2
    set -- -m engine.server --model "$HY4_VIT" --capacity 4608 --vision-device "$1"
else
    make -s -j4 -C engine/vision >&2
    if [[ $2 == full ]]; then
        set -- -m unittest -v engine.vision.test_hip.Native.test_full_device
    else
        size=64x96
        if [[ $2 == rect ]]; then size=256x288; fi
        py=${PYTHON:-python3}
        HY4_VIT_REFERENCE=$(mktemp engine/vision/build/reference.XXXXXXXX.npz)
        export HY4_VIT_REFERENCE
        trap 'rm -f -- "$HY4_VIT_REFERENCE"' EXIT
        "$py" -m bench.affinity --check -- "$py" -m engine.vision \
            --model "$HY4_VIT" --fixture "$size" --out "$HY4_VIT_REFERENCE"
        set -- -m unittest -v "engine.vision.test_hip.Native.test_$2"
    fi
fi
source engine/kernels/guard.sh
guard preflight
export -f guard
python3 "$q/cache/gpu_lock.py" --owner L14-hip-vit-sub200ms -- timeout 30s \
    bash -c '
        set -eu
        guard locked
        py=${PYTHON:-python3}
        exec "$py" -m bench.affinity --check -- "$py" "$@"
    ' _ "$@"
