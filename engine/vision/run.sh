#!/usr/bin/env bash
# CPU reference is intentionally outside the GPU lease.
set -euo pipefail
cd "$(dirname "$0")/../.."
if [[ $# != 3 || ! $1 =~ ^[01]$ || ! $2 =~ ^(small|rect|full)$ ||
      ! $3 =~ ^(fp32|bf16|fp16|fp16x2)$ ]]; then
    echo 'usage: bash engine/vision/run.sh 0|1 small|rect|full fp32|bf16|fp16|fp16x2' >&2
    exit 2
fi
q=/mnt/z/aiproject/qwen4-infra2
export PATH="$q/rocm102/bin:$PATH"
export LD_LIBRARY_PATH="$q/rocm102/lib:${LD_LIBRARY_PATH:-}"
export CCACHE_DIR=/mnt/z/aiproject/hy4-infra/cache/ccache
export HY4_VIT="${MODEL:-/mnt/z/llmmodel/hy4.1/Hy4.1-flash-INT4}"
export HY4_VIT_DEVICE="$1" HY4_VIT_MATH="$3"
make -s -j4 -C engine/vision >&2
test=full_device
if [[ $2 != full ]]; then
    test=$2
    size=64x96
    if [[ $2 == rect ]]; then size=256x288; fi
    py=${PYTHON:-python3}
    HY4_VIT_REFERENCE=$(mktemp engine/vision/build/reference.XXXXXXXX.npz)
    export HY4_VIT_REFERENCE
    trap 'rm -f -- "$HY4_VIT_REFERENCE"' EXIT
    "$py" -m bench.affinity --check -- "$py" -m engine.vision \
        --model "$HY4_VIT" --fixture "$size" --out "$HY4_VIT_REFERENCE"
fi
source engine/core/gpu_idle.sh
idle
export -f idle
python3 "$q/cache/gpu_lock.py" --owner L19-vit-wmma-and-engram-prefetch -- timeout 30s \
    bash -c '
        set -eu
        idle
        py=${PYTHON:-python3}
        exec "$py" -m bench.affinity --check -- "$py" -m unittest -v "engine.vision.test_hip.Native.test_$1"
    ' _ "$test"
