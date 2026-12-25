#!/usr/bin/env bash
# In the lane's NVMe worktree: bash engine/core/run_l1.sh catalog|lookup|bus|load
set -euo pipefail
cd "$(dirname "$0")"
q=/mnt/z/aiproject/qwen4-infra2
export PATH="$q/rocm102/bin:$PATH"
export LD_LIBRARY_PATH="$q/rocm102/lib:${LD_LIBRARY_PATH:-}"
export CCACHE_DIR=/mnt/z/aiproject/hy4-infra/cache/ccache
model=${MODEL:-/mnt/z/llmmodel/hy4.1/Hy4.1-flash-INT4}
make -s -j4
case ${1:-} in
    catalog|lookup) exec ./build/measure "$1" "$model" ;;
    bus|load) ;;
    *) echo "usage: bash run_l1.sh catalog|lookup|bus|load" >&2; exit 2 ;;
esac

idle() {
    local dir used busy node monitor count=0
    for dir in /sys/class/drm/card[0-9]/device; do
        [[ -f "$dir/mem_info_vram_used" ]] || continue
        # A runtime-suspended AMD card returns EBUSY, not 0%. A read-only
        # render handle refreshes telemetry without changing power policy.
        if [[ $(< "$dir/power/runtime_status") == suspended ]]; then
            for node in "$dir"/drm/renderD*; do
                exec {monitor}<"/dev/dri/${node##*/}" || return 1
            done
            sleep 0.5
        fi
        used=$(< "$dir/mem_info_vram_used")
        busy=$(< "$dir/gpu_busy_percent")
        if [[ -n ${monitor:-} ]]; then exec {monitor}<&-; unset monitor; fi
        echo "$dir: $((used/1048576)) MiB, $busy% busy" >&2
        [[ $used =~ ^[0-9]+$ && $busy =~ ^[0-9]+$ ]] || return 1
        (( used < 3072*1048576 && busy <= 30 )) || return 1
        count=$((count+1))
    done
    (( count == 2 ))
}
idle || { echo "GPU preflight refused" >&2; exit 1; }
export -f idle
exec python3 "$q/cache/gpu_lock.py" --owner L1-memory-tier-loader -- timeout 30s \
    bash -ec 'idle || exit 1; exec ./build/measure "$@"' _ "$1" "$model"
