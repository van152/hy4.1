#!/usr/bin/env bash
# bash engine/target/run.sh parity | bench [blocks] | speed [blocks] | decode N ID...
# HY4_EXPERT_MAP=hot (default), block8, prefix (L4), or path to L5 ASCII map.
# The binary itself accepts a file path; unset means budgeted prefix.
set -euo pipefail
start_dir=$PWD
cd "$(dirname "$0")"
q=/mnt/z/aiproject/qwen4-infra2
export PATH="$q/rocm102/bin:$PATH"
export LD_LIBRARY_PATH="$q/rocm102/lib:${LD_LIBRARY_PATH:-}"
export CCACHE_DIR=/mnt/z/aiproject/hy4-infra/cache/ccache
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-12} OMP_PLACES=${OMP_PLACES:-cores} OMP_PROC_BIND=close
echo "CPU threads: $OMP_NUM_THREADS places: $OMP_PLACES" >&2
model=${MODEL:-/mnt/z/llmmodel/hy4.1/Hy4.1-flash-INT4}
oracle=/mnt/z/aiproject/hy4-infra/wt/L0-oracle-and-spec
case ${1:-} in
    parity) [[ $# == 1 ]] ;;
    bench|speed) if [[ $# == 1 ]]; then set -- "$1" 1; fi ;;
    decode) [[ $# -ge 3 ]] ;;
    *) echo 'usage: bash run.sh parity | bench [blocks] | speed [blocks] | decode N ID...' >&2; exit 2 ;;
esac
make -s -j4 >&2
case ${HY4_EXPERT_MAP:-hot} in
    prefix) unset HY4_EXPERT_MAP ;;
    hot|block8)
        # Match the L4 text-only 38/100-column budget; fit only on L5 train.
        src=../../tracks/hotset
        map=build/l5-1558-4100/${HY4_EXPERT_MAP:-hot}.txt
        if [[ ! -s $map || $src/analyze.py -nt $map || $src/routes.npz -nt $map ]]; then
            "${PYTHON:-$oracle/.small/bin/python}" "$src/analyze.py" "$src/routes.npz" \
                --slots 1558 4100 --out "${map%/*}"
        fi
        export HY4_EXPERT_MAP=$map ;;
    /*) ;;
    *) export HY4_EXPERT_MAP="$start_dir/$HY4_EXPERT_MAP" ;;
esac
echo "expert map: ${HY4_EXPERT_MAP:-prefix}" >&2
guard() {
    local file used busy node fd count=0
    for file in /sys/class/drm/card*/device/mem_info_vram_used; do
        used=$(<"$file")
        busy=$(<"${file%/*}/gpu_busy_percent")
        # Runtime PM returns EBUSY while suspended. Never infer a numeric
        # sample: acquire the lock, open the render node read-only and recheck.
        if [[ -z $busy && $(<"${file%/*}/power/runtime_status") == suspended ]]; then
            [[ $used =~ ^[0-9]+$ ]] && ((used < 3072*1048576)) || exit 75
            if [[ $1 == preflight ]]; then
                echo "$file suspended, deferring busy check until locked" >&2
                ((++count))
                continue
            fi
            for node in "${file%/*}"/drm/renderD*; do
                exec {fd}<"/dev/dri/${node##*/}"
            done
            # Let the first (resume) utilization interval elapse.
            sleep 0.6
            used=$(<"$file")
            busy=$(<"${file%/*}/gpu_busy_percent")
        fi
        echo "$file $((used/1048576)) MiB $busy%" >&2
        [[ $used =~ ^[0-9]+$ && $busy =~ ^[0-9]+$ ]] && ((used < 3072*1048576 && busy <= 30)) || exit 75
        ((++count))
    done
    ((count >= 2)) || exit 75
}

guard preflight
export -f guard
if [[ $1 == parity ]]; then
    dir=$(mktemp -d build/golden.XXXXXX)
    echo "trace $dir" >&2
    set -- parity "$dir"
fi
python3 "$q/cache/gpu_lock.py" --owner L8-hotset-and-panel-gemm -- timeout 30s \
    bash -c 'set -eu; guard locked; exec build/target "$@"' _ "$model" "$@"
if [[ $1 == parity ]]; then
    "${PYTHON:-$oracle/.small/bin/python}" compare.py "$dir" "${GOLD:-$oracle/build-gold/full.npz}" "${EXTENDED:-}"
fi
