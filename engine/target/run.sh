#!/usr/bin/env bash
# spec: adaptive generation. check/check8: paired serial reference vs adaptive/full.
# audit: paired serial pre/post-norm proposals. serve [capacity]: locked loopback smoke.
set -euo pipefail
cd "$(dirname "$0")"
q=/mnt/z/aiproject/qwen4-infra2
export PATH="$q/rocm102/bin:$PATH"
export LD_LIBRARY_PATH="$q/rocm102/lib:${LD_LIBRARY_PATH:-}"
export CCACHE_DIR=/mnt/z/aiproject/hy4-infra/cache/ccache
export OMP_NUM_THREADS=12 OMP_PLACES=cores OMP_PROC_BIND=close
model=${MODEL:-/mnt/z/llmmodel/hy4.1/Hy4.1-flash-INT4}
oracle=/mnt/z/aiproject/hy4-infra/wt/L0-oracle-and-spec
case ${1:-} in
    parity) [[ $# == 1 ]] ;;
    bench|speed) if [[ $# == 1 ]]; then set -- "$1" 1; fi ;;
    serve) [[ $# -le 2 ]] ;;
    decode|spec|check|check8|audit) [[ $# -ge 3 ]] ;;
    *) echo 'usage: bash run.sh parity | bench [blocks] | speed [blocks] | serve [capacity] | {decode|spec|check|check8|audit} N ID...' >&2; exit 2 ;;
esac
make -s -j4 >&2
# Optional L5 train-only frequency placement. Allow a precomputed table
# for deployments without the L5 git object and the oracle's NumPy venv.
if [[ ${HOT:-0} == 1 && -z ${HY4_RANKS:-} ]]; then
    HY4_RANKS=$(mktemp build/ranks.XXXXXX)
    export HY4_RANKS
    git show 42830822e79731fb0e274b2d6636a516366e35d2:tracks/hotset/routes.npz |
        "${PYTHON:-$oracle/.small/bin/python}" rank.py > "$HY4_RANKS"
fi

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
python3 "$q/cache/gpu_lock.py" --owner L10-dfly-al-audit-and-server -- timeout 30s \
    bash -c '
        set -eu
        guard locked
        if [[ $2 == serve ]]; then
            if [[ -n ${HY4_RANKS:-} && $HY4_RANKS != /* ]]; then
                export HY4_RANKS="$PWD/$HY4_RANKS"
            fi
            cd ../..
            exec "${PYTHON:-python3}" -m engine.server --model "$1" --capacity "${3:-4096}"
        fi
        exec build/target "$@"
    ' _ "$model" "$@"
if [[ $1 == parity ]]; then
    "${PYTHON:-$oracle/.small/bin/python}" compare.py "$dir" "${GOLD:-$oracle/build-gold/full.npz}" "${EXTENDED:-}"
fi
