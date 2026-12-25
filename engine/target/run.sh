#!/usr/bin/env bash
# spec: adaptive generation. check/check8: paired serial reference vs adaptive/full.
# HY4_TOPOLOGY=A0 (default) | B25 (single tail E, CPU cold, prompt tiles <=8).
# HY4_VRAM_CASCADE=1: full DFly -> local hot screen -> exact surviving prefix.
# Example: HY4_TOPOLOGY=B25 HY4_KV=bf16 HY4_VRAM_CASCADE=1 bash run.sh check8 12 802 8778
# audit: paired serial pre/post-norm proposals. serve [capacity]: locked loopback smoke.
# bash engine/target/run.sh parity | bench [blocks] | speed [blocks] | decode N ID...
# Optional leading --profile NAME or HY4_EXPERT_PROFILE=global|code|math|zh|en|chat|code_zh.
# A named profile is exclusive with an explicit map, order or ranks.
# HY4_EXPERT_MAP=k1|k8 (live marginal slots), hot|block8 (fixed L8), prefix or file.
# HY4_KV=fp32|bf16|q8_0 (default fp32 <=4096, bf16 above), HY4_CHUNK=0..1024
# (default 0 <=4096, 128 above), HY4_COLD=split|cpu|stream. For a controlled
# 128 Ki A/B: HY4_BASE_SLOTS=533,4223 HY4_EXPERT_MAP=k1 HY4_REINVEST=0|1.
# These are caps, not overrides of the live VRAM/RAM checks.
# The binary itself accepts a file path; unset means budgeted prefix.
set -euo pipefail
start_dir=$PWD
if [[ ${1:-} == --profile ]]; then
    export HY4_EXPERT_PROFILE=${2:?expected profile name}
    shift 2
fi
if [[ -n ${HY4_PROFILE_FILE:-} && $HY4_PROFILE_FILE != /* ]]; then
    export HY4_PROFILE_FILE="$PWD/$HY4_PROFILE_FILE"
fi
cd "$(dirname "$0")"
q=/mnt/z/aiproject/qwen4-infra2
export PATH="$q/rocm102/bin:$PATH"
export LD_LIBRARY_PATH="$q/rocm102/lib:${LD_LIBRARY_PATH:-}"
export CCACHE_DIR=/mnt/z/aiproject/hy4-infra/cache/ccache
taskset -pc 0-8,10,12-20,22 "$BASHPID" >&2
export OMP_NUM_THREADS=10 OMP_PLACES='{0,12},{1,13},{2,14},{3,15},{4,16},{5,17},{6,18},{7,19},{8,20},{10,22}' OMP_PROC_BIND=close
echo "CPU threads: $OMP_NUM_THREADS places: $OMP_PLACES" >&2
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

# Filter a complete training order per owner; fixed A0 maps cannot migrate.
if [[ ${HY4_TOPOLOGY:-A0} == B25 && -z ${HY4_EXPERT_PROFILE:-} && -z ${HY4_EXPERT_MAP:-} && -z ${HY4_EXPERT_ORDER:-} && -z ${HY4_RANKS:-} ]]; then
    HY4_EXPERT_MAP=k1
fi
case ${HY4_EXPERT_MAP:-prefix} in
    prefix) unset HY4_EXPERT_MAP ;;
    k1|k8)
        src=../../tracks/hotset
        order=$PWD/build/l5-order/$HY4_EXPERT_MAP.order
        if [[ ! -s $order || $src/analyze.py -nt $order || $src/routes.npz -nt $order ]]; then
            "${PYTHON:-$oracle/.small/bin/python}" "$src/analyze.py" "$src/routes.npz" \
                --order "$HY4_EXPERT_MAP" --out "${order%/*}"
        fi
        export HY4_EXPERT_ORDER=$order
        unset HY4_EXPERT_MAP ;;
    hot|block8)
        # Match the L4 text-only 38/100-column budget; fit only on L5 train.
        src=../../tracks/hotset
        map=$PWD/build/l5-1558-4100/${HY4_EXPERT_MAP:-hot}.txt
        if [[ ! -s $map || $src/analyze.py -nt $map || $src/routes.npz -nt $map ]]; then
            "${PYTHON:-$oracle/.small/bin/python}" "$src/analyze.py" "$src/routes.npz" \
                --slots 1558 4100 --out "${map%/*}"
        fi
        export HY4_EXPERT_MAP=$map ;;
    /*) ;;
    *) export HY4_EXPERT_MAP="$start_dir/$HY4_EXPERT_MAP" ;;
esac
if [[ -n ${HY4_EXPERT_ORDER:-} && $HY4_EXPERT_ORDER != /* ]]; then
    export HY4_EXPERT_ORDER="$start_dir/$HY4_EXPERT_ORDER"
fi
echo "expert placement: ${HY4_EXPERT_PROFILE:-${HY4_EXPERT_ORDER:-${HY4_EXPERT_MAP:-prefix}}}" >&2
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
python3 "$q/cache/gpu_lock.py" --owner L21-domain-hotset-profiles -- timeout 30s \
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
