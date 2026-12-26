#!/usr/bin/env bash
# spec: adaptive generation. check/check8: paired serial reference vs adaptive/full.
# check-width: compare both adaptive policies (HY4_VEFF first) with one serial run.
# check-beam: compare B=1/2/4 then B=4 with leaf swap at the selected width policy.
# Both accept N ID... like check; each JSON trial marker overrides startup settings.
# HY4_TOPOLOGY=A0 (default) | B25 (single tail E, CPU cold, prompt tiles <=8).
# HY4_VRAM_CASCADE=1: full DFly -> local hot screen -> exact surviving prefix.
# Example: HY4_TOPOLOGY=B25 HY4_KV=bf16 HY4_VRAM_CASCADE=1 bash run.sh check8 12 802 8778
# audit: paired serial pre/post-norm proposals. serve [capacity]: locked loopback smoke.
# HY4_GREEDY=device (8 B/row) | host (default, full logits) | check (both,
# identical head). speed checks IDs only; parity/bench always replay full logits.
# bash engine/target/run.sh parity | bench [blocks] | speed [blocks] | decode N ID...
# HY4_OVERLAP=1 to overlap events (default 0); fenced bench always uses that order.
# HY4_VEFF=online (causal rate selector) | legacy (fixed DDR price model).
# HY4_LC_BEAM=1|2|4; HY4_LC_LEAF_SWAP=1 requires B=2 or B=4.
# Optional leading --profile NAME or HY4_EXPERT_PROFILE=global|code|math|zh|en|chat|code_zh.
# A named profile is exclusive with an explicit map, order or ranks.
# HY4_EXPERT_MAP=k1|k8 (live marginal slots), hot|block8 (fixed L8), prefix or file.
# HY4_KV=fp32|bf16|q8_0 (default fp32 <=4096, bf16 above), HY4_CHUNK=0..1024
# (default 0 <=4096, 128 above), HY4_COLD=split|cpu|stream. For a controlled
# 128 Ki A/B: HY4_BASE_SLOTS=533,4223 HY4_EXPERT_MAP=k1 HY4_REINVEST=0|1.
# These are caps, not overrides of the live VRAM/RAM checks.
# Opt-in lossy RAM only; W4 remains the default. Build once on the same
# host/checkpoint under the safe cpuset (CPU-only, ~46.53 GiB on NVMe):
#   make -C engine/core build/pack_mixedbit
#   HY4_SAFE_CORES=9 engine/core/build/pack_mixedbit "$MODEL" "$PWD/engine/core/build/cold.hycb"
#   HY4_COLD_FORMAT=mixedbit HY4_COLD_CACHE="$PWD/engine/core/build/cold.hycb" HY4_KV=bf16 \
#       bash engine/target/run.sh serve 131072
# Do not set HY4_COLD=split/stream with mixedbit; GPU experts stay raw.
# The binary itself accepts a file path; unset means budgeted prefix.
set -euo pipefail
# Pin the build too: build/safe runs only after make has finished.
export HY4_SAFE_CORES=${HY4_SAFE_CORES:-9}
[[ $HY4_SAFE_CORES == 9 ]] || { echo "oak requires 9 healthy cores" >&2; exit 2; }
taskset -pc 0-8,12-20 "$$" >/dev/null
start_dir=$PWD
root=$(cd -- "$(dirname -- "$0")/../.." && pwd -P)
source "$root/control/launch.sh"
case ${1:-} in
    --profile) select_profile "${2:-}"; shift 2 ;;
    --profile=*) select_profile "${1#*=}"; shift ;;
esac
validate_profile
if (( ${#profile_args[@]} )); then
    [[ ${HOT:-0} != 1 ]] || usage_error 'profile conflicts with HOT ranks'
    export HY4_EXPERT_PROFILE=${profile_args[1]}
fi
if [[ -n ${HY4_PROFILE_FILE:-} && $HY4_PROFILE_FILE != /* ]]; then
    export HY4_PROFILE_FILE="$PWD/$HY4_PROFILE_FILE"
fi
cd "$(dirname "$0")"
q=/mnt/z/aiproject/qwen4-infra2
export PATH="$q/rocm102/bin:$PATH"
export LD_LIBRARY_PATH="$q/rocm102/lib:${LD_LIBRARY_PATH:-}"
export CCACHE_DIR=/mnt/z/aiproject/hy4-infra/cache/ccache
model=${MODEL:-/mnt/z/llmmodel/hy4.1/Hy4.1-flash-INT4}
oracle=/mnt/z/aiproject/hy4-infra/wt/L0-oracle-and-spec
case ${1:-} in
    parity|beam|greedy-test) [[ $# == 1 ]] ;;
    bench|speed) if [[ $# == 1 ]]; then set -- "$1" 1; fi ;;
    serve) [[ $# -le 2 ]] ;;
    decode|spec|check|check8|check-width|check-beam|audit) [[ $# -ge 3 ]] ;;
    *) echo 'usage: bash run.sh parity | beam | greedy-test | bench [blocks] | speed [blocks] | serve [capacity] | {decode|spec|check|check8|check-width|check-beam|audit} N ID...' >&2; exit 2 ;;
esac
if [[ $1 == beam ]]; then
    make -s build/safe >&2
    make -s -j4 -C ../runtime build/measure >&2
elif [[ $1 == greedy-test ]]; then
    make -s -j4 build/safe build/test_greedy_gpu >&2
else
    make -s -j4 >&2
fi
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
idle || exit 75
export -f idle
if [[ $1 == parity ]]; then
    dir=$(mktemp -d build/golden.XXXXXX)
    echo "trace $dir" >&2
    set -- parity "$dir"
fi
# Use the shared inode directly; the NTFS metadata sidecar is not reliable.
flock -x /home/oak/aiproj_linux/qwen4-infra2-cache/gpu.lock timeout 30s \
    bash -c '
        set -eu
        idle || exit 75
        if [[ $2 == greedy-test ]]; then exec build/safe build/test_greedy_gpu; fi
        if [[ $2 == beam ]]; then
            exec build/safe ../runtime/build/measure beam "$1"
        fi
        if [[ $2 == serve ]]; then
            if [[ -n ${HY4_RANKS:-} && $HY4_RANKS != /* ]]; then
                export HY4_RANKS="$PWD/$HY4_RANKS"
            fi
            cd ../..
            exec engine/target/build/safe "${PYTHON:-python3}" -m engine.server --model "$1" --capacity "${3:-4096}"
        fi
        exec build/safe build/target "$@"
    ' _ "$model" "$@"
if [[ $1 == parity ]]; then
    "${PYTHON:-$oracle/.small/bin/python}" compare.py "$dir" "${GOLD:-$oracle/build-gold/full.npz}" "${EXTENDED:-}"
fi
