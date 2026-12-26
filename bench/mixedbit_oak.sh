#!/usr/bin/env bash
# From the repo root after make -f bench/mixedbit_live.mk and --check-pair:
# bash bench/mixedbit_oak.sh w4 screen build-l37/w4-screen
# bash bench/mixedbit_oak.sh cal speed build-l37/cal-speed
# bash bench/mixedbit_oak.sh hyr screen build-l37/hyr-zh zh
# bash bench/mixedbit_oak.sh cal 131072 build-l37/cal-128
# Use a fresh output directory for every invocation; failure leaves no .jsonl.
set -euo pipefail
if (( $# < 3 || $# > 4 )); then
    echo "usage: $0 {w4|cal|hyr} {screen|speed|32768|131072} OUT [code|zh|math|en|all]" >&2
    exit 2
fi
export HY4_SAFE_CORES=9
taskset -pc 0-8,12-20 "$$" >/dev/null
root=/mnt/z/aiproject/hy4-infra
model=/mnt/z/llmmodel/hy4.1/Hy4.1-flash-INT4
lock=/home/oak/aiproj_linux/qwen4-infra2-cache/gpu.lock
export LD_LIBRARY_PATH=/mnt/z/aiproject/qwen4-infra2/rocm102/lib:${LD_LIBRARY_PATH:-}
export HY4_KV=q8_0 HY4_EXPERT_PROFILE=global HY4_OVERLAP=0 HY4_TOPOLOGY=A0 GPU_MAX_HW_QUEUES=1
export OMP_NUM_THREADS=9 OMP_PLACES='{0},{1},{2},{3},{4},{5},{6},{7},{8}'
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=9
unset HY4_COLD_CACHE HY4_BENCH_HYR HY4_EXPERT_MAP HY4_EXPERT_ORDER HY4_PROFILE_FILE HY4_LOAD_SYNC
export HY4_REINVEST=1
case $1 in
    w4) export HY4_COLD_FORMAT=w4 ;;
    cal|hyr)
        export HY4_COLD_FORMAT=mixedbit HY4_COLD_CACHE=$root/cache/cold_cal.hycb
        if [[ $1 == hyr ]]; then export HY4_BENCH_HYR=1; fi ;;
    *) exit 2 ;;
esac
domain=${4:-all}
case $2 in
    screen|speed) mode=$2; cap=512; slots=1190,4120 ;;
    32768|131072)
        mode=long; cap=$2; domain=zh
        if [[ $cap == 32768 ]]; then slots=1140,4110; else slots=900,4120; fi ;;
    *) exit 2 ;;
esac
export HY4_BASE_SLOTS=${L37_SLOTS:-$slots}
case $domain in code|zh|math|en|all) ;; *) exit 2 ;; esac
out=$3
mkdir -- "$out"
py=$root/wt/L0-oracle-and-spec/.small/bin/python
"$py" -B -c 'from bench.mixedbit_gate import cases, MODEL
for d, ids in cases(MODEL).items(): print(d, *ids)' > "$out/ids"
awk -v d="$domain" 'd=="all" || d==$1' "$out/ids" > "$out/input"
sha256sum "$out/ids" "$out/input" engine/target/build/{profiles.bin,mixedbit_live} > "$out/sha256"
source engine/core/gpu_idle.sh
export -f idle
# A busy pre-check only queues for the lock. Admission requires a fresh
# successful idle check inside it. No retry of a failed measurement.
idle || echo "waiting for exclusive idle window" >&2
flock -x "$lock" timeout 60s bash -euc '
    idle || exit 75
    awk "/^SwapTotal:/ {ok=(\$2==0)} END {exit !ok}" /proc/meminfo
    exec "$@"
' _ engine/target/build/safe engine/target/build/mixedbit_live \
    "$model" "$cap" "$mode" "$out/input" "$out" > "$out/$mode.part"
mv -- "$out/$mode.part" "$out/$mode.jsonl"
sha256sum "$out/$mode.jsonl" "$out/$mode.i8"
