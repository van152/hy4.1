#!/usr/bin/env bash
# Run one layer interval. bench.py owns input/output files and boundary checks.
set -euo pipefail
cd "$(dirname "$0")"
q=/mnt/z/aiproject/qwen4-infra2
export PATH="$q/rocm102/bin:$PATH"
export LD_LIBRARY_PATH="$q/rocm102/lib:${LD_LIBRARY_PATH:-}"
export CCACHE_DIR=/mnt/z/aiproject/hy4-infra/cache/ccache
export HY4_SAFE_CORES=9
program=build/prefill
if [[ ${1:-} == --snapshot ]]; then
    shift
    program="$3/prefill"
    [[ ${3%/*} == "$PWD/build" && -x $program && ! -L $program ]] ||
        { echo "Missing private prefill snapshot" >&2; exit 1; }
fi
mask=0-8,12-20
lock=/home/oak/aiproj_linux/qwen4-infra2-cache/gpu.lock
[[ -f "$lock" ]] || { echo "Missing shared GPU lock" >&2; exit 1; }
taskset -pc "$mask" "$BASHPID" >&2
source ../core/gpu_idle.sh
idle || exit 75
source ../../control/oak_scope.sh
scope=()
if ! scope_ok "$mask" 2>/dev/null; then
    scope=(systemd-run --user --scope --quiet --expand-environment=no
           -p AllowedCPUs="$mask" -p MemoryHigh=56G -p MemoryMax=57G -p MemorySwapMax=0 --)
fi
exec "${scope[@]}" taskset -c "$mask" flock -x "$lock" \
    timeout 60s bash -euc '
        source ../../control/oak_scope.sh
        scope_ok 0-8,12-20 || { echo "Missing verified CPU/memory scope" >&2; exit 1; }
        source ../core/gpu_idle.sh
        idle || exit 75
        exec ../target/build/safe "$@"
    ' _ "$program" "$@"
