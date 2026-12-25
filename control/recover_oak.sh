#!/usr/bin/env bash
# Only called by recover_and_verify.ps1 and the bounded supervisor. Never build
# or update a checkout here. All paths are relative to the pre-staged OID.
set -euo pipefail
umask 077
base=/mnt/z/aiproject/hy4-infra
q=/mnt/z/aiproject/qwen4-infra2
lane=L25-recovery-hardening-and-gate
mask=0-8,12-20
safe=engine/target/build/safe

kernel_log() {
    local file=$1 status
    journalctl -k -b 0 --no-pager -o short-monotonic > "$file"
    grep -q 'kernel:' "$file"
    status=0
    grep -Ei 'hardware error|machine check (exception|events)|mce:.*(bank|logged)|uncorrect(ed|able)|soft lockup|hard lockup|I/O error|AER:.*(fatal|uncorrected)|amdgpu.*(reset|fault|error)|GPU reset|EDAC.*(CE |UE )' "$file" || status=$?
    [[ $status == 1 ]] || { echo "Stop: audit $file" >&2; exit 1; }
}

health() {
    local i d sib l3 start
    journalctl --list-boots --no-pager > "$run/boots"
    journalctl -k -b -1 --no-pager -o short-monotonic > "$run/previous"
    grep -q 'kernel:' "$run/previous"
    printf '%s  %s\n' "$previous_sha256" "$run/previous" | sha256sum --check --strict -
    kernel_log "$run/current"
    lscpu -e=CPU,SOCKET,CORE,NODE,CACHE,ONLINE > "$run/topology"
    for i in {0..23}; do
        d=/sys/devices/system/cpu/cpu$i
        sib=$(<"$d/topology/thread_siblings_list")
        l3=$(<"$d/cache/index3/shared_cpu_list")
        start=$((i%12/3*3))
        printf '%s %s %s\n' "$i" "$sib" "$l3"
        [[ $sib == "$((i%12)),$((i%12+12))" &&
           $l3 == "$start-$((start+2)),$((start+12))-$((start+14))" ]] ||
            { echo "CPU $i: re-audit changed SMT/L3 mapping" >&2; exit 1; }
    done > "$run/siblings"
    "$safe" engine/core/build/test-affinity 2>&1 | tee "$run/affinity.log"
    grep -F 'OpenMP verified' "$run/affinity.log" | grep -F 'places={0},{1},{2},{3},{4},{5},{6},{7},{8} '
    "$py" -B -m bench.affinity --check
    "$py" -B -c 'import numpy, h11, jinja2, jsonschema, tokenizers, torch, safetensors, PIL, openai, anthropic'
    [[ -r $GOLD && -r $MODEL/config.json ]]
    source engine/core/gpu_idle.sh
    idle
}

case $1 in
    start)
        # Invocation is bound to an authorized boot/T0, previous kernel log
        # and digests of the already linked bundle (including gpu_lock.py).
        shift
        [[ $# == 5 && $PWD == "$base/wt/$lane" && $1 =~ ^[0-9a-f]{40}$ && $2 =~ ^[0-9a-f]{32}$ ]]
        mountpoint -q /mnt/z
        [[ $(git rev-parse HEAD) == "$1" ]]
        dirty=$(git status --porcelain --untracked-files=all)
        [[ -z $dirty && -x $3 ]]
        run=$PWD/build/recovery/$2
        mkdir -p "$PWD/build/recovery"
        mkdir "$run"
        # Start a fresh leaf, not an arbitrary ancestor that happens to have
        # the same cpuset. No inherited HY4_*, device remapping or PYTHONPATH.
        exec systemd-run --user --scope --quiet -p "AllowedCPUs=$mask" \
            -p MemoryHigh=56G -p MemoryMax=57G -p MemorySwapMax=0 -- \
            env -i HOME="$HOME" PATH="$q/rocm102/bin:/usr/bin:/bin" LANG=C.UTF-8 \
            LD_LIBRARY_PATH="$q/rocm102/lib" CCACHE_DIR="$base/cache/ccache" \
            MODEL=/mnt/z/llmmodel/hy4.1/Hy4.1-flash-INT4 \
            GOLD="$base/wt/L0-oracle-and-spec/build-gold/full.npz" \
            PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 \
            HY4_SAFE_CORES=9 run="$run" py="$3" \
            "$3" -B -m control.recovery_guard suite "$1" "$4" "$5"
        ;;
    health) health ;;
    ras) kernel_log "$run/$2" ;;
    locked)
        shift
        source engine/core/gpu_idle.sh
        idle || exit 75
        # timeout includes the second idle sample and model load. No nested
        # run.sh (which would build, wait on the same lock and reset the clock).
        exec python3 "$q/cache/gpu_lock.py" --owner "$lane" -- timeout 30s \
            bash control/recover_oak.sh inner "$@"
        ;;
    inner)
        shift
        source engine/core/gpu_idle.sh
        idle || exit 75
        "$py" -B -m control.recovery_guard locked
        exec "$safe" "$@"
        ;;
    *) exit 2 ;;
esac
