# Sourced over SSH by recover_and_verify.ps1, with a frozen SHA and fresh log directory.
set -euo pipefail
umask 077
base=/mnt/z/aiproject/hy4-infra
repo=$base/hy4-infra.git
q=/mnt/z/aiproject/qwen4-infra2
mountpoint -q /mnt/z || { echo 'NVMe mount unavailable' >&2; exit 1; }
[[ -d $repo && $run == "$base"/wt/L20-grand-unification-v2/build/recovery/* ]]
case $cores in
    9) mask=0-8,12-20 ;;
    10) mask=0-8,10,12-20,22 ;;
    *) exit 2 ;;
esac
export HY4_SAFE_CORES=$cores
export PATH="$q/rocm102/bin:$PATH" LD_LIBRARY_PATH="$q/rocm102/lib:${LD_LIBRARY_PATH:-}"
export CCACHE_DIR="$base/cache/ccache"
unset KMP_AFFINITY GOMP_CPU_AFFINITY OMP_NUM_THREADS OMP_PLACES OMP_PROC_BIND
export OMP_DYNAMIC=FALSE

kernel_log() {
    local file=$1
    if ! journalctl -k -b 0 --no-pager -o short-monotonic > "$file" ||
       ! grep -q 'kernel:' "$file"; then
        dmesg --time-format=iso > "$file"
    fi
    [[ -s $file ]]
    if grep -Ei 'hardware error|machine check (exception|events)|mce:.*(bank|logged)|uncorrect(ed|able)|soft lockup|hard lockup|GPU reset|I/O error|AER:.*fatal' "$file"; then
        echo "Stop: inspect kernel errors in $file" >&2
        exit 1
    fi
}

collect() {
    mkdir -p "$(dirname "$run")"
    mkdir "$run"
    cd "$run"
    date --iso-8601=seconds
    hostname
    cat /proc/sys/kernel/random/boot_id > boot
    lscpu -e=CPU,SOCKET,CORE,NODE,CACHE,ONLINE | tee topology
    cat /proc/cpuinfo > cpuinfo
    journalctl --list-boots --no-pager > boots 2>&1 || echo 'Boot index unavailable'
    journalctl -k -b -1 --no-pager -o short-monotonic > previous 2>&1
    grep -q 'kernel:' previous || { echo 'Missing previous boot RAS evidence' >&2; exit 1; }
    journalctl -b -1 -n 200 -o short-precise --no-pager > previous.tail 2>&1 || :
    dmesg --time-format=iso > dmesg.log 2>&1 || echo 'dmesg unavailable'
    ls -l /sys/fs/pstore /var/lib/systemd/pstore /sys/devices/system/edac/mc > pstore 2>&1 || :
    if command -v ras-mc-ctl >/dev/null; then
        for flag in --status --error-count --errors; do
            ras-mc-ctl "$flag" >> ras 2>&1 || echo "Unavailable: ras-mc-ctl $flag"
        done
    fi
    grep -Ei 'mce|machine.check|hardware error|smca|ipid|edac|ecc|ghes|umc|synd|watchdog|lockup|thermal|aer|amdgpu|nvme' previous > previous.ras || :
    kernel_log current
    if grep -Ei 'hardware error|machine check (exception|events)|mce:.*(bank|logged)|uncorrect(ed|able)|soft lockup|hard lockup' previous; then
        if [[ $reviewed != 1 ]]; then
            echo 'Review previous boot RAS evidence before rerunning with -ReviewedPreviousBoot' >&2
            exit 1
        fi
    fi
    for i in {0..23}; do
        d=/sys/devices/system/cpu/cpu$i
        local sib l3 start=$((i%12/3*3))
        sib=$(<"$d/topology/thread_siblings_list")
        l3=$(<"$d/cache/index3/shared_cpu_list")
        printf '%s %s %s\n' "$i" "$sib" "$l3"
        [[ $sib == "$((i%12)),$((i%12+12))" &&
           $l3 == "$start-$((start+2)),$((start+12))-$((start+14))" ]] ||
            { echo "CPU $i: re-audit changed SMT/L3 mapping" >&2; exit 1; }
    done | tee siblings
}

# Use an existing restricted cgroup or request a transient user scope.
# Neither taskset alone nor a successful systemd-run without readback suffices.
scope_ok() {
    local cg dir high limit
    cg=$(awk -F: '$1=="0" {print $3}' /proc/self/cgroup)
    dir=/sys/fs/cgroup$cg
    [[ -n $cg && $(<"$dir/cpuset.cpus.effective") == "$1" &&
       $(<"$dir/memory.swap.max") == 0 && -r $dir/memory.peak && -r $dir/memory.events ]] || return 1
    high=$(<"$dir/memory.high")
    limit=$(<"$dir/memory.max")
    [[ $high =~ ^[0-9]+$ && $limit =~ ^[0-9]+$ ]] &&
        (( 0 < high && high < limit && limit <= 57*1024*1024*1024 ))
}
export -f scope_ok
pinned() {
    local -a scope=()
    if ! scope_ok "$mask"; then
        scope=(systemd-run --user --scope --quiet -p "AllowedCPUs=$mask"
               -p MemoryHigh=56G -p MemoryMax=57G -p MemorySwapMax=0 --)
    fi
    "${scope[@]}" taskset -c "$mask" bash -euc '
        scope_ok "$1" || { echo "Missing verified CPU/memory scope" >&2; exit 1; }
        shift
        exec "$@"
    ' _ "$mask" "$@"
}

health() {
    pinned c++ -std=c++17 -O2 cpu_affinity.launch.cc -o safe
    pinned c++ -std=c++17 -O2 -mavx2 -mfma -fopenmp cpu_affinity.test.cc -o test-affinity
    pinned ./safe ./test-affinity 2>&1 | tee affinity.log
    local places='{0},{1},{2},{3},{4},{5},{6},{7},{8}'
    if (( cores == 10 )); then places+=',{10}'; fi
    grep -F 'OpenMP verified' affinity.log | grep -F "places=$places "
    kernel_log after-probe
}

suite() {
    cd "$run"
    [[ $(<boot) == "$(< /proc/sys/kernel/random/boot_id)" ]]
    kernel_log before-suite
    [[ $(git --git-dir="$repo" rev-parse refs/heads/exp/L20-grand-unification-v2) == "$sha" ]]
    local src
    src="$(dirname "$run")/src-$sha"
    exec 8>"$src.lock"
    flock -n 8
    if [[ ! -e $src ]]; then
        git --git-dir="$repo" worktree add --detach "$src" "$sha"
    fi
    cd "$src"
    [[ $(git rev-parse HEAD) == "$sha" && -z $(git status --porcelain) ]]
    git rev-parse HEAD > "$run/commit.txt"
    export MODEL=/mnt/z/llmmodel/hy4.1/Hy4.1-flash-INT4
    export GOLD="$base/wt/L0-oracle-and-spec/build-gold/full.npz" PYTHON=$py
    export HY4_GRAPH=0 HY4_LC_BEAM=1 HY4_LC_LEAF_SWAP=0 HY4_PRE_NORM=0
    export HY4_TOPOLOGY=A0 HY4_VRAM_CASCADE=0 HY4_CHUNK=0 HY4_KV=fp32 HY4_EXPERT_MAP=k1
    unset HY4_RANKS HOT HY4_EXPERT_ORDER HY4_COLD HY4_BASE_SLOTS HY4_REINVEST HY4_LOAD_SYNC HSA_ENABLE_SDMA EXTENDED
    [[ -x $py && -r $GOLD && -r $MODEL/config.json ]]
    export HY4_TEST_MODEL="$MODEL" HY4_MODEL="$MODEL" HY4_VIT="$MODEL" HY4_TEST_SDK=1
    export HY4_TEST_CPU="$PWD/engine/target/build/test_decode"
    pinned "$py" -c 'import numpy, h11, jinja2, jsonschema, tokenizers, torch, safetensors, PIL, openai, anthropic'
    pinned "$run/safe" "$run/test-affinity"
    pinned "$py" -m bench.affinity --check
    pinned c++ -std=c++17 -O2 -pthread engine/core/tier_loader.test.cc -o "$run/loader"
    pinned "$run/loader" | tee "$run/loader.log"
    [[ $(grep -c 'policies=5 PASS$' "$run/loader.log") == 5 &&
       $(grep -c '^rejected and drained ' "$run/loader.log") == 7 ]]
    pinned make -C engine/target cpu-check 2>&1 | tee "$run/cpu.log"
    grep -Fx 'L9->L10 44 handoffs PASS' "$run/cpu.log"
    grep -Fx 'cascade 64 cases, 28 rollback cases, 224 first-round rows pruned PASS' "$run/cpu.log"
    pinned make -C engine/prefill check 2>&1 | tee "$run/prefill.log"
    pinned make -C engine/runtime build/bench_hybrid
    pinned engine/runtime/build/bench_hybrid | tee "$run/hybrid.log"
    pinned "$py" engine/target/test_compare.py -v 2>&1 | tee "$run/compare.log"
    pinned "$py" -m unittest discover -s engine/server -v 2>&1 | tee "$run/server.log"
    pinned "$py" -m unittest engine.vision.test_vision bench.test_suite bench.test_wire control.test_recovery -v \
        2>&1 | tee "$run/vision-bench.log"
    # unittest returns success on skips. Require the actual SDK, native
    # pipe, tool-cut and image checkpoints, not only Python stubs.
    for log in compare server vision-bench; do
        grep -Fx 'OK' "$run/$log.log"
    done
    for test in test_sdk_roundtrip test_native_cpu_turns test_native_vision test_every_tool_cut test_messages_tools_thinking_and_replay; do
        grep -F "$test (" "$run/server.log"
    done
    grep -F 'test_oracle (' "$run/vision-bench.log"
    pinned "$py" -m bench --out "$run/ref" parity "$(dirname "$GOLD")"
    pinned "$py" -m bench --out "$run/replay" replay
    pinned make -j4 -C engine/target 2>&1 | tee "$run/build.log"

    # run.sh is the sole GPU lock owner. Both idle checks, 30s timeout
    # (including load), ordered comparison and native serial parity are fatal.
    local en=(48 25 3477 341 269 8778 299 12749 2472 32 25)
    smoke parity parity
    HY4_TOPOLOGY=B25 smoke parity-B25 parity
    kernel_log "$run/beam.before"
    pinned bash engine/target/run.sh beam 2>&1 | tee "$run/beam.log"
    for ctx in 64 2048; do
        for width in 2 4; do
            grep -Fx "LC control exact ctx=$ctx B=$width logits=845824 ids+confidence=7" "$run/beam.log"
        done
    done
    kernel_log "$run/beam.after"
    smoke audit audit 17 "${en[@]}"
    pinned "$py" engine/target/audit.py "$run/audit.jsonl" | tee "$run/audit.txt"
    HY4_PRE_NORM=1 smoke pre check8 17 "${en[@]}"
    local b
    for b in 1 2 4; do
        HY4_LC_BEAM=$b smoke "post$b" check8 17 "${en[@]}"
    done
    HY4_LC_BEAM=2 HY4_LC_LEAF_SWAP=1 smoke swap check8 17 "${en[@]}"
    HY4_LC_BEAM=2 smoke adaptive check 17 "${en[@]}"
    # Exercise a non-aligned terminal tile and its first DFly capture.
    # Each cell checks its own serial reference, then all must match post1.
    local topology cascade
    for topology in A0 B25; do
        for cascade in 0 1; do
            HY4_TOPOLOGY=$topology HY4_VRAM_CASCADE=$cascade HY4_CHUNK=3 \
                smoke "$topology-c$cascade" check8 17 "${en[@]}"
        done
    done
    pinned "$py" -m control.verify_recovery "$run" "$cores" matrix | tee "$run/matrix.metrics"
    smoke speed speed 1
}

smoke() {
    local tag=$1
    shift
    kernel_log "$run/$tag.before"
    pinned bash engine/target/run.sh "$@" 2> >(tee "$run/$tag.stderr" >&2) | tee "$run/$tag.jsonl"
    local fusion=post
    if [[ $HY4_PRE_NORM == 1 ]]; then fusion=pre; fi
    pinned "$py" -m control.verify_recovery "$run/$tag.jsonl" "$cores" "$1" \
        --topology "$HY4_TOPOLOGY" --cascade "$HY4_VRAM_CASCADE" --chunk "$HY4_CHUNK" \
        --beam "$HY4_LC_BEAM" --swap "$HY4_LC_LEAF_SWAP" --fusion "$fusion" \
        --cap "${2:-0}" --prompt-len "$(($#-2))" | tee "$run/$tag.metrics"
    kernel_log "$run/$tag.after"
    {
        awk '/MemAvailable/ {print}' /proc/meminfo
        for f in /sys/class/drm/card*/device/mem_info_vram_used; do
            echo "$f $(<"$f")"
        done
    } | tee "$run/$tag.release"
}
