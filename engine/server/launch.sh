# Shared by bin/hy4-server and scripts/fast_bench.sh on oak-direct.
source "$root/control/launch.sh"
export HY4_SAFE_CORES=${HY4_SAFE_CORES:-12}
python=${PYTHON:-python3}
if [[ -z ${PYTHON:-} && -x $root/.venv/bin/python ]]; then
    python=$root/.venv/bin/python
fi

if [[ -n ${HY4_PROFILE_FILE:-} && $HY4_PROFILE_FILE != /* ]]; then
    export HY4_PROFILE_FILE="$PWD/$HY4_PROFILE_FILE"
fi

# The native loader and decode teams pin themselves. Don't pre-bind libgomp
# to a single CPU with build/safe on the 12-core path.
run_worker() {
    [[ -x $target ]] || blocked 'run make -C engine/target first'
    [[ -r $model/config.json && -r $model/model.safetensors.index.json ]] ||
        blocked "missing checkpoint metadata: $model"
    local rocm=/mnt/z/aiproject/qwen4-infra2/rocm102
    export PATH="$rocm/bin:$PATH" LD_LIBRARY_PATH="$rocm/lib:${LD_LIBRARY_PATH:-}"
    export HY4_KV=${HY4_KV:-q8_0} GPU_MAX_HW_QUEUES=${GPU_MAX_HW_QUEUES:-1}
    unset KMP_AFFINITY GOMP_CPU_AFFINITY OMP_PLACES OMP_PROC_BIND
    export OMP_NUM_THREADS=12
    export -f idle
    cd "$root"
    local to_cmd=()
    local timeout_spec=${HY4_TIMEOUT:-120s}
    if [[ -n $timeout_spec && $timeout_spec != 0 && $timeout_spec != none ]]; then
        to_cmd=(timeout "$timeout_spec")
    fi
    exec flock -x /home/oak/aiproj_linux/qwen4-infra2-cache/gpu.lock "${to_cmd[@]}" \
        taskset -c 0-11 bash -euc '
            # VRAM can clear before the last owner releases its host pages.
            # Give W4 a short grace period; the loader owns the actual budget.
            for attempt in {1..10}; do
                if idle; then
                    if (( attempt == 10 )) || awk "/^MemAvailable:/ {exit (\$2 < 58200*1024)}" /proc/meminfo; then
                        exec "$@"
                    fi
                fi
                sleep 0.5
            done
            exit 75
        ' _ "$@"
}
