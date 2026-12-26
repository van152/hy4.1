# Shared by the CLI entry points and target/run.sh. Never build or install here.
source "$root/control/oak_scope.sh"
source "$root/engine/core/gpu_idle.sh"

usage_error() { echo "${0##*/}: $* (see --help)" >&2; exit 2; }
blocked() { echo "${0##*/}: $*" >&2; exit 78; }
max_context=204800
number() { [[ $1 =~ ^[1-9][0-9]{0,5}$ ]] && (( $1 <= $2 )); }

profile_args=()
select_profile() {
    (( ! ${#profile_args[@]} )) || usage_error 'duplicate --profile'
    case $1 in
        global|code|math|zh|en|chat|code_zh) profile_args=(--profile "$1") ;;
        *) usage_error 'expected profile: global|code|math|zh|en|chat|code_zh' ;;
    esac
}

validate_profile() {
    if [[ ${HY4_COLD_FORMAT:-w4} == mixedbit ]]; then
        [[ -n ${HY4_COLD_CACHE:-} ]] || usage_error 'mixedbit requires HY4_COLD_CACHE'
        [[ ${HY4_COLD:-cpu} == cpu ]] || usage_error 'mixedbit requires CPU cold'
        [[ $HY4_COLD_CACHE == /* ]] || export HY4_COLD_CACHE="$PWD/$HY4_COLD_CACHE"
    fi
    if (( ! ${#profile_args[@]} )) && [[ -v HY4_EXPERT_PROFILE ]]; then
        select_profile "$HY4_EXPERT_PROFILE"
    fi
    if (( ${#profile_args[@]} )); then
        [[ -z ${HY4_EXPERT_ORDER:-}${HY4_EXPERT_MAP:-}${HY4_RANKS:-} ]] ||
            usage_error 'profile conflicts with explicit order, map or ranks'
    fi
}

launch() {
    local model=$1
    shift
    local q=/mnt/z/aiproject/qwen4-infra2 mask
    export HY4_SAFE_CORES=${HY4_SAFE_CORES:-9}
    case $HY4_SAFE_CORES in
        9) mask=0-8,12-20 ;;
        10) mask=0-8,10,12-20,22 ;;
        *) usage_error 'HY4_SAFE_CORES must be 9 or 10' ;;
    esac
    [[ -r $model/config.json && -r $model/model.safetensors.index.json ]] ||
        blocked "missing checkpoint metadata: $model"
    [[ -x $root/engine/target/build/safe && -x $root/engine/target/build/target ]] ||
        blocked 'run make -C engine/target first'
    [[ -r $q/cache/gpu_lock.py ]] || blocked 'missing oak GPU lock'
    export PATH="$q/rocm102/bin:$PATH"
    export LD_LIBRARY_PATH="$q/rocm102/lib:${LD_LIBRARY_PATH:-}"
    unset KMP_AFFINITY GOMP_CPU_AFFINITY OMP_NUM_THREADS OMP_PLACES OMP_PROC_BIND
    idle || exit 75
    export -f idle
    pinned python3 "$q/cache/gpu_lock.py" --owner L28-final-unification-v3 -- timeout 30s \
        bash -euc 'idle || exit 75; exec "$@"' _ "$root/engine/target/build/safe" "$@"
}
