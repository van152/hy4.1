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
