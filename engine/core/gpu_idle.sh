# Sourced by locked HIP launchers. Fail closed on unknown telemetry.
idle() {
    local dir used busy node monitor count=0
    for dir in /sys/class/drm/card[0-9]/device; do
        [[ -f "$dir/mem_info_vram_used" ]] || continue
        # A runtime-suspended AMD card returns EBUSY, not 0%. A read-only
        # render handle refreshes telemetry without changing power policy.
        if [[ $(< "$dir/power/runtime_status") == suspended ]]; then
            for node in "$dir"/drm/renderD*; do
                exec {monitor}<"/dev/dri/${node##*/}" || return 1
            done
            sleep 0.5
        fi
        used=$(< "$dir/mem_info_vram_used")
        busy=$(< "$dir/gpu_busy_percent")
        if [[ -n ${monitor:-} ]]; then exec {monitor}<&-; unset monitor; fi
        echo "$dir: $((used/1048576)) MiB, $busy% busy" >&2
        [[ $used =~ ^[0-9]+$ && $busy =~ ^[0-9]+$ ]] || return 1
        (( used < 3072*1048576 && busy <= 30 )) || return 1
        count=$((count+1))
    done
    (( count == 2 ))
}
