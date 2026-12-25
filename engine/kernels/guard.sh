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
