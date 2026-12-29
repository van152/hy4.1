#!/usr/bin/env bash
# Same locked serve-text path as bin/hy4-server; no tool is actually executed.
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
source "$root/engine/server/launch.sh"
target=${HY4_TARGET:-$root/engine/target/build/target}
[[ $target == /* ]] || target="$PWD/$target"
model=${MODEL:-/mnt/z/llmmodel/hy4.1/Hy4.1-flash-INT4}
[[ $model == /* ]] || model="$PWD/$model"
[[ $HY4_SAFE_CORES == 12 ]] || usage_error 'agent_bench requires 12 physical cores'
export HY4_SERVER_STATS=1 HY4_AGENT=${HY4_AGENT:-1}
export HY4_BASE_SLOTS=${HY4_BASE_SLOTS-704,4370}
if [[ -z $HY4_BASE_SLOTS ]]; then unset HY4_BASE_SLOTS; fi
run_worker "$python" -m engine.server.agent_bench "$target" "$model" "$@"
