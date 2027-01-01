#!/usr/bin/env bash
# Direct, uncached serve-text; use the same launcher as the loopback server.
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
source "$root/engine/server/launch.sh"
if [[ ${1:-} == -h || ${1:-} == --help ]]; then
    cat <<'HELP'
Usage: scripts/fast_bench.sh [TARGET] [code|math|zh|en|all|hard] [CAPACITY]
Defaults: engine/target/build/target, code (Fib96 + LIS64), 4096.
  scripts/fast_bench.sh all
  scripts/fast_bench.sh code 32768
  scripts/fast_bench.sh all 204800
  scripts/fast_bench.sh hard 204800
  HY4_EXPERT_PROFILE=code_zh scripts/fast_bench.sh all 4096
HY4_EXPERT_PROFILE pins residency across cases; unset switches tables by domain.
At 4096, code uses code_zh; all/hard then morph to math, zh and en.
Each prompt is fresh. "all" measures short outputs. "hard" reports visible
answers for review. A length-capped turn may have only thinking_chars.
HELP
    exit 0
fi
case ${1:-} in
    code|math|zh|en|all|hard) set -- "$root/engine/target/build/target" "$@" ;;
esac
(( $# <= 3 )) || usage_error 'too many arguments'
[[ $HY4_SAFE_CORES == 12 ]] || usage_error 'fast_bench requires 12 physical cores'
target=${1:-$root/engine/target/build/target}
profile=${2:-code}
capacity=${3:-${HY4_MAX_CTX:-${HY4_CAPACITY:-4096}}}
model=${HY4_MODEL:-${MODEL:-/mnt/z/llmmodel/hy4.1/Hy4.1-flash-INT4}}
[[ $target == /* ]] || target="$PWD/$target"
[[ $model == /* ]] || model="$PWD/$model"
# Compact expert views have a fixed placement for the life of the process.
if [[ -f $model/gguf_experts.json && -z ${HY4_EXPERT_PROFILE:-} ]]; then
    case $profile in
        all|hard|code) export HY4_EXPERT_PROFILE=code_zh ;;
        *) export HY4_EXPERT_PROFILE="$profile" ;;
    esac
fi
number "$capacity" "$max_context" && (( capacity >= 2 )) || usage_error 'bad capacity'
run_worker "$python" -m engine.server.bench "$target" "$model" "$profile" "$capacity"
