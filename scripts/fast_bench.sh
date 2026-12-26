#!/usr/bin/env bash
# Ultra-fast real-machine speed + quality sanity bench for hy4-infra (12 cores, Q8 KV).
# Usage: ./scripts/fast_bench.sh [build/target_path] [profile]
set -euo pipefail

BIN="${1:-engine/target/build/target}"
PROFILE="${2:-code}"
MODEL="${HY4_MODEL:-/mnt/z/llmmodel/hy4.1/Hy4.1-flash-INT4}"

export PATH="/mnt/z/aiproject/qwen4-infra2/rocm102/bin:$PATH"
export LD_LIBRARY_PATH="/mnt/z/aiproject/qwen4-infra2/rocm102/lib:${LD_LIBRARY_PATH:-}"
export HY4_SAFE_CORES="${HY4_SAFE_CORES:-12}"
export HY4_KV="${HY4_KV:-q8_0}"
export HY4_GREEDY="${HY4_GREEDY:-device}"
export GPU_MAX_HW_QUEUES="${GPU_MAX_HW_QUEUES:-1}"

echo "=== HY4 FAST LIVE BENCH (cores=$HY4_SAFE_CORES kv=$HY4_KV profile=$PROFILE) ==="
flock -x /home/oak/aiproj_linux/qwen4-infra2-cache/gpu.lock \
  timeout 120s taskset -c 0-11 "$BIN" "$MODEL" spec 48 --profile "$PROFILE" \
  "def fibonacci(n):\n    if n <= 1:\n"
