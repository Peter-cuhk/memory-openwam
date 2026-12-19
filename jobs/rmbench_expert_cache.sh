#!/usr/bin/env bash
# Pro5000 pod: fill the RMBench expert-check cache (benchmarks_rmbench/rmbench_expert_cache_build.py) so qpos policies
# can be evaluated with the official loop on hosts without CUDA (PPU). No policy, no rendering.
#   PLAN="task:k0-k1:eps ..." TAG=<name> bash rmbench_expert_cache.sh
set -uo pipefail
: "${PLAN:?}" "${TAG:?}"
TOOLS=/mnt/cpfs/workspace/memory-openwam/benchmarks_rmbench
LOG=/mnt/cpfs/workspace/memory-openwam/outputs/rmbench_diag/expert_cache_$TAG.log
mkdir -p "$(dirname "$LOG")"
nvidia-smi -L || true
# shellcheck source=/dev/null
source "$TOOLS/rmbench_env.sh"
export PYTHONFAULTHANDLER=1 RMBENCH_EXPERT_CACHE_MODE=write
cd "$RMBENCH_ROOT"
PYTHONWARNINGS=ignore::UserWarning python "$TOOLS/rmbench_expert_cache_build.py" --plan "$PLAN" > "$LOG" 2>&1
echo "[expert-cache] rc=$? $(date -u +%FT%TZ)" >> "$LOG"
