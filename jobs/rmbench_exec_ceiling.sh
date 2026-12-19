#!/usr/bin/env bash
# Pro5000 pod: execution ceiling of RMBench action paths (benchmarks_rmbench/rmbench_exec_ceiling.py): replay demo
# episodes open-loop through qpos / ee (cuRobo) / ee + fallback, no policy, no rendering.
#   TAG=<name> TASKS=a,b EPISODES=3 [MODES=qpos,ee,ee_fb] [FALLBACK=screw,ik] bash rmbench_exec_ceiling.sh
set -uo pipefail
: "${TAG:?}"
TOOLS=/mnt/cpfs/workspace/memory-openwam/benchmarks_rmbench
OUT=/mnt/cpfs/workspace/memory-openwam/outputs/rmbench_diag/$TAG
mkdir -p "$OUT"
nvidia-smi -L || true
# shellcheck source=/dev/null
source "$TOOLS/rmbench_env.sh"
export PYTHONFAULTHANDLER=1 PYTHONPATH="$RMBENCH_ROOT:$TOOLS:${PYTHONPATH:-}"
cd "$RMBENCH_ROOT"
PYTHONWARNINGS=ignore::UserWarning python "$TOOLS/rmbench_exec_ceiling.py" --out "$OUT" \
  --tasks "${TASKS:-battery_try,blocks_ranking_try,cover_blocks,press_button,put_back_block,rearrange_blocks,swap_T,swap_blocks}" \
  --episodes "${EPISODES:-3}" --modes "${MODES:-qpos,ee,ee_fb}" --fallback "${FALLBACK:-screw,ik}" > "$OUT/ceiling.log" 2>&1
echo "[ceiling] rc=$? $(date -u +%FT%TZ)"
