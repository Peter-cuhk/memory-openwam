#!/usr/bin/env bash
# Diagnostic variant of eval_rmbench_5kpro.sh (kept separate: running pods read that script while it executes).
# Same pod layout and output layout, plus:
#   SERVER_EXTRA="--config configs/deploy_nocache.yaml --denoise-steps 20"   extra args for scripts/deploy.py
#                (paths relative to the OpenWAM-rmbench worktree)
#   EE_FALLBACK=screw,ik | none   -> RMBENCH_EE_FALLBACK (rmbench_ee_fallback_patch.py); the cuRobo failure counters
#                are written to $OUT/ee_stats.jsonl at client exit (also with "none")
#   CKPT_DIR=... CKPT_NAME=... TASK=... TEST_NUM=5 SEED=1 RUN_TAG=<diag tag> [SERVER_EXTRA=...] [EE_FALLBACK=...] \
#     bash /mnt/cpfs/workspace/memory-openwam/jobs/eval_rmbench_diag.sh
set -uo pipefail
echo "[diag] start $(date -u +%FT%TZ) host=$(hostname)"
: "${CKPT_DIR:?}" "${TASK:?}" "${RUN_TAG:?}"
SEED=${SEED:-0}; TEST_NUM=${TEST_NUM:-5}; PORT=${PORT:-8848}
OW=/mnt/cpfs/workspace/OpenWAM-rmbench
TOOLS=/mnt/cpfs/workspace/memory-openwam/benchmarks_rmbench
OUT=/mnt/cpfs/workspace/memory-openwam/outputs/eval_rmbench/$RUN_TAG/${TASK}_s${SEED}
SETTING="${RUN_TAG}_s${SEED}"
mkdir -p "$OUT"
nvidia-smi -L || true
echo "[diag] SERVER_EXTRA=${SERVER_EXTRA:-} EE_FALLBACK=${EE_FALLBACK:-unset}" | tee "$OUT/diag_settings.txt"

( unset LD_PRELOAD VK_ICD_FILENAMES VK_DRIVER_FILES
  cd "$OW"
  export PYTHONPATH="$OW" TMPDIR=/tmp
  # shellcheck disable=SC2086
  exec /mnt/cpfs/workspace/env/openwam-cuda/bin/python scripts/deploy.py --ckpt-dir "$CKPT_DIR" \
      ${CKPT_NAME:+--ckpt-name "$CKPT_NAME"} --port "$PORT" --inference-horizon 16 --compile-enabled false ${SERVER_EXTRA:-}
) > "$OUT/server.log" 2>&1 &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null || true' EXIT

export PYTHONFAULTHANDLER=1
[[ "${TRACE:-0}" == 1 ]] && export RMBENCH_TRACE_FILE="$OUT/trace.jsonl"
if [[ -n "${EE_FALLBACK:-}" ]]; then export RMBENCH_EE_FALLBACK="$EE_FALLBACK" RMBENCH_EE_STATS_FILE="$OUT/ee_stats.jsonl"; fi
POLICY_NAME=${POLICY_NAME:-openwam2rmbench_interface} RMBENCH_TEST_NUM=$TEST_NUM SEED=$SEED \
  bash "$TOOLS/openwam_rmbench_eval.sh" "$TASK" "$PORT" 127.0.0.1 "$SETTING" > "$OUT/client.log" 2>&1
rc=$?
echo "[diag] client rc=$rc $(date -u +%FT%TZ)"
