#!/usr/bin/env bash
# Memory-OpenWAM on RMBench: one (task, seed shard) per Pro5000 pod. The OpenWAM policy server
# (env/openwam-cuda, code from the OpenWAM-rmbench worktree) and the RMBench sim client (conda env
# rmbench, lavapipe CPU rendering) run in the same pod and talk over localhost WebSocket.
#
#   CKPT_DIR=<run>/<timestamp>/training CKPT_NAME=checkpoint_step_N.safetensors TASK=put_back_block \
#   TEST_NUM=25 SEED=0 RUN_TAG=<eval name> bash /mnt/cpfs/workspace/memory-openwam/jobs/eval_rmbench_5kpro.sh
#
# SEED=k makes RMBench start at seed 100000*(k+1) and count TEST_NUM expert-solvable seeds from there,
# so shards SEED=0..K-1 are disjoint; SEED=0 = the official first seeds.
# POLICY_NAME defaults to the render-light adapter (benchmarks_rmbench/openwam2rmbench_interface.py:
# one render per 4 actions); POLICY_NAME=openwam2robotwin_interface renders every action.
# Output: /mnt/cpfs/workspace/memory-openwam/outputs/eval_rmbench/<RUN_TAG>/<TASK>_s<SEED>/{server,client}.log + result/
set -uo pipefail
# NOTE: never source the ai-proxy bootstrap here (it calls exit).
echo "[eval] start $(date -u +%FT%TZ) host=$(hostname)"
: "${CKPT_DIR:?}" "${TASK:?}" "${RUN_TAG:?}"
SEED=${SEED:-0}; TEST_NUM=${TEST_NUM:-100}; PORT=${PORT:-8848}
OW=/mnt/cpfs/workspace/OpenWAM-rmbench
TOOLS=/mnt/cpfs/workspace/memory-openwam/benchmarks_rmbench
OUT=/mnt/cpfs/workspace/memory-openwam/outputs/eval_rmbench/$RUN_TAG/${TASK}_s${SEED}
SETTING="${RUN_TAG}_s${SEED}"
mkdir -p "$OUT"
nvidia-smi -L || true

# Policy server: clean env (no lavapipe / LD_PRELOAD from the sim side).
( unset LD_PRELOAD VK_ICD_FILENAMES VK_DRIVER_FILES
  cd "$OW"
  export PYTHONPATH="$OW" TMPDIR=/tmp
  exec /mnt/cpfs/workspace/env/openwam-cuda/bin/python scripts/deploy.py --ckpt-dir "$CKPT_DIR" \
      ${CKPT_NAME:+--ckpt-name "$CKPT_NAME"} --port "$PORT" --inference-horizon 16 --compile-enabled false
) > "$OUT/server.log" 2>&1 &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null || true' EXIT
echo "[eval] server pid $SERVER_PID ckpt=$CKPT_DIR/${CKPT_NAME:-latest}"

# Sim client (waits up to 300 s for the server health check). faulthandler: a native crash still prints the
# Python stack into client.log. TRACE=1: per-action trace (openwam2rmbench_interface) -> $OUT/trace.jsonl
# (~0.5 KB per action; debugging only, CPFS quota is tight).
export PYTHONFAULTHANDLER=1
[[ "${TRACE:-0}" == 1 ]] && export RMBENCH_TRACE_FILE="$OUT/trace.jsonl"
POLICY_NAME=${POLICY_NAME:-openwam2rmbench_interface} RMBENCH_TEST_NUM=$TEST_NUM SEED=$SEED \
  bash "$TOOLS/openwam_rmbench_eval.sh" "$TASK" "$PORT" 127.0.0.1 "$SETTING" > "$OUT/client.log" 2>&1
rc=$?
echo "[eval] client rc=$rc $(date -u +%FT%TZ)"

# Collect RMBench's result dir(s) for this setting.
for d in /mnt/cpfs/workspace/RMBench/eval_result/"$TASK"/*/demo_clean/"$SETTING"/*/; do
  [ -d "$d" ] && mkdir -p "$OUT/result" && cp -r "$d" "$OUT/result/"
done
grep -a -h -E 'Success rate' "$OUT/client.log" | tail -1 | sed 's/\x1b\[[0-9;]*m//g' | tee "$OUT/success_rate.txt"
exit $rc
