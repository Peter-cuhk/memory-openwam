#!/usr/bin/env bash
# Cross-episode push_cube eval (memory-openwam docs/11, 2026-10-06), local PPU or a 1-PPU pod.
# Episode 2 of each eval session runs closed loop with a 3-push budget (judge total_trial_num=3: all three pushes must
# stop in the target zone); the server injects the session's episode 1 per --prior-map (condition matched / none /
# mismatched, files in data/push_cube_xep/eval/).
#   CKPT_DIR=... CKPT_NAME=... RUN=<name> COND=matched|none|mismatched [TRIALS=3] [ENV_NUM=10] [DEVICE=cuda:0] [PORT=18765]
#   bash eval_push_cube_xep.sh
set -uo pipefail
: "${CKPT_DIR:?}" "${CKPT_NAME:?}" "${RUN:?}" "${COND:?}"
CODE=/mnt/cpfs/workspace/OpenWAM-xep
VENV=/mnt/cpfs/workspace/OpenWAM/.venv
GMP=/mnt/cpfs/workspace/RSS/gated-memory-policy/mujoco-env
MJ_PY=/mnt/cpfs/workspace/tools/miniforge3/envs/mujoco-env/bin/python
EV=${EV:-/mnt/cpfs/workspace/memory-openwam/data/push_cube_xep/eval}
OUT=/mnt/cpfs/workspace/memory-openwam/outputs/eval_xep_pc/$RUN/$COND
PORT=${PORT:-18765}; DEVICE=${DEVICE:-cuda:0}; ENV_NUM=${ENV_NUM:-10}; TRIALS=${TRIALS:-3}
test -f "$EV/ep2_configs.json" && test -f "$EV/prior_map_$COND.json" || { echo "eval session files missing in $EV" >&2; exit 2; }
mkdir -p "$OUT"
[ -e /mnt/cpfs/PeterX ] || ln -s /mnt/cpfs/workspace /mnt/cpfs/PeterX
set +u; source /usr/local/PPU_SDK/envsetup.sh cuda >/dev/null 2>&1; set -u
(
  cd "$CODE" || exit 1
  export PATH="$VENV/bin:$PATH" TMPDIR=/tmp PYTHONPATH="$CODE"
  source scripts/env.sh >/dev/null 2>&1
  exec "$VENV/bin/python" benchmarks/memmimic/robotmq_policy_server.py --ckpt-dir "$CKPT_DIR" --ckpt-name "$CKPT_NAME" \
    --device "$DEVICE" --endpoint "tcp://0.0.0.0:$PORT" --memory-inference recompute \
    --prior-map "$EV/prior_map_$COND.json" ${SERVER_ARGS:-}
) > "$OUT/policy_server.log" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null' EXIT
until grep -q "Waiting for environment requests" "$OUT/policy_server.log"; do
  kill -0 $SERVER 2>/dev/null || { echo "[xep-eval] policy server died"; tail -30 "$OUT/policy_server.log"; exit 1; }
  sleep 5
done
echo "[xep-eval] server up ($(date -u +%T)) cond=$COND trials=$TRIALS"
cd "$GMP" || exit 1
# RAY_DEDUP_LOGS=0: ray folds identical judge lines ("[repeated 2x across cluster]"), which undercounts per-push stats
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa POLICY_INFERENCE_TIMEOUT_S=1800 PYTHONUNBUFFERED=1 TMPDIR=/tmp RAY_DEDUP_LOGS=0
"$MJ_PY" scripts/rollout_policy_parallel.py policy_server_port=$PORT task_name=push_cube \
  task.env_num=$ENV_NUM +episode_config_file="$EV/ep2_configs.json" task.data_storage_dir="$OUT/rollout" \
  +task.env.judge.total_trial_num=$TRIALS \
  +task.agent.action_prediction_horizon=32 +task.agent.action_execution_horizon=16 \
  '+task.render_image_indices=[-13,-9,-5,-1]' > "$OUT/rollout.log" 2>&1
RC=$?
echo "[xep-eval] rollout exit $RC"
grep -E "Success rate|Mean reward|Time taken" "$OUT/rollout.log" | tail -3
exit $RC
