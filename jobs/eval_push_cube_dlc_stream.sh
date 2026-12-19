#!/usr/bin/env bash
# Phase 2 (docs/07 V3): push_cube rollout eval served from the streaming-inference worktree.
# Same as eval_push_cube_dlc.sh, but OPENWAM=/mnt/cpfs/workspace/OpenWAM-stream (the server puts its own
# repo root first on sys.path) and per-request timing goes to <run>/timing.jsonl.
#   EVAL_CKPT_DIR=... EVAL_CKPT_NAME=... EVAL_RUN=... MEMORY_INFERENCE=recompute|prefix_once|streaming \
#   [EVAL_EPISODES=100 EVAL_ENV_NUM=6 EVAL_START_SEED=10005] bash eval_push_cube_dlc_stream.sh
set -uo pipefail
set +u; source /usr/local/PPU_SDK/envsetup.sh cuda; set -u
export LD_LIBRARY_PATH=/mnt/cpfs/workspace/tools/osmesa-libs:${LD_LIBRARY_PATH:-}
export OPENWAM=/mnt/cpfs/workspace/OpenWAM-stream
OUT=/mnt/cpfs/workspace/memory-openwam/outputs/eval/$EVAL_RUN
mkdir -p "$OUT"
export SERVER_ARGS="--memory-inference ${MEMORY_INFERENCE:-streaming} --timing-jsonl $OUT/timing.jsonl"
echo "[dlc-eval-stream] start $(date -u +%FT%TZ) host=$(hostname) ckpt=$EVAL_CKPT_DIR/$EVAL_CKPT_NAME run=$EVAL_RUN $SERVER_ARGS"
cd "$OPENWAM"
CKPT_NAME=$EVAL_CKPT_NAME START_SEED=${EVAL_START_SEED:-10005} \
  bash benchmarks/memmimic/run_push_cube_eval.sh "$EVAL_CKPT_DIR" "$EVAL_RUN" "${EVAL_EPISODES:-100}" "${EVAL_ENV_NUM:-6}"
rc=$?
echo "[dlc-eval-stream] rc=$rc $(grep 'Success rate' $OUT/rollout.log 2>/dev/null | tail -1)"
tail -20 $OUT/rollout.log 2>/dev/null | grep -iE "error|traceback" | head -5
exit $rc
