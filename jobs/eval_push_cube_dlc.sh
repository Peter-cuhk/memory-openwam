#!/usr/bin/env bash
# Memory-OpenWAM push_cube rollout eval on a DLC PPU pod (1 PPU for the policy, CPUs for MuJoCo + OSMesa).
#   EVAL_CKPT_DIR=<training dir> EVAL_CKPT_NAME=checkpoint_step_N.safetensors EVAL_RUN=<unique run name> \
#   [EVAL_EPISODES=100 EVAL_ENV_NUM=6 EVAL_START_SEED=10005 SERVER_ARGS=...] bash eval_push_cube_dlc.sh
# OSMesa is not in the training image: the host's libOSMesa + deps are bundled at tools/osmesa-libs.
set -uo pipefail
set +u; source /usr/local/PPU_SDK/envsetup.sh cuda; set -u
export LD_LIBRARY_PATH=/mnt/cpfs/workspace/tools/osmesa-libs:${LD_LIBRARY_PATH:-}
echo "[dlc-eval] start $(date -u +%FT%TZ) host=$(hostname) ckpt=$EVAL_CKPT_DIR/$EVAL_CKPT_NAME run=$EVAL_RUN"
cd /mnt/cpfs/workspace/OpenWAM
CKPT_NAME=$EVAL_CKPT_NAME START_SEED=${EVAL_START_SEED:-10005} \
  bash benchmarks/memmimic/run_push_cube_eval.sh "$EVAL_CKPT_DIR" "$EVAL_RUN" "${EVAL_EPISODES:-100}" "${EVAL_ENV_NUM:-6}"
rc=$?
OUT=/mnt/cpfs/workspace/memory-openwam/outputs/eval/$EVAL_RUN
echo "[dlc-eval] rc=$rc $(grep 'Success rate' $OUT/rollout.log 2>/dev/null | tail -1)"
tail -20 $OUT/rollout.log 2>/dev/null | grep -iE "error|traceback" | head -5
exit $rc
