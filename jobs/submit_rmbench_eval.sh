#!/usr/bin/env bash
# Submit a Memory-OpenWAM RMBench eval: one Pro5000 1-GPU job per (task, seed shard).
#   CKPT_DIR=<run>/<timestamp>/training CKPT_NAME=checkpoint_step_N.safetensors RUN_TAG=<eval name> \
#   [SHARDS=4] [TEST_NUM=25] [TASKS="battery_try ..."] [DRY=1] bash submit_rmbench_eval.sh
# SHARDS x TEST_NUM episodes per task; shard k starts at seed 100000*(k+1) (shard 0 = the official first seeds).
# Job ids go to evaljobs_rmbench_<RUN_TAG>.txt next to this script.
set -euo pipefail
: "${CKPT_DIR:?}" "${RUN_TAG:?}"
HERE="$(cd "$(dirname "$0")" && pwd)"
SKILL=/mnt/cpfs/shared/skills/coco-skills/skills/cloud/aliyun/coco-submit-aliyun-dlc-job/scripts/dlc.py
SHARDS=${SHARDS:-4}; TEST_NUM=${TEST_NUM:-25}
TASKS=${TASKS:-"battery_try blocks_ranking_try cover_blocks press_button put_back_block rearrange_blocks swap_T swap_blocks"}
DRY=${DRY:-0}
LIST="$HERE/evaljobs_rmbench_${RUN_TAG}.txt"
cd "$HERE"
for task in $TASKS; do
  for k in $(seq 0 $((SHARDS - 1))); do
    cmd="CKPT_DIR=$CKPT_DIR ${CKPT_NAME:+CKPT_NAME=$CKPT_NAME }TASK=$task TEST_NUM=$TEST_NUM SEED=$k RUN_TAG=$RUN_TAG bash $HERE/eval_rmbench_5kpro.sh"
    name="mo-rmb-$(echo "$RUN_TAG" | tr '_' '-' | cut -c1-24)-$(echo "$task" | tr '_' '-')-s$k"
    if [ "$DRY" = 1 ]; then echo "$name :: $cmd"; continue; fi
    id=$(/mnt/cpfs/workspace/tools/uv run "$SKILL" submit --config_path eval-rmbench-5kpro.yaml --display_name "$name" \
          --user_command "$cmd" --env_path /mnt/cpfs/workspace/env/aliyun.env --region_id cn-wulanchabu --dry_run false 2>&1 \
          | grep -o '"JobId": "[^"]*"' | cut -d'"' -f4)
    echo "$(date -u +%FT%TZ) $task s$k $id" | tee -a "$LIST"
  done
done
