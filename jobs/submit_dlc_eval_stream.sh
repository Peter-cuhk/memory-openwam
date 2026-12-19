#!/usr/bin/env bash
# Submit one Phase 2 eval (see eval_push_cube_dlc_stream.sh):
#   submit_dlc_eval_stream.sh <ckpt_dir> <ckpt_name> <eval_run> <recompute|prefix_once|streaming> [episodes=100] [start_seed=10005]
S=/mnt/cpfs/shared/skills/coco-skills/skills/cloud/aliyun/coco-submit-aliyun-dlc-job/scripts/dlc.py
CK_DIR=$1; CK=$2; RUN=$3; MODE=$4; EP=${5:-100}; SEED=${6:-10005}
cd /mnt/cpfs/workspace/memory-openwam/jobs
/mnt/cpfs/workspace/tools/uv run $S submit --config_path eval-push-cube-1ppu.yaml --display_name "mow-evs-$(echo $RUN | tr '_' '-' | cut -c1-50)" \
  --user_command "EVAL_CKPT_DIR=$CK_DIR EVAL_CKPT_NAME=$CK EVAL_RUN=$RUN EVAL_EPISODES=$EP EVAL_START_SEED=$SEED MEMORY_INFERENCE=$MODE bash /mnt/cpfs/workspace/memory-openwam/jobs/eval_push_cube_dlc_stream.sh" \
  --env_path /mnt/cpfs/workspace/env/aliyun.env --region_id cn-wulanchabu --dry_run false 2>&1 | grep -oE '"JobId": "[a-z0-9]+"' | grep -oE 'dlc[a-z0-9]+'
