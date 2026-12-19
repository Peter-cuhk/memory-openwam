#!/usr/bin/env bash
# Submit one DLC push_cube eval: submit_dlc_eval.sh <ckpt_dir> <ckpt_name> <eval_run> [episodes=100] [start_seed=10005] [server_args]
S=/mnt/cpfs/shared/skills/coco-skills/skills/cloud/aliyun/coco-submit-aliyun-dlc-job/scripts/dlc.py
CK_DIR=$1; CK=$2; RUN=$3; EP=${4:-100}; SEED=${5:-10005}; SA=${6:-}
cd /mnt/cpfs/workspace/memory-openwam/jobs
/mnt/workspace/tools/uv run $S submit --config_path eval-push-cube-1ppu.yaml --display_name "mow-eval-$(echo $RUN | tr '_' '-' | cut -c1-50)" \
  --user_command "EVAL_CKPT_DIR=$CK_DIR EVAL_CKPT_NAME=$CK EVAL_RUN=$RUN EVAL_EPISODES=$EP EVAL_START_SEED=$SEED SERVER_ARGS='$SA' bash /mnt/cpfs/workspace/memory-openwam/jobs/eval_push_cube_dlc.sh" \
  --env_path /mnt/cpfs/workspace/env/aliyun.env --region_id cn-wulanchabu --dry_run false 2>&1 | grep -oE '"JobId": "[a-z0-9]+"' | grep -oE 'dlc[a-z0-9]+'
