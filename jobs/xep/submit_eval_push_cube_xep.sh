#!/usr/bin/env bash
# submit_eval_push_cube_xep.sh <ckpt_dir> <ckpt_name> <run> <cond> [ev_dir] [trials=3]  -> one 1-PPU DLC pod; prints the job id
S=/mnt/cpfs/shared/skills/coco-skills/skills/cloud/aliyun/coco-submit-aliyun-dlc-job/scripts/dlc.py
CK_DIR=$1; CK=$2; RUN=$3; COND=$4; EVD=${5:-/mnt/cpfs/workspace/memory-openwam/data/push_cube_xep/eval}; TR=${6:-3}
cd /mnt/cpfs/workspace/memory-openwam/jobs
/mnt/workspace/tools/uv run -q $S submit --config_path eval-push-cube-1ppu.yaml \
  --display_name "mow-xepeval-$(echo ${RUN}-${COND} | tr '_' '-' | cut -c1-50)" \
  --user_command "EV=$EVD TRIALS=$TR CKPT_DIR=$CK_DIR CKPT_NAME=$CK RUN=$RUN COND=$COND bash /mnt/cpfs/workspace/memory-openwam/jobs/xep/eval_push_cube_xep_dlc.sh > /mnt/cpfs/workspace/memory-openwam/outputs/eval_xep_pc/${RUN}_${COND}.pod.log 2>&1" \
  --env_path /mnt/cpfs/workspace/env/aliyun.env --region_id cn-wulanchabu --dry_run false 2>&1 | grep -oE '"JobId": "[a-z0-9]+"' | grep -oE 'dlc[a-z0-9]+'
