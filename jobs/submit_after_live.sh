#!/usr/bin/env bash
# Submit job YAML $2 once run $1 has finished training, then live-evaluate every new ckpt of run $3 (eval_new_ckpts.sh).
RUN=$1; YAML=$2; WATCH_RUN=$3
S=/mnt/cpfs/shared/skills/coco-skills/skills/cloud/aliyun/coco-submit-aliyun-dlc-job/scripts/dlc.py
while [ ! -f /mnt/cpfs/workspace/memory-openwam/outputs/push_cube/$RUN/TRAIN_DONE ]; do sleep 300; done
cd /mnt/cpfs/workspace/memory-openwam/jobs
out=$(/mnt/workspace/tools/uv run $S submit --config_path $YAML --env_path /mnt/cpfs/workspace/env/aliyun.env --region_id cn-wulanchabu --dry_run false 2>&1)
echo "$out" | grep JobId
job=$(echo "$out" | grep -oE '"JobId": "[a-z0-9]+"' | grep -oE 'dlc[a-z0-9]+')
nohup setsid bash eval_new_ckpts.sh $WATCH_RUN > wait_and_eval_dlc_live_$WATCH_RUN.log 2>&1 < /dev/null & disown
echo "SUBMITTED $job $(date -u +%FT%TZ)"
