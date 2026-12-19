#!/usr/bin/env bash
# Exit when the run has picked its batch and logged training progress, or the job failed / timed out.
RUN=$1; JOB=$2; OUT=/mnt/cpfs/workspace/memory-openwam/outputs/push_cube/$RUN
S=/mnt/cpfs/shared/skills/coco-skills/skills/cloud/aliyun/coco-submit-aliyun-dlc-job/scripts/dlc.py
ENV="--env_path /mnt/cpfs/workspace/env/aliyun.env --region_id cn-wulanchabu"
end=$(( $(date +%s) + 3*3600 ))
while [ $(date +%s) -lt $end ]; do
  st=$(timeout 120 /mnt/workspace/tools/uv run $S status $JOB $ENV 2>/dev/null | grep -oE '"Status": *"[A-Za-z]+"' | tail -1)
  case "$st" in *Failed*|*Stopped*|*Succeeded*) echo "JOB_ENDED $st"; ls $OUT 2>/dev/null; exit 1;; esac
  if [ -f $OUT/batch_chosen.txt ] && ls $OUT/20*/training >/dev/null 2>&1; then
    sleep 900; echo "STARTED batch=$(cat $OUT/batch_chosen.txt) $st"; exit 0; fi
  sleep 300
done
echo "TIMEOUT $st"; ls $OUT 2>/dev/null; exit 2
