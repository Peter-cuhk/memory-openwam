#!/usr/bin/env bash
# Watch DLC push_cube evals listed in <jobs_file> ("<eval_run> <job_id>" per line); log "<eval_run> eval: <Success rate line>"
# (or "<eval_run> eval: FAILED <status>") as each finishes. Usage: watch_dlc_evals.sh <jobs_file>
S=/mnt/cpfs/shared/skills/coco-skills/skills/cloud/aliyun/coco-submit-aliyun-dlc-job/scripts/dlc.py
ENV="--env_path /mnt/cpfs/workspace/env/aliyun.env --region_id cn-wulanchabu"
E=/mnt/cpfs/workspace/memory-openwam/outputs/eval; JOBS=$1
declare -A DONE=()
while :; do
  n=0; left=0
  while read -r run job; do
    [ -z "$run" ] && continue; n=$((n+1))
    [ -n "${DONE[$run]:-}" ] && continue
    if grep -q "Success rate" $E/$run/rollout.log 2>/dev/null; then
      echo "[$(date -u +%FT%TZ)] $run eval: $(grep 'Success rate' $E/$run/rollout.log | tail -1)"; DONE[$run]=1; continue
    fi
    st=$(timeout 120 /mnt/workspace/tools/uv run $S status $job $ENV 2>/dev/null | grep -oE '"Status": *"[A-Za-z]+"' | tail -1)
    case "$st" in *Failed*|*Stopped*|*Succeeded*) echo "[$(date -u +%FT%TZ)] $run eval: FAILED $st ($job)"; DONE[$run]=1; continue;; esac
    left=$((left+1))
  done < $JOBS
  [ $left -eq 0 ] && [ $n -gt 0 ] && { echo "all done"; exit 0; }
  sleep 300
done
