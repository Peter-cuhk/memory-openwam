#!/usr/bin/env bash
# Exit (to wake the agent) as soon as any of the given DLC jobs Failed/Stopped; exit 0 when all Succeeded.
S=/mnt/cpfs/shared/skills/coco-skills/skills/cloud/aliyun/coco-submit-aliyun-dlc-job/scripts/dlc.py
ENV="--env_path /mnt/cpfs/workspace/env/aliyun.env --region_id cn-wulanchabu"
while :; do
  ok=0
  for j in "$@"; do
    st=$(timeout 120 /mnt/workspace/tools/uv run $S status $j $ENV 2>/dev/null | grep -oE '"Status": *"[A-Za-z]+"' | tail -1 | grep -oE '[A-Za-z]+"$' | tr -d '"')
    case "$st" in Failed|Stopped) echo "JOB_$st $j $(date -u +%FT%TZ)"; exit 1;; Succeeded) ok=$((ok+1));; esac
  done
  [ $ok -eq $# ] && { echo "ALL_SUCCEEDED $(date -u +%FT%TZ)"; exit 0; }
  sleep 600
done
