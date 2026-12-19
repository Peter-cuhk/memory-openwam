#!/usr/bin/env bash
# Exit when all listed DLC jobs are terminal, or when any TRAIN_DONE marker in $MARKERS appears.
S=/mnt/cpfs/shared/skills/coco-skills/skills/cloud/aliyun/coco-submit-aliyun-dlc-job/scripts/dlc.py
JOBS="$1"; MARKERS="${2:-}"
while true; do
  for m in $MARKERS; do [ -f "$m" ] && { echo "$(date -u +%FT%TZ) marker $m"; exit 0; }; done
  left=0; out=""
  for j in $JOBS; do
    st=$(cd /tmp && timeout 120 /mnt/workspace/tools/uv run $S status $j --env_path /mnt/cpfs/workspace/env/aliyun.env --region_id cn-wulanchabu 2>/dev/null | grep -m1 '"Status"' | grep -oE '"[A-Za-z]+",?$' | tr -d '",')
    out="$out $j=$st"
    [[ "$st" =~ ^(Succeeded|Failed|Stopped)$ ]] || left=$((left+1))
  done
  [ $left -eq 0 ] && { echo "$(date -u +%FT%TZ) all terminal:$out"; exit 0; }
  sleep 300
done
