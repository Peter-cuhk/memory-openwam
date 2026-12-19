#!/usr/bin/env bash
# User (2026-09-30): stop the 20 mow-lrc-eval jobs at 10:00 Beijing (02:00 UTC); partial results are enough.
S=/mnt/cpfs/shared/skills/coco-skills/skills/cloud/aliyun/coco-submit-aliyun-dlc-job/scripts/dlc.py
JOBS="dlc1oj50cqjp5p6q dlc1p3474a90xtuy dlc1pd3si237ph80 dlc1pn3dvu93zrbe dlc1px2z9mttzu8o dlc1q72kne47r2et dlc1qh2616lriy8z dlc1qh2616h96gd7 dlc1qr1reypmbd8m dlc1r11csq8usuwa dlc1rb0y6ip8ux46 dlc1rl0jkaaw2sv6 dlc1anqpsapv6j3d dlc1b7pwjuvbm1x6 dlc1bhphxmypvuhf dlc1brp3bexon0xu dlc1brp3bezqixrr dlc1cboa2yens6z3 dlc1clnvgq8wxbup dlc1clnvgqwl0plm"
target=$(date -u -d "2026-09-30 02:00:00" +%s)
while [ $(date -u +%s) -lt $target ]; do sleep 20; done
cd /tmp
for j in $JOBS; do
  st=$(timeout 120 /mnt/workspace/tools/uv run $S status $j --env_path /mnt/cpfs/workspace/env/aliyun.env --region_id cn-wulanchabu 2>/dev/null | grep -m1 '"Status"' | grep -oE '"[A-Za-z]+",?$' | tr -d '",')
  if [[ "$st" =~ ^(Succeeded|Failed|Stopped|Stopping)$ ]]; then echo "$j already $st"; continue; fi
  timeout 120 /mnt/workspace/tools/uv run $S stop $j --yes --env_path /mnt/cpfs/workspace/env/aliyun.env --region_id cn-wulanchabu > /dev/null 2>&1 && echo "$j stopped (was $st)" || echo "$j STOP FAILED (was $st)"
done
echo "done $(date -u +%FT%TZ)"
