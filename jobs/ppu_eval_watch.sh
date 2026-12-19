#!/usr/bin/env bash
# Watch PPU eval pods (2026-10-04, after rest-b sat 37 h queued on a pinned node and swap_T s6 looped 37 h unnoticed).
# Exits (so the caller gets notified) when: a job is queued > QMAX s, a job ends (any final status), or a client.log
# grows past 50 MB (seed-scan loop). Usage: ppu_eval_watch.sh <job_id>...
SK=/mnt/cpfs/shared/skills/coco-skills/skills/cloud/aliyun/coco-submit-aliyun-dlc-job/scripts/dlc.py
E=(--env_path /mnt/cpfs/workspace/env/aliyun.env --region_id cn-wulanchabu)
QMAX=${QMAX:-900}; start=$(date +%s)
while true; do
  for j in "$@"; do
    st=$(timeout 150 /mnt/cpfs/workspace/tools/uv run -q $SK status "$j" "${E[@]}" 2>&1 | grep -m1 -oE '"Status": "[A-Za-z]+"' | cut -d'"' -f4)
    case "$st" in
      Queuing|Creating|Pending) (( $(date +%s) - start > QMAX )) && { echo "$j still $st after $QMAX s"; exit 0; } ;;
      Succeeded|Failed|Stopped) echo "$j -> $st"; exit 0 ;;
    esac
  done
  big=$(find /mnt/cpfs/workspace/memory-openwam/outputs/eval_rmbench/jointB_final /mnt/cpfs/workspace/memory-openwam/outputs/eval_rmbench/jointC_g16_final -name client.log -size +50M 2>/dev/null | head -3)
  [ -n "$big" ] && { echo "client.log > 50 MB (loop?): $big"; exit 0; }
  sleep 300
done
