#!/usr/bin/env bash
# Exit (-> notification) as soon as any xep training job ends (TRAIN_DONE / Failed / Stopped / Succeeded without marker).
S=/mnt/cpfs/shared/skills/coco-skills/skills/cloud/aliyun/coco-submit-aliyun-dlc-job/scripts/dlc.py
declare -A JOB=([libero_xep_ctx2_ep4]=dlc1axyqdm9csbc0 [libero_xep_intra_ep4]=dlc1bhxx56x7t1ap)
declare -A SEEN
while true; do
  for run in "${!JOB[@]}"; do
    [ -n "${SEEN[$run]:-}" ] && continue
    st=$(cd /tmp && timeout 120 /mnt/workspace/tools/uv run $S status ${JOB[$run]} --env_path /mnt/cpfs/workspace/env/aliyun.env --region_id cn-wulanchabu 2>/dev/null | grep -m1 '"Status"' | grep -oE '"[A-Za-z]+",?$' | tr -d '",')
    done_f=/mnt/cpfs/workspace/memory-openwam/outputs/libero_xep/$run/TRAIN_DONE
    if [ -f "$done_f" ] || [[ "$st" =~ ^(Failed|Stopped|Succeeded|Stopping)$ ]]; then
      echo "$(date -u +%FT%TZ) $run status=$st train_done=$([ -f $done_f ] && echo yes || echo no)"; SEEN[$run]=1
    fi
  done
  [ ${#SEEN[@]} -ge 1 ] && exit 0
  sleep 300
done
