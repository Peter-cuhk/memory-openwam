#!/usr/bin/env bash
# Wait for an xep training run to finish, then submit LIBERO-Recovery evals for every kept checkpoint:
# the final one with ARMS_FINAL on 10 shards, earlier ones with ARMS_SCAN on 5 shards.
#   nohup bash wait_and_eval_xep.sh <RUN_ID> "<arms final>" "<arms scan>" > wait_<RUN_ID>.log 2>&1 &
# Light mode (quota is shared, 64-card cap): FINAL_SHARDS (default 10), SCAN_SHARDS (0 = final ckpt only),
# EXTRA_EVAL="<ckpt_dir>|<run>|<arms>" submits one more eval (e.g. the no-memory base) alongside.
RUN=$1; ARMS_FINAL=$2; ARMS_SCAN=$3
FINAL_SHARDS=${FINAL_SHARDS:-10}; SCAN_SHARDS=${SCAN_SHARDS:-5}
S=/mnt/cpfs/shared/skills/coco-skills/skills/cloud/aliyun/coco-submit-aliyun-dlc-job/scripts/dlc.py
OUT=/mnt/cpfs/workspace/memory-openwam/outputs/libero_xep/$RUN
cd /mnt/cpfs/workspace/memory-openwam/jobs/xep
# Never pile up the shared queue (queued jobs were cleared once, 2026-09-29): submit a 1-card pod only
# when this account's submitted cards (running + queued) are below the 64-card cap.
wait_for_card() {
  while true; do
    sub=$(cd /tmp && timeout 120 /mnt/workspace/tools/uv run /mnt/cpfs/workspace/tools/pai_quota_status.py --quota_id quota17z1v62yqp0 \
          --region_id cn-wulanchabu --env_path /mnt/cpfs/workspace/env/aliyun.env 2>/dev/null | awk '$1=="xieyuxiang"{print $7}')
    [ -n "$sub" ] && [ "$sub" -lt "${CARD_CAP:-64}" ] && return 0
    sleep 300
  done
}
echo "[wait] $RUN start $(date -u +%FT%TZ)"
until [ -f "$OUT/TRAIN_DONE" ]; do sleep 120; done
TD=$(ls -d "$OUT"/*/training | head -1)
cks=$(ls "$TD"/checkpoint_step_*.safetensors | sort -V)
last=$(echo "$cks" | tail -1)
echo "[wait] $RUN done $(date -u +%FT%TZ); ckpts: $(echo $cks | xargs -n1 basename | tr '\n' ' ')"
for ck in $cks; do
  name=$(basename "$ck"); step=${name#checkpoint_step_}; step=${step%.safetensors}
  if [ "$ck" = "$last" ]; then arms=$ARMS_FINAL; n=$FINAL_SHARDS; else arms=$ARMS_SCAN; n=$SCAN_SHARDS; fi
  [ -n "$arms" ] && [ "$n" -gt 0 ] || continue
  for i in $(seq 0 $((n - 1))); do
    wait_for_card
    j=$(timeout 180 /mnt/workspace/tools/uv run $S submit --config_path eval-recovery-xep-1ppu.yaml \
        --display_name "mo-xep-eval-$(echo $RUN | tr '_' '-' | cut -c1-24)-$step-s$i" \
        --user_command "CKPT_DIR=$TD CKPT_NAME=$name RUN=${RUN}_s${step} ARMS='$arms' SHARD=$i NUM_SHARDS=$n bash /mnt/cpfs/workspace/memory-openwam/jobs/xep/eval_recovery_xep_dlc.sh" \
        --env_path /mnt/cpfs/workspace/env/aliyun.env --region_id cn-wulanchabu --dry_run false 2>&1 | grep -oE 'dlc[a-z0-9]{10,}' | head -1)
    echo "${RUN}_s${step} shard $i/$n arms '$arms' $j" | tee -a evaljobs_$RUN.txt
  done
done
if [ -n "${EXTRA_EVAL:-}" ]; then
  IFS='|' read -r xdir xrun xarms <<< "$EXTRA_EVAL"
  for i in $(seq 0 $((FINAL_SHARDS - 1))); do
    wait_for_card
    j=$(timeout 180 /mnt/workspace/tools/uv run $S submit --config_path eval-recovery-xep-1ppu.yaml \
        --display_name "mo-xep-eval-$(echo $xrun | tr '_' '-' | cut -c1-24)-s$i" \
        --user_command "CKPT_DIR=$xdir RUN=$xrun ARMS='$xarms' SHARD=$i NUM_SHARDS=$FINAL_SHARDS bash /mnt/cpfs/workspace/memory-openwam/jobs/xep/eval_recovery_xep_dlc.sh" \
        --env_path /mnt/cpfs/workspace/env/aliyun.env --region_id cn-wulanchabu --dry_run false 2>&1 | grep -oE 'dlc[a-z0-9]{10,}' | head -1)
    echo "$xrun shard $i/$FINAL_SHARDS arms '$xarms' $j" | tee -a evaljobs_$RUN.txt
  done
fi
echo "[wait] $RUN submitted all evals $(date -u +%FT%TZ)"
