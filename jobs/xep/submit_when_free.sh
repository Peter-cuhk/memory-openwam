#!/usr/bin/env bash
# Submit one xep training job only when this account's submitted cards + NEED <= CAP (no queue pile-up).
#   NEED=8 RUN_ID=... EXTRA="..." bash submit_when_free.sh
S=/mnt/cpfs/shared/skills/coco-skills/skills/cloud/aliyun/coco-submit-aliyun-dlc-job/scripts/dlc.py
cd /mnt/cpfs/workspace/memory-openwam/jobs/xep
while true; do
  sub=$(cd /tmp && timeout 120 /mnt/workspace/tools/uv run /mnt/cpfs/workspace/tools/pai_quota_status.py --quota_id quota17z1v62yqp0 \
        --region_id cn-wulanchabu --env_path /mnt/cpfs/workspace/env/aliyun.env 2>/dev/null | awk '$1=="xieyuxiang"{print $7}')
  if [ -n "$sub" ] && [ $((sub + ${NEED:-8})) -le ${CAP:-64} ]; then break; fi
  echo "$(date -u +%T) submitted=$sub, waiting for ${NEED:-8} cards"; sleep 300
done
j=$(timeout 180 /mnt/workspace/tools/uv run $S submit --config_path train-libero-xep-8ppu.yaml --display_name "mo-xep-$(echo $RUN_ID | tr '_' '-')" \
    --user_command "RUN_ID=$RUN_ID NGPU=8 bash /mnt/cpfs/workspace/memory-openwam/jobs/xep/train_libero_xep.sh training.gradient_accumulation_steps=2 training.num_epochs=4 training.save_steps=1500 $EXTRA" \
    --env_path /mnt/cpfs/workspace/env/aliyun.env --region_id cn-wulanchabu --dry_run false 2>&1 | grep -oE 'dlc[a-z0-9]{10,}' | head -1)
echo "$(date -u +%FT%TZ) submitted $RUN_ID -> $j" | tee -a trainjobs.txt
