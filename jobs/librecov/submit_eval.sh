#!/usr/bin/env bash
# submit_eval.sh <ckpt_dir> <ckpt_name> <eval_run> <arm> <num_shards> [extra env, e.g. 'SEEDS="0 1" MAX_STEPS=400']
S=/mnt/cpfs/shared/skills/coco-skills/skills/cloud/aliyun/coco-submit-aliyun-dlc-job/scripts/dlc.py
CK_DIR=$1; CK=$2; RUN=$3; ARM=$4; N=$5; EXTRA=${6:-}
cd /mnt/cpfs/workspace/memory-openwam/jobs/librecov
for i in $(seq 0 $((N-1))); do
  /mnt/cpfs/workspace/tools/uv run -q $S submit --config_path librecov-1ppu.yaml \
    --display_name "mow-lrc-eval-$(echo ${RUN}-${ARM}-$i | tr '_' '-' | cut -c1-45)" \
    --user_command "CKPT_DIR=$CK_DIR CKPT_NAME=$CK EVAL_RUN=$RUN ARM=$ARM SHARD=$i NUM_SHARDS=$N $EXTRA bash /mnt/cpfs/workspace/memory-openwam/jobs/librecov/eval_librecov_dlc.sh" \
    --env_path /mnt/cpfs/workspace/env/aliyun.env --region_id cn-wulanchabu --dry_run false 2>&1 | grep -oE '"JobId": "[a-z0-9]+"' | grep -oE 'dlc[a-z0-9]+' | sed "s/$/ $RUN $ARM $i/"
done
