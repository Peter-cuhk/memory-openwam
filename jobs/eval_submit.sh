#!/usr/bin/env bash
# Submit a push_cube eval as N one-PPU DLC shards (seeds START..START+TOTAL-1 split evenly).
#   bash eval_submit.sh <run_base> <ckpt_dir> <ckpt_name> [shards=4] [total=100] [start_seed=10005]   (env SERVER_ARGS passes through)
RUN=$1; CKPT_DIR=$2; CKPT_NAME=$3; N=${4:-4}; TOTAL=${5:-100}; START=${6:-10005}
S=/mnt/cpfs/shared/skills/coco-skills/skills/cloud/aliyun/coco-submit-aliyun-dlc-job/scripts/dlc.py
PER=$(( TOTAL / N ))
cd /mnt/cpfs/workspace/memory-openwam/jobs
for i in $(seq 0 $((N-1))); do
  seed=$(( START + i * PER ))
  cmd="CKPT_DIR=$CKPT_DIR CKPT_NAME=$CKPT_NAME RUN=${RUN}_s$i START_SEED=$seed EPISODES=$PER SERVER_ARGS='${SERVER_ARGS:-}' bash /mnt/cpfs/workspace/memory-openwam/jobs/eval_push_cube_dlc.sh"
  job=$(/mnt/workspace/tools/uv run $S submit --config_path eval-push-cube-1ppu.yaml --display_name "mo-eval-${RUN//_/-}-s$i" \
        --user_command "$cmd" --env_path /mnt/cpfs/workspace/env/aliyun.env --region_id cn-wulanchabu --dry_run false 2>&1 | grep -oE 'dlc[a-z0-9]{10,}' | head -1)
  echo "$(date -u +%FT%TZ) $RUN shard $i seeds $seed..$((seed+PER-1)) -> $job" | tee -a eval_shards.log
done
