#!/usr/bin/env bash
# Wait for an RMBench training checkpoint to be fully written, then submit a Pro5000 eval for it.
#   nohup bash wait_and_eval_rmbench.sh <training_dir> <step> <run_tag> [SHARDS] [TEST_NUM] [TASKS...] > log 2>&1 &
# A checkpoint counts as written when checkpoint_step_<step>.safetensors exists and its size has been
# stable for 3 minutes (the trainer writes it in place, ~25 GB).
set -euo pipefail
TRAIN_DIR=${1:?training dir}; STEP=${2:?step}; TAG=${3:?run tag}; SHARDS=${4:-1}; TEST_NUM=${5:-3}
shift $(( $# < 5 ? $# : 5 ))
TASKS=${*:-"battery_try blocks_ranking_try cover_blocks press_button put_back_block rearrange_blocks swap_T swap_blocks"}
F="$TRAIN_DIR/checkpoint_step_${STEP}.safetensors"
echo "[wait] $(date -u +%FT%TZ) waiting for $F"
until [ -f "$F" ]; do sleep 60; done
prev=-1
while true; do
  cur=$(stat -c %s "$F")
  [ "$cur" = "$prev" ] && break
  prev=$cur; sleep 180
done
# Guard against hole-filled files written under ENOSPC (size ok, content empty): the safetensors header must parse.
python3 - "$F" <<'EOF'
import json, struct, sys
with open(sys.argv[1], "rb") as f:
    n = struct.unpack("<Q", f.read(8))[0]
    hdr = json.loads(f.read(n))
print(f"[wait] header ok: {len(hdr)} tensors")
EOF
echo "[wait] $(date -u +%FT%TZ) $F ready ($prev bytes); submitting eval $TAG"
CKPT_DIR="$TRAIN_DIR" CKPT_NAME="checkpoint_step_${STEP}.safetensors" RUN_TAG="$TAG" SHARDS="$SHARDS" TEST_NUM="$TEST_NUM" \
  TASKS="$TASKS" bash /mnt/cpfs/workspace/memory-openwam/jobs/submit_rmbench_eval.sh
