#!/usr/bin/env bash
# Evaluate every new checkpoint of a training run as soon as it is written (DLC, 100 ep), until TRAIN_DONE.
# Usage: [SERVER_ARGS="..."] nohup bash eval_new_ckpts.sh <run> > wait_and_eval_dlc_live_<run>.log 2>&1 &
# Delta + action-history runs need SERVER_ARGS="--history-fixed-dims 0=0.1,2=0.365,9=0.08" (docs/01, action-history offset test).
cd /mnt/cpfs/workspace/memory-openwam/jobs
R=/mnt/cpfs/workspace/memory-openwam/outputs/push_cube/$1; JF=evaljobs_live_$1.txt; touch $JF
echo "[$(date -u +%FT%TZ)] live-evaluating new ckpts of $1 (server args: ${SERVER_ARGS:-none})"
while :; do
  d=$(ls -d $R/20*/training 2>/dev/null | tail -1)
  for f in $(ls $d/checkpoint_step_*.safetensors 2>/dev/null); do
    ck=$(basename $f .safetensors | sed 's/checkpoint_step_//'); run=${1}_100ep_step$ck
    grep -q "^$run " $JF && continue
    sleep 120  # let the (25 GB) file finish writing
    echo "$run $(bash submit_dlc_eval.sh $d checkpoint_step_$ck.safetensors $run 100 10005 "${SERVER_ARGS:-}")" >> $JF; echo "[$(date -u +%FT%TZ)] submitted $run"
  done
  [ -f $R/TRAIN_DONE ] && break
  sleep 300
done
bash watch_dlc_evals.sh $JF
