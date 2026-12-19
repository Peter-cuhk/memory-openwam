#!/usr/bin/env bash
# Wait for each training run's TRAIN_DONE marker, then evaluate EVERY kept checkpoint on push_cube (100 ep)
# as parallel 1-PPU DLC jobs (jobs/submit_dlc_eval.sh) and log "<run>_100ep_stepN eval: ..." as they finish.
# Usage: nohup bash wait_and_eval.sh run1 run2 ... > wait_and_eval_<name>.log 2>&1 &
cd /mnt/cpfs/workspace/memory-openwam/jobs
ROOT=/mnt/cpfs/workspace/memory-openwam/outputs/push_cube
RUNS="$*"; DEADLINE=$(( $(date +%s) + 40*3600 ))
echo "[$(date -u +%FT%TZ)] watching (DLC evals, all kept ckpts): $RUNS"
for r in $RUNS; do
  ( while [ ! -f $ROOT/$r/TRAIN_DONE ]; do [ $(date +%s) -gt $DEADLINE ] && exit 1; sleep 300; done
    d=$(ls -d $ROOT/$r/20*/training | tail -1); jf=/mnt/cpfs/workspace/memory-openwam/jobs/evaljobs_$r.txt; : > $jf
    for ck in $(ls $d/checkpoint_step_*.safetensors | sed 's/.*step_//; s/\.safetensors//' | sort -n); do
      run=${r}_100ep_step$ck; job=$(bash submit_dlc_eval.sh $d checkpoint_step_$ck.safetensors $run)
      echo "[$(date -u +%FT%TZ)] $r finished; step $ck -> DLC eval $job"; echo "$run $job" >> $jf
    done
    bash watch_dlc_evals.sh $jf ) &
done
wait; echo "all done"
