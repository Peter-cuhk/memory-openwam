#!/usr/bin/env bash
# [session 522648] Like mo_eval_after_train.sh but for one given step: wait for TRAIN_DONE, eval checkpoint_step_$2 (4 shards).
RUN=$1; STEP=$2; N=${3:-4}
ROOT=/mnt/cpfs/workspace/memory-openwam/outputs; J=/mnt/cpfs/workspace/memory-openwam/jobs
while [ ! -f $ROOT/push_cube/$RUN/TRAIN_DONE ]; do sleep 300; done
d=$(ls -d $ROOT/push_cube/$RUN/20*/training | tail -1)
[ -f $d/checkpoint_step_$STEP.safetensors ] || { echo "no step $STEP in $d"; exit 1; }
bash $J/mo_eval_shards.sh ${RUN}_100ep_step${STEP} $d checkpoint_step_$STEP.safetensors $N
end=$(( $(date +%s) + 6*3600 ))
while :; do
  n=0; for i in $(seq 0 $((N-1))); do grep -q "Success rate" $ROOT/eval/${RUN}_100ep_step${STEP}_s$i/rollout.log 2>/dev/null && n=$((n+1)); done
  [ $n -ge $N ] && break; [ $(date +%s) -gt $end ] && { echo "TIMEOUT ($n/$N)"; exit 2; }; sleep 120
done
cd /mnt/cpfs/workspace/OpenWAM && .venv/bin/python $J/eval_collect.py ${RUN}_100ep_step${STEP} 2>&1 | grep -v libhggcrt
