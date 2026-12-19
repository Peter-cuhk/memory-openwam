#!/usr/bin/env bash
# Wait for run $1 to finish training, submit its sharded DLC eval, wait for all shards, print the total.
RUN=$1; N=${2:-4}
ROOT=/mnt/cpfs/workspace/memory-openwam/outputs; S=/mnt/cpfs/workspace/memory-openwam/jobs
while [ ! -f $ROOT/push_cube/$RUN/TRAIN_DONE ]; do sleep 300; done
d=$(ls -d $ROOT/push_cube/$RUN/20*/training | tail -1)
ck=$(ls $d/checkpoint_step_*.safetensors | sed 's/.*step_//; s/\.safetensors//' | sort -n | tail -1)
bash $S/eval_submit.sh ${RUN}_100ep $d checkpoint_step_$ck.safetensors $N
end=$(( $(date +%s) + 6*3600 ))
while [ $(ls $ROOT/eval/${RUN}_100ep_s*/EVAL_DONE 2>/dev/null | wc -l) -lt $N ]; do
  [ $(date +%s) -gt $end ] && { echo "TIMEOUT waiting for shards"; ls $ROOT/eval/${RUN}_100ep_s*/ 2>/dev/null; exit 2; }
  sleep 120
done
cd /mnt/cpfs/workspace/OpenWAM && .venv/bin/python $S/eval_collect.py ${RUN}_100ep 2>&1 | grep -v libhggcrt
