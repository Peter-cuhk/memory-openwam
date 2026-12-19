#!/usr/bin/env bash
# [session 522648] Wait for run $1 to finish training, submit its sharded DLC eval, wait until every shard's
# rollout.log has its "Success rate" line, print the total (eval_collect.py).
# Env: SERVER_ARGS (passed to the policy server via mo_eval_shards.sh), EVAL_TAG (suffix on the eval run name, e.g. _histfix).
RUN=$1; N=${2:-4}; TAG=${EVAL_TAG:-}
ROOT=/mnt/cpfs/workspace/memory-openwam/outputs; J=/mnt/cpfs/workspace/memory-openwam/jobs
while [ ! -f $ROOT/push_cube/$RUN/TRAIN_DONE ]; do sleep 300; done
d=$(ls -d $ROOT/push_cube/$RUN/20*/training | tail -1)
ck=$(ls $d/checkpoint_step_*.safetensors | sed 's/.*step_//; s/\.safetensors//' | sort -n | tail -1)
bash $J/mo_eval_shards.sh ${RUN}_100ep_final${TAG} $d checkpoint_step_$ck.safetensors $N
end=$(( $(date +%s) + 6*3600 ))
while :; do
  done_n=0
  for i in $(seq 0 $((N-1))); do grep -q "Success rate" $ROOT/eval/${RUN}_100ep_final${TAG}_s$i/rollout.log 2>/dev/null && done_n=$((done_n+1)); done
  [ $done_n -ge $N ] && break
  [ $(date +%s) -gt $end ] && { echo "TIMEOUT waiting for shards ($done_n/$N)"; exit 2; }
  sleep 120
done
cd /mnt/cpfs/workspace/OpenWAM && .venv/bin/python $J/eval_collect.py ${RUN}_100ep_final${TAG} 2>&1 | grep -v libhggcrt
