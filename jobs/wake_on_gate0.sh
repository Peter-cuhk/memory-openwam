#!/usr/bin/env bash
# Blocks until the gate0 run is evaluated (or something went wrong), then exits so the agent is re-invoked.
LOG=/mnt/cpfs/workspace/memory-openwam/jobs/wait_and_eval.log
RUN=/mnt/cpfs/workspace/memory-openwam/outputs/push_cube/push_cube_gate0_8ep
while :; do
  if grep -q "push_cube_gate0_8ep eval:" $LOG; then echo "EVAL_DONE"; grep "push_cube_gate0_8ep" $LOG | tail -2; exit 0; fi
  if ! pgrep -f "wait_and_eval.sh" >/dev/null; then echo "WATCHER_DIED"; tail -5 $LOG; exit 1; fi
  newest=$(ls -t $RUN/*/training/checkpoint_step_*.safetensors 2>/dev/null | head -1)
  if [ ! -f $RUN/TRAIN_DONE ] && [ -n "$newest" ] && [ $(( $(date +%s) - $(stat -c %Y "$newest") )) -gt 10800 ]; then
    echo "TRAIN_STALLED newest=$newest"; exit 2; fi
  sleep 300
done
