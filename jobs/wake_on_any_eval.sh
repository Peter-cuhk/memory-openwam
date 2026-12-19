#!/usr/bin/env bash
# Exit as soon as any watched run gets a new eval result (or a watched run stalls), so the agent is re-invoked.
D=/mnt/cpfs/workspace/memory-openwam/jobs; R=/mnt/cpfs/workspace/memory-openwam/outputs/push_cube
RUNS="$*"
base=$(cat $D/wait_and_eval*.log 2>/dev/null | grep -c " eval:")
while :; do
  now=$(cat $D/wait_and_eval*.log 2>/dev/null | grep -c " eval:")
  if [ "$now" -gt "$base" ]; then echo "NEW_EVAL"; grep -h " eval:" $D/wait_and_eval*.log | sort | tail -$((now-base)) | cut -c1-200; exit 0; fi
  for r in $RUNS; do
    newest=$(ls -t $R/$r/*/training/checkpoint_step_*.safetensors 2>/dev/null | head -1)
    if [ ! -f $R/$r/TRAIN_DONE ] && [ -n "$newest" ] && [ $(( $(date +%s) - $(stat -c %Y "$newest") )) -gt 14400 ]; then echo "STALLED $r"; exit 2; fi
  done
  sleep 300
done
