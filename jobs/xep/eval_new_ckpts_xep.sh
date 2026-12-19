#!/usr/bin/env bash
# Auto-eval every new checkpoint of a cross-episode push_cube run (3 conditions, 3-push budget, 1-PPU DLC pods).
# Hard-links each checkpoint into outputs/push_cube_xep/eval_hold/<run>/ (keep_last_k rotation cannot delete it).
#   [SPECS="matched:3 none:3 mismatched:3"] eval_new_ckpts_xep.sh <RUN_ID>   (exits after TRAIN_DONE once all are submitted)
# SPECS = cond:trials pairs; a 6-push spec writes to run name <run>_s<step>_t6 (success = last 3 of 6 in the zone).
set -uo pipefail
RUN=$1
ROOT=/mnt/cpfs/workspace/memory-openwam/outputs/push_cube_xep/$RUN
HOLD=/mnt/cpfs/workspace/memory-openwam/outputs/push_cube_xep/eval_hold/$RUN
DONE=$HOLD/submitted.txt
mkdir -p "$HOLD"; touch "$DONE"
while true; do
  TD=$(ls -d "$ROOT"/*/training 2>/dev/null | head -1)
  if [ -n "$TD" ]; then
    for n in config.yaml normalization_stats.npy tokenizer; do [ -e "$HOLD/$n" ] || cp -rl "$TD/$n" "$HOLD/$n" 2>/dev/null; done
    for f in $(ls "$TD"/checkpoint_step_*.safetensors 2>/dev/null | sort -V); do
      ck=$(basename "$f"); grep -qx "$ck" "$DONE" && continue
      s1=$(stat -c %s "$f"); sleep 60; s2=$(stat -c %s "$f"); [ "$s1" = "$s2" ] || continue   # still being written
      ln -f "$f" "$HOLD/$ck"
      step=${ck#checkpoint_step_}; step=${step%.safetensors}
      for spec in ${SPECS:-matched:3 none:3 mismatched:3}; do
        c=${spec%%:*}; tr=${spec#*:}; name="${RUN}_s${step}"; [ "$tr" != 3 ] && name="${name}_t${tr}"
        j=$(bash /mnt/cpfs/workspace/memory-openwam/jobs/xep/submit_eval_push_cube_xep.sh "$HOLD" "$ck" "$name" "$c" /mnt/cpfs/workspace/memory-openwam/data/push_cube_xep/eval "$tr")
        echo "$(date -u +%FT%TZ) $name $c $j" | tee -a /mnt/cpfs/workspace/memory-openwam/jobs/xep/evaljobs_push_cube_xep.txt
      done
      echo "$ck" >> "$DONE"
    done
  fi
  if [ -f "$ROOT/TRAIN_DONE" ] && [ -n "$TD" ]; then
    left=$(comm -23 <(ls "$TD"/checkpoint_step_*.safetensors 2>/dev/null | xargs -n1 basename | sort) <(sort "$DONE") | wc -l)
    [ "$left" -eq 0 ] && { echo "all checkpoints submitted"; exit 0; }
  fi
  sleep 120
done
