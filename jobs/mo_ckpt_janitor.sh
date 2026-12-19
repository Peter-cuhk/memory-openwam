#!/usr/bin/env bash
# DEPRECATED 2026-09-26: use s9d_ckpt_janitor.sh (eval-aware, per-instance list file). Kept for reference.
# [session 522648] Keep the /users/yxxie quota breathing while runs train: every 10 min, for each RUN_ID keep the newest
# $KEEP checkpoints on CPFS and move older (header-verified) ones to OSS via move_ckpts_to_oss.sh (user rule 2026-09-26).
# Exits (to wake the agent) if a checkpoint older than 15 min has a broken safetensors header (ENOSPC hole file),
# or when every run has TRAIN_DONE and nothing is left to move.   Usage: mo_ckpt_janitor.sh RUN_ID...
KEEP=${KEEP:-2}; J=/mnt/cpfs/workspace/memory-openwam/jobs; ROOT=/mnt/cpfs/workspace/memory-openwam/outputs/push_cube
CHK=/mnt/cpfs/workspace/memory-openwam/scripts/check_safetensors.py; LOG=$J/mo_ckpt_janitor.log
while :; do
  alldone=1
  for r in "$@"; do
    [ -f $ROOT/$r/TRAIN_DONE ] || alldone=0
    mapfile -t cks < <(ls $ROOT/$r/20*/training/checkpoint_step_*.safetensors 2>/dev/null | awk -F'checkpoint_step_' '{split($2,a,"."); print a[1]" "$0}' | sort -n | cut -d' ' -f2-)
    n=${#cks[@]}
    for ((i=0; i<n; i++)); do
      f=${cks[$i]}; age=$(( $(date +%s) - $(stat -c %Y "$f") ))
      [ $age -lt 900 ] && continue
      if ! python3 $CHK "$f" >/dev/null 2>&1; then echo "[$(date -u +%FT%TZ)] CORRUPT $f" | tee -a $LOG; exit 3; fi
      if [ $i -lt $((n-KEEP)) ]; then echo "$f" > $J/.janitor_list; bash $J/move_ckpts_to_oss.sh $J/.janitor_list >> $LOG 2>&1; fi
    done
  done
  echo "[$(date -u +%FT%TZ)] quota used $(df -B1G /mnt/cpfs/workspace | tail -1 | awk '{print $3}') GB" >> $LOG
  [ $alldone = 1 ] && { echo "ALL_DONE"; exit 0; }
  sleep 600
done
