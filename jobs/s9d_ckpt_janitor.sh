#!/usr/bin/env bash
# [session 9d17b55d] Eval-aware checkpoint janitor (based on mo_ckpt_janitor.sh): every 10 min, for each RUN_ID keep the newest
# $KEEP ckpts on CPFS; an older ckpt is moved to OSS (move_ckpts_to_oss.sh, header-verified) only once its live eval
# (outputs/eval/<run>_100ep_step<N>[_r2]/rollout.log) has a "Success rate" line. Exits 3 on a corrupt (ENOSPC hole) ckpt
# older than 15 min, 0 when every run has TRAIN_DONE and nothing is left to move.  Usage: KEEP=2 s9d_ckpt_janitor.sh RUN_ID...
KEEP=${KEEP:-2}; J=/mnt/cpfs/workspace/memory-openwam/jobs; ROOT=/mnt/cpfs/workspace/memory-openwam/outputs/push_cube
EV=/mnt/cpfs/workspace/memory-openwam/outputs/eval; LOG=$J/s9d_ckpt_janitor.log; LIST=$J/.s9d_janitor_list_$$
hdr_ok() { python3 -c "import sys,struct,json; h=open(sys.argv[1],'rb'); n=struct.unpack('<Q',h.read(8))[0]; json.loads(h.read(n))" "$1" 2>/dev/null; }
evaluated() { grep -qs "Success rate" $EV/${1}_100ep_step${2}/rollout.log $EV/${1}_100ep_step${2}_r2/rollout.log; }
while :; do
  alldone=1; pending=0
  for r in "$@"; do
    [ -f $ROOT/$r/TRAIN_DONE ] || alldone=0
    mapfile -t cks < <(ls $ROOT/$r/20*/training/checkpoint_step_*.safetensors 2>/dev/null | awk -F'checkpoint_step_' '{split($2,a,"."); print a[1]" "$0}' | sort -n | cut -d' ' -f2-)
    n=${#cks[@]}
    for ((i=0; i<n; i++)); do
      f=${cks[$i]}; step=$(basename $f .safetensors | sed 's/checkpoint_step_//')
      [ $(( $(date +%s) - $(stat -c %Y "$f") )) -lt 900 ] && continue
      hdr_ok "$f" || { echo "[$(date -u +%FT%TZ)] CORRUPT $f" | tee -a $LOG; exit 3; }
      [ $i -ge $((n-KEEP)) ] && continue
      if evaluated $r $step; then echo "$f" > $LIST; bash $J/move_ckpts_to_oss.sh $LIST >> $LOG 2>&1; else pending=$((pending+1)); fi
    done
  done
  echo "[$(date -u +%FT%TZ)] quota used $(df -B1G /mnt/cpfs/workspace | tail -1 | awk '{print $3}') GB; waiting-for-eval $pending" >> $LOG
  [ $alldone = 1 ] && [ $pending = 0 ] && { echo "ALL_DONE"; rm -f $LIST; exit 0; }
  sleep 600
done
