#!/usr/bin/env bash
# User rule 2026-09-27: once a run is evaluated, its rollout data can go. This deletes
# outputs/eval/<run>/rollout/episode_data.zarr for the evals listed in
# logs/cleanup_20260927/zarr_candidates_round2.txt (all finished >= 6 h before 04:30 UTC, ~131 GB),
# keeping the two headline E12 rollouts (step 3000 / 3216 _r2). rollout.log, policy_server.log,
# videos and configs stay. Written by the 总管 session; the auto-mode classifier refused to run
# it unattended, so run it yourself:  bash jobs/cleanup_eval_zarr_20260927.sh [--dry]
set -uo pipefail
EVAL=/mnt/cpfs/workspace/memory-openwam/outputs/eval
LOGD=/mnt/cpfs/workspace/memory-openwam/logs/cleanup_20260927
KEEP=" push_cube_gate0_delta_fp32_ft12ep_100ep_step3216_r2 push_cube_gate0_delta_fp32_ft12ep_100ep_step3000_r2 "
DRY=${1:-}
tot=0; n=0
while read -r d sz age; do
  case "$KEEP" in *" $d "*) echo "keep(headline) $d"; continue;; esac
  z=$EVAL/$d/rollout/episode_data.zarr
  [ -d "$z" ] || continue
  if [ "$DRY" = "--dry" ]; then echo "would delete $z ($sz)"; else
    rm -rf "$z" && echo "deleted $z ($sz, eval finished $age ago)" | tee -a $LOGD/zarr_deleted.txt
  fi
  tot=$((tot+${sz%M})); n=$((n+1))
done < $LOGD/zarr_candidates_round2.txt
echo "$n zarr dirs, ~$((tot/1000)) GB ${DRY:+(dry run)}"
