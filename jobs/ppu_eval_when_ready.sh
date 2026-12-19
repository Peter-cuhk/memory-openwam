#!/usr/bin/env bash
# Wait for checkpoint_step_<STEP> of a RMBench run, hard-link it into outputs/rmbench/eval_hold/<TAG> (the run keeps only
# the last 3 ckpts), then evaluate it: LOCAL=1 runs eval_rmbench_ppu.sh on this machine's PPU(s), otherwise it submits an
# NPPU-card main_ppu pod pinned to a partially used node (submit_pai_nppu.sh).
#   RUN=rmbench8_joint_ws4320_p16 STEP=1000 TAG=jointA_s1000 ITEMS="task:shard:eps ..." [NPPU=4] [LOCAL=1] \
#     nohup bash ppu_eval_when_ready.sh >> ppu_eval_when_ready.log 2>&1 &
set -uo pipefail
: "${RUN:?}" "${STEP:?}" "${TAG:?}" "${ITEMS:?}"
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT=/mnt/cpfs/workspace/memory-openwam/outputs/rmbench
ck=""
while [ -z "$ck" ]; do
  ck=$(ls "$ROOT/$RUN"/*/training/checkpoint_step_"$STEP".safetensors 2>/dev/null | head -1)
  [ -z "$ck" ] && sleep 120
done
sleep 180   # let the writer finish
tdir=$(dirname "$ck"); H="$ROOT/eval_hold/$TAG"; mkdir -p "$H"
[ -e "$H/$(basename "$ck")" ] || ln "$ck" "$H/"
cp -r "$tdir/config.yaml" "$tdir/normalization_stats.npy" "$tdir/tokenizer" "$H/"
echo "[when-ready] $(date -u +%FT%TZ) $RUN step $STEP held at $H"
CMD="CKPT_DIR=$H CKPT_NAME=$(basename "$ck") RUN_TAG=$TAG ITEMS=\"$ITEMS\" bash $HERE/eval_rmbench_ppu.sh > /mnt/cpfs/workspace/memory-openwam/outputs/eval_rmbench/$TAG.pod.log 2>&1"
if [ "${LOCAL:-0}" = 1 ]; then
  echo "[when-ready] running locally"; bash -c "$CMD"; echo "[when-ready] local eval done rc=$? $(date -u +%FT%TZ)"
else
  NPPU=${NPPU:-4} bash "$HERE/submit_pai_nppu.sh" "mo-rmb-ppueval-$(echo "$TAG" | tr '_' '-')" "$CMD" 2>&1 | grep -E "node|created|JobId|rror"
fi
