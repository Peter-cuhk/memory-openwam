#!/usr/bin/env bash
# Memory-OpenWAM cross-episode (xep) training on LIBERO spatial+object, one pod.
#   RUN_ID=<unique> NGPU=8 bash train_libero_xep.sh [hydra overrides...]
set -euo pipefail
set +u; source /usr/local/PPU_SDK/envsetup.sh cuda; set -u
echo "[xep] entry start $(date -u +%FT%TZ)"
CODE=/mnt/cpfs/workspace/OpenWAM-xep
VENV=/mnt/cpfs/workspace/OpenWAM/.venv
RUN_ID="${RUN_ID:?set RUN_ID (unique, immutable run name)}"
OUT=/mnt/cpfs/workspace/memory-openwam/outputs/libero_xep/${RUN_ID}
CACHE=/mnt/cpfs/workspace/memory-openwam/cache/libero_xep
test -f "$CACHE/DONE" || { echo "xep cache incomplete: $CACHE/DONE missing" >&2; exit 3; }
test -f /mnt/cpfs/workspace/models/openwam/OpenWAM-Alpha-Sim-LIBERO/checkpoint_step_10690.safetensors || { echo "LIBERO ckpt missing" >&2; exit 2; }
test ! -e "$OUT" || { echo "output dir exists: $OUT (RUN_ID must be unique)" >&2; exit 4; }
mkdir -p "$OUT"
export TMPDIR=/tmp
export PATH="$VENV/bin:$PATH"
cd "$CODE"
source scripts/env.sh
export WANDB_MODE="${WANDB_MODE:-online}"
if [ "$WANDB_MODE" = online ] && ! curl -sm 15 -o /dev/null "${WANDB_BASE_URL:-https://api.wandb.ai}"; then
  echo "[xep] WARNING: W&B unreachable -> offline"; export WANDB_MODE=offline
fi
export NPROC_PER_NODE=${NGPU:-8}
git -C "$CODE" rev-parse HEAD > "$OUT/openwam_commit.txt"
git -C "$CODE" status --short > "$OUT/openwam_dirty.txt"
echo "[xep] host=$(hostname) gpus=$NPROC_PER_NODE run=$RUN_ID commit=$(cat $OUT/openwam_commit.txt)"
set +e
bash scripts/train.sh --config-name train_libero_xep project.output_dir="$OUT" project.wandb.run_name="$RUN_ID" "$@"
rc=$?
set -e
[ $rc -eq 0 ] && date -u +%FT%TZ > "$OUT/TRAIN_DONE"
echo "[xep] train.sh exit $rc $(date -u +%FT%TZ)"
exit $rc
