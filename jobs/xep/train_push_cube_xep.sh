#!/usr/bin/env bash
# Cross-episode push_cube (memory-openwam docs/11, 2026-10-06): finetune E12 on sessions of two same-friction episodes
# (episode 2 sees episode 1 as context) mixed with the original single episodes. Code = OpenWAM-xep worktree,
# venv = the main OpenWAM checkout's.  RUN_ID=<unique> [NGPU=16] bash train_push_cube_xep.sh [hydra overrides...]
set -euo pipefail
set +u; source /usr/local/PPU_SDK/envsetup.sh cuda; set -u
echo "[xep-pc] entry start $(date -u +%FT%TZ)"
CODE=/mnt/cpfs/workspace/OpenWAM-xep
VENV=/mnt/cpfs/workspace/OpenWAM/.venv
RUN_ID="${RUN_ID:?set RUN_ID (unique, immutable run name)}"
OUT=/mnt/cpfs/workspace/memory-openwam/outputs/push_cube_xep/${RUN_ID}
E12=/mnt/cpfs/workspace/memory-openwam/outputs/push_cube/push_cube_gate0_delta_fp32_ft12ep/2026-09-26_10-23-11/training/checkpoint_step_3216.safetensors
DATA=/mnt/cpfs/workspace/memory-openwam/data/push_cube_xep
FT=${FINETUNE:-$E12}   # warm start (default E12; v2 starts from the v1 run)
test -f "$FT" || { echo "warm-start checkpoint missing: $FT" >&2; exit 2; }
test -f "$DATA/view/prior_map.json" && test -f "$DATA/latents/manifest.json" || { echo "xep view / latents not built" >&2; exit 3; }
test ! -e "$OUT" || { echo "output dir exists: $OUT (RUN_ID must be unique)" >&2; exit 4; }
mkdir -p "$OUT"
export TMPDIR=/tmp
export PATH="$VENV/bin:$PATH"
cd "$CODE"
source scripts/env.sh
export WANDB_MODE="${WANDB_MODE:-online}"
if [ "$WANDB_MODE" = online ] && ! curl -sm 15 -o /dev/null "${WANDB_BASE_URL:-https://api.wandb.ai}"; then
  echo "[xep-pc] WARNING: W&B unreachable -> offline"; export WANDB_MODE=offline
fi
export NPROC_PER_NODE=${NGPU:-16}
git -C "$CODE" rev-parse HEAD > "$OUT/openwam_commit.txt"
git -C "$CODE" status --short > "$OUT/openwam_dirty.txt"
git -C "$CODE" diff > "$OUT/openwam_dirty.diff"
echo "[xep-pc] host=$(hostname) gpus=$NPROC_PER_NODE run=$RUN_ID commit=$(cat $OUT/openwam_commit.txt)"
set +e
bash scripts/train.sh --config-name train_memmimic dataloader=memmimic_xep \
  training.finetune_ckpt_path="$FT" \
  +model.architecture.memory.episode_embed=4 +model.architecture.memory.structured_attention=true \
  project.output_dir="$OUT" project.wandb.run_name="$RUN_ID" "$@"
rc=$?
set -e
[ $rc -eq 0 ] && date -u +%FT%TZ > "$OUT/TRAIN_DONE"
echo "[xep-pc] train.sh exit $rc $(date -u +%FT%TZ)"
exit $rc
