#!/usr/bin/env bash
# Memory-OpenWAM librecov training entry for a PAI-DLC PPU job (1 pod x 8 PPU).
#   RUN_ID=<unique> [MEMORY=0] [BATCH_CANDIDATES="4 2"] bash /mnt/cpfs/workspace/memory-openwam/jobs/librecov/train_librecov.sh [hydra overrides...]
# MEMORY=0 trains the no-memory control on the same windows (memory disabled in model and reader).
set -euo pipefail
set +u; source /usr/local/PPU_SDK/envsetup.sh cuda; set -u
echo "[librecov] entry start $(date -u +%FT%TZ)"

OPENWAM=/mnt/cpfs/workspace/OpenWAM-librecov
RUN_ID="${RUN_ID:?set RUN_ID (unique, immutable run name)}"
OUT=/mnt/cpfs/workspace/memory-openwam/outputs/librecov/${RUN_ID}
DATA=/mnt/cpfs/workspace/memory-openwam/data/librecov
CACHE=/mnt/cpfs/workspace/memory-openwam/cache/librecov
CKPT=/mnt/cpfs/workspace/models/openwam/OpenWAM-Alpha-Sim-LIBERO/checkpoint_step_10690.safetensors
MEMORY=${MEMORY:-1}

test -x "$OPENWAM/.venv/bin/python" || { echo "venv missing at $OPENWAM" >&2; exit 2; }
test -f "$CKPT" || { echo "LIBERO checkpoint missing: $CKPT" >&2; exit 2; }
test -f "$DATA/manifest.jsonl" || { echo "librecov data missing: $DATA" >&2; exit 2; }
if [ "$MEMORY" = 1 ]; then
  n_ep=$(wc -l < "$DATA/manifest.jsonl"); n_pt=$(ls "$CACHE" | grep -c '\.pt$' || true)
  [ "$n_pt" -ge "$n_ep" ] || { echo "latent cache incomplete: $n_pt/$n_ep in $CACHE" >&2; exit 3; }
  MEM_ARGS=(dataloader.memory_latent_cache_dir="$CACHE")
else
  MEM_ARGS=(model.architecture.memory.enabled=false dataloader.memory_enabled=false dataloader.memory_latent_cache_dir=null)
fi
test ! -e "$OUT" || { echo "output dir exists: $OUT (RUN_ID must be unique)" >&2; exit 4; }
mkdir -p "$OUT"
echo "[librecov] prerequisites ok; out=$OUT memory=$MEMORY"

export TMPDIR=/tmp PYTHONPATH="$OPENWAM"
cd "$OPENWAM"
source scripts/env.sh
export PYTHONPATH="$OPENWAM"
export WANDB_MODE="${WANDB_MODE:-online}"
if [ "$WANDB_MODE" = online ] && ! curl -sm 15 -o /dev/null "${WANDB_BASE_URL:-https://api.wandb.ai}"; then
  echo "[librecov] WARNING: W&B unreachable -> WANDB_MODE=offline (sync later)"; export WANDB_MODE=offline
fi
echo "[librecov] host=$(hostname) rank=${RANK:-0} world=${WORLD_SIZE:-1} run=$RUN_ID wandb=$WANDB_MODE"
.venv/bin/python -c 'import torch, openwam; print("[librecov] devices", torch.cuda.device_count(), torch.__version__, openwam.__file__, flush=True)'
git -C "$OPENWAM" rev-parse HEAD > "$OUT/openwam_commit.txt" 2>/dev/null || true
git -C "$OPENWAM" status --short > "$OUT/openwam_dirty.txt" 2>/dev/null || true
git -C "$OPENWAM" diff > "$OUT/openwam_diff.patch" 2>/dev/null || true
# the branch is not committed: snapshot every modified / untracked file with the run
(cd "$OPENWAM" && git status --porcelain | awk '{print $2}' | grep -v "^\.venv" | tar czf "$OUT/code_snapshot.tgz" -T -) 2>/dev/null || true

# Fill the cards: probe per-card batch candidates (largest first) on the longest-memory windows; accumulation keeps
# per-card batch x accum x cards = EFFECTIVE_BATCH (64).
BATCH_ARGS=()
if [ -n "${BATCH_CANDIDATES:-}" ]; then
  NCARDS=$(( $(.venv/bin/python -c 'import torch; print(torch.cuda.device_count())') * ${WORLD_SIZE:-1} ))
  EFF=${EFFECTIVE_BATCH:-64}; i=0; best=""
  for b in $BATCH_CANDIDATES; do
    i=$((i+1))
    [ $(( EFF % (b * NCARDS) )) -eq 0 ] || { echo "[librecov] skip batch $b"; continue; }
    acc=$(( EFF / (b * NCARDS) ))
    echo "[librecov] batch probe: $b x accum $acc ($(date -u +%T))"
    if WANDB_MODE=disabled MASTER_PORT=$(( ${MASTER_PORT:-29500} + i )) bash scripts/train.sh --config-name train_librecov \
        "${MEM_ARGS[@]}" dataloader.min_window_offset=${PROBE_OFFSET:-448} \
        project.output_dir="$OUT/batch_probe_b$b" project.wandb.run_name="${RUN_ID}_probe_b$b" \
        training.num_epochs=null training.max_steps=6 training.save_steps=0 \
        training.batch_size=$b training.gradient_accumulation_steps=$acc "$@" > "$OUT/batch_probe_b$b.log" 2>&1; then
      echo "batch $b fits: $(grep -aoE 'mem=[0-9.]+G' "$OUT/batch_probe_b$b.log" | sort -t= -k2 -n | tail -1)" | tee -a "$OUT/batch_probe_summary.txt"
      best="$b $acc"; break
    else
      echo "batch $b failed: $(grep -m1 -aiE 'out of memory|error' "$OUT/batch_probe_b$b.log" | cut -c1-160)" | tee -a "$OUT/batch_probe_summary.txt"
    fi
  done
  [ -n "$best" ] || { echo "[librecov] no batch candidate fits" >&2; exit 5; }
  read -r b acc <<< "$best"
  BATCH_ARGS=(training.batch_size=$b training.gradient_accumulation_steps=$acc)
  echo "$b $acc" > "$OUT/batch_chosen.txt"
fi

bash scripts/train.sh --config-name train_librecov \
  "${MEM_ARGS[@]}" \
  project.output_dir="$OUT" \
  project.wandb.run_name="$RUN_ID" \
  "${BATCH_ARGS[@]}" \
  "$@"
rc=$?
if [ $rc -eq 0 ]; then date -u +%FT%TZ > "$OUT/TRAIN_DONE"; fi
echo "[librecov] train.sh exit $rc $(date -u +%FT%TZ)"
exit $rc
