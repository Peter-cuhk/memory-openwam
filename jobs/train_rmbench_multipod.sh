#!/usr/bin/env bash
# Memory-OpenWAM RMBench training entry for a PAI-DLC PPU job with 1 or 2 pods (8/16 PPU each).
# Copy of train_rmbench.sh (2026-09-27, 总管 session) that tolerates pod_count=2: only pod rank 0 creates the run
# dir. Used to continue rmbench8_gist8_20ep on 32 PPU from its step-2000 weights (docs/06 §5).
# Code comes from the worktree /mnt/cpfs/workspace/OpenWAM-rmbench (branch memory-openwam-rmbench), so the
# push_cube runs in /mnt/cpfs/workspace/OpenWAM are unaffected by RMBench code changes and vice versa.
# Same conventions as train_push_cube_16ppu.sh (batch probe, TRAIN_DONE marker, W&B online).
#   RUN_ID=rmbench8_gist8_20ep BATCH_CANDIDATES="4 2 1" bash /mnt/cpfs/workspace/memory-openwam/jobs/train_rmbench.sh [hydra overrides...]
set -euo pipefail
set +u; source /usr/local/PPU_SDK/envsetup.sh cuda; set -u
# NOTE: do not `source` the ai-proxy bootstrap here (it `exit`s inside the caller's shell).
echo "[memory-openwam] entry start $(date -u +%FT%TZ)"

OPENWAM=/mnt/cpfs/workspace/OpenWAM-rmbench
RUN_ID="${RUN_ID:?set RUN_ID (unique, immutable run name)}"
OUT=/mnt/cpfs/workspace/memory-openwam/outputs/rmbench/${RUN_ID}
VIEW=/mnt/cpfs/workspace/memory-openwam/cache/rmbench_view
CACHE=/mnt/cpfs/workspace/memory-openwam/cache/rmbench_latents
FOUNDATION=/mnt/cpfs/shared/models/base/OpenWAM-Alpha-Pretrain-Foundation-Model
TASKS="battery_try blocks_ranking_try cover_blocks press_button put_back_block rearrange_blocks swap_T swap_blocks"

test -d "$OPENWAM" && test -x "$OPENWAM/.venv/bin/python" || { echo "OpenWAM venv missing at $OPENWAM" >&2; exit 2; }
test -f "$FOUNDATION/checkpoint_step_154000.safetensors" || { echo "foundation checkpoint missing: $FOUNDATION" >&2; exit 2; }
test -f "$VIEW/meta/robotwin_clean_50_normalization_stats.npy" || { echo "eef stats missing under $VIEW/meta (build the view + stats first)" >&2; exit 3; }
for t in $TASKS; do
  n_h5=$(ls "$VIEW/$t/aloha-agilex_clean_50/data/" 2>/dev/null | grep -c 'hdf5$' || true)
  n_lat=$(ls "$CACHE/$t/" 2>/dev/null | grep -c '\.pt$' || true)
  [ "$n_h5" -ge 50 ] && [ "$n_lat" -eq "$n_h5" ] || { echo "task $t: $n_h5 episodes, $n_lat cached latents (need 50 + full cache)" >&2; exit 3; }
done
if [ "${RANK:-0}" = 0 ]; then
  test ! -e "$OUT" || { echo "output dir exists: $OUT (RUN_ID must be unique)" >&2; exit 4; }
  mkdir -p "$OUT"
else
  # Multi-pod job: pod rank 0 owns the run dir; the other pods wait for it (shared CPFS).
  for _ in $(seq 1 120); do [ -d "$OUT" ] && break; sleep 5; done
  test -d "$OUT" || { echo "pod rank ${RANK}: run dir $OUT not created by rank 0 within 10 min" >&2; exit 4; }
fi
echo "[memory-openwam] prerequisites ok; out=$OUT"

export TMPDIR=/tmp                       # DataLoader worker sockets cannot live on CPFS
cd "$OPENWAM"
source scripts/env.sh
export PYTHONPATH="$OPENWAM${PYTHONPATH:+:$PYTHONPATH}"   # the shared venv's editable install points at ../OpenWAM
export WANDB_MODE="${WANDB_MODE:-online}"   # user: always online (2026-09-24)
if [ "$WANDB_MODE" = online ] && ! curl -sm 15 -o /dev/null "${WANDB_BASE_URL:-https://api.wandb.ai}"; then
  echo "[memory-openwam] WARNING: ${WANDB_BASE_URL:-https://api.wandb.ai} unreachable from this pod -> WANDB_MODE=offline (sync later: wandb sync)"
  export WANDB_MODE=offline
fi
echo "[memory-openwam] WANDB_MODE=$WANDB_MODE"
echo "[memory-openwam] host=$(hostname) rank=${RANK:-0} world=${WORLD_SIZE:-1} master=${MASTER_ADDR:-127.0.0.1}:${MASTER_PORT:-29500} run=$RUN_ID"
.venv/bin/python -c 'import torch, openwam; print("[memory-openwam] devices", torch.cuda.device_count(), torch.__version__, openwam.__file__, flush=True)'
git -C "$OPENWAM" rev-parse HEAD > "$OUT/openwam_commit.txt" 2>/dev/null || true
git -C "$OPENWAM" status --short > "$OUT/openwam_dirty.txt" 2>/dev/null || true
git -C "$OPENWAM" diff > "$OUT/openwam_dirty.diff" 2>/dev/null || true

# Fill the cards (same probe as train_push_cube_16ppu.sh): each BATCH_CANDIDATES entry ("<batch>" or
# "<batch>:<grad_ckpt>") runs 6 steps on the longest-memory windows (start >= 1008 raw steps -> c >= 63, the
# full 64-slot memory); first fit wins, or with PROBE_ALL=1 the highest samples/s. Accumulation makes
# per-card batch x accum x cards = EFFECTIVE_BATCH (64).
BATCH_ARGS=()
if [ -n "${BATCH_CANDIDATES:-}" ]; then
  NCARDS=$(( $(.venv/bin/python -c 'import torch; print(torch.cuda.device_count())') * ${WORLD_SIZE:-1} ))
  EFF=${EFFECTIVE_BATCH:-64}
  i=0; best=""; best_tp=0
  for cand in $BATCH_CANDIDATES; do
    i=$((i+1)); b=${cand%%:*}; gc=""; [ "$cand" != "$b" ] && gc=${cand#*:}
    if [ $(( EFF % (b * NCARDS) )) -ne 0 ]; then echo "[memory-openwam] skip $cand: $EFF not divisible by $b x $NCARDS"; continue; fi
    acc=$(( EFF / (b * NCARDS) ))
    gc_arg=(); [ -n "$gc" ] && gc_arg=(training.use_gradient_checkpointing=$gc)
    tag=b${b}${gc:+_gc$gc}
    echo "[memory-openwam] batch probe: $cand, accum $acc ($(date -u +%T))"
    if WANDB_MODE=disabled MASTER_PORT=$(( ${MASTER_PORT:-29500} + i )) bash scripts/train.sh --config-name train_rmbench \
        dataloader.memory_latent_cache_dir="$CACHE" dataloader.min_window_offset=1008 \
        project.output_dir="$OUT/batch_probe_$tag" project.wandb.run_name="${RUN_ID}_probe_$tag" \
        training.num_epochs=null training.max_steps=6 training.save_steps=0 \
        training.batch_size=$b training.gradient_accumulation_steps=$acc "${gc_arg[@]}" "$@" > "$OUT/batch_probe_$tag.log" 2>&1; then
      sps=$(tr '\r' '\n' < "$OUT/batch_probe_$tag.log" | grep -aoE '6/6 \[[^]]*\]' | tail -1 | grep -oE '[0-9.]+s/step' | grep -oE '[0-9.]+')
      mem=$(grep -aoE 'mem=[0-9.]+G' "$OUT/batch_probe_$tag.log" | sort -t= -k2 -n | tail -1)
      tp=$(python3 -c "print(round($b / float('${sps:-inf}'), 4))")
      echo "$cand fits: ${sps}s/step, $mem, ${tp} samples/s/card" | tee -a "$OUT/batch_probe_summary.txt"
      if python3 -c "import sys; sys.exit(0 if $tp > $best_tp else 1)"; then best="$b $acc $gc"; best_tp=$tp; fi
      [ "${PROBE_ALL:-0}" = 1 ] || break
    else
      echo "$cand failed: $(grep -m1 -aiE 'out of memory|error' "$OUT/batch_probe_$tag.log" | cut -c1-160)" | tee -a "$OUT/batch_probe_summary.txt"
    fi
  done
  [ -n "$best" ] || { echo "[memory-openwam] no batch candidate fits" >&2; exit 5; }
  read -r b acc gc <<< "$best"
  BATCH_ARGS=(training.batch_size=$b training.gradient_accumulation_steps=$acc)
  [ -n "$gc" ] && BATCH_ARGS+=(training.use_gradient_checkpointing=$gc)
  echo "$b $acc ${gc:-default} ($best_tp samples/s/card)" | tee "$OUT/batch_chosen.txt"
  echo "[memory-openwam] chosen: per-card $b, accum $acc, grad_ckpt ${gc:-default}"
fi

set +e
bash scripts/train.sh --config-name train_rmbench \
  dataloader.memory_latent_cache_dir="$CACHE" \
  project.output_dir="$OUT" \
  project.wandb.run_name="$RUN_ID" \
  "${BATCH_ARGS[@]}" \
  "$@"
rc=$?
set -e
# Completion marker for offline watchers: only on a clean exit.
if [ $rc -eq 0 ]; then date -u +%FT%TZ > "$OUT/TRAIN_DONE"; fi
echo "[memory-openwam] train.sh exit $rc $(date -u +%FT%TZ)"
exit $rc
