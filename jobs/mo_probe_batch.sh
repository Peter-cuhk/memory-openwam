#!/usr/bin/env bash
# [session 522648] Probe-only: for each "<per-card batch> <grad ckpt on/off>" config, run 6 training steps on the
# longest-memory windows (worst-case tokens) and report peak memory and s/step. No real training.
set -uo pipefail
set +u; source /usr/local/PPU_SDK/envsetup.sh cuda; set -u
OPENWAM=/mnt/cpfs/workspace/OpenWAM; OUT=/mnt/cpfs/workspace/memory-openwam/outputs/probe/batch_probe_$(date -u +%m%d%H%M)
CACHE=/mnt/cpfs/workspace/memory-openwam/cache/push_cube_latents
mkdir -p $OUT; export TMPDIR=/tmp WANDB_MODE=disabled
cd $OPENWAM; source scripts/env.sh
i=0
for cfg in "16 true" "12 true" "8 false" "4 false" "2 false"; do
  set -- $cfg; b=$1; gc=$2; i=$((i+1))
  log=$OUT/b${b}_gc${gc}.log
  MASTER_PORT=$(( 29600 + i )) bash scripts/train.sh --config-name train_memmimic \
    dataloader.memory_latent_cache_dir=$CACHE dataloader.min_window_offset=480 \
    dataloader.action_repr=delta dataloader.action_mode=memmimic_delta10 model.architecture.memory.gate_init=0.0 \
    project.output_dir=$OUT/run_b${b}_gc${gc} training.num_epochs=null training.max_steps=6 training.save_steps=0 \
    training.batch_size=$b training.gradient_accumulation_steps=1 training.use_gradient_checkpointing=$gc > $log 2>&1
  rc=$?
  last=$(tr '\r' '\n' < $log | grep -aoE "6/6 \[[^]]*\][^T]*" | tail -1)
  echo "[probe] batch $b grad_ckpt $gc rc=$rc | $(echo "$last" | grep -oE '[0-9.]+s/step') | $(grep -aoE 'mem=[0-9.]+G' $log | sort -t= -k2 -n | tail -1) | $(grep -m1 -aoiE 'out of memory[^\n]{0,60}' $log)" | tee -a $OUT/summary.txt
done
echo "[probe] done -> $OUT/summary.txt"
