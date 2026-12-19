#!/usr/bin/env bash
# gate0 eval-time memory ablations, sequential on the local PPU (each ~2 h / 100 ep).
cd /mnt/cpfs/workspace/OpenWAM
for abl in anchor_only shuffle; do
  CKPT_NAME=checkpoint_step_8560.safetensors SERVER_ARGS="--memory-ablation $abl" bash benchmarks/memmimic/run_push_cube_eval.sh /mnt/cpfs/workspace/memory-openwam/outputs/push_cube/push_cube_gate0_8ep/2026-09-24_05-59-43/training push_cube_gate0_8ep_100ep_$abl 100 6
  echo "[$(date -u +%FT%TZ)] $abl: $(grep 'Success rate' /mnt/cpfs/workspace/memory-openwam/outputs/eval/push_cube_gate0_8ep_100ep_$abl/rollout.log | tail -1)"
done
echo ABLATIONS_DONE
