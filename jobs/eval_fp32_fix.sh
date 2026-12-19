#!/usr/bin/env bash
# Re-evaluate the best checkpoints after the fp32 action-integration fix (base.generate, 2026-09-25).
cd /mnt/cpfs/workspace/OpenWAM
E=/mnt/cpfs/workspace/memory-openwam/outputs/eval; R=/mnt/cpfs/workspace/memory-openwam/outputs/push_cube
CKPT_NAME=checkpoint_step_8560.safetensors bash benchmarks/memmimic/run_push_cube_eval.sh $R/push_cube_gate0_8ep/2026-09-24_05-59-43/training push_cube_gate0_8ep_100ep_fp32 100 6
echo "[$(date -u +%FT%TZ)] gate0 fp32: $(grep 'Success rate' $E/push_cube_gate0_8ep_100ep_fp32/rollout.log | tail -1)"
D=$(ls -d $R/push_cube_gate0_crit5_ft4ep/20*/training | tail -1); CK=$(ls $D/checkpoint_step_*.safetensors | sed 's/.*step_//; s/\.safetensors//' | sort -n | tail -1)
CKPT_NAME=checkpoint_step_$CK.safetensors bash benchmarks/memmimic/run_push_cube_eval.sh $D push_cube_gate0_crit5_ft4ep_100ep_fp32 100 6
echo "[$(date -u +%FT%TZ)] crit5 fp32: $(grep 'Success rate' $E/push_cube_gate0_crit5_ft4ep_100ep_fp32/rollout.log | tail -1)"
echo FP32_EVALS_DONE
