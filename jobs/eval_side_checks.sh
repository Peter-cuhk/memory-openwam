#!/usr/bin/env bash
# Local-PPU side checks while push_cube_gate0_crit5_ft4ep trains.
cd /mnt/cpfs/workspace/OpenWAM
E=/mnt/cpfs/workspace/memory-openwam/outputs/eval
A=/mnt/cpfs/workspace/memory-openwam/outputs/push_cube/push_cube_acthist_8ep/2026-09-24_20-12-32/training
G=/mnt/cpfs/workspace/memory-openwam/outputs/push_cube/push_cube_gate0_8ep/2026-09-24_05-59-43/training
CKPT_NAME=checkpoint_step_4280.safetensors SERVER_ARGS="--memory-ablation zero_actions" bash benchmarks/memmimic/run_push_cube_eval.sh $A push_cube_acthist_8ep_100ep_zero_actions 100 6
echo "[$(date -u +%FT%TZ)] acthist zero_actions: $(grep 'Success rate' $E/push_cube_acthist_8ep_100ep_zero_actions/rollout.log | tail -1)"
CKPT_NAME=checkpoint_step_8560.safetensors START_SEED=20005 bash benchmarks/memmimic/run_push_cube_eval.sh $G push_cube_gate0_8ep_100ep_seed20005 100 6
echo "[$(date -u +%FT%TZ)] gate0 seed20005: $(grep 'Success rate' $E/push_cube_gate0_8ep_100ep_seed20005/rollout.log | tail -1)"
echo SIDE_CHECKS_DONE
