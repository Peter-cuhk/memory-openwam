#!/usr/bin/env bash
# PPU-image probe (0-GPU pod): does the RMBench sim client run there with the no-CUDA fixes (open3d CPU pybind, empty
# libcuda stub first on LD_LIBRARY_PATH; 2026-10-02)?
set -uo pipefail
export RMBENCH_NO_CUDA=1 CUDA_VISIBLE_DEVICES= LP_NUM_THREADS=8 PYTHONFAULTHANDLER=1
source /mnt/cpfs/workspace/memory-openwam/benchmarks_rmbench/rmbench_env.sh
echo "LDLP=$LD_LIBRARY_PATH"
cd /mnt/cpfs/workspace/RMBench
timeout 300 python -W ignore -c 'import sapien, sapien.render; r=sapien.render.RenderSystem(); print("RENDER_OK", r.device)'; echo "rc_render=$?"
timeout 1500 python /mnt/cpfs/workspace/memory-openwam/benchmarks_rmbench/rmbench_nocuda_selftest.py put_back_block 2>&1 | grep -v "^Extension modules" | tail -20; echo "rc_selftest=${PIPESTATUS[0]}"
echo "== done"
