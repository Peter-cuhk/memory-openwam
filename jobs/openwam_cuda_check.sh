#!/usr/bin/env bash
# Pro5000 pod: verify the OpenWAM CUDA venv (/mnt/cpfs/workspace/env/openwam-cuda) + openwam imports.
# DLC user_command: bash /mnt/cpfs/workspace/memory-openwam/jobs/openwam_cuda_check.sh
OUT=/mnt/cpfs/workspace/memory-openwam/outputs/rmbench_smoke/openwam_cuda_check_$(date +%Y%m%d_%H%M%S)
mkdir -p "$OUT"; exec > >(tee -a "$OUT/pod.log") 2>&1
nvidia-smi --query-gpu=name,compute_cap,driver_version,memory.total --format=csv
# drop the NGC image's CUDA-12.5 compat libcuda and image torch libs from the search path
LD_LIBRARY_PATH="$(tr ':' '\n' <<<"${LD_LIBRARY_PATH:-}" | grep -vE 'dist-packages/torch|torch_tensorrt|cuda/compat' | paste -sd: -)"
export LD_LIBRARY_PATH TMPDIR=/tmp TRITON_CACHE_DIR=/tmp/triton TORCHINDUCTOR_CACHE_DIR=/tmp/inductor
unset ALL_PROXY all_proxy
cd /tmp
PYTHONPATH=/mnt/cpfs/workspace/OpenWAM-rmbench /mnt/cpfs/workspace/env/openwam-cuda/bin/python \
    /mnt/cpfs/workspace/memory-openwam/benchmarks_rmbench/openwam_cuda_check.py
echo "[job] rc=$?"
