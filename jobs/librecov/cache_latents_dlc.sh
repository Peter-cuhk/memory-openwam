#!/usr/bin/env bash
# One shard of the librecov memory-latent cache on a 1-PPU DLC pod: SHARD=i NUM_SHARDS=n bash cache_latents_dlc.sh
set -euo pipefail
set +u; source /usr/local/PPU_SDK/envsetup.sh cuda; set -u
OW=/mnt/cpfs/workspace/OpenWAM-librecov
cd "$OW"; source scripts/env.sh
export TMPDIR=/tmp PYTHONPATH="$OW"
.venv/bin/python scripts/precompute_librecov_latents.py \
  --dataset_dir /mnt/cpfs/workspace/memory-openwam/data/librecov \
  --output_dir /mnt/cpfs/workspace/memory-openwam/cache/librecov \
  --model_path /mnt/cpfs/shared/models/base/Wan2.2-TI2V-5B \
  --shard "${SHARD:?}" --num_shards "${NUM_SHARDS:?}" 2>&1 | grep -v "models available" | tee /mnt/cpfs/workspace/memory-openwam/jobs/librecov/logs/cache_shard${SHARD}of${NUM_SHARDS}.log
