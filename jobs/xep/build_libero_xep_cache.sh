#!/usr/bin/env bash
# Build the LIBERO cross-episode cache (index + eef10 arrays + VAE latents) on one pod: one shard per GPU.
# Usage (DLC): NGPU=8 bash build_libero_xep_cache.sh
set -euo pipefail
set +u; source /usr/local/PPU_SDK/envsetup.sh cuda; set -u
export TMPDIR=/tmp
CODE=/mnt/cpfs/workspace/OpenWAM-xep
PY=/mnt/cpfs/workspace/OpenWAM/.venv/bin/python
OUT=${OUT:-/mnt/cpfs/workspace/memory-openwam/cache/libero_xep}
NGPU=${NGPU:-8}
LOG=$OUT/build_logs; mkdir -p "$LOG"
cd "$CODE"
echo "[xep-cache] start $(date -u +%FT%TZ) out=$OUT ngpu=$NGPU"
$PY scripts/build_libero_xep_cache.py --out "$OUT" --index_only
pids=()
for i in $(seq 0 $((NGPU - 1))); do
  CUDA_VISIBLE_DEVICES=$i $PY scripts/build_libero_xep_cache.py --out "$OUT" --shard $i --num_shards $NGPU > "$LOG/shard_$i.log" 2>&1 &
  pids+=($!)
done
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
tail -n 2 "$LOG"/shard_*.log
[ "$fail" = 0 ] || { echo "[xep-cache] a shard failed" >&2; exit 1; }
$PY scripts/build_libero_xep_cache.py --out "$OUT" --finalize
du -sh "$OUT"
echo "[xep-cache] done $(date -u +%FT%TZ)"
