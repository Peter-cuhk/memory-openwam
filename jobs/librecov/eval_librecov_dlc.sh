#!/usr/bin/env bash
# One librecov eval shard on a 1-PPU DLC pod: policy server (OpenWAM venv, PPU) + LIBERO client (CPU / OSMesa).
#   CKPT_DIR=... CKPT_NAME=... ARM=nohistory|history EVAL_RUN=<name> SHARD=i NUM_SHARDS=n [SEEDS="0 1"]
#   [SCENE_DIR=...] [MAX_STEPS=400] [WAIT_STEPS=0] bash eval_librecov_dlc.sh
set -uo pipefail
set +u; source /usr/local/PPU_SDK/envsetup.sh cuda; set -u
OW=/mnt/cpfs/workspace/OpenWAM-librecov
OUTD=/mnt/cpfs/workspace/memory-openwam/outputs/eval_librecov/${EVAL_RUN:?}
mkdir -p "$OUTD"
TAG=${ARM:?}_shard${SHARD:?}of${NUM_SHARDS:?}
PORT=$((8871 + SHARD % 50))
cd "$OW"; source scripts/env.sh; export PYTHONPATH="$OW" TMPDIR=/tmp
.venv/bin/python benchmarks/librecov/policy_server.py --ckpt-dir "${CKPT_DIR:?}" --ckpt-name "${CKPT_NAME:?}" --port $PORT > "$OUTD/server_$TAG.log" 2>&1 &
SPID=$!
for i in $(seq 1 120); do grep -q "serving on" "$OUTD/server_$TAG.log" && break; kill -0 $SPID 2>/dev/null || { echo "server died" >&2; tail -20 "$OUTD/server_$TAG.log" >&2; exit 2; }; sleep 5; done
export LD_LIBRARY_PATH=/mnt/cpfs/workspace/tools/osmesa-libs:${LD_LIBRARY_PATH:-}
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa PYTHONPATH=/mnt/cpfs/workspace/RSS/LIBERO-Recovery/LIBERO LIBERO_CONFIG_PATH=/mnt/cpfs/workspace/env/libero-cpu/.libero
/mnt/cpfs/workspace/env/libero-cpu/bin/python benchmarks/librecov/eval_client.py \
  --scene-dir "${SCENE_DIR:-/mnt/cpfs/workspace/RSS/data/recovery_eval_splits/balanced}" --arm "$ARM" --port $PORT \
  --max-steps "${MAX_STEPS:-400}" --wait-steps "${WAIT_STEPS:-0}" --seeds ${SEEDS:-0 1} \
  --shard "$SHARD" --num-shards "$NUM_SHARDS" --expect-ckpt "$CKPT_DIR/$CKPT_NAME" --out "$OUTD/$TAG.jsonl" > "$OUTD/client_$TAG.log" 2>&1
rc=$?
kill $SPID 2>/dev/null
[ $rc -eq 0 ] && date -u +%FT%TZ > "$OUTD/DONE_$TAG"
exit $rc
