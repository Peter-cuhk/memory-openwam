#!/usr/bin/env bash
# LIBERO-Recovery closed-loop eval (xep), one 1-PPU pod: one policy server + one CPU sim client,
# running this pod's shard of scenes through each memory arm in turn.
#   CKPT_DIR=<dir with config.yaml + ckpt> [CKPT_NAME=checkpoint_step_N.safetensors] RUN=<name>
#   ARMS="paired none mismatch" SHARD=i NUM_SHARDS=n [SPLIT=strict] [MAX_STEPS=520] bash eval_recovery_xep_dlc.sh
set -uo pipefail
set +u; source /usr/local/PPU_SDK/envsetup.sh cuda; set -u
export LD_LIBRARY_PATH=/mnt/cpfs/workspace/tools/osmesa-libs:${LD_LIBRARY_PATH:-}
export TMPDIR=/tmp
CODE=/mnt/cpfs/workspace/OpenWAM-xep
RSS=/mnt/cpfs/workspace/RSS
OUT=/mnt/cpfs/workspace/memory-openwam/outputs/eval_xep/${RUN:?}
mkdir -p "$OUT/logs"
PORT=$((8900 + ${SHARD:?} % 50))
cd "$CODE"
source scripts/env.sh
echo "[xep-eval] start $(date -u +%FT%TZ) host=$(hostname) ckpt=$CKPT_DIR/${CKPT_NAME:-latest} run=$RUN arms=$ARMS shard=$SHARD/$NUM_SHARDS"
name_arg=(); [ -n "${CKPT_NAME:-}" ] && name_arg=(--ckpt-name "$CKPT_NAME")
/mnt/cpfs/workspace/OpenWAM/.venv/bin/python scripts/deploy.py --ckpt-dir "$CKPT_DIR" "${name_arg[@]}" --port $PORT \
  --inference-horizon 16 --denoise-steps 10 --compile-enabled false > "$OUT/logs/server_shard$SHARD.log" 2>&1 &
SERVER=$!
for i in $(seq 1 180); do grep -q "server listening" "$OUT/logs/server_shard$SHARD.log" 2>/dev/null && break; kill -0 $SERVER 2>/dev/null || { echo "server died"; tail -20 "$OUT/logs/server_shard$SHARD.log"; exit 3; }; sleep 5; done
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LIBERO_CONFIG_PATH=/mnt/cpfs/workspace/env/libero-cpu/.libero
export PYTHONPATH=$CODE:$RSS/LIBERO-Recovery/LIBERO:$RSS/LIBERO-Recovery
rc=0
for ARM in $ARMS; do
  /mnt/cpfs/workspace/env/libero-cpu/bin/python -m benchmarks.libero_recovery.eval_recovery_xep \
    --scene_root $RSS/data/recovery_eval_splits/${SPLIT:-strict} --arm $ARM --port $PORT --out "$OUT/$ARM" \
    --shard $SHARD --num_shards $NUM_SHARDS --max_steps ${MAX_STEPS:-520} > "$OUT/logs/client_${ARM}_shard$SHARD.log" 2>&1 || rc=1
  echo "[xep-eval] arm $ARM shard $SHARD: $(grep -c '"success": true' $OUT/$ARM/results_shard$SHARD.jsonl 2>/dev/null)/$(grep -c '"success": ' $OUT/$ARM/results_shard$SHARD.jsonl 2>/dev/null) ok"
done
kill $SERVER 2>/dev/null
echo "[xep-eval] done rc=$rc $(date -u +%FT%TZ)"
exit $rc
