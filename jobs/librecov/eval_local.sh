#!/usr/bin/env bash
# Run a librecov eval on THIS machine's PPU with N parallel server+client pairs (not counted in the DLC quota).
#   eval_local.sh <ckpt_dir> <ckpt_name> <eval_run> <arm> [n_pairs=2] [base_port=8881]
CK_DIR=$1; CK=$2; RUN=$3; ARM=$4; N=${5:-2}; BP=${6:-8881}
OW=/mnt/cpfs/workspace/OpenWAM-librecov; OUTD=/mnt/cpfs/workspace/memory-openwam/outputs/eval_librecov/$RUN; mkdir -p "$OUTD"
cd "$OW"; source scripts/env.sh >/dev/null 2>&1
pids=(); cpids=()
for i in $(seq 0 $((N-1))); do
  PORT=$((BP+i))
  if (exec 3<>/dev/tcp/127.0.0.1/$PORT) 2>/dev/null; then echo "port $PORT already in use -- refusing to start (a stale server would answer)" >&2; exit 3; fi
done
for i in $(seq 0 $((N-1))); do
  TAG=${ARM}_shard${i}of${N}; PORT=$((BP+i))
  (export PYTHONPATH="$OW" TMPDIR=/tmp; exec .venv/bin/python benchmarks/librecov/policy_server.py --ckpt-dir "$CK_DIR" --ckpt-name "$CK" --port $PORT > "$OUTD/server_$TAG.log" 2>&1) &
  pids+=($!)
done
for i in $(seq 0 $((N-1))); do
  TAG=${ARM}_shard${i}of${N}; PORT=$((BP+i))
  for k in $(seq 1 120); do grep -q "serving on" "$OUTD/server_$TAG.log" && break; sleep 5; done
  (export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa PYTHONPATH=/mnt/cpfs/workspace/RSS/LIBERO-Recovery/LIBERO LIBERO_CONFIG_PATH=/mnt/cpfs/workspace/env/libero-cpu/.libero
   /mnt/cpfs/workspace/env/libero-cpu/bin/python benchmarks/librecov/eval_client.py --scene-dir /mnt/cpfs/workspace/RSS/data/recovery_eval_splits/balanced \
     --arm "$ARM" --port $PORT --max-steps ${MAX_STEPS:-400} --seeds 0 1 --shard $i --num-shards $N --expect-ckpt "$CK_DIR/$CK" --out "$OUTD/$TAG.jsonl" > "$OUTD/client_$TAG.log" 2>&1 \
   && date -u +%FT%TZ > "$OUTD/DONE_$TAG") &
  cpids+=($!)
done
wait "${cpids[@]}"
kill "${pids[@]}" 2>/dev/null; sleep 3; kill -9 "${pids[@]}" 2>/dev/null
echo "local eval $RUN $ARM done $(date -u)"
