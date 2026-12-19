#!/usr/bin/env bash
# RMBench eval of a joint-space (qpos) Memory-OpenWAM checkpoint on a main_ppu pod, without CUDA / cuRobo.
# N workers per pod; worker i = one OpenWAM policy server on PPU i (loaded once) + the RMBench sim client on a CPU share
# (lavapipe), running its list of (task, shard) items one after another. The official eval_policy() loop is unchanged:
#   RMBENCH_NO_CUDA=1            cuRobo stubbed (qpos executes through mplib TOPP)       benchmarks_rmbench/rmbench_nocuda_patch.py
#   RMBENCH_EXPERT_CACHE_MODE=read  the per-seed expert check (needs cuRobo) is replayed from the cache filled on Pro5000
#                                (benchmarks_rmbench/rmbench_expert_cache_patch.py); a seed missing from it is an error
# Output layout = eval_rmbench_5kpro.sh: outputs/eval_rmbench/<RUN_TAG>/<task>_s<shard>/{client.log,success_rate.txt,result/},
# servers in outputs/eval_rmbench/<RUN_TAG>/_ppu/<host>_w<i>.log. Items with a success_rate.txt are skipped (re-runnable).
#   CKPT_DIR=<run>/<ts>/training CKPT_NAME=checkpoint_step_N.safetensors RUN_TAG=<tag> \
#   ITEMS="put_back_block:0:10 swap_T:0:10 ..." [NWORK=<#PPU>] [SERVER_EXTRA="--config configs/deploy_nocache.yaml"] \
#   bash /mnt/cpfs/workspace/memory-openwam/jobs/eval_rmbench_ppu.sh
# Shard k of a task starts at seed 100000*(k+1), as on Pro5000.
set -uo pipefail
echo "[ppu-eval] start $(date -u +%FT%TZ) host=$(hostname)"
: "${CKPT_DIR:?}" "${CKPT_NAME:?}" "${RUN_TAG:?}" "${ITEMS:?}"
OW=/mnt/cpfs/workspace/OpenWAM-rmbench
TOOLS=/mnt/cpfs/workspace/memory-openwam/benchmarks_rmbench
OUTROOT=/mnt/cpfs/workspace/memory-openwam/outputs/eval_rmbench/$RUN_TAG
mkdir -p "$OUTROOT/_ppu"
if [[ -z "${NWORK:-}" ]]; then
  NWORK=$( (set +u; source /usr/local/PPU_SDK/envsetup.sh cuda >/dev/null 2>&1; "$OW/.venv/bin/python" -c 'import torch; print(torch.cuda.device_count())') 2>/dev/null | tail -1)
fi
[[ "$NWORK" =~ ^[0-9]+$ && "$NWORK" -gt 0 ]] || { echo "[ppu-eval] no PPU visible (NWORK=$NWORK)" >&2; exit 2; }
THR=${THR:-$(( $(nproc) / NWORK ))}; [[ $THR -ge 1 ]] || THR=1  # pass THR=<pod cpu / NWORK>: nproc can report the host, not the pod limit
read -r -a ALL <<< "$ITEMS"
echo "[ppu-eval] $NWORK workers, $THR CPU threads each, ${#ALL[@]} items, ckpt $CKPT_DIR/$CKPT_NAME"

worker() {
  local i=$1 port=$((8848 + $1)) slog="$OUTROOT/_ppu/$(hostname)_w$1.log" n item task shard eps out rc
  ( set +u; source /usr/local/PPU_SDK/envsetup.sh cuda >/dev/null 2>&1; set -u
    cd "$OW"; export PYTHONPATH="$OW" TMPDIR=/tmp
    # shellcheck disable=SC2086
    exec .venv/bin/python scripts/deploy.py --ckpt-dir "$CKPT_DIR" --ckpt-name "$CKPT_NAME" --device "cuda:$i" \
        --port "$port" --inference-horizon 16 --compile-enabled false ${SERVER_EXTRA:-}
  ) > "$slog" 2>&1 &
  local spid=$!
  for n in $(seq 1 240); do grep -q "server listening" "$slog" 2>/dev/null && break; kill -0 $spid 2>/dev/null || break; sleep 5; done
  if ! grep -q "server listening" "$slog"; then echo "[ppu-eval] w$i: server did not come up (see $slog)"; kill $spid 2>/dev/null; return 1; fi
  echo "[ppu-eval] w$i: server up on :$port ($(date -u +%T))"
  for ((n = i; n < ${#ALL[@]}; n += NWORK)); do
    item=${ALL[$n]}; IFS=: read -r task shard eps <<< "$item"
    out="$OUTROOT/${task}_s${shard}"
    if [[ -s "$out/success_rate.txt" ]]; then echo "[ppu-eval] w$i: skip $item (done)"; continue; fi
    mkdir -p "$out"
    local setting="${RUN_TAG}_s${shard}"
    # Own XDG_RUNTIME_DIR per worker: without it every lavapipe client mkdirs /tmp/xdg-runtime-mesa-0 at start, the
    # losers of that race get "Failed to create anonymous file for memory allocations" and segfault (rc 139: 7 of 42
    # clients that started together on 2026-10-04 02:49).
    mkdir -p -m 700 "/tmp/xdg-rt-w$i"
    ( export XDG_RUNTIME_DIR="/tmp/xdg-rt-w$i" RMBENCH_NO_CUDA=1 CUDA_VISIBLE_DEVICES="" RMBENCH_EXPERT_CACHE_MODE=read PYTHONFAULTHANDLER=1 \
             LP_NUM_THREADS=$THR OMP_NUM_THREADS=$THR MKL_NUM_THREADS=$THR \
             POLICY_CONFIG="$TOOLS/policy_config_rmbench_qpos.yml" POLICY_NAME=openwam2rmbench_interface \
             RMBENCH_TEST_NUM="$eps" SEED="$shard"
      bash "$TOOLS/openwam_rmbench_eval.sh" "$task" "$port" 127.0.0.1 "$setting" ) > "$out/client.log" 2>&1
    rc=$?
    for d in /mnt/cpfs/workspace/RMBench/eval_result/"$task"/*/demo_clean/"$setting"/*/; do
      [ -d "$d" ] && mkdir -p "$out/result" && cp -r "$d" "$out/result/"
    done
    grep -a -h -E 'Success rate' "$out/client.log" | tail -1 | sed 's/\x1b\[[0-9;]*m//g' > "$out/success_rate.txt.tmp"
    if [[ $rc -eq 0 && -s "$out/success_rate.txt.tmp" ]]; then mv "$out/success_rate.txt.tmp" "$out/success_rate.txt"; else rm -f "$out/success_rate.txt.tmp"; fi
    echo "[ppu-eval] w$i: $item rc=$rc $(cat "$out/success_rate.txt" 2>/dev/null) ($(date -u +%T))"
  done
  kill $spid 2>/dev/null
}

pids=()
for ((i = 0; i < NWORK; i++)); do worker "$i" & pids+=($!); sleep 20; done   # stagger ckpt loads
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=$((fail + 1)); done
echo "[ppu-eval] done $(date -u +%FT%TZ); workers failed: $fail"
