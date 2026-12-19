#!/usr/bin/env bash
# Debug an RMBench sim-client crash on a Pro5000 pod (server + client in one pod, as eval_rmbench_5kpro.sh):
# per-action trace (RMBENCH_TRACE_FILE), Python faulthandler, optional gdb native backtrace.
#   TASK=swap_T RUN_TAG=dbg1 [MODE=server|fake|replay] [GDB=1] [POLICY_NAME=openwam2rmbench_interface]
#   [CKPT_DIR=... CKPT_NAME=...] [REPLAY_TRACE=<trace.jsonl>] [TEST_NUM=1] [SEED=0] [EXTRA_ENV="K=V ..."] [HOG=0]
#   bash rmbench_client_debug.sh
#   MODE=server: real Memory-OpenWAM server (needs CKPT_DIR); fake: fake_openwam_server.py (holds pose);
#   replay: no server, rmbench_trace_replay_policy replays REPLAY_TRACE's actions.
# Output: outputs/rmbench_debug/<RUN_TAG>/{pod.log,server.log,client.log,trace.jsonl,result/}
set -uo pipefail
# NOTE: never source the ai-proxy bootstrap here (it calls exit).
: "${TASK:?}" "${RUN_TAG:?}"
MODE=${MODE:-server}; SEED=${SEED:-0}; TEST_NUM=${TEST_NUM:-1}; PORT=${PORT:-8848}
OW=/mnt/cpfs/workspace/OpenWAM-rmbench
TOOLS=/mnt/cpfs/workspace/memory-openwam/benchmarks_rmbench
OUT=/mnt/cpfs/workspace/memory-openwam/outputs/rmbench_debug/$RUN_TAG
SETTING="dbg_${RUN_TAG}"
mkdir -p "$OUT"
exec > >(tee -a "$OUT/pod.log") 2>&1
echo "[debug] start $(date -u +%FT%TZ) host=$(hostname) task=$TASK mode=$MODE gdb=${GDB:-0} seed=$SEED n=$TEST_NUM"
nvidia-smi -L || true
echo "[debug] core_pattern=$(cat /proc/sys/kernel/core_pattern 2>/dev/null) ulimit -c=$(ulimit -c)"

if [[ "${GDB:-0}" == 1 ]] && ! command -v gdb >/dev/null; then
  echo "[debug] installing gdb"
  ( sed -i -E 's#https?://(archive|security)\.ubuntu\.com#http://mirrors.aliyun.com#g' /etc/apt/sources.list 2>/dev/null
    rm -f /etc/apt/sources.list.d/cuda* 2>/dev/null
    timeout 300 apt-get update -qq && DEBIAN_FRONTEND=noninteractive timeout 300 apt-get install -y -qq gdb ) > "$OUT/gdb_install.log" 2>&1
  command -v gdb >/dev/null || echo "[debug] gdb install FAILED (see gdb_install.log); running without gdb"
fi

SP=
case "$MODE" in
  server)
    : "${CKPT_DIR:?}"
    ( unset LD_PRELOAD VK_ICD_FILENAMES VK_DRIVER_FILES
      cd "$OW"
      export PYTHONPATH="$OW" TMPDIR=/tmp
      exec /mnt/cpfs/workspace/env/openwam-cuda/bin/python scripts/deploy.py --ckpt-dir "$CKPT_DIR" \
          ${CKPT_NAME:+--ckpt-name "$CKPT_NAME"} --port "$PORT" --inference-horizon 16 --compile-enabled false
    ) > "$OUT/server.log" 2>&1 &
    SP=$! ;;
  fake)
    ( source "$TOOLS/rmbench_env.sh"; exec python "$TOOLS/fake_openwam_server.py" --port "$PORT" --log "$OUT/fake_server.jsonl" ) > "$OUT/server.log" 2>&1 &
    SP=$! ;;
  replay)
    : "${REPLAY_TRACE:?}"
    export RMBENCH_REPLAY_TRACE="$REPLAY_TRACE"
    POLICY_NAME=rmbench_trace_replay_policy ;;
  *) echo "bad MODE=$MODE"; exit 2 ;;
esac
# HOG=N: N busy-loop processes (CPU contention like a policy server in the same pod); CPU sampler -> cpu.log
HOG_PIDS=
for _ in $(seq 1 "${HOG:-0}"); do ( while :; do :; done ) & HOG_PIDS="$HOG_PIDS $!"; done
( while :; do date -u +%T; top -b -n 1 -w 200 2>/dev/null | head -16 || ps -eo pid,pcpu,nlwp,comm --sort=-pcpu | head -8; sleep 30; done ) > "$OUT/cpu.log" 2>&1 &
MON=$!
trap 'kill $SP $HOG_PIDS $MON 2>/dev/null || true' EXIT

export RMBENCH_TRACE_FILE="$OUT/trace.jsonl" PYTHONFAULTHANDLER=1
if [[ "${GDB:-0}" == 1 ]] && command -v gdb >/dev/null; then
  export RMBENCH_PY_PREFIX="bash $TOOLS/gdb_run.sh"
fi
# shellcheck disable=SC2086
[[ -n "${EXTRA_ENV:-}" ]] && export ${EXTRA_ENV}
t0=$(date +%s)
POLICY_NAME=${POLICY_NAME:-openwam2rmbench_interface} RMBENCH_TEST_NUM=$TEST_NUM SEED=$SEED \
  bash "$TOOLS/openwam_rmbench_eval.sh" "$TASK" "$PORT" 127.0.0.1 "$SETTING" > "$OUT/client.log" 2>&1
rc=$?
echo "[debug] client rc=$rc wall=$(( $(date +%s) - t0 ))s $(date -u +%FT%TZ)"
for d in /mnt/cpfs/workspace/RMBench/eval_result/"$TASK"/*/demo_clean/"$SETTING"/*/; do
  [ -d "$d" ] && mkdir -p "$OUT/result" && cp -r "$d" "$OUT/result/"
done
tail -3 "$OUT/trace.jsonl" 2>/dev/null
grep -a -h -E 'Success rate|Fatal Python|Segmentation|GDB STOP' "$OUT/client.log" | sed 's/\x1b\[[0-9;]*m//g' | tail -5
exit $rc
