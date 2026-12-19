#!/usr/bin/env bash
# Pro5000 smoke of the render-light RMBench adapter (benchmarks_rmbench/openwam2rmbench_interface.py)
# against the fake OpenWAM server (holds the current pose): checks the loop runs end to end, that the
# server still sees one request per action, and the per-step time.
#   RUN_TAG=adapter1 [CLIENT_TASK=put_back_block] bash rmbench_adapter_smoke.sh
set -uo pipefail
# NOTE: never source the ai-proxy bootstrap here (it calls exit).
TOOLS=/mnt/cpfs/workspace/memory-openwam/benchmarks_rmbench
OUT=/mnt/cpfs/workspace/memory-openwam/outputs/rmbench_smoke/${RUN_TAG:?}
TASK=${CLIENT_TASK:-put_back_block}
mkdir -p "$OUT"
echo "[adapter-smoke] start $(date -u +%FT%TZ) task=$TASK"
( source "$TOOLS/rmbench_env.sh"; exec python "$TOOLS/fake_openwam_server.py" --port 18848 --log "$OUT/fake_server.jsonl" ) > "$OUT/fake_server.log" 2>&1 &
SP=$!
trap 'kill $SP 2>/dev/null || true' EXIT
t0=$(date +%s)
POLICY_NAME=openwam2rmbench_interface RMBENCH_TEST_NUM=1 SEED=0 \
  bash "$TOOLS/openwam_rmbench_eval.sh" "$TASK" 18848 127.0.0.1 "adapter_smoke_${RUN_TAG}" > "$OUT/client.log" 2>&1
rc=$?
t1=$(date +%s)
echo "[adapter-smoke] client rc=$rc wall=$((t1 - t0))s"
tail -3 "$OUT/fake_server.log"
grep -a -E 'Success rate|Error|Traceback' "$OUT/client.log" | sed 's/\x1b\[[0-9;]*m//g' | tail -5
grep -a -o 'rmbench_render_patch[^\r]*' "$OUT/client.log" | head -2
exit $rc
