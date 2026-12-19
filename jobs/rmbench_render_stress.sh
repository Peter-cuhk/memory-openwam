#!/usr/bin/env bash
# Pro5000 pod: render-path stress (benchmarks_rmbench/rmbench_render_stress.py) for the lavapipe SIGSEGV.
#   RUN_TAG=<tag> [TASK=swap_T] [SERIAL=0|1] [SPP=1] [HOG=6] [ITERS=1500] [MAX_S=1500] [GDB=0|1] bash rmbench_render_stress.sh
#   (MALLOC_PERTURB_=165 in the environment makes use-after-free reads crash immediately)
# Output: outputs/rmbench_debug/<RUN_TAG>/{pod.log,stress.log}
set -uo pipefail
TOOLS=/mnt/cpfs/workspace/memory-openwam/benchmarks_rmbench
OUT=/mnt/cpfs/workspace/memory-openwam/outputs/rmbench_debug/${RUN_TAG:?}
mkdir -p "$OUT"
exec > >(tee -a "$OUT/pod.log") 2>&1
echo "[stress] start $(date -u +%FT%TZ) host=$(hostname) task=${TASK:-swap_T} serial=${SERIAL:-1} spp=${SPP:-1} hog=${HOG:-6}"
HOG_PIDS=
for _ in $(seq 1 "${HOG:-6}"); do ( while :; do :; done ) & HOG_PIDS="$HOG_PIDS $!"; done
trap 'kill $HOG_PIDS 2>/dev/null || true' EXIT
source "$TOOLS/rmbench_env.sh"
export RMBENCH_SERIAL_RENDER="${SERIAL:-1}" RMBENCH_RT_SPP="${SPP:-1}" PYTHONFAULTHANDLER=1
cd /tmp
PREFIX=; [[ "${GDB:-0}" == 1 ]] && command -v gdb >/dev/null && PREFIX="bash $TOOLS/gdb_run.sh"
# shellcheck disable=SC2086
$PREFIX python "$TOOLS/rmbench_render_stress.py" --task "${TASK:-swap_T}" --iters "${ITERS:-1500}" --max-seconds "${MAX_S:-1500}" \
  > "$OUT/stress.log" 2>&1
rc=$?
echo "[stress] rc=$rc $(date -u +%FT%TZ)"
grep -a -E "STRESS_DONE|Fatal Python|iter [0-9]+ " "$OUT/stress.log" | tail -3
exit $rc
