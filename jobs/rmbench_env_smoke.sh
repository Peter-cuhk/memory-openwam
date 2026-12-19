#!/usr/bin/env bash
# RMBench simulator env smoke on a Pro5000 (RTX PRO 5000) DLC pod.  DLC user_command:
#   bash /mnt/cpfs/workspace/memory-openwam/jobs/rmbench_env_smoke.sh
# Env knobs (all optional):
#   RUN_TAG        output sub-dir name        (default: <date>_<hostname>)
#   BUILD_CUROBO=1 (re)build cuRobo for sm_120 inside the pod before the smoke
#   SMOKE_ARGS     extra args for rmbench_smoke.py (e.g. "--stages info,assets,expert --expert-tasks swap_T")
#   OPENWAM_CHECK=0 skip the OpenWAM CUDA venv check
#   HOLD_SECONDS   keep the pod alive this long at the end (debugging); default 0
# NOTE: never source the ai-proxy bootstrap here (it calls exit).
set -uo pipefail
TOOLS=/mnt/cpfs/workspace/memory-openwam/benchmarks_rmbench
RUN_TAG="${RUN_TAG:-$(date +%Y%m%d_%H%M%S)_$(hostname)}"
OUT=/mnt/cpfs/workspace/memory-openwam/outputs/rmbench_smoke/$RUN_TAG
mkdir -p "$OUT"
exec > >(tee -a "$OUT/pod.log") 2>&1
echo "[job] out=$OUT start=$(date -Is)"

echo "== GPU"; nvidia-smi || true
nvidia-smi --query-gpu=name,compute_cap,driver_version,memory.total --format=csv || true
echo "== host"; head -2 /etc/os-release; nproc; free -g | head -2; ldd --version | head -1
echo "NVIDIA_DRIVER_CAPABILITIES=${NVIDIA_DRIVER_CAPABILITIES:-}"; ls /dev/dri 2>&1 | head -3
ls /usr/share/vulkan/icd.d /etc/vulkan/icd.d 2>&1 | head -10

source "$TOOLS/rmbench_env.sh"
echo "VK_ICD_FILENAMES=${VK_ICD_FILENAMES:-} LD_PRELOAD=${LD_PRELOAD:-} LP_NUM_THREADS=${LP_NUM_THREADS:-}"

if [[ "${BUILD_CUROBO:-0}" == 1 ]]; then
    echo "== building cuRobo in pod"
    bash "$TOOLS/setup_rmbench_sim_env.sh" curobo || echo "[job] cuRobo build FAILED"
fi

rc_sim=0
echo "== RMBench smoke"
# shellcheck disable=SC2086
python "$TOOLS/rmbench_smoke.py" --out "$OUT" ${SMOKE_ARGS:-} || rc_sim=$?
echo "[job] rmbench_smoke rc=$rc_sim"

rc_cli=0
if [[ "${OPENWAM_CLIENT:-1}" == 1 ]]; then
    # OpenWAM's unmodified RoboTwin client -> RMBench, against a fake OpenWAM server that echoes the
    # proprio state as the action (hold pose). Exercises ws protocol, 3-camera PNG payload, 20-D eef
    # proprio -> 16-D ee action conversion, cuRobo ee execution, RMBench success/step-limit loop.
    echo "== OpenWAM client (unmodified) vs fake server, ${CLIENT_TASK:-put_back_block}, ${CLIENT_ACTION_TYPE:-ee}"
    python "$TOOLS/fake_openwam_server.py" --port 18848 --log "$OUT/fake_server.jsonl" > "$OUT/fake_server.log" 2>&1 &
    srv=$!
    cfg="$OUT/policy_config_client.yml"
    if [[ "${CLIENT_ACTION_TYPE:-ee}" == qpos ]]; then
        sed -e 's/^action_type:.*/action_type: qpos/' -e 's/^state_dim:.*/state_dim: 14/' "$TOOLS/policy_config_rmbench.yml" > "$cfg"
    else
        cp "$TOOLS/policy_config_rmbench.yml" "$cfg"
    fi
    t0=$(date +%s)
    RMBENCH_TEST_NUM="${CLIENT_EPISODES:-1}" POLICY_CONFIG="$cfg" \
        bash "$TOOLS/openwam_rmbench_eval.sh" "${CLIENT_TASK:-put_back_block}" 18848 127.0.0.1 smoke_fake_server \
        > "$OUT/openwam_client.log" 2>&1 || rc_cli=$?
    echo "[job] openwam client rc=$rc_cli wall=$(( $(date +%s) - t0 ))s"
    grep -aE "Success rate|Success!|Fail!|OpenWAMClient|eval_policy_wrapper|Error|Traceback" "$OUT/openwam_client.log" | tail -20
    kill $srv 2>/dev/null
fi

rc_ow=0
if [[ "${OPENWAM_CHECK:-1}" == 1 && -x /mnt/cpfs/workspace/env/openwam-cuda/bin/python ]]; then
    echo "== OpenWAM CUDA venv check"
    ( unset LD_PRELOAD VK_ICD_FILENAMES VK_DRIVER_FILES
      PYTHONPATH=/mnt/cpfs/workspace/OpenWAM-rmbench \
      /mnt/cpfs/workspace/env/openwam-cuda/bin/python "$TOOLS/openwam_cuda_check.py" ) || rc_ow=$?
    echo "[job] openwam_cuda_check rc=$rc_ow"
fi

if [[ "${HOLD_SECONDS:-0}" -gt 0 ]]; then echo "[job] holding ${HOLD_SECONDS}s"; sleep "$HOLD_SECONDS"; fi
echo "[job] done $(date -Is) rc_sim=$rc_sim rc_client=$rc_cli rc_ow=$rc_ow"
exit $(( rc_sim != 0 || rc_cli != 0 || rc_ow != 0 ))
