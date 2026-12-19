#!/usr/bin/env bash
# DRAFT: evaluate an OpenWAM policy server on one RMBench task with OpenWAM's *unmodified* RoboTwin
# client (benchmarks/robotwin/eval_policy_wrapper.py + openwam2robotwin_interface.py).
# RMBench@87e0498's script/eval_policy.py has the same layout/API as RoboTwin 2.0's, so the wrapper
# loads it via ROBOTWIN_PATH=<RMBench>; only the environment (lavapipe, LD paths) and a policy
# config (action_type/state_dim) differ. Nothing in OpenWAM is modified.
#
# Usage: bash openwam_rmbench_eval.sh <task> [port] [host] [ckpt_setting]
#   env: RMBENCH_TEST_NUM (default 100 = official), OPENWAM_REPO (default OpenWAM-rmbench),
#        POLICY_CONFIG (default: policy_config_rmbench.yml next to this script), SEED (default 0)
#        POLICY_NAME (default openwam2robotwin_interface = one render per action; openwam2rmbench_interface =
#        Memory-OpenWAM adapter that renders every RMBENCH_RENDER_EVERY=4 actions, see that module)
# Results: <RMBench>/eval_result/<task>/openwam2robotwin_interface/demo_clean/<ckpt_setting>/<time>/
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=/dev/null
source "$HERE/rmbench_env.sh"
task="${1:?task}"; port="${2:-8848}"; host="${3:-127.0.0.1}"; ckpt_setting="${4:-openwam}"
OPENWAM_REPO="${OPENWAM_REPO:-/mnt/cpfs/workspace/OpenWAM-rmbench}"
POLICY_CONFIG="${POLICY_CONFIG:-$HERE/policy_config_rmbench.yml}"
WRAPPER="$OPENWAM_REPO/benchmarks/robotwin/eval_policy_wrapper.py"
[[ -f "$WRAPPER" ]] || { echo "missing $WRAPPER" >&2; exit 1; }

runtime_config="$(mktemp "${TMPDIR:-/tmp}/openwam_rmbench_cfg.XXXXXX.yml")"
trap 'rm -f "$runtime_config"' EXIT
sed -e "s/^host:.*/host: \"${host}\"/" -e "s/^port:.*/port: ${port}/" "$POLICY_CONFIG" > "$runtime_config"

export ROBOTWIN_PATH="$RMBENCH_ROOT"
export ROBOTWIN_SKIP_VERSION_CHECK=1           # RMBench is not the RoboTwin commit the wrapper pins
[[ -n "${RMBENCH_TEST_NUM:-}" ]] && export ROBOTWIN_TEST_NUM="$RMBENCH_TEST_NUM"
export PYTHONPATH="$RMBENCH_ROOT:$OPENWAM_REPO/benchmarks/robotwin:${PYTHONPATH:-}"
cd "$RMBENCH_ROOT"
# RMBENCH_PY_PREFIX: optional command prefix for debugging, e.g. "gdb -q -batch -ex run -ex bt --args"
# shellcheck disable=SC2086
PYTHONWARNINGS=ignore::UserWarning ${RMBENCH_PY_PREFIX:-} python "$WRAPPER" \
    --config "$runtime_config" \
    --overrides \
    --task_name "$task" \
    --task_config demo_clean \
    --ckpt_setting "$ckpt_setting" \
    --seed "${SEED:-0}" \
    --policy_name "${POLICY_NAME:-openwam2robotwin_interface}"
