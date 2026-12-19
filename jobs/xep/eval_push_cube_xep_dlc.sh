#!/usr/bin/env bash
# DLC 1-PPU pod wrapper for eval_push_cube_xep.sh (OSMesa libs are not in the training image).
#   CKPT_DIR=... CKPT_NAME=... RUN=... COND=... [ENV_NUM=6] bash eval_push_cube_xep_dlc.sh
set -uo pipefail
export LD_LIBRARY_PATH=/mnt/cpfs/workspace/tools/osmesa-libs:${LD_LIBRARY_PATH:-}
export ENV_NUM=${ENV_NUM:-6}
echo "[xep-eval-dlc] start $(date -u +%FT%TZ) host=$(hostname) $RUN/$COND"
bash /mnt/cpfs/workspace/memory-openwam/jobs/xep/eval_push_cube_xep.sh
rc=$?
echo "[xep-eval-dlc] rc=$rc $(date -u +%FT%TZ)"
exit $rc
