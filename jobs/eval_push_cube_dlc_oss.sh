#!/usr/bin/env bash
# push_cube rollout eval for a ckpt that was moved to OSS: pull it to pod-local disk (internal endpoint), symlink the
# rest of the training dir, then run the usual jobs/eval_push_cube_dlc.sh.
#   EVAL_SRC_DIR=<CPFS training dir: config.yaml, normalization_stats.npy, tokenizer>
#   EVAL_OSS=<oss://.../checkpoint_step_N.safetensors> EVAL_RUN=<unique> [EVAL_EPISODES EVAL_START_SEED EVAL_ENV_NUM SERVER_ARGS]
set -uo pipefail
D=""
for c in /dev/shm /tmp; do
  avail=$(df -BG --output=avail $c 2>/dev/null | tail -1 | tr -dc 0-9)
  if [ "${avail:-0}" -ge 30 ]; then D=$c/eval_ck; break; fi
done
[ -z "$D" ] && { echo "[dlc-eval-oss] no pod-local disk with 30G free"; exit 3; }
mkdir -p $D
for f in config.yaml normalization_stats.npy tokenizer; do ln -sfn $EVAL_SRC_DIR/$f $D/$f; done
CK=$(basename $EVAL_OSS)
/mnt/cpfs/workspace/tools/ossutil -c /mnt/cpfs/workspace/env/ossutil.cfg -e oss-cn-wulanchabu-internal.aliyuncs.com \
  cp -f --parallel=16 "$EVAL_OSS" $D/$CK >/dev/null || { echo "[dlc-eval-oss] download failed"; exit 4; }
echo "[dlc-eval-oss] pulled $EVAL_OSS -> $D ($(du -h $D/$CK | cut -f1))"
EVAL_CKPT_DIR=$D EVAL_CKPT_NAME=$CK exec bash /mnt/cpfs/workspace/memory-openwam/jobs/eval_push_cube_dlc.sh
