#!/usr/bin/env bash
# Action-history sensitivity probe (scripts/acthist_offset_probe.py) on a 1-PPU DLC pod.
# The ckpt lives on OSS (moved off CPFS): pull it to pod-local disk over the internal endpoint, symlink the rest.
#   PROBE_SRC_DIR=<CPFS training dir: config.yaml, normalization_stats.npy, tokenizer>
#   PROBE_OSS=<oss://.../checkpoint_step_N.safetensors> PROBE_OUT=<out.jsonl> [PROBE_N=40]
#   [PROBE_SCRIPT=<other probe .py> PROBE_ARGS='...']  (e.g. scripts/acthist_gripfix_replay.py)
#   [PROBE_CK=checkpoint_step_N.safetensors]  ckpt still in PROBE_SRC_DIR on CPFS -> skip the OSS pull
set -uo pipefail
set +u; source /usr/local/PPU_SDK/envsetup.sh cuda; set -u
echo "[probe] start $(date -u +%FT%TZ) host=$(hostname) src=$PROBE_SRC_DIR oss=${PROBE_OSS:-} ck=${PROBE_CK:-}"
if [ -n "${PROBE_CK:-}" ]; then   # ckpt still on CPFS: use the training dir as is, no OSS pull
  D=$PROBE_SRC_DIR; CK=$PROBE_CK
else
df -h /dev/shm /tmp 2>&1
D=""
for c in /dev/shm /tmp; do
  avail=$(df -BG --output=avail $c 2>/dev/null | tail -1 | tr -dc 0-9)
  if [ "${avail:-0}" -ge 30 ]; then D=$c/probe_ck; break; fi
done
[ -z "$D" ] && { echo "[probe] no pod-local disk with 30G free"; exit 3; }
mkdir -p $D
for f in config.yaml normalization_stats.npy tokenizer; do ln -sfn $PROBE_SRC_DIR/$f $D/$f; done
CK=$(basename $PROBE_OSS)
/mnt/cpfs/workspace/tools/ossutil -c /mnt/cpfs/workspace/env/ossutil.cfg -e oss-cn-wulanchabu-internal.aliyuncs.com \
  cp -f --parallel=16 "$PROBE_OSS" $D/$CK || { echo "[probe] download failed"; exit 4; }
ls -la $D
fi
cd /mnt/cpfs/workspace/OpenWAM
source scripts/env.sh >/dev/null 2>&1
export TMPDIR=/tmp PYTHONUNBUFFERED=1
if [ -n "${PROBE_SCRIPT:-}" ]; then   # other probes with the same <ckpt_dir> <ckpt_name> <out> [args...] signature
  .venv/bin/python "$PROBE_SCRIPT" $D $CK "$PROBE_OUT" ${PROBE_ARGS:-}
else
  .venv/bin/python /mnt/cpfs/workspace/memory-openwam/scripts/acthist_offset_probe.py $D $CK "$PROBE_OUT" ${PROBE_N:-40}
fi
rc=$?
echo "[probe] rc=$rc $(date -u +%FT%TZ)"
exit $rc
