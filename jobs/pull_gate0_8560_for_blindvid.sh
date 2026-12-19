#!/usr/bin/env bash
# Experiment B (blind video, 2026-09-27): pull gate0 step 8560 back from OSS to its original CPFS path
# (finetune_ckpt_path of push_cube_gate0_delta_acthist_hnoise_blindvid_fp32_ft8ep). Copy to .part, verify size + safetensors header, then rename.
set -uo pipefail
SRC=oss://ali-pai-oss-ppu/PeterX/memory-openwam/outputs/push_cube/push_cube_gate0_8ep/2026-09-24_05-59-43/training/checkpoint_step_8560.safetensors
DST=/mnt/cpfs/workspace/memory-openwam/outputs/push_cube/push_cube_gate0_8ep/2026-09-24_05-59-43/training/checkpoint_step_8560.safetensors
SIZE=24813816860
echo "[pull] start $(date -u +%FT%TZ)"
if [ -f "$DST" ] && [ "$(stat -c %s "$DST")" = "$SIZE" ]; then echo "[pull] already there"; exit 0; fi
/mnt/cpfs/workspace/tools/ossutil -c /mnt/cpfs/workspace/env/ossutil.cfg -e oss-cn-wulanchabu-internal.aliyuncs.com \
  cp -f --parallel=16 "$SRC" "$DST.part" || { echo "[pull] ossutil failed"; rm -f "$DST.part"; exit 4; }
s=$(stat -c %s "$DST.part")
python3 -c "import sys,struct,json; h=open(sys.argv[1],'rb'); n=struct.unpack('<Q',h.read(8))[0]; json.loads(h.read(n))" "$DST.part" || { echo "[pull] header check failed"; exit 5; }
[ "$s" = "$SIZE" ] || { echo "[pull] size mismatch $s != $SIZE"; exit 6; }
mv "$DST.part" "$DST" && echo "[pull] ok $DST ($s bytes) $(date -u +%FT%TZ)"
