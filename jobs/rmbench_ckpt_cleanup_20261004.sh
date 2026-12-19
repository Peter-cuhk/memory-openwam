#!/usr/bin/env bash
# RMBench storage cleanup (user 2026-10-04: "最终权重移到 OSS，中间的删掉").
# 1) delete intermediate checkpoints (incl. eval_hold hard-link dirs of intermediate steps);
# 2) upload each final run dir to OSS with ossutil (/mnt/oss ossfs mount is down), check the final ckpt's size on OSS,
#    then delete the CPFS ckpt and its eval_hold hard link. Small files (config, logs, tokenizer) stay on CPFS too.
set -uo pipefail
OSSU=(/home/pai/bin/ossutil -c /mnt/cpfs/workspace/env/ossutil.cfg)
R=/mnt/cpfs/workspace/memory-openwam/outputs/rmbench
DST=oss://ali-pai-oss-ppu/PeterX/memory-openwam/outputs/rmbench
log() { echo "[cleanup] $(date -u +%FT%TZ) $*"; }
for f in \
  rmbench8_gist8_20ep/2026-09-27_04-05-55/training/checkpoint_step_2000.safetensors \
  rmbench8_gist8_20ep_r32b/2026-09-27_15-23-45/training/checkpoint_step_4000.safetensors \
  rmbench8_joint_ws4320_p16/2026-09-29_13-51-33/training/checkpoint_step_5000.safetensors \
  rmbench8_joint_ws4320_p16/2026-09-29_13-51-33/training/checkpoint_step_5250.safetensors \
  rmbench8_joint_rkv_ws4320_p16/2026-09-29_13-51-31/training/checkpoint_step_5000.safetensors \
  rmbench8_joint_rkv_ws4320_p16/2026-09-29_13-51-31/training/checkpoint_step_5250.safetensors \
  rmbench8_joint_rkv_g16_ws4320_p16/2026-10-02_11-41-20/training/checkpoint_step_5000.safetensors \
  rmbench8_joint_rkv_g16_ws4320_p16/2026-10-02_11-41-20/training/checkpoint_step_5250.safetensors; do
  [ -f "$R/$f" ] && rm -f "$R/$f" && log "deleted intermediate $f"
done
for d in jointA_s1000 jointA_s3750 jointA_s4750 jointA_s500_local jointA_step250 jointB_s1000 jointB_s3750 jointB_s4750; do
  [ -d "$R/eval_hold/$d" ] && rm -rf "$R/eval_hold/$d" && log "deleted eval_hold/$d"
done
for spec in "rmbench8_gist8_20ep_r32b 2026-09-27_15-23-45 4320 -" \
            "rmbench8_joint_ws4320_p16 2026-09-29_13-51-33 5320 jointA_final" \
            "rmbench8_joint_rkv_ws4320_p16 2026-09-29_13-51-31 5320 jointB_final" \
            "rmbench8_joint_rkv_g16_ws4320_p16 2026-10-02_11-41-20 5320 jointC_g16_final"; do
  read -r run ts step hold <<< "$spec"
  ck="$ts/training/checkpoint_step_$step.safetensors"
  [ -f "$R/$run/$ck" ] || { log "SKIP $run: $ck missing"; continue; }
  size=$(stat -c %s "$R/$run/$ck")
  log "upload $run ($((size/1000000000)) GB ckpt)"
  "${OSSU[@]}" cp -r -f "$R/$run/" "$DST/$run/" --jobs 4 --parallel 8 > "/tmp/claude-0/ossup_$run.log" 2>&1 || { log "FAIL upload $run (see /tmp/claude-0/ossup_$run.log)"; continue; }
  osize=$("${OSSU[@]}" stat "$DST/$run/$ck" 2>/dev/null | awk -F': ' '/^Content-Length/{print $2}' | tr -d ' \r')
  if [ "$osize" = "$size" ]; then
    rm -f "$R/$run/$ck"; [ "$hold" != "-" ] && rm -rf "$R/eval_hold/$hold"
    log "moved $run/$ck -> $DST/$run/$ck (size ok $size); eval_hold/$hold removed"
  else
    log "FAIL verify $run: local $size, oss '$osize' -- CPFS copy kept"
  fi
done
log "done; outputs/rmbench now $(du -sh "$R" | cut -f1)"
