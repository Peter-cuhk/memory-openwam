#!/usr/bin/env bash
# Move checkpoints from CPFS to OSS (user rule 2026-09-26: evaluated + not needed now -> /mnt/oss/PeterX/<same relative path>).
# Copy, verify size, then delete the CPFS source. Usage: move_ckpts_to_oss.sh <list_file with absolute CPFS paths>
set -uo pipefail
SRC_ROOT=/mnt/cpfs/workspace; DST_ROOT=/mnt/oss/PeterX
while read -r f; do
  [ -z "$f" ] && continue
  [ -f "$f" ] || { echo "[skip] missing $f"; continue; }
  case "$f" in $SRC_ROOT/*) ;; *) echo "[skip] not under $SRC_ROOT: $f"; continue;; esac
  d=$DST_ROOT/${f#$SRC_ROOT/}; mkdir -p "$(dirname "$d")"
  s=$(stat -c %s "$f")
  if [ -f "$d" ] && [ "$(stat -c %s "$d")" = "$s" ]; then echo "[exists] $d"; else
    cp "$f" "$d.part$$" && mv "$d.part$$" "$d" || { echo "[FAIL copy] $f"; rm -f "$d.part$$"; continue; }
  fi
  # Size alone is not enough (ENOSPC leaves full-size sparse files): also parse the safetensors header of the copy.
  hdr_ok=1
  case "$d" in *.safetensors) python3 -c "import sys,struct,json; h=open(sys.argv[1],'rb'); n=struct.unpack('<Q',h.read(8))[0]; json.loads(h.read(n))" "$d" 2>/dev/null || hdr_ok=0;; esac
  if [ "$(stat -c %s "$d")" = "$s" ] && [ $hdr_ok = 1 ]; then rm -f "$f" && echo "[moved] $f -> $d ($((s/1000000000)) GB)"; else echo "[FAIL verify] $f (size or header)"; fi
done < "$1"
echo "[done] $(date -u +%FT%TZ)"
