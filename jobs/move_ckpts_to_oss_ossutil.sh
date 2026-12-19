#!/usr/bin/env bash
# ossutil variant of move_ckpts_to_oss.sh (use when the /mnt/oss ossfs mount is down).
# Per file: parse the LOCAL safetensors header (catches ENOSPC sparse files), upload (ossutil checks CRC64),
# compare remote size, then delete the CPFS source. Dest: oss://ali-pai-oss-ppu/PeterX/<path relative to /mnt/cpfs/workspace>.
# Usage: move_ckpts_to_oss_ossutil.sh <list_file with absolute CPFS paths>
set -uo pipefail
OSSU="/home/pai/bin/ossutil -c /mnt/cpfs/workspace/env/ossutil.cfg"
SRC_ROOT=/mnt/cpfs/workspace; DST=oss://ali-pai-oss-ppu/PeterX
while read -r f; do
  [ -z "$f" ] && continue
  [ -f "$f" ] || { echo "[skip] missing $f"; continue; }
  case "$f" in $SRC_ROOT/*) ;; *) echo "[skip] not under $SRC_ROOT: $f"; continue;; esac
  case "$f" in *.safetensors) python3 -c "import sys,struct,json; h=open(sys.argv[1],'rb'); n=struct.unpack('<Q',h.read(8))[0]; json.loads(h.read(n))" "$f" 2>/dev/null \
      || { echo "[FAIL header] local $f"; continue; };; esac
  d=$DST/${f#$SRC_ROOT/}; s=$(stat -c %s "$f")
  $OSSU cp "$f" "$d" -f --parallel 16 > /dev/null 2>&1 || { echo "[FAIL upload] $f"; continue; }
  rs=$($OSSU stat "$d" 2>/dev/null | awk -F': *' '/^Content-Length/{print $2}' | tr -d ' \r')
  if [ "$rs" = "$s" ]; then rm -f "$f" && echo "[moved] $f -> $d ($((s/1000000000)) GB)"; else echo "[FAIL verify] $f local=$s remote=$rs"; fi
done < "$1"
echo "[done] $(date -u +%FT%TZ)"
