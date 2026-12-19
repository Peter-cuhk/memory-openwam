#!/usr/bin/env bash
# Wait for every job of an RMBench eval (evaljobs_rmbench_<tag>.txt) to finish, write a per-task summary,
# then (optional) delete the eval hold dir (hard-linked ckpt copy) per the storage rule.
#   nohup bash collect_rmbench_eval.sh <run_tag> [hold_dir_to_delete] > collect_<tag>.log 2>&1 &
# Summary: /mnt/cpfs/workspace/memory-openwam/outputs/eval_rmbench/<tag>/SUMMARY.md
set -uo pipefail
TAG=${1:?run tag}; HOLD=${2:-}
HERE="$(cd "$(dirname "$0")" && pwd)"
SKILL=/mnt/cpfs/shared/skills/coco-skills/skills/cloud/aliyun/coco-submit-aliyun-dlc-job/scripts/dlc.py
LIST="$HERE/evaljobs_rmbench_${TAG}.txt"
OUT=/mnt/cpfs/workspace/memory-openwam/outputs/eval_rmbench/$TAG
ids=$(awk '{print $4}' "$LIST")
declare -A final
while true; do
  pending=0
  for id in $ids; do
    [ -n "${final[$id]:-}" ] && continue
    st=$(timeout 60 /mnt/cpfs/workspace/tools/uv run "$SKILL" status "$id" --env_path /mnt/cpfs/workspace/env/aliyun.env \
         --region_id cn-wulanchabu 2>/dev/null | grep -m1 '"Status"' | tr -d ' ",' | cut -d: -f2)
    case "$st" in Succeeded|Failed|Stopped) final[$id]=$st ;; *) pending=$((pending+1)) ;; esac
  done
  [ $pending -eq 0 ] && break
  sleep 300
done
{
  echo "# RMBench eval \`$TAG\`"
  echo
  echo "| task | shard | job | status | success |"
  echo "| --- | --- | --- | --- | --- |"
  while read -r ts task shard id; do
    sr=$(cat "$OUT/${task}_${shard}/success_rate.txt" 2>/dev/null | grep -oE '[0-9]+/[0-9]+ => [0-9.]+%' | head -1)
    echo "| $task | $shard | \`$id\` | ${final[$id]} | ${sr:-n/a} |"
  done < "$LIST"
} > "$OUT/SUMMARY.md"
cat "$OUT/SUMMARY.md"
if [ -n "$HOLD" ] && [ -d "$HOLD" ]; then
  rm -rf -- "$HOLD" && echo "deleted eval hold $HOLD"
fi
echo "done $(date -u +%FT%TZ)"
