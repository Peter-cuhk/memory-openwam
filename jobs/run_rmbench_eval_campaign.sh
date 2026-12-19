#!/usr/bin/env bash
# Full RMBench eval of one checkpoint on Pro5000, throttled: keep at most MAX_ACTIVE of our eval jobs
# queued/running, and at most POOL_CAP GPUs of *all* our DLC jobs (Zeva etc. included) in POOL_QUOTA;
# submit the next shard when there is room, then aggregate.
#   CKPT_DIR=... CKPT_NAME=checkpoint_step_N.safetensors RUN_TAG=<tag> [MAX_ACTIVE=16] [PLAN="task:shards:eps ..."] \
#   [CLEANUP_LIST=<file>] [RESUME=1] [INTERLEAVE=1] nohup bash run_rmbench_eval_campaign.sh >> campaign_<tag>.log 2>&1 &
# Shard k of a task starts at seed 100000*(k+1) (shard 0 = the official first seeds); shards x eps episodes per task.
# Since 2026-09-28 jobs go to the main_5kpro child quota (CONFIG=eval-rmbench-5kpro-main.yaml, workspace 302297):
# while anything is queued in the parent quota the child quota admits nothing, and the user capped our share at 6.
# RESUME=1 continues an existing ledger: shards whose latest job Succeeded are skipped, Running/Queuing ones are
# tracked, Failed/Stopped ones are submitted again.
# Ledger: evaljobs_rmbench_<tag>.txt (same format as submit_rmbench_eval.sh; the last line of a shard wins); summary:
# outputs/eval_rmbench/<tag>/SUMMARY.md. If every shard's latest job Succeeded and CLEANUP_LIST is set, runs
# move_ckpts_to_oss.sh on the MOVE lines and deletes the DELETE lines of that file (storage rule 2026-09-27).
set -uo pipefail
: "${CKPT_DIR:?}" "${CKPT_NAME:?}" "${RUN_TAG:?}"
HERE="$(cd "$(dirname "$0")" && pwd)"
SKILL=/mnt/cpfs/shared/skills/coco-skills/skills/cloud/aliyun/coco-submit-aliyun-dlc-job/scripts/dlc.py
UV=/mnt/cpfs/workspace/tools/uv
DLC_ENV=(--env_path /mnt/cpfs/workspace/env/aliyun.env --region_id cn-wulanchabu)
MAX_ACTIVE=${MAX_ACTIVE:-16}
CONFIG=${CONFIG:-eval-rmbench-5kpro-main.yaml}
POOL_QUOTA=${POOL_QUOTA:-quotau0c7pmspzrt}
POOL_CAP=${POOL_CAP:-6}
# Long tasks first and in smaller shards (failed episodes run to step_lim at ~0.9 s/step).
PLAN=${PLAN:-"blocks_ranking_try:20:5 cover_blocks:10:10 press_button:10:10 battery_try:10:10 swap_blocks:10:10 rearrange_blocks:10:10 swap_T:10:10 put_back_block:10:10"}
LIST="$HERE/evaljobs_rmbench_${RUN_TAG}.txt"
OUT=/mnt/cpfs/workspace/memory-openwam/outputs/eval_rmbench/$RUN_TAG
mkdir -p "$OUT"
if [ -e "$LIST" ] && [ "${RESUME:-0}" != 1 ]; then echo "ledger $LIST exists: RUN_TAG already used (RESUME=1 to continue)" >&2; exit 4; fi

declare -A final latest
ids=()
status_of() { timeout 60 "$UV" run "$SKILL" status "$1" "${DLC_ENV[@]}" 2>/dev/null | grep -m1 '"Status"' | tr -d ' ",' | cut -d: -f2; }
pool_used() { timeout 120 "$UV" run -q "$HERE/pool_active.py" --quota_id "$POOL_QUOTA" 2>/dev/null | tail -1; }

# Latest job per shard from an existing ledger.
if [ -e "$LIST" ]; then
  while read -r _ task shard jid; do latest["$task $shard"]=$jid; done < "$LIST"
fi
# INTERLEAVE=1: round-robin over tasks by shard index (shard 0 of every task first), so every task gets a first
# number early; default is task-major (all shards of the first task, then the next task).
items=()
if [ "${INTERLEAVE:-0}" = 1 ]; then
  maxs=0; for item in $PLAN; do IFS=: read -r _ shards _ <<< "$item"; [ "$shards" -gt "$maxs" ] && maxs=$shards; done
  for k in $(seq 0 $((maxs - 1))); do
    for item in $PLAN; do IFS=: read -r task shards eps <<< "$item"; [ "$k" -lt "$shards" ] && items+=("$task $k $eps"); done
  done
else
  for item in $PLAN; do
    IFS=: read -r task shards eps <<< "$item"
    for k in $(seq 0 $((shards - 1))); do items+=("$task $k $eps"); done
  done
fi
queue=()
for it in "${items[@]}"; do
  read -r task k eps <<< "$it"
  {
    jid=${latest["$task s$k"]:-}
    if [ -n "$jid" ]; then
      st=$(status_of "$jid")
      case "$st" in
        Succeeded) final[$jid]=Succeeded; continue ;;
        Failed|Stopped) ;;                              # submit again
        *) ids+=("$jid"); continue ;;                   # still queued / running: track it
      esac
    fi
    queue+=("$task $k $eps")
  }
done
echo "[campaign] $(date -u +%FT%TZ) $RUN_TAG: ${#queue[@]} to submit, ${#ids[@]} in flight, max active $MAX_ACTIVE," \
     "pool $POOL_QUOTA cap $POOL_CAP, config $CONFIG, ckpt $CKPT_DIR/$CKPT_NAME"

count_active() {
  local n=0 id st
  for id in "${ids[@]}"; do
    [ -n "${final[$id]:-}" ] && continue
    st=$(status_of "$id")
    case "$st" in Succeeded|Failed|Stopped) final[$id]=$st; echo "[campaign] $(date -u +%T) $id $st" ;; *) n=$((n + 1)) ;; esac
  done
  echo "$n" > "$OUT/.active"
}

i=0
while [ $i -lt ${#queue[@]} ]; do
  count_active
  active=$(cat "$OUT/.active")
  pool=$(pool_used)
  [[ $pool =~ ^[0-9]+$ ]] || { echo "[campaign] $(date -u +%T) pool query failed, retry later"; pool=$POOL_CAP; }
  while [ "$active" -lt "$MAX_ACTIVE" ] && [ "$pool" -lt "$POOL_CAP" ] && [ $i -lt ${#queue[@]} ]; do
    read -r task k eps <<< "${queue[$i]}"
    cmd="CKPT_DIR=$CKPT_DIR CKPT_NAME=$CKPT_NAME TASK=$task TEST_NUM=$eps SEED=$k RUN_TAG=$RUN_TAG bash $HERE/eval_rmbench_5kpro.sh"
    name="mo-rmb-$(echo "$RUN_TAG" | tr '_' '-' | cut -c1-24)-$(echo "$task" | tr '_' '-')-s$k"
    id=$(cd "$HERE" && "$UV" run "$SKILL" submit --config_path "$CONFIG" --display_name "$name" \
          --user_command "$cmd" "${DLC_ENV[@]}" --dry_run false 2>&1 | grep -o '"JobId": "[^"]*"' | cut -d'"' -f4)
    if [ -z "$id" ]; then echo "[campaign] submit failed for $task s$k, retry later"; break; fi
    echo "$(date -u +%FT%TZ) $task s$k $id" | tee -a "$LIST"
    ids+=("$id"); latest["$task s$k"]=$id; i=$((i + 1)); active=$((active + 1)); pool=$((pool + 1))
  done
  [ $i -lt ${#queue[@]} ] && sleep 180
done
echo "[campaign] all submitted $(date -u +%FT%TZ)"
while true; do count_active; [ "$(cat "$OUT/.active")" -eq 0 ] && break; sleep 300; done

# Aggregate per task (sum over shards) from each shard's success_rate.txt; the last ledger line of a shard wins.
python3 - "$LIST" "$OUT" <<'EOF'
import re, sys, collections
ledger, out = sys.argv[1], sys.argv[2]
last = collections.OrderedDict()
for line in open(ledger):
    ts, task, shard, jid = line.split()
    last[(task, shard)] = jid
tot = collections.OrderedDict(); missing = []
for (task, shard), jid in last.items():
    try:
        m = re.search(r"(\d+)/(\d+)", open(f"{out}/{task}_{shard}/success_rate.txt").read())
    except OSError:
        m = None
    s, n = tot.setdefault(task, [0, 0])
    if m:
        tot[task] = [s + int(m.group(1)), n + int(m.group(2))]
    else:
        missing.append(f"{task} {shard} {jid}")
rows = ["| task | success | episodes | rate |", "| --- | ---: | ---: | ---: |"]
S = N = 0
for t, (s, n) in tot.items():
    S += s; N += n
    rows.append(f"| {t} | {s} | {n} | {100 * s / n:.1f}% |" if n else f"| {t} | {s} | 0 | n/a |")
rows.append(f"| **mean over tasks** | | {N} | **{sum(100 * s / n for s, n in tot.values() if n) / max(1, sum(1 for s, n in tot.values() if n)):.1f}%** |")
txt = "\n".join(rows) + ("\n\nshards without a result: " + "; ".join(missing) if missing else "") + "\n"
open(f"{out}/SUMMARY.md", "w").write(f"# RMBench eval `{out.rsplit('/', 1)[-1]}`\n\n" + txt)
print(txt)
EOF

bad=0
for key in "${!latest[@]}"; do [ "${final[${latest[$key]}]:-}" = Succeeded ] || bad=$((bad + 1)); done
echo "[campaign] finished $(date -u +%FT%TZ); shards whose latest job did not succeed: $bad"
if [ -n "${CLEANUP_LIST:-}" ] && [ $bad -eq 0 ]; then
  grep '^DELETE ' "$CLEANUP_LIST" | cut -d' ' -f2- | while read -r f; do rm -f -- "$f" && echo "[cleanup] deleted $f"; done
  grep '^MOVE ' "$CLEANUP_LIST" | cut -d' ' -f2- > "$OUT/.move_list"
  [ -s "$OUT/.move_list" ] && bash "$HERE/move_ckpts_to_oss.sh" "$OUT/.move_list"
elif [ -n "${CLEANUP_LIST:-}" ]; then
  echo "[campaign] skipped cleanup: $bad shard(s) not Succeeded (re-run them first)"
fi
