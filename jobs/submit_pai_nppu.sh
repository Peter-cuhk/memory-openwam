#!/usr/bin/env bash
# Submit a single-node N-PPU (NPPU env, default 8; CPU 10 and memory 93Gi per PPU) Memory-OpenWAM job through the team tool pai.py, PINNED to a node (user rule 2026-09-26:
# fill partially used nodes first; do not split an idle 16-PPU node unless two 8-PPU jobs pair up on it).
# Node = best fit from `list_quota_nodes.py --pick ${NPPU:-8}`. Usage: submit_pai_8ppu.sh <job_name> '<shell command>' [--dry|--node <name>]
set -uo pipefail
NAME=$1; CMD=$2; shift 2
MODE=create; NODE=""
while [ $# -gt 0 ]; do case "$1" in --dry) MODE=dry;; --node) NODE=$2; shift;; esac; shift; done
J=/mnt/cpfs/workspace/memory-openwam/jobs; cd $J
case "$CMD" in *"'"*) echo "command must not contain single quotes" >&2; exit 2;; esac
if [ -z "$NODE" ]; then
  touch $J/pai_yaml/pinned_nodes.txt
  read -r NODE KIND FREE < <(/mnt/workspace/tools/uv run list_quota_nodes.py --pick ${NPPU:-8} 2>/dev/null | tail -1)
  [ -n "${NODE:-}" ] || { echo "no node with >= ${NPPU:-8} free PPU" >&2; exit 3; }
  echo "[pai-8ppu] node $NODE ($KIND, $FREE)"; FREE_N=${FREE#free=}
fi
mkdir -p $J/pai_yaml; Y=$J/pai_yaml/$NAME.yaml
cat > $Y <<EOT
kind: DLC
cluster: ppu
name: $NAME
command: |
  bash -lc '$CMD'
image: ai-acr-ppu-registry-vpc.cn-wulanchabu.cr.aliyuncs.com/ai-repo/mmld:ppu15-sdk22-0922-wam-keke-v1
resources:
  gpu: ${NPPU:-8}
  cpu: $(( ${NPPU:-8} * 10 ))
  memory: $(( ${NPPU:-8} * 93 ))Gi
  shared_memory: 128Gi
  pods: 1
priority: 3
max_running_minutes: 2880
data_sources:
  - {id: d-rcbq9hd85aldg0fliz, mount_path: /mnt/cpfs/workspace}
  - {id: "@shared", mount_path: /mnt/cpfs/shared}
environment:
  EXPERIMENT_NAME: memory-openwam-rmbench
scheduling:
  node_names: $NODE
EOT
set -a; source /mnt/cpfs/workspace/env/aliyun.env; set +a
cd /mnt/cpfs/pai-self-service
/mnt/workspace/tools/uv run pai.py check $Y || { echo "pai.py check failed" >&2; exit 4; }
[ "$MODE" = dry ] && { echo "[pai-8ppu] dry run only: $Y"; exit 0; }
# pin log: node epoch name free_before (free_before = free PPUs on the node when picked; "NA" with --node)
/mnt/workspace/tools/uv run pai.py create $Y --yes && echo "$NODE $(date +%s) $NAME ${FREE_N:-NA}" >> $J/pai_yaml/pinned_nodes.txt
