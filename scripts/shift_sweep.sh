#!/usr/bin/env bash
# In-distribution push-speed precision of a ckpt vs the inference action shift / denoise steps.
cd /mnt/cpfs/workspace/OpenWAM; source scripts/env.sh >/dev/null 2>&1; export TMPDIR=/tmp
D=$1; C=$2; TAG=$3; P=/mnt/cpfs/workspace/memory-openwam/outputs/probe
for cfg in "5 10" "2 10" "1 10" "1 20" "1 40"; do set -- $cfg
  .venv/bin/python benchmarks/memmimic/memory_swap_probe.py --ckpt-dir $D --ckpt-name $C --n-pairs 5 --pushes 2 4 5 6 --n-seeds 2 --shift $1 --denoise-steps $2 2>&1 | grep -E "^A=|probes" > $P/${TAG}_shift$1_steps$2.txt
  echo "shift $1 steps $2: $(tail -1 $P/${TAG}_shift$1_steps$2.txt | grep -oE 'MAE own-vs-gtA [0-9.]+|seed std [0-9.]+|bias own-gtA [-+0-9.]+' | tr '\n' ' ')"
done
