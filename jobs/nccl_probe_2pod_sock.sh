#!/usr/bin/env bash
# Inter-node collective probe (2 pods x 1 PPU): IB/RDMA device visibility, NCCL/PCCL env, and an allreduce bandwidth test.
# Variant B (socket thread/socket-count sweep). Written 2026-09-27 (总管 session) after the 32-PPU RMBench job showed "PCCL WARN ncclIbInitDevices res=0x3" and 30 s/step.
set -uo pipefail
set +u; source /usr/local/PPU_SDK/envsetup.sh cuda; set -u
OUT=/mnt/cpfs/workspace/memory-openwam/outputs/scratch/nccl_probe_${PROBE_TAG:-default}; mkdir -p "$OUT"
LOG="$OUT/pod_${RANK:-0}.log"; exec > >(tee -a "$LOG") 2>&1
echo "== $(date -u +%FT%TZ) host=$(hostname) RANK=${RANK:-?} WORLD_SIZE=${WORLD_SIZE:-?} MASTER=${MASTER_ADDR:-?}:${MASTER_PORT:-?}"
echo "== /dev/infiniband:"; ls -la /dev/infiniband 2>&1 | head; echo "== ibv_devinfo:"; (command -v ibv_devinfo && ibv_devinfo 2>&1 | head -30) || echo "no ibv_devinfo"
echo "== ibdev2netdev:"; (command -v ibdev2netdev && ibdev2netdev 2>&1) || echo "no ibdev2netdev"
echo "== ip -br addr:"; ip -br addr 2>&1 | head -12
echo "== env (nccl/pccl/hccl/rdma/ib):"; env | grep -iE "nccl|pccl|hccl|rdma|ib_|gloo" | sort
echo "== PPU SDK envsetup exports (nccl/pccl):"; grep -iE "nccl|pccl|rdma|ib_" /usr/local/PPU_SDK/envsetup.sh 2>/dev/null | head -20
echo "== libnccl/pccl:"; ls /usr/local/PPU_SDK/lib* 2>/dev/null | grep -iE "nccl|pccl" | head; ldconfig -p | grep -iE "nccl|pccl" | head -5
cd /mnt/cpfs/workspace/OpenWAM-rmbench && export TMPDIR=/tmp && source scripts/env.sh >/dev/null 2>&1
for cfg in "${PROBE_ENVS:-default}"; do :; done
run_bench () {  # $1 = label, rest = env assignments
  local label=$1; shift
  echo "== allreduce bench [$label] extra env: $*"
  env "$@" NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET .venv/bin/python -m torch.distributed.run --nnodes "${WORLD_SIZE:-2}" --node_rank "${RANK:-0}" \
    --master_addr "${MASTER_ADDR}" --master_port "$((${MASTER_PORT:-29500} + ${BENCH_PORT_OFFSET:-0}))" --nproc_per_node 1 - <<'PY' 2>&1 | grep -aE "NET/|NCCL INFO (Using|Connected|Channel 00|NET)|Setting|allreduce|bench|Error|error" | head -40
import os, time, torch, torch.distributed as dist
dist.init_process_group("nccl")
r = dist.get_rank(); torch.cuda.set_device(0)
for mb in (64, 512, 2048):
    x = torch.ones(mb * 1024 * 1024 // 2, dtype=torch.bfloat16, device="cuda")
    for _ in range(2): dist.all_reduce(x)
    torch.cuda.synchronize(); t0 = time.time(); n = 5
    for _ in range(n): dist.all_reduce(x)
    torch.cuda.synchronize(); dt = (time.time() - t0) / n
    if r == 0: print(f"bench allreduce {mb} MB bf16: {dt*1000:.0f} ms/iter -> algbw {mb/1024/dt:.2f} GB/s", flush=True)
dist.barrier(); dist.destroy_process_group()
PY
}
run_bench default
BENCH_PORT_OFFSET=1 run_bench "sock-4x4" NCCL_SOCKET_NTHREADS=4 NCCL_NSOCKS_PERTHREAD=4
BENCH_PORT_OFFSET=2 run_bench "sock-8x2" NCCL_SOCKET_NTHREADS=8 NCCL_NSOCKS_PERTHREAD=2
BENCH_PORT_OFFSET=3 run_bench "sock-8x4-eth0" NCCL_SOCKET_NTHREADS=8 NCCL_NSOCKS_PERTHREAD=4 NCCL_SOCKET_IFNAME=eth0
echo "== done $(date -u +%FT%TZ)"
