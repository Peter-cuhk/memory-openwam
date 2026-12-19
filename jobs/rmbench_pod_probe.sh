#!/usr/bin/env bash
# Quick Pro5000 pod probe: GPU model, driver, OS, Vulkan/graphics availability, mounts, network.
OUT=/mnt/cpfs/workspace/memory-openwam/outputs/rmbench_smoke/probe_$(date +%Y%m%d_%H%M%S)
mkdir -p "$OUT"; exec > >(tee -a "$OUT/pod.log") 2>&1
set -x
nvidia-smi; nvidia-smi --query-gpu=name,compute_cap,driver_version,memory.total --format=csv
head -4 /etc/os-release; uname -r; nproc; free -g; ldd --version | head -1; strings /usr/lib/x86_64-linux-gnu/libstdc++.so.6 | grep -c GLIBCXX_3.4.3
env | grep -E "NVIDIA|CUDA|LD_LIBRARY" | sort
ls -la /dev/dri /dev/nvidia* 2>&1 | head
ls /usr/share/vulkan/icd.d /etc/vulkan/icd.d /usr/share/glvnd/egl_vendor.d 2>&1
ls /usr/lib/x86_64-linux-gnu/ | grep -iE "nvidia|vulkan|lvp|GLX|EGL" | head -40
which nvcc; nvcc --version 2>&1 | tail -2; which ffmpeg vulkaninfo
df -h /mnt/cpfs/workspace /mnt/cpfs/shared | cat; ls /mnt/cpfs/workspace | head; ls /mnt/cpfs/shared | head
curl -s -m 10 -o /dev/null -w "aliyun-pypi %{http_code}\n" https://mirrors.aliyun.com/pypi/simple/pip/
curl -s -m 10 -o /dev/null -w "pypi %{http_code}\n" https://pypi.org/simple/pip/
curl -s -m 10 -o /dev/null -w "github %{http_code}\n" https://github.com
echo PROBE_DONE
