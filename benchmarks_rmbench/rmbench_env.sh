# Source me (bash) before running anything RMBench-side, locally or in a Pro5000 DLC pod.
#   source /mnt/cpfs/workspace/memory-openwam/benchmarks_rmbench/rmbench_env.sh
# Sets: python env, CPU-Vulkan (lavapipe) for SAPIEN, PYTHONPATH for RMBench, writable caches.
# Why lavapipe: DLC starts containers as compute jobs (no /dev/dri, no nvidia-drm), so the NVIDIA
# Vulkan ICD is injected but vkCreateInstance finds no driver. SAPIEN (svulkan2) is Vulkan-only, so
# it renders on the CPU through Mesa lavapipe while CUDA (cuRobo / torch) still uses the GPU.
export RMBENCH_ENV="${RMBENCH_ENV:-/mnt/cpfs/workspace/tools/miniforge3/envs/rmbench}"
export RMBENCH_ROOT="${RMBENCH_ROOT:-/mnt/cpfs/workspace/RMBench}"
export RMBENCH_TOOLS="${RMBENCH_TOOLS:-/mnt/cpfs/workspace/memory-openwam/benchmarks_rmbench}"
export PATH="$RMBENCH_ENV/bin:$PATH"

# The PAI NGC pytorch image (24.06, CUDA 12.5) puts its own torch/lib and the CUDA-12.5 *compat*
# libcuda (driver 555) on LD_LIBRARY_PATH. On the Pro5000 driver (580) that compat libcuda gives
# CUDA_ERROR_SYSTEM_DRIVER_MISMATCH and the image torch libs could shadow ours -> drop those entries.
# The PPU training image puts the PPU SDK (its libcuda) and its python3.12 torch/lib there too; the sim client never uses
# the PPU, and SAPIEN / open3d probing that libcuda segfault (rc=139, 2026-10-02 probe) -> drop those as well.
if [[ -n "${LD_LIBRARY_PATH:-}" ]]; then
    LD_LIBRARY_PATH="$(tr ':' '\n' <<<"$LD_LIBRARY_PATH" | { grep -vE 'dist-packages/torch|site-packages/torch/lib|torch_tensorrt|cuda/compat|PPU_SDK' || true; } | paste -sd: -)"
    export LD_LIBRARY_PATH
fi

# No-CUDA hosts (RMBENCH_NO_CUDA=1, qpos eval on PPU): the PPU training image has the PPU SDK libcuda.so.1 in its ld.so
# cache and SAPIEN's CUDA runtime segfaults in it while creating the RenderSystem (2026-10-02 probes). Put an empty
# libcuda.so.1 first (tools/rmbench_nocuda_lib/libcuda_stub.c): no CUDA entry points -> "no driver", as on the DSW.
if [[ "${RMBENCH_NO_CUDA:-0}" == "1" ]]; then
    export LD_LIBRARY_PATH="/mnt/cpfs/workspace/tools/rmbench_nocuda_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

# --- Vulkan: force Mesa lavapipe from the conda env, ignore any injected NVIDIA ICD ---
_lvp_json="$(ls "$RMBENCH_ENV"/share/vulkan/icd.d/lvp_icd*.json 2>/dev/null | head -1)"
if [[ -n "$_lvp_json" ]]; then
    export VK_ICD_FILENAMES="$_lvp_json"          # loader < 1.3.234
    export VK_DRIVER_FILES="$_lvp_json"           # loader >= 1.3.234
fi
unset _lvp_json
# lavapipe (LLVM 23 from conda-forge) needs a newer libstdc++ than Ubuntu 22.04's; make sure the
# env's copy wins even if torch/sapien pulled in the system one first.
if [[ -f "$RMBENCH_ENV/lib/libstdc++.so.6" ]]; then
    export LD_PRELOAD="$RMBENCH_ENV/lib/libstdc++.so.6${LD_PRELOAD:+:$LD_PRELOAD}"
fi
# lavapipe worker threads: = CPUs visible to this process (the pod has 16 vCPU; don't let llvmpipe
# size itself from the host's core count)
export LP_NUM_THREADS="${LP_NUM_THREADS:-$(nproc)}"
# SAPIEN's import-time EGL probe can crash when /usr/share/glvnd/egl_vendor.d is absent (OpenWAM note);
# point it at an existing (possibly empty) vendor dir so the probe is harmless.
if [[ ! -d /usr/share/glvnd/egl_vendor.d && -z "${__EGL_VENDOR_LIBRARY_DIRS:-}" ]]; then
    export __EGL_VENDOR_LIBRARY_DIRS="$RMBENCH_ENV/share/glvnd/egl_vendor.d"
    mkdir -p "$__EGL_VENDOR_LIBRARY_DIRS" 2>/dev/null || true
fi

# RMBench hard-codes rt shader + 32 spp + OIDN denoiser; OIDN needs a CUDA-visible Vulkan device,
# which lavapipe is not ("Vulkan Device is not visible to CUDA"). sitecustomize.py (in RMBENCH_TOOLS)
# installs rmbench_render_patch, which re-applies these settings after Base_Task.setup_scene.
export RMBENCH_RENDER_PATCH="${RMBENCH_RENDER_PATCH:-1}"
# Default = rt 8 spp + CPU OIDN post-denoise: PSNR 36-39 dB vs the demo frames (rendered rt/32spp/GPU-OIDN)
# at ~1.9 s per get_obs (5 cameras, 16 vCPU). Faster: RMBENCH_RT_SPP=4 (~1.0 s, 33-35 dB).
# Upstream-literal but slow/noisy: RMBENCH_RT_SPP=32 RMBENCH_CPU_DENOISE=0 (~6.7 s, 32-33 dB).
export RMBENCH_RENDER="${RMBENCH_RENDER:-rt}"             # rt | raster (raster: slower AND worse on lavapipe)
export RMBENCH_RT_DENOISER="${RMBENCH_RT_DENOISER:-none}" # SAPIEN's own denoiser: none | oidn (oidn needs GPU Vulkan)
export RMBENCH_RT_SPP="${RMBENCH_RT_SPP:-8}"
export RMBENCH_CPU_DENOISE="${RMBENCH_CPU_DENOISE:-1}"    # CPU OIDN on returned RGB (pyoidn)
export RMBENCH_SKIP_FRONT_CAMERA="${RMBENCH_SKIP_FRONT_CAMERA:-0}"  # 1 = don't render front_camera (-20%)
# 1 = wait for each camera before the next take_picture: fixes a lavapipe SIGSEGV (svulkan2 resets its shared
# AS-update command buffer while the previous camera's submit may still run; eval-env doc §6 #17). 0 = upstream.
export RMBENCH_SERIAL_RENDER="${RMBENCH_SERIAL_RENDER:-1}"

export PYTHONPATH="$RMBENCH_ROOT:$RMBENCH_ROOT/description/utils:$RMBENCH_TOOLS${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export TMPDIR="${RMBENCH_TMPDIR:-/tmp}"
export MPLCONFIGDIR="$TMPDIR/rmbench_mpl"
export XDG_CACHE_HOME="$TMPDIR/rmbench_cache"     # sapien/warp/curobo kernel caches stay pod-local
export WARP_CACHE_PATH="$TMPDIR/rmbench_warp_cache"
mkdir -p "$MPLCONFIGDIR" "$XDG_CACHE_HOME/torch/kernels" 2>/dev/null || true   # torch JIT fuser cache (non-recursive mkdir)
unset ALL_PROXY all_proxy

# Expert-check cache (rmbench_expert_cache_patch.py, 2026-09-29): on CUDA hosts every eval records the expert result
# per (task, seed) so qpos policies can later be evaluated on PPU hosts (RMBENCH_NO_CUDA=1 + MODE=read).
if [[ "${RMBENCH_NO_CUDA:-0}" == 1 ]]; then
  export RMBENCH_EXPERT_CACHE_MODE="${RMBENCH_EXPERT_CACHE_MODE:-read}"
else
  export RMBENCH_EXPERT_CACHE_MODE="${RMBENCH_EXPERT_CACHE_MODE:-write}"
fi
export RMBENCH_EXPERT_CACHE="${RMBENCH_EXPERT_CACHE:-/mnt/cpfs/workspace/memory-openwam/cache/rmbench_expert_cache.jsonl}"

# System libs the PPU training image lacks (open3d needs libGL -> glvnd; copied from the DSW host 2026-09-29).
# LD_LIBRARY_PATH wins over the system lib dirs even when appended, and these copies need glibc >= 2.38
# (Ubuntu 24.04): on the Pro5000 image (glibc 2.35) they broke `import open3d` (libudev GLIBC_2.38, 2026-09-30).
# So only add them where libGL is missing and glibc is new enough.
# (No `| head` / `grep -q` here: callers run with pipefail, and an early-exiting reader SIGPIPEs the writer -> rc 141.)
_rmb_glibc_minor=$( { ldd --version 2>/dev/null || true; } | sed -n '1s/.* [0-9]*\.\([0-9]*\)$/\1/p' )
_rmb_has_libgl=$( { ldconfig -p 2>/dev/null || true; } | grep -c 'libGL\.so\.1 ' || true )
if [[ "${_rmb_has_libgl:-0}" -eq 0 && "${_rmb_glibc_minor:-0}" -ge 38 ]]; then
  export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}/mnt/cpfs/workspace/tools/rmbench_sysdeps"
fi
unset _rmb_glibc_minor _rmb_has_libgl
