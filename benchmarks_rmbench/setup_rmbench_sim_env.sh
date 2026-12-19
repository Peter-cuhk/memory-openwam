#!/usr/bin/env bash
# Build the RMBench simulator/evaluator env on CPFS for Pro5000 (RTX PRO 5000 Blackwell, sm_120).
#   conda env : /mnt/cpfs/workspace/tools/miniforge3/envs/rmbench  (Python 3.10, conda-forge)
#   checkout  : /mnt/cpfs/workspace/RMBench @ 87e0498 (cuRobo v0.7.8 source in envs/curobo)
#
# Stage "base" (any x86_64 host, no GPU needed):
#   conda-forge: python 3.10, mesa-lavapipe (CPU Vulkan ICD for SAPIEN), vulkan loader,
#                cuda-nvcc/cudart-dev/cccl 12.8 (to build cuRobo for sm_120)
#   pip (uv)   : torch 2.7.1+cu128 / torchvision 0.22.1+cu128 + requirements_rmbench_sim_cu128.txt
#                (warp-lang 1.8.1, pyoidn, ...); ffmpeg = imageio-ffmpeg's static binary
#   patches    : the two sed patches from RMBench script/_install.sh (sapien urdf_loader, mplib planner)
# Stage "curobo" (compile only; also no GPU needed because TORCH_CUDA_ARCH_LIST is explicit):
#   pip install -e envs/curobo --no-build-isolation
#
# Usage: bash setup_rmbench_sim_env.sh [base|curobo|all]
set -euo pipefail
unset ALL_PROXY all_proxy
STAGE="${1:-all}"
MF=/mnt/cpfs/workspace/tools/miniforge3
E="${RMBENCH_ENV:-$MF/envs/rmbench}"
RMBENCH_ROOT="${RMBENCH_ROOT:-/mnt/cpfs/workspace/RMBench}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYPI=https://mirrors.aliyun.com/pypi/simple/
TORCH_LINKS=https://mirrors.aliyun.com/pytorch-wheels/cu128/
# The shared miniforge pkgs/ cache lost its symlinks in the machine migration (0-byte files
# where symlinks should be) -> use a private, clean package cache.
export CONDA_PKGS_DIRS="$MF/pkgs_rmbench"
# conda.anaconda.org through the HTTP proxy crawls (~50 KB/s, stalls). The NJU conda-forge mirror
# is ~30-40 MB/s reached directly (no proxy). (TUNA is faster but answers conda's parallel
# downloads with HTTP 403.) Keep few fetch threads to stay under mirror rate limits.
CF="${CONDA_FORGE_MIRROR:-https://mirror.nju.edu.cn/anaconda/cloud/conda-forge}"
export NO_PROXY="${NO_PROXY:-},.nju.edu.cn,.tsinghua.edu.cn" no_proxy="${no_proxy:-},.nju.edu.cn,.tsinghua.edu.cn"
export CONDA_FETCH_THREADS=2
PY="$E/bin/python"
# uv (shared cache /mnt/cpfs/workspace/uv_cache, which already holds the cu128 nvidia-* wheels from
# the OpenWAM venv) is much faster than pip here; installs into the conda env's interpreter.
export UV_CACHE_DIR=/mnt/cpfs/workspace/uv_cache UV_LINK_MODE=copy UV_HTTP_TIMEOUT=300
PIP=(/mnt/cpfs/workspace/tools/uv pip install --python "$PY" --index-url "$PYPI" --find-links "$TORCH_LINKS"
     --index-strategy unsafe-best-match)

conda_retry() {  # conda-forge through the HTTP proxy occasionally returns 0-byte files
    local i
    for i in 1 2 3 4; do
        "$MF/bin/conda" "$@" && return 0
        find "$CONDA_PKGS_DIRS" -maxdepth 1 -name '*.conda' -size 0 -delete || true
        rm -f "$CONDA_PKGS_DIRS"/*.partial || true
        echo "conda retry $i" >&2
    done
    return 1
}

if [[ "$STAGE" == base || "$STAGE" == all ]]; then
    [[ -x "$PY" ]] || conda_retry create -y -p "$E" --override-channels -c "$CF" python=3.10 mesa-lavapipe libvulkan-loader
    conda_retry install -y -p "$E" --override-channels -c "$CF" "cuda-version=12.8" "cuda-nvcc=12.8" "cuda-cudart-dev=12.8" "cuda-cccl=12.8"
    "${PIP[@]}" torch==2.7.1+cu128 torchvision==0.22.1+cu128
    "${PIP[@]}" -r "$HERE/requirements_rmbench_sim_cu128.txt"
    # ffmpeg on PATH (RMBench eval-video writer + colleague's env check): use imageio-ffmpeg's static
    # binary instead of conda-forge ffmpeg (which drags in ~100 media/driver packages).
    ln -sf "$("$PY" -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')" "$E/bin/ffmpeg"

    # --- patches from RMBench script/_install.sh (identical sed expressions) ---
    SAPIEN_LOCATION="$("$PY" -m pip show sapien | awk '/^Location/{print $2}')/sapien"
    sed -i -E 's/("r")(\))( as)/\1, encoding="utf-8") as/g' "$SAPIEN_LOCATION/wrapper/urdf_loader.py"
    MPLIB_LOCATION="$("$PY" -m pip show mplib | awk '/^Location/{print $2}')/mplib"
    sed -i -E 's/(if np.linalg.norm\(delta_twist\) < 1e-4 )(or collide )(or not within_joint_limit:)/\1\3/g' "$MPLIB_LOCATION/planner.py"
    grep -n 'encoding="utf-8") as' "$SAPIEN_LOCATION/wrapper/urdf_loader.py" | head -3
    grep -n 'delta_twist) < 1e-4' "$MPLIB_LOCATION/planner.py"
fi

if [[ "$STAGE" == curobo || "$STAGE" == all ]]; then
    cd "$RMBENCH_ROOT/envs/curobo"
    export CUDA_HOME="$E"
    export PATH="$E/bin:$PATH"
    # conda-forge CUDA 12 keeps headers/libs under targets/x86_64-linux
    export CPATH="$E/targets/x86_64-linux/include:${CPATH:-}"
    export LIBRARY_PATH="$E/targets/x86_64-linux/lib:$E/lib:${LIBRARY_PATH:-}"
    # sm_120 = RTX PRO 5000 Blackwell (Pro5000). 8.9/9.0 kept so the build also runs on L20/H20-class GPUs.
    export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.9;9.0;12.0}"
    export MAX_JOBS="${MAX_JOBS:-8}"
    "$PY" -m pip install --no-cache-dir --no-build-isolation --no-deps -e .
    "$PY" -c "import torch, curobo, os; from curobo.curobolib import kinematics_fused_cu, geom_cu, lbfgs_step_cu, line_search_cu, tensor_step_cu; print('curobo', curobo.__version__ if hasattr(curobo,'__version__') else '?', 'extensions OK')"
fi
echo "RMBENCH_SIM_ENV_STAGE_DONE $STAGE"
