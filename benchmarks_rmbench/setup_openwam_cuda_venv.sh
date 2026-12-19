#!/usr/bin/env bash
# Build an NVIDIA-CUDA (cu128) venv for the OpenWAM policy server, for Pro5000 (RTX PRO 5000, sm_120).
# Mirrors OpenWAM's own docker lock (docker/requirements-cu128.txt + constraints-cu128.txt):
# Python 3.12, torch 2.7.1+cu128, DeepSpeed without prebuilt ops. The PPU venv (OpenWAM/.venv) is untouched.
# openwam itself is NOT installed (no egg-info written into the repo): use PYTHONPATH=<OpenWAM-rmbench>.
#
# Usage (any x86_64 host with network; no GPU needed):
#   bash setup_openwam_cuda_venv.sh [/mnt/cpfs/workspace/env/openwam-cuda] [/mnt/cpfs/workspace/OpenWAM-rmbench]
set -euo pipefail
unset ALL_PROXY all_proxy   # socks5h proxy breaks pip/uv; HTTPS_PROXY (http) is fine

VENV="${1:-/mnt/cpfs/workspace/env/openwam-cuda}"
OPENWAM="${2:-/mnt/cpfs/workspace/OpenWAM-rmbench}"
UV=/mnt/cpfs/workspace/tools/uv
export UV_PYTHON_INSTALL_DIR=/mnt/cpfs/workspace/tools/uv_pythons
export UV_CACHE_DIR=/mnt/cpfs/workspace/uv_cache
export UV_LINK_MODE=copy
export UV_HTTP_TIMEOUT=300
PYPI=https://mirrors.aliyun.com/pypi/simple/
TORCH_INDEX=https://download.pytorch.org/whl/cu128     # via proxy: slow (~1 MB/s)
TORCH_LINKS=https://mirrors.aliyun.com/pytorch-wheels/cu128/  # same wheels, direct & fast
LOCK="${OPENWAM}/docker/requirements-cu128.txt"

"$UV" python install 3.12
[[ -x "${VENV}/bin/python" ]] || "$UV" venv --python 3.12 "${VENV}"
PY="${VENV}/bin/python"

# 1) torch trio (cu128 builds), exactly the locked versions, from the aliyun copy of download.pytorch.org.
"$UV" pip install --python "$PY" --no-deps --no-index --find-links "$TORCH_LINKS" \
    torch==2.7.1+cu128 torchvision==0.22.1+cu128 torchaudio==2.7.1+cu128

# 2) the rest of the lock (minus deepspeed) from PyPI; torch pins are already satisfied.
tmp_req="$(mktemp)"
sed '/^deepspeed==/d' "$LOCK" > "$tmp_req"
"$UV" pip install --python "$PY" --index-url "$PYPI" --find-links "$TORCH_LINKS" \
    --index-strategy unsafe-best-match -r "$tmp_req" pip setuptools wheel ninja
rm -f "$tmp_req"

# 3) DeepSpeed without compiled ops (JIT-built on first use if ever needed).
DS_BUILD_OPS=0 "$UV" pip install --python "$PY" --index-url "$PYPI" --no-build-isolation \
    "$(grep '^deepspeed==' "$LOCK")"

"$PY" - <<'EOF'
import torch, numpy, transformers, diffusers
print("torch", torch.__version__, "cuda", torch.version.cuda, "arch_list", torch.cuda.get_arch_list() if hasattr(torch.cuda, "get_arch_list") else "?")
print("numpy", numpy.__version__, "transformers", transformers.__version__, "diffusers", diffusers.__version__)
EOF
echo "OPENWAM_CUDA_VENV_READY ${VENV}"
