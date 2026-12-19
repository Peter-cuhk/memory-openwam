#!/usr/bin/env bash
# 1-PPU runtime preflight: does the OpenWAM venv (built on this DSW's torch 2.6.0 PPU stack) work in the DLC image?
set -u
echo "[preflight] host=$(hostname) image_os=$(. /etc/os-release && echo $PRETTY_NAME)"
set +u; source /usr/local/PPU_SDK/envsetup.sh cuda 2>/dev/null; set -u
python3 -c "import torch, sys; print('[preflight] system python', sys.version.split()[0], 'torch', torch.__version__, 'devices', torch.cuda.device_count())" 2>&1 | tail -1
export TMPDIR=/tmp
cd /mnt/cpfs/workspace/OpenWAM && source scripts/env.sh >/dev/null 2>&1
.venv/bin/python -c "import torch, deepspeed, accelerate, transformers; print('[preflight] venv torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'devices', torch.cuda.device_count(), 'ds', deepspeed.__version__)" 2>&1 | tail -3
.venv/bin/python -c "
import torch
x = torch.randn(1024, 1024, device='cuda', dtype=torch.bfloat16); y = (x @ x).float().sum().item(); print('[preflight] bf16 matmul on PPU ok', y == y)
import torch.nn.functional as F
q = torch.randn(1, 4, 256, 64, device='cuda', dtype=torch.bfloat16); m = torch.ones(1, 1, 256, 256, dtype=torch.bool, device='cuda')
print('[preflight] sdpa bool mask ok', F.scaled_dot_product_attention(q, q, q, attn_mask=m).shape)
" 2>&1 | tail -3
timeout 900 .venv/bin/python -m pytest -q -x tests/test_memory_layout.py tests/test_memory_buffer.py 2>&1 | tail -2
echo "[preflight] done"
