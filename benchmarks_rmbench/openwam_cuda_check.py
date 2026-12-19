#!/usr/bin/env python3
"""Check the OpenWAM CUDA venv (/mnt/cpfs/workspace/env/openwam-cuda) on an NVIDIA GPU.

Run: PYTHONPATH=/mnt/cpfs/workspace/OpenWAM-rmbench /mnt/cpfs/workspace/env/openwam-cuda/bin/python openwam_cuda_check.py
Checks: torch/CUDA/GPU arch, bf16 matmul, SDPA (flash / mem-efficient / math) vs fp32 reference,
torch.compile on a tiny function, and that openwam's server/model modules import (no weights).
"""
import importlib
import json
import sys
import time

import torch
import torch.nn.functional as F

res = {"python": sys.version.split()[0], "torch": torch.__version__, "cuda": torch.version.cuda,
       "cudnn": torch.backends.cudnn.version(), "available": torch.cuda.is_available()}
assert torch.cuda.is_available(), "CUDA not available"
res["gpu"] = torch.cuda.get_device_name(0)
res["capability"] = "sm_%d%d" % torch.cuda.get_device_capability(0)
res["arch_list"] = torch.cuda.get_arch_list()
res["mem_GiB"] = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1)

# bf16 matmul
a = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
b = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
torch.cuda.synchronize(); t0 = time.time()
for _ in range(20):
    c = a @ b
torch.cuda.synchronize(); dt = (time.time() - t0) / 20
ref = a.float() @ b.float()
res["bf16_matmul_TFLOPS"] = round(2 * 4096**3 / dt / 1e12, 1)
res["bf16_matmul_rel_err"] = float(((c.float() - ref).norm() / ref.norm()).item())

# SDPA backends
from torch.nn.attention import SDPBackend, sdpa_kernel  # noqa: E402

q, k, v = (torch.randn(2, 16, 1024, 128, device="cuda", dtype=torch.bfloat16) for _ in range(3))
# reference: math kernel in float64 (the default fp32 path may pick a TF32 kernel)
with sdpa_kernel([SDPBackend.MATH]):
    ref = F.scaled_dot_product_attention(q.double(), k.double(), v.double()).float()
for name, be in (("flash", SDPBackend.FLASH_ATTENTION), ("efficient", SDPBackend.EFFICIENT_ATTENTION),
                 ("cudnn", SDPBackend.CUDNN_ATTENTION), ("math", SDPBackend.MATH)):
    try:
        with sdpa_kernel([be]):
            o = F.scaled_dot_product_attention(q, k, v)
        torch.cuda.synchronize()
        res[f"sdpa_{name}_max_abs_err"] = round(float((o.float() - ref).abs().max().item()), 5)
        res[f"sdpa_{name}_rel_err"] = round(float(((o.float() - ref).norm() / ref.norm()).item()), 5)
    except Exception as exc:  # noqa: BLE001
        res[f"sdpa_{name}"] = f"FAILED {type(exc).__name__}: {str(exc)[:200]}"

# torch.compile (triton on sm_120)
try:
    f = torch.compile(lambda x: (x @ x.T).float().square().mean())
    x = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16)
    torch.testing.assert_close(f(x), (x @ x.T).float().square().mean(), rtol=0.02, atol=0.02)
    res["torch_compile"] = "ok"
except Exception as exc:  # noqa: BLE001
    res["torch_compile"] = f"FAILED {type(exc).__name__}: {str(exc)[:300]}"

# optional kernels
for mod in ("flash_attn", "flash_attn_interface", "sageattention", "xformers", "deepspeed", "transformers", "diffusers"):
    try:
        m = importlib.import_module(mod)
        res[f"import_{mod}"] = getattr(m, "__version__", "ok")
    except Exception as exc:  # noqa: BLE001
        res[f"import_{mod}"] = f"missing ({type(exc).__name__})"

# openwam imports (from PYTHONPATH, no weights)
for mod in ("openwam", "openwam.deploy.server", "openwam.deploy.policy", "openwam.deploy.model_loader",
            "openwam.model.video_backbone.wan.shared.core.attention.attention"):
    try:
        m = importlib.import_module(mod)
        res[f"import_{mod}"] = "ok"
        if mod.endswith("attention.attention"):
            res["openwam_attention_impl"] = getattr(m, "ATTENTION_IMPLEMENTATION", "?")
    except Exception as exc:  # noqa: BLE001
        res[f"import_{mod}"] = f"FAILED {type(exc).__name__}: {str(exc)[:300]}"

print("OPENWAM_CUDA_CHECK " + json.dumps(res, indent=1))
bad = [k for k, v in res.items() if isinstance(v, str) and v.startswith("FAILED") and "cudnn" not in k]
print("OPENWAM_CUDA_CHECK_RESULT", "OK" if not bad else f"FAILED: {bad}")
sys.exit(1 if bad else 0)
