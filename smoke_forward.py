"""Real-scale smoke: OpenWAM-α foundation + memory on one PPU, one forward/backward.

Builds the architecture exactly like the trainer's finetune path (foundation
checkpoint config as base, train_memmimic.yaml as override), pulls a 2-sample
batch with different history lengths from the MemMimic reader, and runs
prepare_inputs -> compute_loss -> backward. Reports losses, peak memory and
whether the new memory parameters receive gradients.
"""

import os
import sys
import time

import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

OPENWAM = "/mnt/cpfs/workspace/OpenWAM"
sys.path.insert(0, OPENWAM)

overrides = sys.argv[1:] or []
with initialize_config_dir(config_dir=os.path.join(OPENWAM, "configs"), version_base=None):
    cfg = compose(config_name="train_memmimic", overrides=["dataloader.traj_num=8", *overrides])

from openwam.dataloader.registry import build_dataset
from openwam.train.utils.ckpt_model_loader import build_architecture_from_ckpt_dir

t0 = time.time()
resolved, arch, ckpt_cfg = build_architecture_from_ckpt_dir(
    cfg.training.finetune_ckpt_path, weights_required=True, override_cfg=cfg
)
print(f"[smoke] architecture built + weights loaded in {time.time() - t0:.0f}s; memory={arch.memory_cfg}", flush=True)
arch.set_dtype_device(torch.bfloat16, torch.device("cuda"))
for name in arch.freeze_modules(list(cfg.model.freeze)):
    print("[smoke] frozen:", name)
arch.init_training_schedulers(1000)
arch.set_training_runtime(use_gradient_checkpointing=bool(cfg.training.use_gradient_checkpointing))
arch.train()
n_params = sum(p.numel() for p in arch.parameters())
n_train = sum(p.numel() for p in arch.parameters() if p.requires_grad)
print(f"[smoke] params total={n_params/1e9:.2f}B trainable={n_train/1e9:.2f}B memory params={[tuple(p.shape) for p in arch.memory.parameters()]}")

ds = build_dataset(cfg.dataloader, split="train")
idx = [0, min(len(ds) - 1, 30)]
batch = [ds[i] for i in idx]
print("[smoke] batch c =", [b["memory_context_index"] for b in batch], "history frames =", [len(b["memory_video"]) for b in batch])

torch.cuda.reset_peak_memory_stats()
t0 = time.time()
inputs = arch.prepare_inputs(batch)
t_prep = time.time() - t0
print(f"[smoke] prepare_inputs {t_prep:.1f}s: latents={tuple(inputs['input_latents'].shape)} memory_latents={tuple(inputs['memory_latents'].shape)} times={inputs['memory_times'][0][:3]}.. ctx={inputs['memory_context_index']}", flush=True)

t0 = time.time()
out = arch.compute_loss(**inputs, lambda_video=1.0, lambda_action=1.0)
out["loss"].backward()
torch.cuda.synchronize()
t_fb = time.time() - t0
print(f"[smoke] forward+backward {t_fb:.1f}s loss={out['loss'].item():.4f} video={out['loss_video'].item():.4f} action={out['loss_action'].item():.4f}")
print(f"[smoke] peak GPU memory {torch.cuda.max_memory_allocated()/2**30:.1f} GiB")
for n, p in arch.memory.named_parameters():
    g = None if p.grad is None else p.grad.float().norm().item()
    print(f"[smoke] grad {n}: shape={tuple(p.shape)} norm={g}")
vg = [p.grad for p in arch.video_backbone.dit.blocks[0].parameters() if p.grad is not None]
ag = [p.grad for p in arch.action_backbone.blocks[0].parameters() if p.grad is not None]
print(f"[smoke] video block0 grads: {len(vg)} tensors, norm={sum(g.float().norm()**2 for g in vg).sqrt().item():.4f}")
print(f"[smoke] action block0 grads: {len(ag)} tensors, norm={sum(g.float().norm()**2 for g in ag).sqrt().item():.4f}")

# Same batch with memory disabled at the mask level (gate at init) vs a vanilla
# forward: with gate_init=-8 the memory should barely change the losses.
with torch.no_grad():
    arch.eval()
    torch.manual_seed(0)
    a = arch.compute_loss(**{k: v for k, v in inputs.items()}, lambda_video=1.0, lambda_action=1.0)
    torch.manual_seed(0)
    inputs2 = dict(inputs)
    inputs2["memory_reader_sees_memory"] = torch.zeros(len(batch), dtype=torch.bool, device="cuda")
    b = arch.compute_loss(**inputs2, lambda_video=1.0, lambda_action=1.0)
print(f"[smoke] eval loss with gist visible (gated) video={a['loss_video'].item():.4f} action={a['loss_action'].item():.4f}")
print(f"[smoke] eval loss with memory dropped        video={b['loss_video'].item():.4f} action={b['loss_action'].item():.4f}")
print("[smoke] OK")
