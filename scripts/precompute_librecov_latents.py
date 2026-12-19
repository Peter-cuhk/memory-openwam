"""Precompute per-episode Wan-VAE memory latents for the librecov training set.

Same contract as ``precompute_memmimic_latents.py``: every episode's stride-sampled 384x320 L-shape canvases
``s_0 .. s_K`` are encoded ONCE as a single causal clip, so latent ``k`` is history chunk ``k`` exactly as the
streaming VAE produces it at deployment. For spliced episodes that clip runs through the failed rollout and on
into the recovery, so the first recovery latents are encoded with the failure frames in the causal context.

Output: ``<output_dir>/<episode id>.pt`` (``(z, T_lat, h, w)`` bf16) + ``manifest_<shard>.json``.

    python scripts/precompute_librecov_latents.py --dataset_dir /mnt/cpfs/workspace/memory-openwam/data/librecov \
        --output_dir /mnt/cpfs/workspace/memory-openwam/cache/librecov \
        --model_path /mnt/cpfs/shared/models/base/Wan2.2-TI2V-5B [--shard 0 --num_shards 4]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset_dir", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--model_path", required=True)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num_shards", type=int, default=1)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()

    from openwam.dataloader.libero_recovery_memory import LiberoRecoveryMemoryDataset
    from openwam.model.video_backbone.wan import encode as wan_encode
    from openwam.model.video_backbone.wan.loader import build_holder_from_model_path

    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    ds = LiberoRecoveryMemoryDataset(a.dataset_dir, memory_enabled=False, window_stride=1)
    order = sorted(range(len(ds.episodes)), key=lambda i: ds.episodes[i]["id"])[a.shard :: a.num_shards]
    if a.limit:
        order = order[: a.limit]
    holder = build_holder_from_model_path(a.model_path, device="cpu", skip_text_encoder=True)
    vae = holder.vae.to(device=a.device, dtype=torch.bfloat16)
    device = torch.device(a.device)
    manifest, t0 = {}, time.time()
    for n, i in enumerate(order):
        eid = ds.episodes[i]["id"]
        target = out / f"{eid}.pt"
        expected = (ds.episodes[i]["length"] - 1) // 4 // 4 + 1  # canvases every 4 steps, 4 canvases per latent
        if target.is_file():
            lat = torch.load(target, map_location="cpu", weights_only=True)
            if lat.shape[1] == expected:
                manifest[eid] = {"latents": int(lat.shape[1])}
                continue
        frames = ds.episode_history_frames(i)
        with torch.no_grad():
            pixels = wan_encode.preprocess_video(frames, dtype=torch.bfloat16, device=device)
            lat = wan_encode.encode_video(pixels, vae=vae)[0].to(torch.bfloat16).cpu()
        if lat.shape[1] != (len(frames) - 1) // 4 + 1 or lat.shape[1] != expected:
            raise RuntimeError(f"{eid}: {len(frames)} canvases -> {lat.shape[1]} latents, expected {expected}")
        tmp = target.with_name(target.name + ".tmp")
        torch.save(lat, tmp)
        tmp.replace(target)
        manifest[eid] = {"canvases": len(frames), "latents": int(lat.shape[1])}
        if n % 20 == 0:
            print(f"[shard {a.shard}] {n + 1}/{len(order)} {eid}: {len(frames)} canvases -> {tuple(lat.shape)} ({time.time() - t0:.0f}s)", flush=True)
    (out / f"manifest_{a.shard}of{a.num_shards}.json").write_text(json.dumps({"dataset_dir": a.dataset_dir, "model_path": a.model_path, "episodes": manifest}, indent=1))
    print(f"[shard {a.shard}] done: {len(manifest)} episodes in {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
