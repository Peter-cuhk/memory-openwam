"""Precompute per-episode Wan-VAE latents of the RMBench memory history stream.

Same contract as ``precompute_memmimic_latents.py``: for every episode the
stride-sampled canvases ``s_0, s_1, ..., s_K`` (raw steps 0, 4, 8, ...; the
3-camera L-shape layout of the training window) are encoded ONCE as a single
causal clip, so latent ``k`` = history chunk ``k`` (frames ``s_{4k-3..4k}``;
latent 0 = ``s_0`` alone) -- what ``RMBenchMemoryDataset`` slices as
``memory_latents[:, :c+1]`` and what a streaming VAE produces at deployment.

Output: ``<output_dir>/<task>/episode<N>.pt`` holding a ``(z, T_lat, h, w)``
bf16 tensor, plus ``<output_dir>/manifest_shard<i>.json``. Latents depend on the
frames only, so this runs per task subset as tasks finish downloading.

    python scripts/precompute_rmbench_latents.py \
        --dataset_dir /mnt/cpfs/workspace/memory-openwam/cache/rmbench_view \
        --output_dir  /mnt/cpfs/workspace/memory-openwam/cache/rmbench_latents \
        --model_path  /mnt/cpfs/shared/models/base/Wan2.2-TI2V-5B [--shard 0 --num_shards 8]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset_dir", required=True, help="RoboTwin-layout view (scripts/make_rmbench_view.py)")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--model_path", required=True, help="Wan2.2-TI2V-5B directory (VAE weights)")
    parser.add_argument("--tasks", nargs="*", default=None, help="default: the 8 MemoryWAM tasks")
    parser.add_argument("--height", type=int, default=384)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--video_stride", type=int, default=4)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--episodes", type=int, default=None, help="per-task limit (debug)")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    from openwam.dataloader.rmbench import RMBENCH_MEMORYWAM_TASKS, MultiTaskRMBenchDataset
    from openwam.model.video_backbone.wan import encode as wan_encode
    from openwam.model.video_backbone.wan.loader import build_holder_from_model_path

    ds = MultiTaskRMBenchDataset(
        dataset_dir=args.dataset_dir,
        embodiment="aloha-agilex",
        variant="clean_50",
        tasks=list(args.tasks or RMBENCH_MEMORYWAM_TASKS),
        action_mode="eef",
        normalize_mode=None,  # frames only: no stats needed (and none written for a task subset)
        num_frames=33,
        height=args.height,
        width=args.width,
        video_stride=args.video_stride,
        window_stride=16,
        multiview=True,
        camera_layout=["head_camera", "left_camera", "right_camera"],
        unify_action=True,
        unify_action_map=["0-9", "34-43"],
        memory_enabled=False,
    )
    jobs = []
    for task, sub in ds.iter_task_datasets():
        n_eps = len(sub._episode_files) if args.episodes is None else min(args.episodes, len(sub._episode_files))
        jobs += [(task, sub, e) for e in range(n_eps)]
    jobs = jobs[args.shard :: args.num_shards]
    print(f"shard {args.shard}/{args.num_shards}: {len(jobs)} episodes", flush=True)

    holder = build_holder_from_model_path(args.model_path, device="cpu", skip_text_encoder=True)
    vae = holder.vae.to(device=args.device, dtype=torch.bfloat16)
    device = torch.device(args.device)
    out = Path(args.output_dir)
    manifest = {}
    t0 = time.time()
    for n, (task, sub, e) in enumerate(jobs):
        name = sub.episode_name(e)
        target = out / task / f"{name}.pt"
        target.parent.mkdir(parents=True, exist_ok=True)
        n_frames = (sub._episode_lengths[e] - 1) // args.video_stride + 1
        expected = (n_frames - 1) // 4 + 1
        if target.is_file():
            lat = torch.load(target, map_location="cpu", weights_only=True)
            if lat.shape[1] == expected:
                manifest[f"{task}/{name}"] = {"frames": n_frames, "latents": int(lat.shape[1])}
                continue
        frames = sub.episode_history_frames(e)
        with torch.no_grad():
            pixels = wan_encode.preprocess_video(frames, dtype=torch.bfloat16, device=device)  # (1, C, T, H, W)
            # Causal VAE with a standalone first frame: one call over the whole clip
            # is exactly the streaming semantics.
            lat = wan_encode.encode_video(pixels, vae=vae)[0].to(torch.bfloat16).cpu()  # (z, T_lat, h, w)
        if lat.shape[1] != expected:
            raise RuntimeError(f"{task}/{name}: {len(frames)} frames -> {lat.shape[1]} latents, expected {expected}")
        tmp = target.with_name(target.name + ".tmp")
        torch.save(lat, tmp)
        tmp.replace(target)
        manifest[f"{task}/{name}"] = {"frames": len(frames), "latents": int(lat.shape[1])}
        if n % 10 == 0:
            print(f"[{n + 1}/{len(jobs)}] {task}/{name}: {len(frames)} frames -> {tuple(lat.shape)} ({time.time() - t0:.0f}s)", flush=True)
    (out / f"manifest_shard{args.shard}.json").write_text(
        json.dumps(
            {
                "dataset_dir": str(args.dataset_dir),
                "video_stride": args.video_stride,
                "height": args.height,
                "width": args.width,
                "camera_layout": ["head_camera", "left_camera", "right_camera"],
                "model_path": str(args.model_path),
                "episodes": manifest,
            },
            indent=2,
        )
    )
    print(f"done: {len(manifest)} episodes in {time.time() - t0:.0f}s -> {out}", flush=True)


if __name__ == "__main__":
    main()
