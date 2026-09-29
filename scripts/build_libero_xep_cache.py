"""Build the packed LIBERO cross-episode (xep) cache: eef10 arrays + Wan-VAE latents.

One directory holds everything ``LiberoXepDataset`` reads, so training never decodes a video or
runs the VAE:

* ``index.json`` -- every episode with its kind, suite, task, length, windows and joins:
    - ``demo``   LIBERO no-noops demonstrations (LeRobot v3, ``--demo_dir``), current episodes;
    - ``expert`` LIBERO-Recovery expert takeovers (LeRobot v2.1, ``--expert_dir``), current episodes,
                 joined to the failure rollout / snapshot step they start from;
    - ``fail``   failed policy rollouts from LIBERO_10_LL (``--ll_dir``), cross-episode context only.
  Failure rollouts carry ``test_strict`` / ``test_balanced`` flags (they host a held-out eval scene
  of ``splits.json``) and experts carry ``train_strict`` / ``train_balanced``.
* ``arrays/<key>.npz`` -- raw (unnormalized) ``state10`` / ``action10`` in the OpenWAM-Alpha-Sim-LIBERO
  ``native_delta_eef10`` contract: state ``[xyz, rot6d(R), open_scale]``, action ``[native dxyz,
  rot6d(Exp(native drotvec)), gripper_open_command]`` (-1 closed / +1 open).
* ``lat/<key>.pt`` -- ``{"mem": (z, T_lat, h, w), "win": (n_win, z, 3, h, w) | None}`` bf16.
  ``mem`` encodes the stride-sampled frames ``s_0..s_{4m}`` of the whole episode as ONE causal clip
  (latent ``k`` = history chunk ``k``, what a streaming VAE produces at deployment). ``win[c]`` is
  the 9-frame window ``s_{4c}..s_{4c+8}`` (raw steps ``16c .. 16c+32``, tail padded with the last
  frame) encoded on its own, i.e. exactly what OpenWAM's online ``preprocess_input_for_train``
  would produce for a window starting at step ``16c``.

Frames: the 384x320 L-shaped canvas of the OpenWAM LIBERO reader (agentview LANCZOS-resized to
256x320 on top, wrist to 128x160 bottom-left, bottom-right black). All sources are 20 fps and
already rotated like the LeRobot LIBERO data.

Run sharded (one process per GPU)::

    python scripts/build_libero_xep_cache.py --out <dir> --shard $i --num_shards $n
    python scripts/build_libero_xep_cache.py --out <dir> --finalize   # after all shards
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

VIDEO_STRIDE = 4
LATENT_STEPS = 16  # control steps per latent (video_stride * VAE temporal factor 4)
WINDOW_STEPS = 33  # num_frames of the OpenWAM window
MIN_WINDOW_STEPS = 16  # a window needs at least one latent's worth of real steps
HEIGHT, WIDTH = 384, 320
LIBERO_GRIPPER_WIDTH_OPEN = 0.08
SUITES = ("spatial", "object")
DEFAULT_DEMO = "/mnt/cpfs/shared/datasets/libero/libero_all_no_noops_1.0.0_lerobot_v3"
DEFAULT_EXPERT = "/mnt/cpfs/workspace/RSS/data/LIBERO_Recovery_Expert_clean"
DEFAULT_LL = "/mnt/cpfs/workspace/RSS/data/LIBERO_10_LL"
DEFAULT_SPLITS = "/mnt/cpfs/workspace/RSS/data/libero_recovery_pairing/splits.json"
DEFAULT_VAE = "/mnt/cpfs/shared/models/base/Wan2.2-TI2V-5B"
# no-noops v3 episode-id ranges per suite (meta/episodes: spatial 0-431, object 432-885)
DEMO_RANGES = {"spatial": (0, 432), "object": (432, 886)}
_ROLLOUT_RE = re.compile(r"bddl_scenes_(object|spatial)/([^/]+)/episode_(\d+)")
_SCENE_RE = re.compile(r"selected_bddl_scenes_(object|spatial)/([^/]+)/episode_(\d+)/step_\d+")


# ------------------------------------------------------------------ eef10 contract
def axis_angle_to_matrix(axis_angle: np.ndarray) -> np.ndarray:
    v = np.asarray(axis_angle, dtype=np.float64)
    angle = np.linalg.norm(v, axis=-1, keepdims=True)
    axis = np.where(angle > 1e-8, v / np.maximum(angle, 1e-8), 0.0)
    x, y, z = axis[..., 0], axis[..., 1], axis[..., 2]
    a = angle[..., 0]
    c, s, C = np.cos(a), np.sin(a), 1.0 - np.cos(a)
    R = np.stack(
        [
            np.stack([c + x * x * C, x * y * C - z * s, x * z * C + y * s], -1),
            np.stack([y * x * C + z * s, c + y * y * C, y * z * C - x * s], -1),
            np.stack([z * x * C - y * s, z * y * C + x * s, c + z * z * C], -1),
        ],
        -2,
    )
    return R


def matrix_to_rot6d(R: np.ndarray) -> np.ndarray:
    return np.concatenate([R[..., :, 0], R[..., :, 1]], axis=-1).astype(np.float32)


def to_eef10(state8: np.ndarray, action7: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """LIBERO (state8, action7 with gripper 1=open/0=close) -> native_delta_eef10 (state10, action10).

    Same arithmetic as OpenWAM's ``convert_lerobot_libero_to_eef10_v3.py`` (the converter behind the
    OpenWAM-Alpha-Sim-LIBERO checkpoint); verified against that checkpoint's normalization stats.
    """
    state8 = np.asarray(state8, np.float64)
    action7 = np.asarray(action7, np.float64)
    if state8.ndim != 2 or state8.shape[1] != 8 or action7.shape != (state8.shape[0], 7):
        raise ValueError(f"expected state (T,8) / action (T,7), got {state8.shape} / {action7.shape}")
    grip_state = np.clip(2.0 * (state8[:, 6] - state8[:, 7]) / LIBERO_GRIPPER_WIDTH_OPEN - 1.0, -1.0, 1.0)
    state10 = np.concatenate(
        [state8[:, :3], matrix_to_rot6d(axis_angle_to_matrix(state8[:, 3:6])), grip_state[:, None]], axis=1
    ).astype(np.float32)
    grip_cmd = 2.0 * action7[:, 6] - 1.0  # 1=open -> +1, 0=close -> -1  (== -(native close scale))
    action10 = np.concatenate(
        [action7[:, :3], matrix_to_rot6d(axis_angle_to_matrix(action7[:, 3:6])), grip_cmd[:, None]], axis=1
    ).astype(np.float32)
    return state10, action10


# ------------------------------------------------------------------ frames
def decode_all(path: str) -> np.ndarray:
    import av

    with av.open(path) as container:
        stream = container.streams.video[0]
        frames = [f.to_ndarray(format="rgb24") for f in container.decode(stream)]
    return np.stack(frames)


def canvas(head: np.ndarray, wrist: Optional[np.ndarray]):
    """One 384x320 L-shaped canvas, exactly as LiberoDataset builds it (LANCZOS to slot, paste)."""
    from PIL import Image

    from openwam.dataloader.transforms.multiview import assemble_multiview_layout

    top_h, bot_h, bot_w = HEIGHT * 2 // 3, HEIGHT - HEIGHT * 2 // 3, WIDTH // 2
    frames = {"head": Image.fromarray(head).resize((WIDTH, top_h), Image.LANCZOS)}
    if wrist is not None:
        frames["wrist"] = Image.fromarray(wrist).resize((bot_w, bot_h), Image.LANCZOS)
    return assemble_multiview_layout(frames, ["head", "wrist", None], HEIGHT, WIDTH)


def window_starts(length: int) -> List[int]:
    if length < MIN_WINDOW_STEPS:
        return []
    return list(range(0, length - MIN_WINDOW_STEPS + 1, LATENT_STEPS))


# ------------------------------------------------------------------ index
def _canon(task_dir: str) -> str:
    return task_dir.replace("_", " ").strip()


def build_index(args) -> Dict:
    import pandas as pd
    import pyarrow.parquet as pq

    episodes: List[dict] = []
    ll_dir, demo_dir, expert_dir = Path(args.ll_dir), Path(args.demo_dir), Path(args.expert_dir)

    # --- failure rollouts (LIBERO_10_LL): global id = task_idx*50 + k, k-th rollout of that task
    ll_task_global: Dict[tuple, int] = {}
    ll_tasks: Dict[str, set] = {}
    for suite in SUITES:
        rows = [json.loads(line) for line in open(ll_dir / f"libero_{suite}" / "libero_goal" / "raw" / "manifest.jsonl")]
        by_task: Dict[str, list] = {}
        for r in sorted(rows, key=lambda r: int(r["episode_index"])):
            by_task.setdefault(r["task"], []).append(r)
        ll_tasks[suite] = set(by_task)
        for task, rs in by_task.items():
            for k, r in enumerate(rs):
                ll_task_global[(suite, task.replace(" ", "_"), k)] = int(r["episode_index"])
                if r["success"]:
                    continue
                episodes.append(
                    {
                        "key": f"fail/{suite}/{int(r['episode_index']):06d}",
                        "kind": "fail",
                        "suite": suite,
                        "task": task,
                        "length": int(r["length"]),
                        "rollout_k": k,
                        "src": str(ll_dir / f"libero_{suite}" / "libero_goal" / "raw" / f"episode_{int(r['episode_index']):06d}.npz"),
                    }
                )

    # held-out eval scenes -> failure rollouts they live in
    splits = json.load(open(args.splits))
    test_keys = {}
    for name in ("strict", "balanced"):
        keys = set()
        for scene in splits[name]["test_scenes"]:
            m = _SCENE_RE.search(scene)
            if m:
                keys.add((m.group(1), m.group(2), int(m.group(3))))
        test_keys[name] = keys
    for ep in episodes:
        k = (ep["suite"], ep["task"].replace(" ", "_"), ep["rollout_k"])
        ep["test_strict"] = k in test_keys["strict"]
        ep["test_balanced"] = k in test_keys["balanced"]

    # --- expert takeovers (LeRobot v2.1), object/spatial sources only
    info = json.load(open(expert_dir / "meta" / "info.json"))
    chunks = int(info["chunks_size"])
    pairing = [json.loads(line) for line in open(expert_dir / "meta" / "pairing.jsonl")]
    lengths = {int(json.loads(l)["episode_index"]): int(json.loads(l)["length"]) for l in open(expert_dir / "meta" / "episodes.jsonl")}
    train_sets = {n: set(int(i) for i in splits[n]["train_episodes"]) for n in ("strict", "balanced")}
    for p in pairing:
        m = _ROLLOUT_RE.search(p.get("rollout") or "")
        if not m or p.get("tier", "").startswith("C"):
            continue
        suite, task_dir, k = m.group(1), m.group(2), int(m.group(3))
        task = _canon(task_dir)
        if task not in ll_tasks[suite]:
            raise ValueError(f"expert rollout task {task_dir!r} has no LIBERO_10_LL task in {suite}")
        e = int(p["episode_index"])
        chunk = e // chunks
        src = int(p["source_episode_index"])
        episodes.append(
            {
                "key": f"expert/{e:06d}",
                "kind": "expert",
                "suite": suite,
                "task": task,
                "length": lengths[e],
                "rollout": f"fail/{suite}/{ll_task_global[(suite, task_dir, k)]:06d}",
                "step": int(p["step"]),
                "tier": p.get("tier"),
                "source_episode_index": src,
                "train_strict": src in train_sets["strict"],
                "train_balanced": src in train_sets["balanced"],
                "src": str(expert_dir / "data" / f"chunk-{chunk:03d}" / f"episode_{e:06d}.parquet"),
                "video_head": str(expert_dir / "videos" / f"chunk-{chunk:03d}" / "observation.images.image" / f"episode_{e:06d}.mp4"),
                "video_wrist": str(expert_dir / "videos" / f"chunk-{chunk:03d}" / "observation.images.wrist_image" / f"episode_{e:06d}.mp4"),
            }
        )

    # --- LIBERO no-noops demos (LeRobot v3; one data/video file per episode)
    from openwam.dataloader.utils.lerobotv3 import load_episodes_parquet

    meta = load_episodes_parquet(demo_dir)
    tasks = pd.read_parquet(demo_dir / "meta" / "tasks.parquet")
    task_of = {int(i): t for t, i in zip(tasks.index, tasks["task_index"])}
    dinfo = json.load(open(demo_dir / "meta" / "info.json"))
    excluded = set(json.load(open(demo_dir / "meta" / "excluded_episodes.json"))) if (demo_dir / "meta" / "excluded_episodes.json").is_file() else set()
    for _, row in meta.iterrows():
        e = int(row["episode_index"])
        suite = next((s for s, (lo, hi) in DEMO_RANGES.items() if lo <= e < hi), None)
        if suite is None or e in excluded:
            continue
        data_path = demo_dir / dinfo["data_path"].format(chunk_index=int(row["data/chunk_index"]), file_index=int(row["data/file_index"]))
        vids = {}
        for cam, tag in (("observation.images.image", "video_head"), ("observation.images.wrist_image", "video_wrist")):
            vids[tag] = str(
                demo_dir
                / dinfo["video_path"].format(
                    video_key=cam,
                    chunk_index=int(row[f"videos/{cam}/chunk_index"]),
                    file_index=int(row[f"videos/{cam}/file_index"]),
                )
            )
        drows = pq.read_table(data_path, columns=["episode_index", "task_index"])
        tids = drows.column("task_index").to_numpy()[drows.column("episode_index").to_numpy() == e]
        if len(tids) == 0 or len(set(tids.tolist())) != 1:
            raise ValueError(f"demo episode {e}: task_index rows {sorted(set(tids.tolist()))} in {data_path}")
        task = task_of[int(tids[0])]
        episodes.append(
            {
                "key": f"demo/{e:06d}",
                "kind": "demo",
                "suite": suite,
                "task": task.strip(),
                "length": int(row["length"]),
                "src": str(data_path),
                "row_from": int(row["dataset_from_index"]),
                "row_to": int(row["dataset_to_index"]),
                "video_from_ts": float(row.get("videos/observation.images.image/from_timestamp", 0.0)),
                **vids,
            }
        )
    for ep in episodes:
        ep["windows"] = window_starts(ep["length"]) if ep["kind"] != "fail" else []
    return {"version": 1, "video_stride": VIDEO_STRIDE, "height": HEIGHT, "width": WIDTH, "episodes": episodes}


# ------------------------------------------------------------------ per-episode payload
def load_episode(ep: dict):
    """-> (state8, action7, head frames (T,256,256,3), wrist frames (T,...))."""
    import pyarrow.parquet as pq

    if ep["kind"] == "fail":
        z = np.load(ep["src"])
        return z["states"], z["actions"], z["images"], z["wrist_images"]
    t = pq.read_table(ep["src"], columns=["observation.state", "action", "frame_index", "episode_index"])
    state = np.stack(t.column("observation.state").to_numpy(zero_copy_only=False)).astype(np.float32)
    action = np.stack(t.column("action").to_numpy(zero_copy_only=False)).astype(np.float32)
    if ep["kind"] == "demo" and len(state) != ep["length"]:
        # v3 files may pack several episodes; keep this episode's rows only
        eps = t.column("episode_index").to_numpy()
        keep = eps == int(ep["key"].split("/")[1])
        state, action = state[keep], action[keep]
    head, wrist = decode_all(ep["video_head"]), decode_all(ep["video_wrist"])
    n = len(state)
    if len(head) < n or len(wrist) < n:
        raise ValueError(f"{ep['key']}: {n} rows but {len(head)}/{len(wrist)} video frames")
    return state, action, head[:n], wrist[:n]


def encode_episode(ep: dict, vae, device, window_batch: int):
    import torch

    from openwam.model.video_backbone.wan import encode as wan_encode

    state8, action7, head, wrist = load_episode(ep)
    T = len(state8)
    if T != ep["length"]:
        raise ValueError(f"{ep['key']}: index says {ep['length']} steps, data has {T}")
    state10, action10 = to_eef10(state8, action7)
    K = (T - 1) // VIDEO_STRIDE  # last stride-sampled frame index
    stride_imgs = [canvas(head[j * VIDEO_STRIDE], wrist[j * VIDEO_STRIDE]) for j in range(K + 1)]
    n_mem = 4 * (K // 4) + 1  # frames of whole latents
    with torch.no_grad():
        pix = wan_encode.preprocess_video(stride_imgs[:n_mem], dtype=torch.bfloat16, device=device)
        mem = wan_encode.encode_video(pix, vae=vae)[0].to(torch.bfloat16).cpu()
        if mem.shape[1] != (n_mem - 1) // 4 + 1:
            raise RuntimeError(f"{ep['key']}: {n_mem} frames -> {tuple(mem.shape)}")
        win = None
        if ep["windows"]:
            clips = []
            for start in ep["windows"]:
                j0 = start // VIDEO_STRIDE
                clips.append([stride_imgs[min(j0 + k, K)] for k in range(9)])
            outs = []
            for i in range(0, len(clips), window_batch):
                batch = torch.cat(
                    [wan_encode.preprocess_video(c, dtype=torch.bfloat16, device=device) for c in clips[i : i + window_batch]], 0
                )
                outs.append(wan_encode.encode_video(batch, vae=vae).to(torch.bfloat16).cpu())
            win = torch.cat(outs, 0)
            if win.shape[2] != 3:
                raise RuntimeError(f"{ep['key']}: window latents {tuple(win.shape)}")
    return state10, action10, mem, win


def _atomic_save(obj, path: Path, saver) -> None:
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    saver(obj, tmp)
    tmp.replace(path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--demo_dir", default=DEFAULT_DEMO)
    ap.add_argument("--expert_dir", default=DEFAULT_EXPERT)
    ap.add_argument("--ll_dir", default=DEFAULT_LL)
    ap.add_argument("--splits", default=DEFAULT_SPLITS)
    ap.add_argument("--vae_path", default=DEFAULT_VAE)
    ap.add_argument("--kinds", default="fail,expert,demo")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None, help="per-kind episode limit (debug)")
    ap.add_argument("--window_batch", type=int, default=8)
    ap.add_argument("--index_only", action="store_true")
    ap.add_argument("--finalize", action="store_true", help="check every payload exists and write DONE")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    out = Path(args.out)
    (out / "arrays").mkdir(parents=True, exist_ok=True)
    (out / "lat").mkdir(parents=True, exist_ok=True)
    index_path = out / "index.json"
    if not index_path.is_file():
        if args.shard == 0:
            index = build_index(args)
            _atomic_save(index, index_path, lambda o, p: p.write_text(json.dumps(o)))
            n_by = {}
            for ep in index["episodes"]:
                n_by[ep["kind"]] = n_by.get(ep["kind"], 0) + 1
            print(f"index: {n_by} -> {index_path}", flush=True)
        else:
            while not index_path.is_file():
                time.sleep(5)
    index = json.loads(index_path.read_text())
    if args.index_only:
        return
    kinds = set(args.kinds.split(","))
    todo, per_kind = [], {}
    for ep in index["episodes"]:
        if ep["kind"] not in kinds:
            continue
        per_kind[ep["kind"]] = per_kind.get(ep["kind"], 0) + 1
        if args.limit is not None and per_kind[ep["kind"]] > args.limit:
            continue
        todo.append(ep)
    if args.finalize:
        missing = [ep["key"] for ep in todo if not (out / "lat" / (ep["key"].replace("/", "_") + ".pt")).is_file()]
        if missing:
            raise SystemExit(f"{len(missing)} payloads missing, e.g. {missing[:5]}")
        (out / "DONE").write_text(json.dumps({"episodes": len(todo), "time": time.time()}))
        print(f"cache complete: {len(todo)} episodes", flush=True)
        return

    import torch

    from openwam.model.video_backbone.wan.loader import build_holder_from_model_path

    mine = todo[args.shard :: args.num_shards]
    holder = build_holder_from_model_path(args.vae_path, device="cpu", skip_text_encoder=True)
    vae = holder.vae.to(device=args.device, dtype=torch.bfloat16)
    device = torch.device(args.device)
    t0, done = time.time(), 0
    for n, ep in enumerate(mine):
        name = ep["key"].replace("/", "_")
        lat_path, arr_path = out / "lat" / f"{name}.pt", out / "arrays" / f"{name}.npz"
        if lat_path.is_file() and arr_path.is_file():
            continue
        state10, action10, mem, win = encode_episode(ep, vae, device, args.window_batch)
        _atomic_save({"state10": state10, "action10": action10}, arr_path, lambda o, p: np.savez(open(p, "wb"), **o))
        _atomic_save({"mem": mem, "win": win}, lat_path, lambda o, p: torch.save(o, p))
        done += 1
        if done % 10 == 1:
            rate = (time.time() - t0) / done
            print(
                f"[shard {args.shard}] {n + 1}/{len(mine)} {ep['key']} T={ep['length']} mem={tuple(mem.shape)} "
                f"win={None if win is None else tuple(win.shape)} {rate:.1f}s/ep eta {rate * (len(mine) - n - 1) / 60:.0f} min",
                flush=True,
            )
    print(f"[shard {args.shard}] done {done} new episodes in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
