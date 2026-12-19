"""Build the LIBERO-Recover memory training set (Memory-OpenWAM, librecov line).

Three kinds of training episodes, all LIBERO-spatial / LIBERO-object:

  normal            a LIBERO no_noops demonstration (no failure), from the v3 dataset the official
                    OpenWAM-Alpha-Sim-LIBERO checkpoint was trained on;
  recovery_only     a human recovery from a failure state (LIBERO_Recovery_Expert, cleaned), memory
                    starts at the failure state -- what the benchmark gives today;
  spliced           the same recovery preceded by the failed rollout that led to it (LIBERO_10_LL raw
                    frames 0 .. t*-1), so the episode memory holds the failure. Only recoveries whose
                    first state matches a rollout frame (eef < SEAM_POS_M, gripper width < SEAM_GRIP_M)
                    are spliced; the history frames get action-loss weight 0 (the model's failing actions
                    are context, never targets).

Every source segment is stored once as HDF5 (JPEG frames for the agentview and wrist cameras, 8-D state,
7-D action -- LIBERO's native layout, gripper action 0 = close / 1 = open for demos and recoveries); a
manifest lists each episode as a sequence of segment slices. Recoveries come from the *train* side of the
chosen split in libero_recovery_pairing/splits.json, so no training episode starts at, or shares a failure
rollout with, a test scene.

usage: python scripts/build_librecov_data.py --out /mnt/cpfs/workspace/memory-openwam/data/librecov [--split balanced]
"""

from __future__ import annotations

import argparse
import glob
import io
import json
import os
import re
from collections import defaultdict
from multiprocessing import Pool

import av
import h5py
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image

V3 = "/mnt/cpfs/shared/datasets/libero/libero_all_no_noops_1.0.0_lerobot_v3"
CLEAN = "/mnt/cpfs/workspace/RSS/data/LIBERO_Recovery_Expert_clean"
PAIRING = "/mnt/cpfs/workspace/RSS/data/libero_recovery_pairing"
RAW = {"spatial": "/mnt/cpfs/workspace/RSS/data/LIBERO_10_LL/libero_spatial/libero_goal/raw",
       "object": "/mnt/cpfs/workspace/RSS/data/LIBERO_10_LL/libero_object/libero_goal/raw"}
LIBERO_BDDL = "/mnt/cpfs/workspace/RSS/LIBERO-Recovery/LIBERO/libero/libero/bddl_files"
CAMS = {"head": "observation.images.image", "wrist": "observation.images.wrist_image"}
SEAM_POS_M = 0.003
SEAM_GRIP_M = 0.01
JPEG_QUALITY = 95
SUITES = ("spatial", "object")
LATENT_STEPS = 16  # video_stride 4 x VAE temporal factor 4


def suite_tasks():
    """task name (bddl stem) -> suite, for LIBERO-spatial / -object (stem == benchmark language with '_')."""
    out = {}
    for suite in SUITES:
        for f in glob.glob(f"{LIBERO_BDDL}/libero_{suite}/*.bddl"):
            out[os.path.basename(f)[:-5]] = suite
    return out


def jpeg(arr: np.ndarray) -> np.ndarray:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=JPEG_QUALITY)
    return np.frombuffer(buf.getvalue(), dtype=np.uint8)


def write_segment(path, head, wrist, state, action, attrs):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + f".tmp{os.getpid()}"
    vlen = h5py.vlen_dtype(np.dtype("uint8"))
    with h5py.File(tmp, "w") as f:
        for name, frames in (("head", head), ("wrist", wrist)):
            d = f.create_dataset(name, (len(frames),), dtype=vlen)
            for i, fr in enumerate(frames):
                d[i] = jpeg(fr)
        f.create_dataset("state", data=np.asarray(state, np.float32))
        f.create_dataset("action", data=np.asarray(action, np.float32))
        for k, v in attrs.items():
            f.attrs[k] = v
    os.replace(tmp, path)


def decode(path, t0=None, t1=None):
    frames = []
    with av.open(path) as c:
        for fr in c.decode(video=0):
            if t0 is not None and fr.time < t0 - 1e-6:
                continue
            if t1 is not None and fr.time >= t1 - 1e-6:
                break
            frames.append(fr.to_ndarray(format="rgb24"))
    return frames


# ------------------------------------------------------------------ segment jobs
def job_normal(args):
    ep, row, out = args
    path = f"{out}/segments/normal/{ep:05d}.h5"
    if os.path.exists(path):
        return path
    frames = {}
    for k, cam in CAMS.items():
        ci, fi = int(row[f"videos/{cam}/chunk_index"]), int(row[f"videos/{cam}/file_index"])
        frames[k] = decode(f"{V3}/videos/{cam}/chunk-{ci:03d}/file-{fi:03d}.mp4",
                           row[f"videos/{cam}/from_timestamp"], row[f"videos/{cam}/to_timestamp"])
    ci, fi = int(row["data/chunk_index"]), int(row["data/file_index"])
    df = pd.read_parquet(f"{V3}/data/chunk-{ci:03d}/file-{fi:03d}.parquet")
    df = df[df["episode_index"] == ep].sort_values("frame_index")
    n = len(df)
    assert len(frames["head"]) == n and len(frames["wrist"]) == n, (ep, n, len(frames["head"]), len(frames["wrist"]))
    write_segment(path, frames["head"], frames["wrist"], np.stack(df["observation.state"].values),
                  np.stack(df["action"].values), {"source": "libero_v3", "episode_index": ep})
    return path


def job_recovery(args):
    ep, out = args
    path = f"{out}/segments/recovery/{ep:05d}.h5"
    if os.path.exists(path):
        return path
    t = pq.read_table(f"{CLEAN}/data/chunk-{ep // 1000:03d}/episode_{ep:06d}.parquet").to_pandas()
    frames = {k: decode(f"{CLEAN}/videos/chunk-{ep // 1000:03d}/{cam}/episode_{ep:06d}.mp4") for k, cam in CAMS.items()}
    assert len(frames["head"]) == len(t) == len(frames["wrist"]), ep
    write_segment(path, frames["head"], frames["wrist"], np.stack(t["observation.state"].values),
                  np.stack(t["action"].values), {"source": "LIBERO_Recovery_Expert_clean", "episode_index": ep})
    return path


def job_rollout(args):
    suite, raw_ep, out = args
    path = f"{out}/segments/rollout/{suite}_{raw_ep:04d}.h5"
    if os.path.exists(path):
        return path
    z = np.load(f"{RAW[suite]}/episode_{raw_ep:06d}.npz")
    write_segment(path, list(z["images"]), list(z["wrist_images"]), z["states"], z["actions"],
                  {"source": "LIBERO_10_LL raw", "suite": suite, "raw_episode_index": raw_ep,
                   "note": "actions are the failing policy's own commands (convention unverified); context only"})
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="balanced", choices=["strict", "balanced"])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: keep only the first N normal demos and recoveries")
    a = ap.parse_args()
    out = a.out.rstrip("/")
    os.makedirs(out, exist_ok=True)
    tasks = suite_tasks()
    lang = {name: name.replace("_", " ") for name in tasks}

    # ---- normal demos (v3, spatial + object)
    eps = pd.concat([pd.read_parquet(x) for x in sorted(glob.glob(f"{V3}/meta/episodes/*/*.parquet"))])
    excluded = set(json.load(open(f"{V3}/meta/excluded_episodes.json"))["episode_indices"])
    tmeta = pd.read_parquet(f"{V3}/meta/tasks.parquet")
    task_of_index = {int(v): k for k, v in tmeta["task_index"].items()}
    ep_task = {}
    for f in sorted(glob.glob(f"{V3}/data/*/*.parquet")):
        d = pq.read_table(f, columns=["episode_index", "task_index"]).to_pandas().drop_duplicates("episode_index")
        ep_task.update({int(e): task_of_index[int(ti)] for e, ti in zip(d["episode_index"], d["task_index"])})
    name_of_lang = {v: k for k, v in lang.items()}
    normal_jobs = []
    for r in eps.to_dict("records"):
        e = int(r["episode_index"])
        if e in excluded or ep_task.get(e) not in name_of_lang:
            continue
        normal_jobs.append((e, r, out))

    # ---- recoveries (clean, train side of the split, spatial + object)
    splits = json.load(open(f"{PAIRING}/splits.json"))
    train_src = set(splits[a.split]["train_episodes"])
    pairing = [json.loads(l) for l in open(f"{CLEAN}/meta/pairing.jsonl")]
    recs = []
    for p in pairing:
        if p["source_episode_index"] not in train_src:
            continue
        task = p["snapshot"].split("/")[2]
        if task not in tasks:
            continue
        recs.append({**p, "task": task, "suite": tasks[task]})

    if a.limit:
        normal_jobs, recs = normal_jobs[: a.limit], recs[: a.limit]

    # ---- seams: first recovery state vs every frame of its failed rollout
    raw_manifest = {s: [json.loads(l) for l in open(f"{RAW[s]}/manifest.jsonl")] for s in SUITES}
    by_task = {s: defaultdict(list) for s in SUITES}
    for s in SUITES:
        for m in raw_manifest[s]:
            by_task[s][m["task"]].append(m)
    states_cache = {}
    rollouts_needed = set()
    for r in recs:
        k = int(re.search(r"episode_(\d+)", r["rollout"]).group(1))
        m = by_task[r["suite"]][lang[r["task"]]][k]
        raw_ep = int(m["episode_index"])
        if raw_ep not in states_cache.setdefault(r["suite"], {}):
            states_cache[r["suite"]][raw_ep] = np.load(f"{RAW[r['suite']]}/episode_{raw_ep:06d}.npz")["states"]
        st = states_cache[r["suite"]][raw_ep]
        s0 = pq.read_table(f"{CLEAN}/data/chunk-{r['episode_index'] // 1000:03d}/episode_{r['episode_index']:06d}.parquet",
                           columns=["observation.state"]).to_pandas()["observation.state"].values[0]
        s0 = np.asarray(s0, np.float32)
        dp = np.abs(st[:, :3] - s0[:3]).max(1)
        dg = np.abs((st[:, 6] - st[:, 7]) - (s0[6] - s0[7]))
        ok = (dp < SEAM_POS_M) & (dg < SEAM_GRIP_M)
        r["raw_episode_index"] = raw_ep
        if ok.any():
            t = int(np.nonzero(ok)[0][np.argmin(dp[ok])])
            r.update(seam_frame=t, seam_pos_mm=float(dp[t] * 1000), seam_grip_mm=float(dg[t] * 1000))
            rollouts_needed.add((r["suite"], raw_ep))
        else:
            r.update(seam_frame=None)

    # ---- write segments
    with Pool(a.workers) as pool:
        normal_paths = dict(zip([j[0] for j in normal_jobs], pool.map(job_normal, normal_jobs, chunksize=4)))
        rec_paths = dict(zip([r["episode_index"] for r in recs], pool.map(job_recovery, [(r["episode_index"], out) for r in recs], chunksize=4)))
        roll_jobs = sorted(rollouts_needed)
        roll_paths = dict(zip(roll_jobs, pool.map(job_rollout, [(s, e, out) for s, e in roll_jobs], chunksize=2)))

    # ---- manifest
    rel = lambda p: os.path.relpath(p, out)
    manifest = []
    for e, path in sorted(normal_paths.items()):
        with h5py.File(path, "r") as f:
            n = f["state"].shape[0]
        manifest.append({"id": f"normal_{e:05d}", "kind": "normal", "suite": tasks[name_of_lang[ep_task[e]]],
                         "prompt": ep_task[e], "segments": [[rel(path), 0, n, 1.0]], "length": n})
    for r in recs:
        path = rec_paths[r["episode_index"]]
        with h5py.File(path, "r") as f:
            n = f["state"].shape[0]
        base = {"suite": r["suite"], "prompt": lang[r["task"]], "clean_episode_index": r["episode_index"],
                "source_episode_index": r["source_episode_index"], "tier": r["tier"], "snapshot": r["snapshot"],
                "rollout": r["rollout"], "raw_episode_index": r["raw_episode_index"]}
        manifest.append({"id": f"recovery_only_{r['episode_index']:05d}", "kind": "recovery_only", **base,
                         "segments": [[rel(path), 0, n, 1.0]], "length": n})
        if r["seam_frame"] is not None and r["seam_frame"] > 0:
            rp = roll_paths[(r["suite"], r["raw_episode_index"])]
            t = r["seam_frame"]
            # Windows (and deploy replans) start every LATENT_STEPS steps from the episode start. Drop the first
            # t % LATENT_STEPS history frames so the hand-over lands on a latent boundary: the first recovery
            # window then sees exactly the deploy situation (current frame = first recovery frame, memory = the
            # whole failure). The eval injects the history with the same trim.
            trim = t % LATENT_STEPS
            if t - trim <= 0:
                continue
            manifest.append({"id": f"spliced_{r['episode_index']:05d}", "kind": "spliced", **base,
                             "seam_frame": t, "history_trim": trim, "history_frames": t - trim,
                             "seam_pos_mm": r["seam_pos_mm"], "seam_grip_mm": r["seam_grip_mm"],
                             "segments": [[rel(rp), trim, t, 0.0], [rel(path), 0, n, 1.0]], "length": t - trim + n})
    with open(f"{out}/manifest.jsonl", "w") as f:
        for m in manifest:
            f.write(json.dumps(m) + "\n")
    c = defaultdict(lambda: [0, 0])
    for m in manifest:
        c[(m["kind"], m["suite"])][0] += 1
        c[(m["kind"], m["suite"])][1] += m["length"]
    print(json.dumps({f"{k[0]}/{k[1]}": {"episodes": v[0], "frames": v[1]} for k, v in sorted(c.items())}, indent=1))
    print("rollout segments:", len(roll_paths), "| split:", a.split)


if __name__ == "__main__":
    main()
