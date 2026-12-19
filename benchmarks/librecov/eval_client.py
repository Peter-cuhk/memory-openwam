#!/usr/bin/env python
"""LIBERO-Recover evaluation client for the librecov policy server (runs in the LIBERO simulator env).

Each test scene is a failure snapshot ``scenes/selected_bddl_scenes_<suite>/<task>/episode_<k>/step_<s>``. The
episode starts exactly at the snapshot (no object perturbation, no gripper settling: the recorded failure
history must lead into the current state). Arms:

  nohistory  memory starts at the failure state (what the benchmark gives today);
  history    the failed rollout that produced the snapshot (LIBERO_10_LL raw frames) is injected into the
             episode memory first: frames ``trim .. s`` with ``trim = (s + 1) % 16`` (raw frame s+1 is the
             snapshot), every 4th one -- the same trim the training data uses, so the hand-over sits on a
             latent boundary.

The policy replans every 16 steps and executes the first 16 of the 32 predicted actions; camera pairs are
captured every 4 steps and sent with the next request. Success = LIBERO's goal predicate.

    python benchmarks/librecov/eval_client.py --scene-dir .../recovery_eval_splits/balanced --arm history \
        --out results.jsonl [--suites spatial object] [--seeds 0] [--shard 0 --num-shards 1]
"""

from __future__ import annotations

import argparse
import asyncio
import glob
import json
import math
import os
import re
import sys
import time
from collections import defaultdict

import msgpack
import numpy as np

RAW = {"spatial": "/mnt/cpfs/workspace/RSS/data/LIBERO_10_LL/libero_spatial/libero_goal/raw",
       "object": "/mnt/cpfs/workspace/RSS/data/LIBERO_10_LL/libero_object/libero_goal/raw"}
FALLBACK_DIR = "/mnt/cpfs/workspace/RSS/LIBERO-Recovery/examples/LIBERO/eval_files"
LATENT_STEPS = 16
FRAME_STRIDE = 4


def pack(obj):
    def enc(o):
        if isinstance(o, np.ndarray):
            return {"__nd__": True, "dtype": str(o.dtype), "shape": list(o.shape), "data": o.tobytes()}
        if isinstance(o, np.generic):
            return o.item()
        return o
    return msgpack.packb(obj, default=enc, use_bin_type=True)


def unpack(buf):
    def dec(o):
        if isinstance(o, dict) and o.get("__nd__"):
            return np.frombuffer(o["data"], dtype=np.dtype(o["dtype"])).reshape(o["shape"])
        return o
    return msgpack.unpackb(buf, object_hook=dec, raw=False)


def quat2axisangle(quat):
    q = np.asarray(quat, np.float64).copy()
    q[3] = np.clip(q[3], -1.0, 1.0)
    den = math.sqrt(1.0 - q[3] * q[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return q[:3] * 2.0 * math.acos(q[3]) / den


def obs_pair(obs):
    return [np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]), np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])]


def obs_state8(obs):
    return np.concatenate([obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"]]).astype(np.float32)


class Client:
    def __init__(self, url):
        self.url = url
        self.loop = asyncio.new_event_loop()
        self.ws = None

    def call(self, msg):
        async def go():
            import websockets

            if self.ws is None:
                self.ws = await websockets.connect(self.url, max_size=2**28, ping_interval=None, open_timeout=600)
            await self.ws.send(pack(msg))
            return unpack(await self.ws.recv())

        rep = self.loop.run_until_complete(go())
        if isinstance(rep, dict) and "error" in rep:
            raise RuntimeError(f"server error: {rep['error']}")
        return rep


    def close(self):
        if self.ws is not None:
            self.loop.run_until_complete(self.ws.close())
            self.ws = None


class RawHistory:
    def __init__(self):
        self.manifests = {s: [json.loads(l) for l in open(f"{d}/manifest.jsonl")] for s, d in RAW.items()}
        self.by_task = {s: defaultdict(list) for s in RAW}
        for s, M in self.manifests.items():
            for m in M:
                self.by_task[s][m["task"]].append(m)

    def pairs(self, suite, task, k, s):
        m = self.by_task[suite][task.replace("_", " ")][k]
        z = np.load(f"{RAW[suite]}/episode_{m['episode_index']:06d}.npz")
        trim = (s + 1) % LATENT_STEPS
        idx = list(range(trim, s + 1, FRAME_STRIDE))
        return [[z["images"][i], z["wrist_images"][i]] for i in idx], m["episode_index"], trim


def build_env(bddl, OffScreenRenderEnv, fallback_bddl):
    from robosuite.utils.errors import RandomizationError

    for path in (bddl, None):
        if path is None:
            path = fallback_bddl(bddl)
            if path is None:
                break
        for att in range(8):
            np.random.seed(att)
            try:
                return OffScreenRenderEnv(bddl_file_name=path, camera_heights=256, camera_widths=256), path != bddl
            except RandomizationError:
                continue
    raise RuntimeError(f"cannot build env for {bddl}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene-dir", required=True)
    ap.add_argument("--suites", nargs="+", default=["spatial", "object"])
    ap.add_argument("--arm", choices=["nohistory", "history"], required=True)
    ap.add_argument("--port", type=int, default=8871)
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--wait-steps", type=int, default=0, help="no-op steps before control (clean-LIBERO calibration uses 10)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--expect-ckpt", default=None, help="abort unless the server reports this checkpoint (guards against a stale server on the port)")
    a = ap.parse_args()

    sys.path.insert(0, FALLBACK_DIR)
    from libero.libero.envs import OffScreenRenderEnv
    from scene_bddl_fallback import fallback_bddl

    scenes = []
    for suite in a.suites:
        scenes += sorted(glob.glob(f"{a.scene_dir}/selected_bddl_scenes_{suite}/*/*/*.bddl"))
        scenes += sorted(glob.glob(f"{a.scene_dir}/bddl_scenes_{suite}/*/*/*.bddl"))
    scenes = scenes[a.shard :: a.num_shards]
    if a.limit:
        scenes = scenes[: a.limit]
    done = set()
    if os.path.exists(a.out):
        done = {(r["scene"], r["seed"]) for r in map(json.loads, open(a.out))}
    hist = RawHistory() if a.arm == "history" else None
    client = Client(f"ws://127.0.0.1:{a.port}")
    pong = client.call({"cmd": "ping"})
    print(f"[client] arm={a.arm} scenes={len(scenes)} seeds={a.seeds} max_steps={a.max_steps} server memory={pong['memory']} ckpt={pong.get('ckpt')}", flush=True)
    if a.expect_ckpt and os.path.normpath(str(pong.get("ckpt"))) != os.path.normpath(a.expect_ckpt):
        raise SystemExit(f"server on port {a.port} serves {pong.get('ckpt')}, expected {a.expect_ckpt}")
    t_all = time.time()
    for bddl in scenes:
        rel = os.path.relpath(bddl, a.scene_dir)[: -len(".bddl")]
        m = re.search(r"(?:selected_)?bddl_scenes_(\w+?)/([^/]+)/episode_(\d+)/step_(\d+)$", rel)
        suite, task, k, s = m.group(1), m.group(2), int(m.group(3)), int(m.group(4))
        todo = [sd for sd in a.seeds if (rel, sd) not in done]
        if not todo:
            continue
        env, used_fallback = build_env(bddl, OffScreenRenderEnv, fallback_bddl)
        state = np.load(bddl[: -len(".bddl")] + "_sim_state.npy")
        for seed in todo:
            t0 = time.time()
            for att in range(10):
                np.random.seed(1000 * seed + att)
                try:
                    env.reset()
                    break
                except Exception:
                    continue
            obs = env.set_init_state(state)
            for _ in range(a.wait_steps):
                obs, _, _, _ = env.step([0, 0, 0, 0, 0, 0, -1])
            client.call({"cmd": "reset", "episode": f"{rel}|{seed}", "prompt": task.replace("_", " "), "seed": seed})
            n_hist, raw_ep, trim = 0, None, None
            if hist is not None:
                pairs, raw_ep, trim = hist.pairs(suite, task, k, s)
                if pairs:
                    n_hist = client.call({"cmd": "observe", "frames": pairs})["n_frames"]
            pending, plan, success, t, ctx0 = [obs_pair(obs)], None, False, 0, None
            while t < a.max_steps:
                if t % LATENT_STEPS == 0:
                    rep = client.call({"cmd": "infer", "frames": pending, "state8": obs_state8(obs)})
                    plan, pending = rep["actions"], []
                    ctx0 = rep["ctx"] if ctx0 is None else ctx0
                obs, _, done_flag, _ = env.step(plan[t % LATENT_STEPS].tolist())
                t += 1
                if done_flag or env.check_success():
                    success = True
                    break
                if t % FRAME_STRIDE == 0:
                    pending.append(obs_pair(obs))
            rec = {"scene": rel, "suite": suite, "task": task, "seed": seed, "arm": a.arm, "success": success,
                   "steps": t, "history_canvases": n_hist, "raw_episode": raw_ep, "history_trim": trim,
                   "first_ctx": ctx0, "fallback_bddl": used_fallback, "seconds": round(time.time() - t0, 1)}
            with open(a.out, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"[client] {rel} seed={seed} success={success} steps={t} hist={n_hist} ctx0={ctx0} ({rec['seconds']}s)", flush=True)
        env.close()
    client.close()
    R = [json.loads(l) for l in open(a.out)]
    print(f"[client] done {len(R)} episodes, success {sum(r['success'] for r in R)}/{len(R)} in {time.time() - t_all:.0f}s", flush=True)


if __name__ == "__main__":
    main()
