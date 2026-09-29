"""LIBERO-Recovery closed-loop eval with cross-episode memory injection (xep).

Each scene is a failure snapshot (``.bddl`` + ``_sim_state.npy`` at step S of a failed rollout R).
The env is restored to the snapshot EXACTLY (no object perturbation, no gripper settle, no
controller-goal reset, no dummy wait -- the dummy LIBERO action would open the gripper), the policy
server is reset with a memory context, and the policy acts until success or ``--max_steps``.

Memory arms (``--arm``):
  none      no earlier episode (the model only has this episode's own history)
  paired    R's own frames up to the snapshot (raw frame S+1), as the previous episode -- what the
            training reader gives an expert takeover (anchor + tail, ``--budget`` latents)
  mismatch  control: another failed rollout of the same task, cut at the same step S

Run in the CPU LIBERO venv against an OpenWAM WebSocket policy server::

    MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LIBERO_CONFIG_PATH=/mnt/cpfs/workspace/env/libero-cpu/.libero \\
    PYTHONPATH=<OpenWAM-xep>:<RSS>/LIBERO-Recovery/LIBERO:<RSS>/LIBERO-Recovery \\
    /mnt/cpfs/workspace/env/libero-cpu/bin/python -m benchmarks.libero_recovery.eval_recovery_xep \\
        --scene_root /mnt/cpfs/workspace/RSS/data/recovery_eval_splits/strict --arm paired --port 8848 --out <dir>
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import time
from pathlib import Path

import numpy as np

SCENE_RE = re.compile(r"selected_bddl_scenes_(object|spatial)/([^/]+)/episode_(\d+)/step_(\d+)$")
DEFAULT_CACHE = "/mnt/cpfs/workspace/memory-openwam/cache/libero_xep"


def list_scenes(scene_root: Path, suites) -> list:
    out = []
    lst = scene_root / "SCENES.txt"
    stems = [l.strip() for l in lst.read_text().splitlines() if l.strip()] if lst.is_file() else [
        str(p)[: -len(".bddl")] for p in sorted(scene_root.rglob("*.bddl"))
    ]
    for stem in stems:
        stem = stem[len("scenes/") :] if stem.startswith("scenes/") else stem
        m = SCENE_RE.search(stem)
        if not m or m.group(1) not in suites:
            continue
        base = scene_root / m.group(0)
        out.append({"suite": m.group(1), "task_dir": m.group(2), "k": int(m.group(3)), "step": int(m.group(4)),
                    "bddl": str(base) + ".bddl", "state": str(base) + "_sim_state.npy", "tag": m.group(0)})
    return out


def rollout_index(cache_dir: Path) -> dict:
    """(suite, task_dir, k) -> fail episode entry of the xep cache index (all rollouts, test ones included)."""
    idx = json.loads((cache_dir / "index.json").read_text())
    return {(e["suite"], e["task"].replace(" ", "_"), int(e["rollout_k"])): e for e in idx["episodes"] if e["kind"] == "fail"}


def memory_context(arm: str, scene: dict, rollouts: dict, cache_dir: Path, budget: int, gap: int, rng) -> tuple:
    if arm == "none":
        return None, None
    own = rollouts.get((scene["suite"], scene["task_dir"], scene["k"]))
    if own is None:
        raise KeyError(f"{scene['tag']}: failed rollout not in the xep cache")
    if arm == "paired":
        key = own["key"]
    elif arm == "mismatch":
        others = [e for (s, t, _), e in rollouts.items() if s == scene["suite"] and t == scene["task_dir"] and e["key"] != own["key"]]
        others = [e for e in others if e["length"] >= min(own["length"], scene["step"] + 2)]
        if not others:
            return None, "no-other-rollout"
        key = others[int(rng.integers(len(others)))]["key"]
    else:
        raise ValueError(arm)
    ctx = {"cache_dir": str(cache_dir), "gap": gap, "episodes": [{"key": key, "step": scene["step"], "select": "tail", "budget": budget}]}
    return ctx, key


def build_env(scene: dict, seed: int, attempts: int = 20):
    from libero.libero.envs import OffScreenRenderEnv
    from robosuite.utils.errors import RandomizationError

    def make(bddl):
        for a in range(attempts):
            np.random.seed(seed + a)
            try:
                return OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
            except RandomizationError:
                continue
        return None

    env = make(scene["bddl"])
    fallback = False
    if env is None:
        from examples.LIBERO.eval_files.scene_bddl_fallback import fallback_bddl

        fb = fallback_bddl(scene["bddl"])
        if fb is not None:
            env, fallback = make(fb), True
    return env, fallback


def reset_to_snapshot(env, state: np.ndarray, seed: int, attempts: int = 20):
    from robosuite.utils.errors import RandomizationError

    for a in range(attempts):
        np.random.seed(seed + a)
        try:
            env.reset()
            break
        except RandomizationError:
            continue
    else:
        return None
    return env.set_init_state(state)  # regenerates the observation from the restored state


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene_root", required=True)
    ap.add_argument("--suites", default="spatial,object")
    ap.add_argument("--arm", choices=("none", "paired", "mismatch"), default="paired")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8848)
    ap.add_argument("--out", required=True)
    ap.add_argument("--xep_cache", default=DEFAULT_CACHE)
    ap.add_argument("--budget", type=int, default=8)
    ap.add_argument("--gap", type=int, default=2)
    ap.add_argument("--max_steps", type=int, default=520)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--save_video", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    from benchmarks.libero_recovery.openwam_eef10_client import OpenWAMLiberoPolicy

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res_path = out / f"results_shard{args.shard}.jsonl"
    done = {json.loads(l)["tag"] for l in res_path.read_text().splitlines()} if res_path.is_file() else set()
    scenes = list_scenes(Path(args.scene_root), set(args.suites.split(",")))[args.shard :: args.num_shards]
    if args.limit:
        scenes = scenes[: args.limit]
    rollouts = rollout_index(Path(args.xep_cache))
    policy = OpenWAMLiberoPolicy(host=args.host, port=args.port, request_timeout=600)
    rng = np.random.default_rng(args.seed)
    n_ok = n_all = 0
    for i, scene in enumerate(scenes):
        if scene["tag"] in done:
            continue
        t0 = time.time()
        prompt = scene["task_dir"].replace("_", " ")  # LIBERO benchmark wording for spatial / object
        ctx, ctx_key = memory_context(args.arm, scene, rollouts, Path(args.xep_cache), args.budget, args.gap, rng)
        env, fallback = build_env(scene, seed=args.seed + 1000 * i)
        rec = {"tag": scene["tag"], "suite": scene["suite"], "task": prompt, "snapshot_step": scene["step"], "arm": args.arm,
               "context_key": ctx_key, "fallback_bddl": fallback}
        if env is None:
            rec.update(success=None, error="env-build-failed")
        else:
            obs = reset_to_snapshot(env, np.load(scene["state"]), seed=args.seed + 1000 * i)
            if obs is None:
                rec.update(success=None, error="env-reset-failed")
            else:
                policy.reset(memory_context=ctx, seed=int(args.seed + 1000 * i))
                success, step, frames = False, 0, []
                for step in range(1, args.max_steps + 1):
                    action = policy.act(obs, prompt)
                    obs, _, done_flag, _ = env.step(action.tolist())
                    if args.save_video:
                        frames.append(np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]))
                    if done_flag:
                        success = True
                        break
                rec.update(success=success, steps=step)
                if args.save_video and frames:
                    import imageio

                    imageio.mimsave(out / f"{scene['tag'].replace('/', '__')}_{args.arm}.mp4", frames, fps=20)
            env.close()
        rec["seconds"] = round(time.time() - t0, 1)
        with open(res_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        if rec.get("success") is not None:
            n_all += 1
            n_ok += int(rec["success"])
        logging.info(f"[{args.arm} shard {args.shard}] {i + 1}/{len(scenes)} {scene['tag']} success={rec.get('success')} steps={rec.get('steps')} "
                     f"({rec['seconds']}s) running {n_ok}/{n_all}")
    policy.close()


if __name__ == "__main__":
    main()
