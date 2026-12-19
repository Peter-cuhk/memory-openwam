"""Execution ceiling of RMBench action paths: replay demo_clean episodes open-loop, no policy, no rendering.

For every (task, demo episode) it builds the env at the demo's collection seed and replays the recorded actions
through ``take_action`` in each mode:
  qpos    joint_action/vector (14-D) -> TOPP, what MemoryWAM / Mem-0 / pi0.5 execute
  ee      endpose (xyz + wxyz + gripper per arm, 16-D) -> cuRobo plan_single per step, what our OpenWAM client executes
  ee_fb   same as ee with rmbench_ee_fallback_patch active (RMBENCH_EE_FALLBACK, default "screw,ik")
Success = RMBench's eval_success within step_lim (take_action stops counting there, as in evaluation).
Needs cuRobo (CUDA) for env setup, so it runs on a Pro5000 pod. get_obs() is never called, so nothing is rendered.

  python rmbench_exec_ceiling.py --out <dir> [--tasks a,b] [--episodes 5] [--modes qpos,ee,ee_fb]
Writes <out>/ceiling.jsonl (one line per run) and prints a summary table at the end.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rmbench_smoke import build_args, load_eval_module  # noqa: E402

TASKS = "battery_try,blocks_ranking_try,cover_blocks,press_button,put_back_block,rearrange_blocks,swap_T,swap_blocks"


def load_actions(h5_path: Path, mode: str):
    import h5py
    import numpy as np

    with h5py.File(h5_path, "r") as f:
        if mode == "qpos":
            return np.asarray(f["joint_action/vector"], dtype=np.float64)
        parts = [f["endpose/left_endpose"][:], f["endpose/left_gripper"][:][:, None],
                 f["endpose/right_endpose"][:], f["endpose/right_gripper"][:][:, None]]
        return np.concatenate(parts, axis=1).astype(np.float64)


def run_one(mod, root: Path, task: str, seed: int, h5: Path, mode: str, fb_steps: str) -> dict:
    import rmbench_ee_fallback_patch as fb

    os.environ["RMBENCH_EE_FALLBACK"] = fb_steps if mode == "ee_fb" else "none"
    fb.dump_stats()  # reset the per-run counters
    acts = load_actions(h5, mode)
    args = build_args(mod, root, task)
    args["eval_mode"] = True
    env = mod.class_decorator(task)
    r = {"task": task, "seed": seed, "episode_file": h5.name, "mode": mode, "demo_len": int(acts.shape[0])}
    t0 = time.time()
    try:
        env.setup_demo(now_ep_num=0, seed=seed, is_test=True, **args)
        r["step_lim"] = int(env.step_lim)
        for t in range(1, acts.shape[0]):
            env.take_action(acts[t], action_type="qpos" if mode == "qpos" else "ee")
            if env.eval_success or env.take_action_cnt >= env.step_lim:
                break
        r.update(success=bool(env.eval_success), steps=int(env.take_action_cnt))
    except Exception:  # noqa: BLE001 (UnStableError etc.)
        r.update(success=None, error=traceback.format_exc()[-1500:])
    finally:
        try:
            env.close_env()
        except Exception:  # noqa: BLE001
            pass
    r["seconds"] = round(time.time() - t0, 1)
    r["plan"] = fb.dump_stats(f"{task}:{seed}:{mode}")
    return r


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rmbench-root", default=os.environ.get("RMBENCH_ROOT", "/mnt/cpfs/workspace/RMBench"))
    ap.add_argument("--data-root", default="/mnt/cpfs/shared/datasets/rmbench/v1/data")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tasks", default=TASKS)
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--first-episode", type=int, default=0)
    ap.add_argument("--modes", default="qpos,ee,ee_fb")
    ap.add_argument("--fallback", default="screw,ik", help="RMBENCH_EE_FALLBACK steps for mode ee_fb")
    a = ap.parse_args()
    # The fallback patch must hook envs.robot.robot before RMBench imports it.
    os.environ.setdefault("RMBENCH_EE_FALLBACK", "none")
    import rmbench_ee_fallback_patch

    rmbench_ee_fallback_patch.install()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    root = Path(a.rmbench_root).resolve()
    data_root = Path(a.data_root)  # resolve before load_eval_module chdirs into RMBench
    mod = load_eval_module(root)
    rows = []
    with open(out / "ceiling.jsonl", "a", encoding="utf-8") as fout:
        for task in a.tasks.split(","):
            d = data_root / task / "demo_clean"
            seeds = [int(s) for s in (d / "seed.txt").read_text().split()]
            for ep in range(a.first_episode, a.first_episode + a.episodes):
                for mode in a.modes.split(","):
                    r = run_one(mod, root, task, seeds[ep], d / "data" / f"episode{ep}.hdf5", mode, a.fallback)
                    rows.append(r)
                    fout.write(json.dumps(r) + "\n")
                    fout.flush()
                    p = r["plan"]
                    print(f"[ceiling] {task} ep{ep} seed={seeds[ep]} {mode:5s} success={r.get('success')} "
                          f"steps={r.get('steps')}/{r['demo_len'] - 1} {r['seconds']}s "
                          f"curobo_fail L{p['left']['curobo_fail']}/{p['left']['calls']} R{p['right']['curobo_fail']}/{p['right']['calls']} "
                          f"fb_ok L{p['left']['screw_ok'] + p['left']['ik_ok']} R{p['right']['screw_ok'] + p['right']['ik_ok']}", flush=True)
    print("\n| task | mode | success | runs | cuRobo fail rate (per arm-step) |")
    print("| --- | --- | ---: | ---: | ---: |")
    for task in a.tasks.split(","):
        for mode in a.modes.split(","):
            rs = [r for r in rows if r["task"] == task and r["mode"] == mode]
            ok = sum(1 for r in rs if r.get("success"))
            calls = sum(r["plan"][arm]["calls"] for r in rs for arm in ("left", "right"))
            fails = sum(r["plan"][arm]["curobo_fail"] for r in rs for arm in ("left", "right"))
            rate = f"{100 * fails / calls:.1f}%" if calls else "-"
            print(f"| {task} | {mode} | {ok} | {len(rs)} | {rate} |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
