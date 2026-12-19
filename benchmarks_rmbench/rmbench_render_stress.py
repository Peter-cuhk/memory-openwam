#!/usr/bin/env python3
"""Render-path stress test for the lavapipe SIGSEGV (docs/rmbench-eval-env.md §6 #17), debugging only.

Sets up one RMBench task at one seed, then loops: move both arms a little (joint drive targets + physics
sub-steps with ``_update_render`` after each, like ``take_action``) -> ``TASK_ENV.get_obs()`` (the same
5-camera render the eval loop does). Compare RMBENCH_SERIAL_RENDER=0 (upstream back-to-back take_picture)
with =1 (rmbench_render_patch serialisation); use RMBENCH_RT_SPP=1 to get many get_obs per minute.
Run with rmbench_env.sh sourced:
  python rmbench_render_stress.py --task swap_T --seed 100000 --iters 1500
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rmbench_smoke as sm  # noqa: E402  (prewarm / load_eval_module / build_args)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rmbench-root", default=os.environ.get("RMBENCH_ROOT", "/mnt/cpfs/workspace/RMBench"))
    ap.add_argument("--task", default="swap_T")
    ap.add_argument("--seed", type=int, default=100000)
    ap.add_argument("--iters", type=int, default=1500)
    ap.add_argument("--substeps", type=int, default=20)
    ap.add_argument("--amp", type=float, default=0.25, help="joint offset amplitude (rad)")
    ap.add_argument("--max-seconds", type=float, default=1500)
    a = ap.parse_args()
    import numpy as np

    print("[stress] prewarm", sm.prewarm(), flush=True)
    root = Path(a.rmbench_root).resolve()
    mod = sm.load_eval_module(root)
    args = sm.build_args(mod, root, a.task)
    env = mod.class_decorator(a.task)
    env.setup_demo(now_ep_num=0, seed=a.seed, is_test=True, **args)
    q0 = {"left": np.array(env.robot.get_left_arm_jointState()[:-1]),
          "right": np.array(env.robot.get_right_arm_jointState()[:-1])}
    print(f"[stress] task={a.task} seed={a.seed} serial={os.environ.get('RMBENCH_SERIAL_RENDER')} "
          f"spp={os.environ.get('RMBENCH_RT_SPP')} q0={q0}", flush=True)
    t0 = time.time()
    t_obs = 0.0
    for i in range(a.iters):
        for j, arm in enumerate(("left", "right")):
            tgt = q0[arm] + a.amp * np.sin(0.15 * i + np.arange(q0[arm].size) + 1.7 * j)
            env.robot.set_arm_joints(tgt, np.zeros_like(tgt), arm)
        for _ in range(a.substeps):
            env.scene.step()
            env._update_render()
        t1 = time.time()
        env.get_obs()
        t_obs += time.time() - t1
        if i % 50 == 0:
            print(f"[stress] iter {i} wall {time.time() - t0:.0f}s get_obs avg {t_obs / (i + 1):.3f}s", flush=True)
        if time.time() - t0 > a.max_seconds:
            break
    print(f"[stress] STRESS_DONE iters={i + 1} wall={time.time() - t0:.0f}s get_obs_avg={t_obs / (i + 1):.3f}s",
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
