"""Fallback for RMBench ``take_action(action_type="ee")`` when cuRobo planning fails, without editing RMBench.

Why: with ee actions RMBench plans every step with cuRobo ``plan_single`` (``Robot.left/right_plan_path``).
When that fails, ``Base_Task.take_action`` silently leaves the arm where it is for 50 sub-steps (only the
gripper moves). A policy that keeps asking for a slightly unreachable / table-touching pose then stalls until
step_lim (step 1000 trace: blocks_ranking_try right arm frozen on 26% of its steps, runs up to 255 steps).
qpos policies (MemoryWAM, Mem-0, pi0.5) go through TOPP and never hit this.

What it does (installed by ``sitecustomize.py`` whenever ``RMBENCH_EE_FALLBACK`` is set; an import hook on
``envs.robot.robot``): wraps ``Robot.left_plan_path`` / ``right_plan_path``. If cuRobo's result is not Success it
tries, in order, the steps named in ``RMBENCH_EE_FALLBACK`` (comma list, read at every call):
  screw  mplib ``plan_screw`` to the same end-link pose (straight-line, collision-checked against the scene
         after ``update_from_simulation``), with RMBench's own 2500-step cap;
  ik     mplib ``IK`` (closest collision-free solution) + ``TOPP`` of [current arm qpos, IK arm qpos], i.e. the
         same path the qpos branch of ``take_action`` executes.
The result has the keys ``take_action`` uses (status / position / velocity); if every step fails the original
cuRobo result is returned (arm holds, as upstream).

Counters: ``STATS[arm]`` = calls / curobo_fail / screw_ok / ik_ok / still_fail (the stall statistics are useful even with
``RMBENCH_EE_FALLBACK=none``). ``dump_stats()`` returns them since the previous call; with ``RMBENCH_EE_STATS_FILE``
set it also appends a JSON line there, and does so once more at interpreter exit.
Works with both planner layouts: the wrapper sits on ``Robot.left/right_plan_path`` (so it also sees results that come
back from the per-arm cuRobo subprocesses aloha-agilex uses) and the fallback runs on the in-process mplib planners.
"""
from __future__ import annotations

import importlib.abc
import json
import os
import sys

STATS: dict = {arm: dict(calls=0, curobo_fail=0, screw_ok=0, ik_ok=0, still_fail=0) for arm in ("left", "right")}
_LAST_DUMP: dict = {arm: dict(v) for arm, v in STATS.items()}


def _steps() -> list[str]:
    raw = os.environ.get("RMBENCH_EE_FALLBACK", "none").strip().lower()
    return [s for s in raw.replace("+", ",").split(",") if s in ("screw", "ik")]


def fallback(robot, arm: str, target_pose, res: dict) -> dict:
    st = STATS[arm]
    st["calls"] += 1
    if res.get("status") == "Success":
        return res
    st["curobo_fail"] += 1
    steps = _steps()
    if not steps:
        st["still_fail"] += 1
        return res
    import mplib
    import numpy as np

    wrapper = robot.left_mplib_planner if arm == "left" else robot.right_mplib_planner  # RMBench MplibPlanner
    entity = robot.left_entity if arm == "left" else robot.right_entity
    planner = wrapper.planner  # mplib SapienPlanner (scene-aware) or mplib.Planner
    now_qpos = np.asarray(entity.get_qpos(), dtype=np.float64)
    tp = robot._trans_from_gripper_to_endlink(target_pose, arm_tag=arm)  # sapien.Pose of the end link, world frame
    goal = mplib.Pose(p=np.asarray(tp.p, dtype=np.float64), q=np.asarray(tp.q, dtype=np.float64))
    if hasattr(planner, "update_from_simulation"):
        try:
            planner.update_from_simulation()
        except Exception:  # noqa: BLE001 (stale world is still better than no fallback)
            pass
    for step in steps:
        try:
            if step == "screw":
                r = planner.plan_screw(goal, now_qpos, time_step=1 / 250)
                n = 0 if r.get("status") != "Success" else int(np.asarray(r["position"]).shape[0])
                if 0 < n <= wrapper.plan_step_lim:
                    st["screw_ok"] += 1
                    return {"status": "Success", "position": np.asarray(r["position"]), "velocity": np.asarray(r["velocity"])}
            elif step == "ik":
                status, q = planner.IK(goal, now_qpos, return_closest=True)
                if status == "Success" and q is not None:
                    idx = np.asarray(planner.move_group_joint_indices)
                    path = np.vstack([now_qpos[idx], np.asarray(q, dtype=np.float64)[idx]])
                    _, pos, vel, _, _ = wrapper.TOPP(path, 1 / 250)
                    if 0 < pos.shape[0] <= wrapper.plan_step_lim:
                        st["ik_ok"] += 1
                        return {"status": "Success", "position": np.asarray(pos), "velocity": np.asarray(vel)}
        except Exception:  # noqa: BLE001 (TOPP / IK raise on degenerate input: try the next step)
            continue
    st["still_fail"] += 1
    return res


def dump_stats(tag: str = "") -> dict:
    """Counters since the previous dump; appended to RMBENCH_EE_STATS_FILE when set."""
    delta = {arm: {k: STATS[arm][k] - _LAST_DUMP[arm][k] for k in STATS[arm]} for arm in STATS}
    for arm in STATS:
        _LAST_DUMP[arm] = dict(STATS[arm])
    path = os.environ.get("RMBENCH_EE_STATS_FILE")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"tag": tag, "fallback": os.environ.get("RMBENCH_EE_FALLBACK", "none"), **delta}) + "\n")
    return delta


def _patch_robot(module) -> None:
    cls = module.Robot
    if getattr(cls, "_ee_fallback_patched", False):
        return
    orig_left, orig_right = cls.left_plan_path, cls.right_plan_path

    def left_plan_path(self, target_pose, *a, **k):
        return fallback(self, "left", target_pose, orig_left(self, target_pose, *a, **k))

    def right_plan_path(self, target_pose, *a, **k):
        return fallback(self, "right", target_pose, orig_right(self, target_pose, *a, **k))

    cls.left_plan_path, cls.right_plan_path = left_plan_path, right_plan_path
    cls._ee_fallback_patched = True


# Only envs.robot.robot: rmbench_render_patch hooks envs._base_task / envs.camera.camera, and two finders on the
# same module would call each other's find_spec forever.
_PATCHERS = {"envs.robot.robot": _patch_robot}


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname not in _PATCHERS:
            return None
        for finder in sys.meta_path:
            if finder is self or not hasattr(finder, "find_spec"):
                continue
            spec = finder.find_spec(fullname, path, target)
            if spec is not None:
                break
        else:
            return None
        loader = spec.loader
        orig_exec = loader.exec_module
        patcher = _PATCHERS[fullname]

        def exec_module(module):
            orig_exec(module)
            patcher(module)

        loader.exec_module = exec_module
        return spec


def install() -> None:
    import atexit

    atexit.register(dump_stats, "atexit")
    for name, patcher in _PATCHERS.items():
        if name in sys.modules:
            patcher(sys.modules[name])
    if not any(isinstance(f, _Finder) for f in sys.meta_path):
        sys.meta_path.insert(0, _Finder())
