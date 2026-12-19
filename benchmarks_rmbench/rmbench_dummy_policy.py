"""Trivial RMBench policy module (``--policy_name rmbench_dummy_policy``) for env smoke tests.

RMBench's script/eval_policy.py imports the policy module by name and calls
``get_model(usr_args)``, ``reset_model(model)`` once per episode and ``eval(TASK_ENV, model,
observation)`` in a loop until ``TASK_ENV.take_action_cnt >= TASK_ENV.step_lim`` or
``TASK_ENV.eval_success``. Each ``eval`` call must execute >= 1 ``TASK_ENV.take_action``.

Modes (usr_args["dummy_mode"] or env RMBENCH_DUMMY_MODE):
  hold_qpos : send the current 14-D joint vector back (action_type='qpos')        [default]
  hold_ee   : send the current 16-D end-effector pose + gripper back (action_type='ee', cuRobo plan)
Per-call timing is accumulated in the model object so the smoke script can report it.
"""
from __future__ import annotations

import os
import time

import numpy as np


class DummyModel:
    def __init__(self, mode: str, chunk: int = 1):
        self.mode = mode
        self.chunk = chunk
        self.calls = 0
        self.actions = 0
        self.actions_total = 0
        self.t_action = 0.0
        self.t_obs = 0.0
        self.episodes = 0
        self.obs_summary = None


def get_model(usr_args):
    mode = str(usr_args.get("dummy_mode") or os.environ.get("RMBENCH_DUMMY_MODE", "hold_qpos"))
    return DummyModel(mode, int(usr_args.get("dummy_chunk", 1)))


def reset_model(model):
    model.episodes += 1


def _summarize(observation):
    out = {}
    for cam, d in observation.get("observation", {}).items():
        out[cam] = {k: (list(v.shape), str(v.dtype)) if hasattr(v, "shape") else type(v).__name__ for k, v in d.items()}
    out["joint_action.vector"] = list(np.asarray(observation["joint_action"]["vector"]).shape)
    out["endpose.keys"] = sorted(observation.get("endpose", {}).keys())
    return out


def eval(TASK_ENV, model, observation):  # noqa: A001 - RMBench's required name
    if model.obs_summary is None:
        model.obs_summary = _summarize(observation)
    model.calls += 1
    for i in range(model.chunk):
        if i > 0:  # the eval loop already rendered the obs for the first action of the chunk
            t0 = time.perf_counter()
            observation = TASK_ENV.get_obs()
            model.t_obs += time.perf_counter() - t0
        t0 = time.perf_counter()
        if model.mode == "hold_ee":
            ep = observation["endpose"]
            action = np.concatenate([
                np.asarray(ep["left_endpose"], dtype=np.float64), [float(ep["left_gripper"])],
                np.asarray(ep["right_endpose"], dtype=np.float64), [float(ep["right_gripper"])],
            ])  # 16-D: [xyz, qw qx qy qz, grip] x2 (world frame, t3d wxyz quaternion)
            TASK_ENV.take_action(action, action_type="ee")
        else:
            action = np.asarray(observation["joint_action"]["vector"], dtype=np.float64)  # 14-D
            TASK_ENV.take_action(action, action_type="qpos")
        model.t_action += time.perf_counter() - t0
        model.actions += 1
        model.actions_total += 1
        if TASK_ENV.eval_success or TASK_ENV.take_action_cnt >= TASK_ENV.step_lim:
            return
