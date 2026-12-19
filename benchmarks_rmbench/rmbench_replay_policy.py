"""RMBench policy module that replays a demo_clean HDF5 episode (joint_action/vector, qpos actions).

Used by rmbench_smoke.py stage ``eval_replay``: run RMBench's official eval_policy() loop starting at
the demo's collection seed, so the expert filter passes and the replayed demo should be counted
as a success -> checks the loop's success accounting end to end.
Config: usr_args["replay_hdf5"] or env RMBENCH_REPLAY_HDF5.
"""
from __future__ import annotations

import os

import numpy as np


class ReplayModel:
    def __init__(self, path: str):
        import h5py

        with h5py.File(path, "r") as f:
            self.vec = np.asarray(f["joint_action/vector"], dtype=np.float64)
        self.t = 1


def get_model(usr_args):
    return ReplayModel(str(usr_args.get("replay_hdf5") or os.environ["RMBENCH_REPLAY_HDF5"]))


def reset_model(model):
    model.t = 1


def eval(TASK_ENV, model, observation):  # noqa: A001
    t = min(model.t, len(model.vec) - 1)
    TASK_ENV.take_action(model.vec[t], action_type="qpos")
    model.t += 1
