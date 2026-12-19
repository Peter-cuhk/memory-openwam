"""RMBench policy module (``--policy_name rmbench_trace_replay_policy``) that replays a trace written by
``openwam2rmbench_interface`` (``RMBENCH_TRACE_FILE``) without a policy server: debugging only.

The recorded *server* actions (20-D eef, key ``raw``) of episode ``RMBENCH_REPLAY_EPISODE`` (default 0)
are fed through the adapter's own ``eval()`` (same render cadence, same proprio reads, same 20-D -> 16-D
conversion), so a crash that depends only on the executed actions reproduces in ~1 min instead of
waiting for a 24 GB checkpoint to load. Run it on the same task / seed as the trace
(RMBench episodes are deterministic given seed + actions). When the trace is exhausted the episode is
ended (``take_action_cnt = step_lim``).
  env: RMBENCH_REPLAY_TRACE=<trace.jsonl> [RMBENCH_REPLAY_EPISODE=0] [RMBENCH_TRACE_FILE=<new trace>]
"""
from __future__ import annotations

import json
import os

import numpy as np
import openwam2rmbench_interface as _ad


class ReplayClient:
    """Stands in for OpenWAM's ModelClient: returns the recorded 20-D server actions in order."""

    _action_type = "ee"
    _send_state = True

    def __init__(self, path: str, episode: int):
        acts = {}
        with open(path) as f:
            for line in f:
                d = json.loads(line)
                if d.get("ev") == "pre" and d.get("ep") == episode:
                    acts[int(d["cnt"])] = np.asarray(d["raw"], dtype=np.float32)
        if not acts:
            raise ValueError(f"no 'pre' records for episode {episode} in {path}")
        self.actions = [acts[i] for i in sorted(acts)]
        self.i = 0
        print(f"[trace_replay] {len(self.actions)} actions from {path} (episode {episode})", flush=True)

    def step(self, example: dict) -> np.ndarray:
        a = self.actions[self.i]
        self.i += 1
        return a.copy()


def get_model(usr_args):
    return ReplayClient(os.environ["RMBENCH_REPLAY_TRACE"], int(os.environ.get("RMBENCH_REPLAY_EPISODE", "0")))


def reset_model(model):
    model.i = 0
    _ad._episode = 0
    _ad._trace(ev="reset", ep=0)


def eval(TASK_ENV, model, observation):  # noqa: A001 - RMBench's required name
    remaining = len(model.actions) - model.i
    if remaining <= 0:
        print(f"[trace_replay] trace exhausted at step {TASK_ENV.take_action_cnt}: no crash", flush=True)
        TASK_ENV.take_action_cnt = TASK_ENV.step_lim
        return
    # never let the adapter ask for more actions than recorded
    saved = _ad.RENDER_EVERY
    _ad.RENDER_EVERY = min(saved, remaining)
    try:
        _ad.eval(TASK_ENV, model, observation)
    finally:
        _ad.RENDER_EVERY = saved
