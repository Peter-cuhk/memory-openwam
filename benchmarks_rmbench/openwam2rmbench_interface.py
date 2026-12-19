"""RMBench policy module for a Memory-OpenWAM server: render only the frames the policy uses.

RMBench's main loop (``script/eval_policy.py``) calls ``TASK_ENV.get_obs()`` -- a 5-camera render,
~2 s on CPU lavapipe in a DLC pod -- before every ``eval()`` call, and OpenWAM's RoboTwin client
(``benchmarks/robotwin/openwam2robotwin_interface.py``) executes one action per call, so every
action costs a full render.

A Memory-OpenWAM server (``openwam.deploy.policy.WAMPolicy`` + ``EpisodeMemoryBuffer``) keeps only
every ``video_stride``-th control-step frame (4) in its episode memory and, with
``inference_horizon=16``, replans only on those kept steps; the image of the other steps is never
read. This module therefore executes ``RMBENCH_RENDER_EVERY`` (= ``video_stride`` = 4) actions per
``eval()`` call: the first with the freshly rendered observation, the next three with the same
camera images and a fresh proprio read straight from the robot (``get_arm_pose`` /
``get_*_gripper_val``, exactly what ``get_obs`` returns, no render). The server still gets one
request per executed action, so its control-step count, memory cadence and replans are unchanged,
and the kept frames (request 0, 4, 8, ...) are always freshly rendered ones.

Everything else (WebSocket client, prompt, 20-D eef <-> 16-D ee conversion, step-limit override)
is OpenWAM's RoboTwin client, imported unchanged. Use with ``--policy_name openwam2rmbench_interface``.
"""

from __future__ import annotations

import atexit
import json
import os
import subprocess
import time

import numpy as np
import openwam2robotwin_interface as _iface  # OpenWAM benchmarks/robotwin (on PYTHONPATH)

RENDER_EVERY = int(os.environ.get("RMBENCH_RENDER_EVERY", "4"))
if RENDER_EVERY < 1:
    raise ValueError(f"RMBENCH_RENDER_EVERY must be >= 1, got {RENDER_EVERY}")

get_model = _iface.get_model

# Optional per-action trace (debugging): RMBENCH_TRACE_FILE=<path.jsonl>. One line before and one after
# every take_action (server action, 16-D ee action, proprio sent), flushed immediately, so after a hard
# crash the last line says which call died. rmbench_trace_replay_policy.py replays such a trace.
_TRACE_PATH = os.environ.get("RMBENCH_TRACE_FILE", "").strip()
_trace_fh = None
_episode = -1
_t_last_return = None


# Model-view video (2026-10-02). RMBench records only ``third_view``: a far camera rendered for the video alone and
# not denoised (rt 8 spp, RMBENCH_CPU_DENOISE_THIRD_VIEW=0), so the videos look grainy. With RMBENCH_MODEL_VIEW_VIDEO=1
# (default) every episode also gets ``episode<N>_model_view.mp4`` next to RMBench's ``episode<N>.mp4``: head | left
# wrist | right wrist exactly as sent to the server (denoised), one frame per eval() call (every RENDER_EVERY steps) at
# 10 / RENDER_EVERY fps, i.e. the same playback speed as RMBench's 10 fps one-frame-per-step video. A failure here only
# disables the video, never the eval. The instruction sent to the server is printed once per episode (client.log).
_MV_ON = os.environ.get("RMBENCH_MODEL_VIEW_VIDEO", "1") == "1"
_mv_proc = None


def _mv_close() -> None:
    global _mv_proc
    if _mv_proc is not None:
        try:
            _mv_proc.stdin.close()
            _mv_proc.wait(timeout=120)
        except Exception:  # noqa: BLE001
            pass
        _mv_proc = None


atexit.register(_mv_close)


def _mv_frame(TASK_ENV, cams: dict) -> None:
    global _mv_proc, _MV_ON
    if not _MV_ON:
        return
    try:
        tiles = [np.asarray(c)[..., :3] for c in (cams.get("head"), cams.get("left"), cams.get("right")) if c is not None]
        if len({t.shape[0] for t in tiles}) != 1:
            tiles = tiles[:1]
        frame = np.ascontiguousarray(np.concatenate(tiles, axis=1), dtype=np.uint8)
        if _mv_proc is None:
            path = getattr(TASK_ENV, "eval_video_path", None)
            if path is None:  # RMBench video logging off
                _MV_ON = False
                return
            out = os.path.join(str(path), f"episode{TASK_ENV.test_num}_model_view.mp4")
            _mv_proc = subprocess.Popen(
                ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pixel_format", "rgb24",
                 "-video_size", f"{frame.shape[1]}x{frame.shape[0]}", "-framerate", f"{10 / RENDER_EVERY:g}",
                 "-i", "-", "-pix_fmt", "yuv420p", "-vcodec", "libx264", "-crf", "18", out],
                stdin=subprocess.PIPE)
        _mv_proc.stdin.write(frame.tobytes())
    except Exception as exc:  # noqa: BLE001
        print(f"[openwam2rmbench] model-view video disabled: {exc!r}", flush=True)
        _MV_ON = False
        _mv_close()


def _trace(**kw) -> None:
    global _trace_fh
    if not _TRACE_PATH:
        return
    if _trace_fh is None:
        _trace_fh = open(_TRACE_PATH, "a", buffering=1)
    kw["t"] = round(time.time(), 3)
    _trace_fh.write(json.dumps(kw) + "\n")
    _trace_fh.flush()


def _fl(x) -> list:
    return [round(float(v), 6) for v in np.asarray(x, dtype=np.float64).reshape(-1)]


def reset_model(model) -> None:
    global _episode, _t_last_return
    _episode += 1
    _t_last_return = None
    _trace(ev="reset", ep=_episode)
    _mv_close()
    _iface.reset_model(model)


def _proprio_now(TASK_ENV, model) -> np.ndarray:
    """Current proprio without rendering (same getters as ``Base_Task.get_obs``)."""
    robot = TASK_ENV.robot
    if model._action_type == "ee":
        endpose = {
            "left_endpose": TASK_ENV.get_arm_pose("left"),
            "right_endpose": TASK_ENV.get_arm_pose("right"),
            "left_gripper": robot.get_left_gripper_val(),
            "right_gripper": robot.get_right_gripper_val(),
        }
        return _iface._extract_proprio(model, {"endpose": endpose})
    vector = np.array(robot.get_left_arm_jointState() + robot.get_right_arm_jointState())
    return _iface._extract_proprio(model, {"joint_action": {"vector": vector}})


def eval(TASK_ENV, model, observation: dict) -> None:
    global _t_last_return
    if _TRACE_PATH:  # time since the last eval() returned ~= the main loop's get_obs() render
        _trace(ev="obs", ep=_episode, cnt=int(TASK_ENV.take_action_cnt),
               dt_obs=None if _t_last_return is None else round(time.time() - _t_last_return, 3))
    _iface._apply_step_lim_override(TASK_ENV)
    instruction = str(TASK_ENV.get_instruction())
    if int(TASK_ENV.take_action_cnt) == 0:
        print(f"[openwam2rmbench] episode {getattr(TASK_ENV, 'test_num', '?')} instruction: {instruction}", flush=True)
    obs = observation["observation"]
    cams = {
        "head": obs["head_camera"]["rgb"],
        "left": obs.get("left_camera", {}).get("rgb"),
        "right": obs.get("right_camera", {}).get("rgb"),
    }
    _mv_frame(TASK_ENV, cams)
    for k in range(RENDER_EVERY):
        if k > 0 and (TASK_ENV.eval_success or TASK_ENV.take_action_cnt >= TASK_ENV.step_lim):
            break
        state = None
        if model._send_state:
            state = _iface._extract_proprio(model, observation) if k == 0 else _proprio_now(TASK_ENV, model)
        raw = model.step({"cams": cams, "lang": instruction, "state": state})
        action = raw
        if model._action_type == "ee" and len(action) == 20:
            action = _iface.action_conversion.eef20d_to_ee16d(action)
        if _TRACE_PATH:
            _trace(ev="pre", ep=_episode, cnt=int(TASK_ENV.take_action_cnt), k=k, raw=_fl(raw), a=_fl(action),
                   state=None if state is None else _fl(state))
            t0 = time.time()
        TASK_ENV.take_action(action, action_type=model._action_type)
        if _TRACE_PATH:
            _trace(ev="post", ep=_episode, cnt=int(TASK_ENV.take_action_cnt), dt_act=round(time.time() - t0, 3),
                   succ=bool(TASK_ENV.eval_success))
    if TASK_ENV.eval_success or TASK_ENV.take_action_cnt >= TASK_ENV.step_lim:
        _mv_close()  # episode over: finish the file now (the process may not exit cleanly after the last one)
    _t_last_return = time.time()
