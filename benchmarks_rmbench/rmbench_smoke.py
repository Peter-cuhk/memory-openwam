#!/usr/bin/env python3
"""RMBench simulator/evaluator smoke test (run after `source rmbench_env.sh`).

Stages (all results -> <out>/smoke_report.json, images -> <out>/frames/):
  info    : torch/CUDA/GPU, cuRobo, warp, sapien, mplib versions; SAPIEN render device (should be lavapipe)
  assets  : colleague's check_rmbench_eval_env._check_assets (read-only import) + import of all 9 task classes
  expert  : for each --expert-tasks: setup_demo(seed) -> get_obs() (render, save PNGs) -> play_once() (cuRobo
            planner + physics) -> plan_success & check_success(); first seed from 100000 whose expert succeeds
  eval    : RMBench's own script/eval_policy.py::eval_policy() with the dummy policy module
            (rmbench_dummy_policy, hold current pose) for --eval-episodes on each --eval-tasks, seed 0
            (st_seed=100000), i.e. the exact official loop incl. the expert-must-succeed filter
  eval_replay: official eval_policy() loop from the demo's collection seed with rmbench_replay_policy
            (replays the HDF5 qpos) -> the loop must count it as a success (1/1)
  replay  : replay a demo_clean HDF5 (joint_action/vector) through take_action(qpos) from the matching
            collection seed; checks that qpos actions + success detection reproduce the demo
  ee      : a few take_action(action_type='ee') calls holding the current end pose (cuRobo plan_path path)
  render  : per render mode (rt:32 / rt:8 / raster, see rmbench_render_patch.py) get_obs() time and PSNR of
            every camera vs demo HDF5 frame 0 of the same collection seed
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
import traceback
import types
from pathlib import Path

T_START = time.time()
REPORT: dict = {"stages": {}}


def log(msg: str) -> None:
    print(f"[smoke {time.time() - T_START:7.1f}s] {msg}", flush=True)


# ---------------------------------------------------------------- CUDA / cuRobo prewarm (before SAPIEN)
def prewarm() -> dict:
    import torch
    info = {"torch": torch.__version__, "torch_cuda": torch.version.cuda, "cuda_available": torch.cuda.is_available()}
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
        info["capability"] = "sm_%d%d" % torch.cuda.get_device_capability(0)
        info["arch_list"] = torch.cuda.get_arch_list()
        a = torch.randn(512, 512, device="cuda")
        info["matmul_ok"] = bool(torch.isfinite(a @ a).all().item())
        from curobo.wrap.reacher.motion_gen import MotionGen  # noqa: F401  (OpenWAM: init CUDA before SAPIEN)
    import warp as wp
    info["warp"] = wp.__version__
    if not hasattr(wp, "torch"):  # cuRobo 0.7.8 calls wp.torch.* (OpenWAM compat shim)
        wp.torch = types.SimpleNamespace(**{n: getattr(wp, n, None) for n in (
            "from_torch", "to_torch", "dtype_from_torch", "dtype_to_torch", "device_from_torch",
            "device_to_torch", "stream_from_torch", "stream_to_torch")})
        info["warp_torch_shim"] = True
    import curobo
    info["curobo_path"] = os.path.dirname(curobo.__file__)
    return info


def render_info() -> dict:
    import mplib
    import sapien
    info = {"sapien": sapien.__version__, "mplib": getattr(mplib, "__version__", "?"),
            "VK_ICD_FILENAMES": os.environ.get("VK_ICD_FILENAMES")}
    try:
        info["render_device_summary"] = sapien.render.get_device_summary()
    except Exception as exc:  # noqa: BLE001
        info["render_device_summary_error"] = repr(exc)
    return info


# ---------------------------------------------------------------- RMBench plumbing
def load_eval_module(root: Path):
    os.chdir(root)
    for p in (str(root), str(root / "script"), str(root / "policy"), str(root / "description/utils")):
        if p not in sys.path:
            sys.path.insert(0, p)
    spec = importlib.util.spec_from_file_location("rmbench_eval_policy", root / "script/eval_policy.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_args(mod, root: Path, task_name: str, task_config: str = "demo_clean") -> dict:
    """Replicates script/eval_policy.py::main() argument assembly."""
    import yaml
    with open(root / f"task_config/{task_config}.yml", encoding="utf-8") as f:
        args = yaml.safe_load(f)
    args.update(task_name=task_name, task_config=task_config, ckpt_setting="smoke")
    with open(root / "task_config/_embodiment_config.yml", encoding="utf-8") as f:
        emb_types = yaml.safe_load(f)
    with open(root / "task_config/_camera_config.yml", encoding="utf-8") as f:
        cams = yaml.safe_load(f)
    head = args["camera"]["head_camera_type"]
    args["head_camera_h"], args["head_camera_w"] = cams[head]["h"], cams[head]["w"]
    emb = args["embodiment"]
    assert len(emb) == 1
    robot_file = emb_types[emb[0]]["file_path"]
    args["left_robot_file"] = args["right_robot_file"] = robot_file
    args["dual_arm_embodied"] = True
    args["left_embodiment_config"] = mod.get_embodiment_config(robot_file)
    args["right_embodiment_config"] = mod.get_embodiment_config(robot_file)
    args["eval_video_log"] = False
    args["render_freq"] = 0
    return args


def save_frames(obs: dict, out: Path, tag: str) -> dict:
    import imageio.v2 as imageio
    import numpy as np
    out.mkdir(parents=True, exist_ok=True)
    shapes = {}
    for cam, d in obs.get("observation", {}).items():
        if "rgb" in d:
            imageio.imwrite(out / f"{tag}_{cam}.png", np.asarray(d["rgb"]))
            shapes[cam] = list(d["rgb"].shape)
    if "third_view_rgb" in obs:
        imageio.imwrite(out / f"{tag}_third_view.png", obs["third_view_rgb"])
        shapes["third_view"] = list(obs["third_view_rgb"].shape)
    return shapes


# ---------------------------------------------------------------- stages
def stage_expert(mod, root, tasks, out, max_seeds=6) -> dict:
    import numpy as np
    res = {}
    for task in tasks:
        r = {"attempts": []}
        args = build_args(mod, root, task)
        args["eval_mode"] = True
        env = mod.class_decorator(task)
        for seed in range(100000, 100000 + max_seeds):
            a = {"seed": seed}
            try:
                t0 = time.time()
                env.setup_demo(now_ep_num=0, seed=seed, is_test=True, **args)
                a["setup_s"] = round(time.time() - t0, 2)
                t0 = time.time()
                obs = env.get_obs()
                a["get_obs_s"] = round(time.time() - t0, 3)
                if not r.get("frames"):
                    r["frames"] = save_frames(obs, out / "frames", f"{task}_seed{seed}_init")
                    r["obs_keys"] = sorted(obs.keys())
                    r["joint_vector_dim"] = int(np.asarray(obs["joint_action"]["vector"]).shape[0])
                    r["endpose"] = {k: (np.asarray(v).tolist() if np.ndim(v) else float(v)) for k, v in obs["endpose"].items()}
                    r["step_lim"] = env.step_lim
                t0 = time.time()
                info = env.play_once()
                a["play_once_s"] = round(time.time() - t0, 2)
                a["plan_success"] = bool(env.plan_success)
                a["check_success"] = bool(env.check_success())
                a["info"] = info.get("info") if isinstance(info, dict) else None
                obs = env.get_obs()
                save_frames(obs, out / "frames", f"{task}_seed{seed}_expert_end")
                env.close_env()
            except Exception as exc:  # noqa: BLE001 (UnStableError etc.: skip seed like eval_policy does)
                a["error"] = f"{type(exc).__name__}: {exc}"
                a["traceback"] = traceback.format_exc()[-2000:]
                try:
                    env.close_env()
                except Exception:  # noqa: BLE001
                    pass
            r["attempts"].append(a)
            log(f"expert {task} seed={seed} {json.dumps({k: v for k, v in a.items() if k not in ('traceback', 'info')})}")
            if "traceback" in a and len(r["attempts"]) == 1:
                print(a["traceback"], flush=True)
            if a.get("plan_success") and a.get("check_success"):
                r["expert_success_seed"] = seed
                break
        res[task] = r
    return res


def stage_eval(mod, root, tasks, episodes, dummy_mode) -> dict:
    import rmbench_dummy_policy as dummy
    res = {}
    for task in tasks:
        args = build_args(mod, root, task)
        args["policy_name"] = "rmbench_dummy_policy"
        env = mod.class_decorator(task)
        model = dummy.get_model({"dummy_mode": dummy_mode})
        episodes_log = []
        orig_reset = dummy.reset_model
        orig_close = env.close_env
        orig_play = env.play_once
        state = {"t_ep": None, "t_expert": 0.0}

        def reset_hook(m):
            state["t_ep"] = time.time()
            m.actions = 0
            orig_reset(m)

        def play_hook(*a, **k):
            t0 = time.time()
            try:
                return orig_play(*a, **k)
            finally:
                state["t_expert"] += time.time() - t0

        def close_hook(*a, **k):
            if state["t_ep"] is not None:
                episodes_log.append({
                    "rollout_s": round(time.time() - state["t_ep"], 1),
                    "take_action_cnt": int(env.take_action_cnt), "step_lim": env.step_lim,
                    "eval_success": bool(env.eval_success), "actions": model.actions,
                    "instruction": str(env.get_instruction()),
                })
                log(f"eval {task} episode {json.dumps(episodes_log[-1])}")
                state["t_ep"] = None
            return orig_close(*a, **k)

        dummy.reset_model = reset_hook
        env.play_once = play_hook
        env.close_env = close_hook
        t0 = time.time()
        try:
            st_seed, suc, _ = mod.eval_policy(task, env, args, model, 100000, test_num=episodes,
                                             video_size=None, instruction_type="unseen")
            err = None
        except Exception as exc:  # noqa: BLE001
            st_seed, suc, err = None, None, traceback.format_exc()[-3000:]
        finally:
            dummy.reset_model = orig_reset
        total = time.time() - t0
        res[task] = {
            "episodes": episodes_log, "successes": suc, "next_seed": st_seed, "total_s": round(total, 1),
            "expert_filter_s": round(state["t_expert"], 1), "dummy_mode": dummy_mode,
            "mean_take_action_s": round(model.t_action / max(model.actions_total, 1), 3),
            "mean_get_obs_s": round(model.t_obs / max(model.actions_total, 1), 3),
            "t_action_total_s": round(model.t_action, 1), "t_get_obs_total_s": round(model.t_obs, 1),
            "obs_summary": model.obs_summary, "error": err,
        }
        log(f"eval {task} done: successes={suc} total={total:.1f}s expert_filter={state['t_expert']:.1f}s err={bool(err)}")
    return res


def stage_eval_replay(mod, root, task, data_root: Path, episode: int) -> dict:
    """Official eval_policy() loop from the demo's collection seed with rmbench_replay_policy."""
    import rmbench_replay_policy as rp
    d = data_root / task / "demo_clean"
    seed = [int(s) for s in (d / "seed.txt").read_text().split()][episode]
    os.environ["RMBENCH_REPLAY_HDF5"] = str(d / "data" / f"episode{episode}.hdf5")
    saved_spp = os.environ.get("RMBENCH_RT_SPP")
    os.environ["RMBENCH_RT_SPP"] = "1"  # image quality is irrelevant for a replay; keep it fast
    args = build_args(mod, root, task)
    args["policy_name"] = "rmbench_replay_policy"
    env = mod.class_decorator(task)
    model = rp.get_model({})
    t0 = time.time()
    st_seed, suc, _ = mod.eval_policy(task, env, args, model, seed, test_num=1, video_size=None,
                                     instruction_type="unseen")
    if saved_spp is None:
        os.environ.pop("RMBENCH_RT_SPP", None)
    else:
        os.environ["RMBENCH_RT_SPP"] = saved_spp
    r = {"task": task, "seed": seed, "successes": int(suc), "test_num": 1, "steps_replayed": model.t - 1,
         "wall_s": round(time.time() - t0, 1)}
    log(f"eval_replay {r}")
    return r


def stage_replay(mod, root, task, data_root: Path, episode: int, out: Path) -> dict:
    import h5py
    import numpy as np
    d = data_root / task / "demo_clean"
    seeds = [int(s) for s in (d / "seed.txt").read_text().split()]
    h5 = d / "data" / f"episode{episode}.hdf5"
    with h5py.File(h5, "r") as f:
        keys = []
        f.visit(keys.append)
        vec = np.asarray(f["joint_action/vector"])
        info = {"hdf5": str(h5), "hdf5_keys": keys[:60], "frames": int(vec.shape[0]), "dim": int(vec.shape[1])}
        for cam in ("head_camera", "left_camera", "right_camera", "front_camera"):
            k = f"observation/{cam}/rgb"
            if k in f:
                info[f"{cam}_rgb"] = [list(f[k].shape), str(f[k].dtype)]
    seed = seeds[episode]
    info["seed"] = seed
    args = build_args(mod, root, task)
    args["eval_mode"] = True
    env = mod.class_decorator(task)
    t0 = time.time()
    env.setup_demo(now_ep_num=0, seed=seed, is_test=True, **args)
    info["step_lim"] = env.step_lim
    save_frames(env.get_obs(), out / "frames", f"{task}_replay_seed{seed}_init")
    for t in range(1, vec.shape[0]):
        env.take_action(vec[t], action_type="qpos")
        if env.eval_success:
            break
    info.update(replay_s=round(time.time() - t0, 1), take_action_cnt=int(env.take_action_cnt),
                eval_success=bool(env.eval_success))
    save_frames(env.get_obs(), out / "frames", f"{task}_replay_seed{seed}_end")
    env.close_env()
    log(f"replay {task} ep{episode} seed={seed}: success={info['eval_success']} steps={info['take_action_cnt']}/{vec.shape[0]-1} {info['replay_s']}s")
    return info


def stage_render(mod, root, task, data_root: Path, episode: int, out: Path, modes: list[str]) -> dict:
    """Per render mode: get_obs() wall time on a real scene + PSNR of each camera vs the demo HDF5
    frame 0 of the same collection seed (demo frames were rendered with rt/32spp/OIDN on a GPU)."""
    import cv2
    import h5py
    import numpy as np
    d = data_root / task / "demo_clean"
    seed = [int(s) for s in (d / "seed.txt").read_text().split()][episode]
    ref = {}
    with h5py.File(d / "data" / f"episode{episode}.hdf5", "r") as f:
        for cam in ("head_camera", "front_camera", "left_camera", "right_camera"):
            buf = np.frombuffer(f[f"observation/{cam}/rgb"][0], dtype=np.uint8)
            # pkl2hdf5 does cv2.imencode(".jpg", rgb) on RGB arrays, so cv2.imdecode gives RGB back
            ref[cam] = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    import imageio.v2 as imageio
    (out / "frames").mkdir(parents=True, exist_ok=True)
    for cam, img in ref.items():
        imageio.imwrite(out / "frames" / f"render_{task}_seed{seed}_DEMO_{cam}.png", img)
    res = {"task": task, "seed": seed}
    saved = {k: os.environ.get(k) for k in ("RMBENCH_RENDER", "RMBENCH_RT_SPP", "RMBENCH_RT_DENOISER",
                                             "RMBENCH_CPU_DENOISE")}
    for spec in modes:  # e.g. "rt:32", "rt:4:oidn" (CPU OIDN post-denoise), "raster"
        parts = spec.split(":")
        os.environ["RMBENCH_RENDER"] = parts[0]
        if len(parts) > 1:
            os.environ["RMBENCH_RT_SPP"] = parts[1]
        os.environ["RMBENCH_CPU_DENOISE"] = "1" if (len(parts) > 2 and parts[2] == "oidn") else "0"
        args = build_args(mod, root, task)
        args["eval_mode"] = True
        env = mod.class_decorator(task)
        env.setup_demo(now_ep_num=0, seed=seed, is_test=True, **args)
        times = []
        for _ in range(3):
            t0 = time.time()
            obs = env.get_obs()
            times.append(time.time() - t0)
        t0 = time.time()
        for _ in range(20):
            env._update_render()
        upd = (time.time() - t0) / 20
        r = {"get_obs_s": [round(t, 3) for t in times], "update_render_s": round(upd, 4)}
        for cam, img in ref.items():
            sim = np.asarray(obs["observation"][cam]["rgb"])
            mse = float(np.mean((sim.astype(np.float64) - img.astype(np.float64)) ** 2))
            r[f"psnr_{cam}"] = round(10 * np.log10(255.0 ** 2 / max(mse, 1e-9)), 2)
        save_frames(obs, out / "frames", f"render_{task}_seed{seed}_{spec.replace(':', '')}")
        env.close_env()
        res[spec] = r
        log(f"render {task} {spec}: {r}")
    for k, v in saved.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    return res


def stage_ee(mod, root, task, n_steps=5) -> dict:
    import numpy as np
    args = build_args(mod, root, task)
    args["eval_mode"] = True
    env = mod.class_decorator(task)
    env.setup_demo(now_ep_num=0, seed=100000, is_test=True, **args)
    times, drift = [], []
    obs = env.get_obs()
    ep0 = obs["endpose"]
    for _ in range(n_steps):
        ep = obs["endpose"]
        action = np.concatenate([np.asarray(ep["left_endpose"]), [ep["left_gripper"]],
                                 np.asarray(ep["right_endpose"]), [ep["right_gripper"]]])
        t0 = time.time()
        env.take_action(action, action_type="ee")
        times.append(round(time.time() - t0, 3))
        obs = env.get_obs()
    drift = float(np.abs(np.asarray(obs["endpose"]["left_endpose"])[:3] - np.asarray(ep0["left_endpose"])[:3]).max())
    env.close_env()
    r = {"take_action_ee_s": times, "left_xyz_drift_m": drift}
    log(f"ee {task}: {r}")
    return r


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rmbench-root", default=os.environ.get("RMBENCH_ROOT", "/mnt/cpfs/workspace/RMBench"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--stages", default="info,assets,render,expert,eval,eval_replay,replay,ee")
    ap.add_argument("--render-modes", default="rt:32,rt:8:oidn,rt:4:oidn")
    ap.add_argument("--expert-tasks", default="press_button,put_back_block,swap_T")
    ap.add_argument("--eval-tasks", default="put_back_block")
    ap.add_argument("--eval-episodes", type=int, default=1)
    ap.add_argument("--dummy-mode", default="hold_qpos")
    ap.add_argument("--replay-task", default="battery_try")
    ap.add_argument("--replay-episode", type=int, default=0)
    ap.add_argument("--data-root", default="/mnt/cpfs/shared/datasets/rmbench/v1/data")
    ap.add_argument("--ee-task", default="put_back_block")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    root = Path(a.rmbench_root).resolve()
    stages = a.stages.split(",")

    def run(name, fn):
        t0 = time.time()
        try:
            REPORT["stages"][name] = {"ok": True, "result": fn()}
        except Exception as exc:  # noqa: BLE001
            REPORT["stages"][name] = {"ok": False, "error": f"{type(exc).__name__}: {exc}",
                                      "traceback": traceback.format_exc()[-4000:]}
            log(f"STAGE {name} FAILED: {exc}\n{traceback.format_exc()}")
        REPORT["stages"][name]["seconds"] = round(time.time() - t0, 1)
        (out / "smoke_report.json").write_text(json.dumps(REPORT, indent=2, default=str))
        log(f"stage {name}: ok={REPORT['stages'][name]['ok']} ({REPORT['stages'][name]['seconds']}s)")

    run("prewarm", prewarm)
    if "info" in stages:
        run("render_info", render_info)
    mod_holder = {}

    def _load():
        mod_holder["m"] = load_eval_module(root)
        return {"cwd": os.getcwd()}
    run("load_eval_module", _load)
    mod = mod_holder.get("m")
    if mod is None:
        return 1
    if "assets" in stages:
        def _assets():
            spec = importlib.util.spec_from_file_location(
                "chk", "/mnt/cpfs/workspace/coco_pretrain_memory/memory_causal_wan/tools/check_rmbench_eval_env.py")
            chk = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(chk)
            chk._check_assets(root)
            for t in chk.RMBENCH_TASKS:
                m = importlib.import_module(f"envs.{t}")
                assert hasattr(m, t), t
            return {"assets": "ok", "tasks_imported": list(chk.RMBENCH_TASKS)}
        run("assets", _assets)
    if "render" in stages:
        run("render", lambda: stage_render(mod, root, a.replay_task, Path(a.data_root), a.replay_episode, out,
                                           a.render_modes.split(",")))
    if "expert" in stages:
        run("expert", lambda: stage_expert(mod, root, a.expert_tasks.split(","), out))
    if "eval" in stages:
        run("eval", lambda: stage_eval(mod, root, a.eval_tasks.split(","), a.eval_episodes, a.dummy_mode))
    if "eval_replay" in stages:
        run("eval_replay", lambda: stage_eval_replay(mod, root, a.replay_task, Path(a.data_root), a.replay_episode))
    if "replay" in stages:
        run("replay", lambda: stage_replay(mod, root, a.replay_task, Path(a.data_root), a.replay_episode, out))
    if "ee" in stages:
        run("ee", lambda: stage_ee(mod, root, a.ee_task))
    ok = all(v["ok"] for v in REPORT["stages"].values())
    REPORT["all_ok"] = ok
    REPORT["total_s"] = round(time.time() - T_START, 1)
    (out / "smoke_report.json").write_text(json.dumps(REPORT, indent=2, default=str))
    log(f"SMOKE_DONE all_ok={ok} report={out / 'smoke_report.json'}")
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
