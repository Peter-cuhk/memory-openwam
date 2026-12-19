#!/usr/bin/env python
"""WebSocket policy server for the librecov (LIBERO-Recover failure-history memory) checkpoints.

Protocol (msgpack over one websocket; numpy arrays as {"__nd__": True, dtype, shape, data}):

  {"cmd": "reset", "episode": str, "prompt": str, "seed": int}          -> {"ok": True}
  {"cmd": "observe", "frames": [[head, wrist], ...]}                      -> {"ok": True, "n_frames": int}
        History injection: stride-4 camera pairs written into the episode memory as ground-truth
        observations, no action is generated. Must come before the first "infer" of the episode.
  {"cmd": "infer", "frames": [[head, wrist], ...], "state8": (8,)}       -> {"actions": (32, 7), "ctx": int}
        ``frames`` = the stride-4 camera pairs since the previous request; the last one is the current
        observation (the first request of an episode sends only the current one). ``state8`` = LIBERO
        [eef xyz, axis-angle, q0, q1] at the current step.

Images are 256x256 uint8 in the training orientation (the client rotates the simulator's frames by 180
degrees). The server composes the same 384x320 L-shape canvas as ``LiberoRecoveryMemoryDataset``, converts
the proprio with ``libero_state8_to_eef10`` and maps the predicted native-delta EEF10 back to LIBERO's 7-D OSC
command (rot6d -> axis-angle, gripper open-scale -> env command with the sign flipped, clip to [-1, 1]).

Memory layout matches training: canvases every 4 control steps s_0, s_1, ...; replans every 16 steps; at a
request with ``4c + 1`` canvases the context index is ``c`` and the current canvas closes latent ``c``.
The per-episode K/V stream (docs/07) writes one latent per completed chunk.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
import time
from pathlib import Path

import msgpack
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

logger = logging.getLogger("librecov_policy_server")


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


def eef10_to_libero7(actions: np.ndarray) -> np.ndarray:
    """Native-delta EEF10 ``[Δxyz, rot6d(Exp(Δaxis-angle)), open-scale]`` -> LIBERO env ``[Δxyz, Δaxis-angle, grip]``
    (env gripper +1 = close), as the official OpenWAM LIBERO client did (``native_eef10_to_libero7d``)."""
    from benchmarks.utils.action_conversion import rot6d_to_axis_angle

    a = np.asarray(actions, np.float32).reshape(-1, 10)
    rot = np.stack([rot6d_to_axis_angle(r) for r in a[:, 3:9]]).astype(np.float32)
    out = np.concatenate([a[:, :3], rot, -a[:, 9:10]], axis=1)
    return np.clip(out, -1.0, 1.0).astype(np.float32)


class LiberoRecoveryPolicy:
    def __init__(self, *, ckpt_dir: str, ckpt_name: str | None, device: str, denoise_steps: int | None, seed: int):
        import torch
        from omegaconf import OmegaConf

        from openwam.deploy.engine import JointInferenceEngine
        from openwam.deploy.memory_buffer import FRAMES_PER_LATENT
        from openwam.deploy.model_loader import load_from_checkpoint_dir
        from openwam.deploy.server import merge_deploy_cfg

        self._torch = torch
        training_cfg, arch = load_from_checkpoint_dir(ckpt_dir, device=device, ckpt_name=ckpt_name)
        deploy_cfg = OmegaConf.load(PROJECT_ROOT / "configs" / "deploy.yaml")
        OmegaConf.update(deploy_cfg, "optimization.compile.enabled", False, merge=False)
        OmegaConf.update(deploy_cfg, "optimization.decode_video", False, merge=False)
        if denoise_steps is not None:
            OmegaConf.update(deploy_cfg, "inference.denoise_steps", int(denoise_steps), merge=False)
        self.cfg = merge_deploy_cfg(training_cfg, deploy_cfg)
        self.engine = JointInferenceEngine(cfg=self.cfg, architecture=arch)
        dl = training_cfg.dataloader
        self.height = int(OmegaConf.select(dl, "height", default=384))
        self.width = int(OmegaConf.select(dl, "width", default=320))
        self.video_stride = int(OmegaConf.select(dl, "video_stride", default=4) or 4)
        self.memory_enabled = bool(getattr(arch, "memory_enabled", False))
        self.max_latents = int(arch.memory_cfg.max_latents) if self.memory_enabled else 0
        self.F = int(FRAMES_PER_LATENT)
        self.seed = int(seed)
        self.episode: dict | None = None
        self.ckpt = f"{ckpt_dir}/{ckpt_name or 'latest'}"
        logger.info("librecov policy: ckpt=%s/%s memory=%s max_latents=%d denoise_steps=%s",
                    ckpt_dir, ckpt_name or "latest", self.memory_enabled, self.max_latents, self.cfg.inference.denoise_steps)

    def canvas(self, head: np.ndarray, wrist: np.ndarray) -> Image.Image:
        from openwam.dataloader.transforms.multiview import assemble_multiview_layout

        h = Image.fromarray(np.ascontiguousarray(head, dtype=np.uint8))
        w = Image.fromarray(np.ascontiguousarray(wrist, dtype=np.uint8))
        return assemble_multiview_layout({"head": h, "wrist": w}, ["head", "wrist", None], self.height, self.width)

    def reset(self, episode: str, prompt: str, seed: int) -> None:
        self.episode = {"id": episode, "prompt": prompt, "seed": int(seed), "frames": [], "n_req": 0, "observed": 0}

    def observe(self, pairs) -> int:
        st = self.episode
        if st["n_req"]:
            raise RuntimeError("observe must come before the first infer of an episode")
        st["frames"].extend(self.canvas(h, w) for h, w in pairs)
        st["observed"] = len(st["frames"])
        return len(st["frames"])

    def _memory_stream(self, st: dict, c: int):
        from openwam.deploy.streaming_vae import StreamingVAEEncoder
        from openwam.model.architectures.utils.memory_stream import MemoryKVStream

        if "kv" not in st:
            st["kv"] = MemoryKVStream("streaming")
            st["vae"] = StreamingVAEEncoder(self.engine.architecture.video_backbone)
        kv, vae, F = st["kv"], st["vae"], self.F
        while len(kv.latents) <= c:
            k = len(kv.latents)
            chunk = st["frames"][:1] if k == 0 else st["frames"][1 + F * (k - 1) : 1 + F * k]
            kv.append_latent(vae.append(chunk))
        return kv

    def infer(self, pairs, state8) -> tuple[np.ndarray, int]:
        from openwam.dataloader.libero_recovery_memory import libero_state8_to_eef10
        from openwam.deploy.memory_buffer import memory_times_for

        st = self.episode
        new = [self.canvas(h, w) for h, w in pairs]
        if st["n_req"] == 0 and not st["frames"]:
            st["frames"] = new[-1:]
        else:
            st["frames"].extend(new)
        st["n_req"] += 1
        n = len(st["frames"])
        if (n - 1) % self.F:
            raise RuntimeError(f"{n} canvases is not 4c+1: requests must fall on latent boundaries")
        c = (n - 1) // self.F
        cond = {
            "prompt": st["prompt"],
            "first_frame_image": [st["frames"][-1]],
            "proprio": libero_state8_to_eef10(np.asarray(state8, np.float32))[0],
            "seed": st["seed"] * 1000 + st["n_req"],
        }
        if self.memory_enabled:
            cond.update(memory_stream=self._memory_stream(st, c), memory_times=memory_times_for(c, self.max_latents),
                        memory_context_index=c)
        actions = np.asarray(self.engine.generate(cond)["actions"], np.float32)
        if actions.ndim != 2 or actions.shape[-1] != 10:
            raise RuntimeError(f"expected (32, 10) EEF10 actions, got {actions.shape}")
        return eef10_to_libero7(actions), c


async def serve(policy: LiberoRecoveryPolicy, host: str, port: int) -> None:
    import websockets

    async def handler(ws):
        async for msg in ws:
            req = unpack(msg)
            t0 = time.time()
            try:
                cmd = req["cmd"]
                if cmd == "reset":
                    policy.reset(req["episode"], req["prompt"], req.get("seed", 0))
                    rep = {"ok": True, "memory": policy.memory_enabled}
                elif cmd == "observe":
                    rep = {"ok": True, "n_frames": policy.observe(req["frames"])}
                elif cmd == "infer":
                    acts, c = policy.infer(req["frames"], req["state8"])
                    rep = {"actions": acts, "ctx": c, "t": time.time() - t0}
                elif cmd == "ping":
                    rep = {"ok": True, "memory": policy.memory_enabled, "ckpt": policy.ckpt}
                else:
                    rep = {"error": f"unknown cmd {cmd!r}"}
            except Exception as e:  # report to the client instead of dropping the socket
                logger.exception("request failed")
                rep = {"error": repr(e)}
            await ws.send(pack(rep))

    async with websockets.serve(handler, host, port, max_size=2**28, ping_interval=None):
        logger.info("serving on ws://%s:%d", host, port)
        await asyncio.Future()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--ckpt-name", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--denoise-steps", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8871)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    policy = LiberoRecoveryPolicy(ckpt_dir=a.ckpt_dir, ckpt_name=a.ckpt_name, device=a.device,
                                  denoise_steps=a.denoise_steps, seed=a.seed)
    asyncio.run(serve(policy, a.host, a.port))


if __name__ == "__main__":
    main()
