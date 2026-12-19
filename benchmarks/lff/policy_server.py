#!/usr/bin/env python
"""OpenWAM-α policy server for LFF Bench's VLA evaluator (agentic-robotics ``lffbench/scripts/vla_eval.py``).

Speaks the openpi websocket protocol, like ``ops/vla_sft_20261103/serve_pi05_lff.py``: on connect the server
sends a msgpack metadata dict; each request is a msgpack observation

  {"observation/image": (256,256,3) uint8, "observation/wrist_image": (256,256,3) uint8,
   "observation/state": (8,) float, "prompt": str}

and the reply is {"actions": (32, 7) float32} in LFF's action convention (OSC delta in [-1, 1], gripper +1 = close).
The evaluator executes the first ``--replan`` actions of each chunk.

Model side is exactly the training reader (``openwam.dataloader.lff``): the 384x320 L-shape canvas (image top,
wrist bottom-left, upright), state -> native_delta_eef10 proprio, and predicted EEF10 actions mapped back by
``eef10_to_lff_action7`` (rot6d -> axis-angle, gripper sign flipped back), clipped to [-1, 1].

  source scripts/env.sh; export PYTHONPATH=$PWD TMPDIR=/tmp
  python benchmarks/lff/policy_server.py --ckpt-dir <run>/training [--ckpt-name checkpoint_step_N.safetensors] --port 18000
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

logger = logging.getLogger("lff_policy_server")


# openpi's msgpack_numpy encoding (lffbench.vla._pack / _unpack)
def _pack(o):
    if isinstance(o, np.ndarray):
        return {b"__ndarray__": True, b"data": o.tobytes(), b"dtype": o.dtype.str, b"shape": o.shape}
    if isinstance(o, np.generic):
        return {b"__npgeneric__": True, b"data": o.item(), b"dtype": o.dtype.str}
    return o


def _unpack(o):
    if b"__ndarray__" in o:
        return np.ndarray(buffer=o[b"data"], dtype=np.dtype(o[b"dtype"]), shape=o[b"shape"])
    if b"__npgeneric__" in o:
        return np.dtype(o[b"dtype"]).type(o[b"data"])
    return o


class LFFPolicy:
    def __init__(self, *, ckpt_dir: str, ckpt_name: str | None, device: str, denoise_steps: int | None, seed: int,
                 compile_enabled: bool):
        from omegaconf import OmegaConf

        from openwam.deploy.engine import JointInferenceEngine
        from openwam.deploy.model_loader import load_from_checkpoint_dir
        from openwam.deploy.server import merge_deploy_cfg

        training_cfg, arch = load_from_checkpoint_dir(ckpt_dir, device=device, ckpt_name=ckpt_name)
        deploy_cfg = OmegaConf.load(PROJECT_ROOT / "configs" / "deploy.yaml")
        OmegaConf.update(deploy_cfg, "optimization.compile.enabled", bool(compile_enabled), merge=False)
        OmegaConf.update(deploy_cfg, "optimization.decode_video", False, merge=False)
        if denoise_steps is not None:
            OmegaConf.update(deploy_cfg, "inference.denoise_steps", int(denoise_steps), merge=False)
        self.cfg = merge_deploy_cfg(training_cfg, deploy_cfg)
        self.engine = JointInferenceEngine(cfg=self.cfg, architecture=arch)
        dl = training_cfg.dataloader
        if str(OmegaConf.select(dl, "type")) != "lff":
            raise ValueError(f"{ckpt_dir}: trained on dataloader.type={OmegaConf.select(dl, 'type')}, not lff")
        self.height = int(OmegaConf.select(dl, "height", default=384))
        self.width = int(OmegaConf.select(dl, "width", default=320))
        self.seed = int(seed)
        self.n_req = 0
        self.metadata = {"policy": "openwam-alpha-lff", "checkpoint": f"{ckpt_dir}/{ckpt_name or 'latest'}",
                         "denoise_steps": int(self.cfg.inference.denoise_steps), "action_horizon": 32}
        logger.info("LFF OpenWAM policy: %s", self.metadata)

    def canvas(self, image: np.ndarray, wrist: np.ndarray) -> Image.Image:
        from openwam.dataloader.lff import CAMERA_LAYOUT
        from openwam.dataloader.transforms.multiview import assemble_multiview_layout

        frames = {"image": Image.fromarray(np.ascontiguousarray(image, dtype=np.uint8)),
                  "wrist_image": Image.fromarray(np.ascontiguousarray(wrist, dtype=np.uint8))}
        return assemble_multiview_layout(frames, list(CAMERA_LAYOUT), self.height, self.width)

    def infer(self, obs: dict) -> np.ndarray:
        from openwam.dataloader.lff import eef10_to_lff_action7, lff_state8_to_eef10

        self.n_req += 1
        cond = {
            "prompt": str(obs["prompt"]),
            "first_frame_image": [self.canvas(obs["observation/image"], obs["observation/wrist_image"])],
            "proprio": lff_state8_to_eef10(np.asarray(obs["observation/state"], np.float32))[0],
            "seed": self.seed * 100000 + self.n_req,
        }
        actions = np.asarray(self.engine.generate(cond)["actions"], np.float32)
        if actions.ndim != 2 or actions.shape[-1] != 10:
            raise RuntimeError(f"expected (32, 10) EEF10 actions, got {actions.shape}")
        return np.clip(eef10_to_lff_action7(actions), -1.0, 1.0).astype(np.float32)


async def serve(policy: LFFPolicy, host: str, port: int) -> None:
    import websockets

    async def handler(ws):
        try:
            await ws.send(msgpack.packb(policy.metadata, default=_pack))
            await _loop(ws)
        except websockets.exceptions.ConnectionClosed:  # evaluator process exited without a close frame
            pass

    async def _loop(ws):
        async for msg in ws:
            t0 = time.time()
            try:
                obs = msgpack.unpackb(msg, object_hook=_unpack)
                actions = policy.infer(obs)
                await ws.send(msgpack.packb({"actions": actions, "server_timing": {"infer_s": time.time() - t0}}, default=_pack))
            except Exception:  # openpi sends the traceback as text; the client raises it
                import traceback

                logger.exception("request failed")
                await ws.send(traceback.format_exc())

    async with websockets.serve(handler, host, port, max_size=None, compression=None, ping_interval=None):
        print("POLICY READY", policy.metadata, flush=True)
        await asyncio.Future()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--ckpt-name", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--denoise-steps", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--compile", action="store_true", help="torch.compile (first request compiles for minutes)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18000)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    policy = LFFPolicy(ckpt_dir=a.ckpt_dir, ckpt_name=a.ckpt_name, device=a.device, denoise_steps=a.denoise_steps,
                       seed=a.seed, compile_enabled=a.compile)
    asyncio.run(serve(policy, a.host, a.port))


if __name__ == "__main__":
    main()
