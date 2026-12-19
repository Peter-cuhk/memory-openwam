#!/usr/bin/env python3
"""Minimal stand-in for the OpenWAM policy server (same WebSocket wire protocol), for testing the
OpenWAM RoboTwin client (benchmarks/robotwin/openwam2robotwin_interface.py) against RMBench
without a checkpoint or GPU.

Protocol (mirrors OpenWAM benchmarks/utils/transport.py):
  {"type": "ping"}  -> {"type": "pong"}
  {"type": "reset"} -> {"type": "reset_ack"}
  {"type": "obs", "images": {head_camera, left_wrist_camera, right_wrist_camera: b64 PNG},
   "prompt": str, "state": [..]}  -> {"type": "action", "action": [..], "step": n, "latency_ms": x}
Policy: "hold" = echo the received proprio state back as the action (qpos: 14-D joints;
ee: 20-D xyz+rot6d+grip per arm, which the client converts to RMBench's 16-D ee action).
Also records the first obs' image shapes and prompt to --log.

Run (rmbench env): python fake_openwam_server.py --port 8848 --log /tmp/fake_server.jsonl
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import time


def _img_shape(b64: str | None):
    if not b64:
        return None
    from PIL import Image
    im = Image.open(io.BytesIO(base64.b64decode(b64)))
    return [im.height, im.width, len(im.getbands())]


async def main_async(port: int, log_path: str | None) -> None:
    import websockets

    state = {"step": 0, "episodes": 0, "logged": False}
    logf = open(log_path, "a") if log_path else None

    async def handler(ws):
        async for raw in ws:
            t0 = time.perf_counter()
            msg = json.loads(raw)
            typ = msg.get("type")
            if typ == "ping":
                await ws.send(json.dumps({"type": "pong"}))
            elif typ == "reset":
                state["episodes"] += 1
                state["step"] = 0
                state["logged"] = False
                await ws.send(json.dumps({"type": "reset_ack"}))
            elif typ == "obs":
                st = msg.get("state") or []
                state["step"] += 1
                if logf and not state["logged"]:
                    state["logged"] = True
                    logf.write(json.dumps({
                        "episode": state["episodes"], "prompt": msg.get("prompt"), "state_dim": len(st),
                        "images": {k: _img_shape(v) for k, v in (msg.get("images") or {}).items()},
                        "payload_bytes": len(raw)}) + "\n")
                    logf.flush()
                await ws.send(json.dumps({"type": "action", "action": list(st), "step": state["step"],
                                          "latency_ms": round((time.perf_counter() - t0) * 1e3, 2)}))
            else:
                await ws.send(json.dumps({"type": "error", "code": "unknown_message_type", "message": str(typ)}))

    async with websockets.serve(handler, "0.0.0.0", port, max_size=None, ping_interval=None):
        print(f"[fake_openwam_server] listening on ws://0.0.0.0:{port}", flush=True)
        await asyncio.Future()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8848)
    ap.add_argument("--log", default=None)
    a = ap.parse_args()
    asyncio.run(main_async(a.port, a.log))


if __name__ == "__main__":
    main()
