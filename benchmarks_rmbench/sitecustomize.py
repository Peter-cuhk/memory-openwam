# Auto-imported by Python when this directory is on PYTHONPATH (rmbench_env.sh puts it there).
# Installs the RMBench lavapipe render override (see rmbench_render_patch.py) when
# RMBENCH_RENDER_PATCH=1. Does not import sapien/torch; safe for every interpreter.
import os

if os.environ.get("RMBENCH_RENDER_PATCH", "0") == "1":
    try:
        import rmbench_render_patch

        rmbench_render_patch.install()
    except Exception as exc:  # never break interpreter start-up
        print(f"[sitecustomize] rmbench_render_patch not installed: {exc!r}")

# ee-action fallback for cuRobo planning failures (rmbench_ee_fallback_patch.py). Installed whenever
# RMBENCH_EE_FALLBACK is set (also "none": then it only counts cuRobo failures).
if "RMBENCH_EE_FALLBACK" in os.environ:
    try:
        import rmbench_ee_fallback_patch

        rmbench_ee_fallback_patch.install()
    except Exception as exc:  # never break interpreter start-up
        print(f"[sitecustomize] rmbench_ee_fallback_patch not installed: {exc!r}")

# No-CUDA hosts (PPU / CPU): stub cuRobo so RMBench envs build for qpos policies (rmbench_nocuda_patch.py).
# Must be in sitecustomize because RMBench runs the planners in spawned subprocesses.
if os.environ.get("RMBENCH_NO_CUDA", "0") == "1":
    try:
        import rmbench_nocuda_patch

        rmbench_nocuda_patch.install()
    except Exception as exc:  # never break interpreter start-up
        print(f"[sitecustomize] rmbench_nocuda_patch not installed: {exc!r}")

# Expert-check cache (rmbench_expert_cache_patch.py): RMBENCH_EXPERT_CACHE_MODE=write records the expert result per
# (task, seed) on a CUDA host; =read replays it on hosts without cuRobo.
if os.environ.get("RMBENCH_EXPERT_CACHE_MODE", "") in ("read", "write"):
    try:
        import rmbench_expert_cache_patch

        rmbench_expert_cache_patch.install()
    except Exception as exc:  # never break interpreter start-up
        print(f"[sitecustomize] rmbench_expert_cache_patch not installed: {exc!r}")

# press_button diagnosis (rmbench_press_trace_patch.py): RMBENCH_PRESS_TRACE=<jsonl> logs every button dip, read-only.
if os.environ.get("RMBENCH_PRESS_TRACE"):
    try:
        import rmbench_press_trace_patch

        rmbench_press_trace_patch.install()
    except Exception as exc:  # never break interpreter start-up
        print(f"[sitecustomize] rmbench_press_trace_patch not installed: {exc!r}")
