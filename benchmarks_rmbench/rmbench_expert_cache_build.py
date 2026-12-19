"""Fill the RMBench expert-check cache (rmbench_expert_cache_patch.py) on a CUDA host, without running any policy.

For each task and seed shard k it walks seeds from 100000*(k+1) exactly like eval_policy(): setup_demo(seed) ->
play_once() (the patch in write mode appends {task, seed, plan_success, check_success, info}) -> close_env(), until the
shard has EPISODES expert-solvable seeds. Seeds whose expert raises (UnStableError etc.) are recorded as unsolvable,
as eval_policy() skips them. Seeds already in the cache are not re-run.
  RMBENCH_EXPERT_CACHE_MODE=write python rmbench_expert_cache_build.py --plan "blocks_ranking_try:0-1:5 cover_blocks:0-1:10"
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rmbench_smoke import build_args, load_eval_module  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rmbench-root", default=os.environ.get("RMBENCH_ROOT", "/mnt/cpfs/workspace/RMBench"))
    ap.add_argument("--plan", required=True, help='"task:k0-k1:episodes ..." (shards k0..k1 inclusive)')
    a = ap.parse_args()
    assert os.environ.get("RMBENCH_EXPERT_CACHE_MODE") == "write", "run with RMBENCH_EXPERT_CACHE_MODE=write"
    import rmbench_expert_cache_patch as ec

    ec.install()
    root = Path(a.rmbench_root).resolve()
    mod = load_eval_module(root)
    for item in a.plan.split():
        task, ks, eps = item.split(":")
        k0, k1 = (int(x) for x in ks.split("-"))
        args = build_args(mod, root, task)
        args["eval_mode"] = True
        for k in range(k0, k1 + 1):
            seed, valid, t0 = 100000 * (k + 1), 0, time.time()
            while valid < int(eps):
                cache = ec.load_cache(force=True)
                e = cache.get((task, seed))
                if e is None:
                    env = mod.class_decorator(task)
                    try:
                        env.setup_demo(now_ep_num=0, seed=seed, is_test=True, **args)
                        env.play_once()
                    except Exception as exc:  # noqa: BLE001 (eval_policy skips the seed)
                        with open(ec._write_path(), "a", encoding="utf-8") as f:
                            f.write(json.dumps({"task": task, "seed": seed, "plan_success": False, "check_success": False,
                                                "info": {}, "error": f"{type(exc).__name__}: {exc}"[:300]}) + "\n")
                        traceback.print_exc(limit=2)
                    finally:
                        try:
                            env.close_env()
                        except Exception:  # noqa: BLE001
                            pass
                    e = ec.load_cache(force=True).get((task, seed), {})
                valid += int(bool(e.get("check_success")))
                seed += 1
            print(f"[expert-cache] {task} shard {k}: {valid} solvable, last seed {seed - 1}, {time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
