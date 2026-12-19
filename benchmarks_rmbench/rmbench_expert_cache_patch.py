"""Expert-check cache for RMBench's eval loop, so the official eval_policy() runs unchanged on hosts without CUDA.

eval_policy() filters seeds by running the scripted expert (``play_once``, cuRobo planning) on every seed, counts a
seed only if ``plan_success and check_success()``, and builds the language instruction from the expert's
``episode_info["info"]``. The expert needs cuRobo, i.e. an NVIDIA GPU. This patch (import hooks on the task modules
``envs.<task>``; installed by ``sitecustomize.py`` when ``RMBENCH_EXPERT_CACHE_MODE`` is set) records or replays
exactly what eval_policy() consumes:
  write  (CUDA host) run the real expert, then append {task, seed, plan_success, check_success, info} to the cache
  read   (PPU / CPU host) return the cached result instead of running the expert; ``check_success()`` right after
         answers from the cache once. A (task, seed) missing from the cache exits the process (rc 3): an exception
         would be caught by eval_policy(), which then silently skips the seed and shifts the seed set.
Cache: JSON lines at ``RMBENCH_EXPERT_CACHE`` (default memory-openwam/cache/rmbench_expert_cache.jsonl) plus every
``<that>.d/*.jsonl``; the last line for a (task, seed) wins. Writers append to their own ``<that>.d/<host>_<pid>.jsonl``:
several pods appending to the one shared file on CPFS tore a line (2026-10-02 05:04, `` {}}``) and every later strict
load raised. Unparsable lines are skipped with a warning. Everything after the expert check (policy rollout, success counting) is untouched.
"""
from __future__ import annotations

import glob
import importlib.abc
import json
import os
import socket
import sys

TASKS = ("battery_try", "blocks_ranking_try", "classify_blocks", "cover_blocks", "observe_and_pickup",
         "place_block_mat", "press_button", "put_back_block", "rearrange_blocks", "storage_blocks", "swap_T",
         "swap_blocks")
DEFAULT_CACHE = "/mnt/cpfs/workspace/memory-openwam/cache/rmbench_expert_cache.jsonl"
_CACHE: dict | None = None


def _path() -> str:
    return os.environ.get("RMBENCH_EXPERT_CACHE", DEFAULT_CACHE)


def _paths() -> list:
    return [p for p in [_path()] if os.path.exists(p)] + sorted(glob.glob(os.path.join(_path() + ".d", "*.jsonl")))


def _write_path() -> str:
    d = _path() + ".d"
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, f"{socket.gethostname()}_{os.getpid()}.jsonl")


def load_cache(force: bool = False) -> dict:
    global _CACHE
    if _CACHE is None or force:
        _CACHE, bad = {}, 0
        for p in _paths():
            with open(p, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        e = json.loads(line)
                        key = (e["task"], int(e["seed"]))
                    except (ValueError, KeyError, TypeError):
                        bad += 1
                        continue
                    _CACHE[key] = e
        if bad:
            print(f"[expert-cache] skipped {bad} unparsable line(s) in {_path()}[.d]", flush=True)
    return _CACHE


def _jsonable(x):
    try:
        json.dumps(x)
        return x
    except TypeError:
        if isinstance(x, dict):
            return {str(k): _jsonable(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [_jsonable(v) for v in x]
        return str(x)


def _patch_task(module) -> None:
    name = module.__name__.rsplit(".", 1)[-1]
    cls = getattr(module, name, None)
    if cls is None or getattr(cls, "_expert_cache_patched", False):
        return
    orig_setup, orig_play, orig_check = cls.setup_demo, cls.play_once, cls.check_success

    def setup_demo(self, *a, **k):
        self._cache_seed = k.get("seed")
        self._cached_check = None
        return orig_setup(self, *a, **k)

    def play_once(self, *a, **k):
        mode = os.environ.get("RMBENCH_EXPERT_CACHE_MODE", "")
        key = (self.task_name, int(self._cache_seed))
        if mode == "read":
            e = load_cache().get(key)
            if e is None:
                # Exit the client, do not raise: eval_policy() catches exceptions from the expert check ("error occurs
                # !"), treats the seed as unsolvable and moves on -- a gap in the cache silently shifted battery_try s1
                # to seed 300000 and sent swap_T s6 into a 37 h seed scan (2026-10-02/04). rc 3 -> no success_rate.txt.
                print(f"[expert-cache] FATAL: {_path()} has no entry for task={key[0]} seed={key[1]}; fill it on a "
                      f"CUDA host (rmbench_expert_cache.sh)", flush=True)
                os._exit(3)
            self.plan_success = bool(e["plan_success"])
            self._cached_check = bool(e["check_success"])
            return {"info": e["info"]}
        out = orig_play(self, *a, **k)
        if mode == "write":
            ok = bool(self.plan_success) and bool(orig_check(self))
            rec = {"task": key[0], "seed": key[1], "plan_success": bool(self.plan_success), "check_success": ok,
                   "info": _jsonable((out or {}).get("info", {}))}
            with open(_write_path(), "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            # eval_policy() calls check_success() once more right after; several tasks' checks have side effects
            # (blocks_ranking_try resets the button and press_flag), so a second real call returns False and every
            # seed is skipped forever (2026-09-30, jointA/B_s4750 blocks_ranking s0). Answer it from `ok`, as read does.
            self._cached_check = ok
        return out

    def check_success(self, *a, **k):
        cached = getattr(self, "_cached_check", None)
        if cached is not None:
            self._cached_check = None
            return cached
        return orig_check(self, *a, **k)

    cls.setup_demo, cls.play_once, cls.check_success = setup_demo, play_once, check_success
    cls._expert_cache_patched = True


_PATCHERS = {f"envs.{t}": _patch_task for t in TASKS}


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname not in _PATCHERS:
            return None
        for finder in sys.meta_path:
            if finder is self or not hasattr(finder, "find_spec"):
                continue
            spec = finder.find_spec(fullname, path, target)
            if spec is not None:
                break
        else:
            return None
        loader = spec.loader
        orig_exec = loader.exec_module
        patcher = _PATCHERS[fullname]

        def exec_module(module):
            orig_exec(module)
            patcher(module)

        loader.exec_module = exec_module
        return spec


def install() -> None:
    for name, patcher in _PATCHERS.items():
        if name in sys.modules:
            patcher(sys.modules[name])
    if not any(isinstance(f, _Finder) for f in sys.meta_path):
        sys.meta_path.insert(0, _Finder())
