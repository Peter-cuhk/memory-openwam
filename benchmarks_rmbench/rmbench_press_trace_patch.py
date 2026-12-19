"""Button-press trace for RMBench press_button (diagnosis: both qpos models score 0/40 there, 2026-10-01).

The task: press the left button card_id_1 times, the middle button card_id_2 times, then the right confirm button;
success = press_cnt_1 == card_id_1 and press_cnt_2 == card_id_2 and the confirm button is down. The env counts a
press when a button joint goes below -0.005 and re-arms it when it comes back above -0.001; check_success() runs
after every physics step during the rollout, so wrapping it sees every press.

With RMBENCH_PRESS_TRACE=<file.jsonl> (installed by sitecustomize.py) every check_success() call is watched and one
JSON line is appended per *dip* of a button (joint below -0.001 then back up): which button, how deep it went,
whether it counted (deeper than -0.005), the action step and the counters after it; an "episode" line with the
card numbers at every setup_demo (twice per seed: expert check, then the rollout) and a "success" line. Read-only:
it never changes the env's state or the success result.
"""
from __future__ import annotations

import importlib.abc
import json
import os
import sys

_DIP, _COUNT = -0.001, -0.005
_BUTTONS = (("left", "button1"), ("middle", "button2"), ("confirm", "check_button"))


def _q(button) -> float:
    art = button.actor if hasattr(button, "actor") else button
    names = [j.get_name() for j in art.get_active_joints()]
    return float(art.get_qpos()[names.index("button_joint")])


def _write(rec: dict) -> None:
    with open(os.environ["RMBENCH_PRESS_TRACE"], "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


def _patch(module) -> None:
    cls = getattr(module, "press_button", None)
    if cls is None or getattr(cls, "_press_trace_patched", False):
        return
    orig_setup, orig_check = cls.setup_demo, cls.check_success

    def setup_demo(self, *a, **k):
        out = orig_setup(self, *a, **k)
        self._pt_seed = k.get("seed")
        self._pt_dip = {name: None for name, _ in _BUTTONS}  # min depth of the dip in progress, or None
        _write({"ev": "episode", "seed": self._pt_seed, "card1": int(self.card_id_1), "card2": int(self.card_id_2)})
        return out

    def check_success(self, *a, **k):
        # Read the joints *before* the original check: it ends by lifting every button by 0.002 (set_button_unpressed
        # with target q + 0.002; the confirm button even gets the *left* button's value + 0.002 -- an RMBench bug), so
        # a read afterwards is 0.002 too shallow and misses dips shallower than -0.003 (seen 2026-10-01).
        dips = getattr(self, "_pt_dip", None)
        qs = {name: _q(getattr(self, attr)) for name, attr in _BUTTONS} if dips is not None else None
        ok = orig_check(self, *a, **k)
        if dips is None:  # expert check before setup bookkeeping, or a foreign call
            return ok
        for name, attr in _BUTTONS:
            q = qs[name]
            cur = dips[name]
            if q < _DIP:
                dips[name] = q if cur is None else min(cur, q)
            elif cur is not None:
                dips[name] = None
                _write({"ev": "dip", "seed": self._pt_seed, "step": int(getattr(self, "take_action_cnt", -1)),
                        "button": name, "depth": round(cur, 5), "counted": cur < _COUNT,
                        "cnt1": int(self.press_cnt_1), "cnt2": int(self.press_cnt_2),
                        "cnt_confirm": int(self.press_cnt_check_button), "success": bool(ok)})
        if ok:
            _write({"ev": "success", "seed": self._pt_seed, "step": int(getattr(self, "take_action_cnt", -1))})
        return ok

    cls.setup_demo, cls.check_success = setup_demo, check_success
    cls._press_trace_patched = True


class _Finder(importlib.abc.MetaPathFinder):
    # Re-entrancy guard: rmbench_expert_cache_patch's finder also asks every other finder (this one included) for the
    # same module, so without it the two recurse into each other forever (RecursionError, 2026-10-01).
    _busy = False

    def find_spec(self, fullname, path, target=None):
        if fullname != "envs.press_button" or self._busy:
            return None
        self._busy = True
        try:
            for finder in sys.meta_path:
                if finder is self or not hasattr(finder, "find_spec"):
                    continue
                spec = finder.find_spec(fullname, path, target)
                if spec is not None:
                    break
            else:
                return None
        finally:
            self._busy = False
        orig_exec = spec.loader.exec_module

        def exec_module(module):
            orig_exec(module)
            _patch(module)

        spec.loader.exec_module = exec_module
        return spec


def install() -> None:
    if "envs.press_button" in sys.modules:
        _patch(sys.modules["envs.press_button"])
    if not any(isinstance(f, _Finder) for f in sys.meta_path):
        sys.meta_path.insert(0, _Finder())
