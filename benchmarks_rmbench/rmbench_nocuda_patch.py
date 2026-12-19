"""Run RMBench without CUDA (PPU / CPU hosts) for qpos policies, without editing RMBench.

cuRobo needs an NVIDIA GPU. RMBench imports it inside a try block (``envs/robot/planner.py``), so on a host
without CUDA ``CuroboPlanner`` is simply missing and ``envs/robot/robot.py`` fails to import it. A qpos policy never
needs cuRobo: ``take_action(action_type="qpos")`` executes through mplib TOPP (CPU). What does need it:
  * ``Robot.set_planner`` (constructs the planners at env setup)  -> stub below;
  * the expert ``play_once`` that eval_policy() runs to filter seeds -> use a precomputed list of expert-solvable
    seeds (from a CUDA host) and skip the expert (see rmbench_qpos_eval.py);
  * ee actions -> unsupported here (the stub planner always fails).

Installed by ``sitecustomize.py`` when ``RMBENCH_NO_CUDA=1``: an import hook on ``envs.robot.planner`` that adds a stub
``CuroboPlanner`` if the real one could not be imported, and open3d is kept on its CPU bindings (its CUDA probe segfaults
in the PPU training image).
"""
from __future__ import annotations

import importlib.abc
import sys


class StubCuroboPlanner:
    """Stands in for cuRobo on hosts without CUDA: every plan fails; gripper plans are linear like MplibPlanner's."""

    def __init__(self, *args, **kwargs):
        pass

    def plan_path(self, *args, **kwargs):
        return {"status": "Fail"}

    def plan_batch(self, *args, **kwargs):
        return {"status": "Fail"}

    def plan_grippers(self, now_val, target_val):
        import numpy as np

        num_step = 200
        return {"num_step": num_step, "per_step": (target_val - now_val) / num_step,
                "result": np.linspace(now_val, target_val, num_step)}

    def update_point_cloud(self, *args, **kwargs):
        pass


def _patch_planner(module) -> None:
    if not hasattr(module, "CuroboPlanner"):
        module.CuroboPlanner = StubCuroboPlanner


_PATCHERS = {"envs.robot.planner": _patch_planner}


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


def _block_open3d_cuda() -> None:
    # open3d (imported by RMBench) probes CUDA at import by loading its CUDA pybind and calling
    # open3d_core_cuda_device_count(); in the PPU training image that loads the PPU SDK libcuda and segfaults (rc=139,
    # 2026-09-29, also in 0-GPU pods). open3d binds ctypes.CDLL at its own import and falls back to the CPU pybind on
    # OSError, so refusing just that library here keeps it on the CPU build. Nothing in the qpos path needs open3d CUDA.
    import ctypes

    if getattr(ctypes.CDLL, "_rmbench_no_o3d_cuda", False):
        return

    class _CDLL(ctypes.CDLL):
        _rmbench_no_o3d_cuda = True

        def __init__(self, name, *args, **kwargs):
            if name and "/open3d/cuda/pybind" in str(name).replace("\\", "/"):
                raise OSError("open3d CUDA pybind disabled (RMBENCH_NO_CUDA=1)")
            super().__init__(name, *args, **kwargs)

    ctypes.CDLL = _CDLL


def install() -> None:
    _block_open3d_cuda()
    for name, patcher in _PATCHERS.items():
        if name in sys.modules:
            patcher(sys.modules[name])
    if not any(isinstance(f, _Finder) for f in sys.meta_path):
        sys.meta_path.insert(0, _Finder())
