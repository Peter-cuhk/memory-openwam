"""Render-settings override for RMBench on CPU Vulkan (Mesa lavapipe), without editing RMBench.

Why: RMBench's ``Base_Task.setup_scene`` hard-codes the ray-tracing camera shader ("rt"), 32 spp,
path depth 8 and SAPIEN's **OIDN denoiser**. SAPIEN runs OIDN on CUDA and shares memory with the
Vulkan device; with lavapipe the Vulkan device is not a CUDA device, so on a GPU pod every
``take_picture`` raises ``RuntimeError: Vulkan Device is not visible to CUDA``. Without a denoiser
the rt images are noisy, and rt at 32 spp on the CPU costs ~2.5 s per camera image.

What it does (installed by ``sitecustomize.py`` when ``RMBENCH_RENDER_PATCH=1``; an import hook,
so it also applies inside unmodified launchers: RMBench eval_policy.py, OpenWAM eval_policy_wrapper.py):
  * wraps ``envs._base_task.Base_Task.setup_scene``: re-applies shader / spp / depth / SAPIEN denoiser
    after the original (cameras are created later in ``load_camera``, so they pick it up);
  * wraps ``envs.camera.camera.Camera.get_rgba`` / ``get_third_view_rgb``: optional **CPU OIDN**
    (pyoidn, Intel Open Image Denoise, RT filter, LDR) applied to every RGB image the task returns.
SAPIEN is never imported early (cuRobo must initialise CUDA before SAPIEN).

Env knobs (read at every call):
  RMBENCH_RENDER        rt (default) | raster
  RMBENCH_RT_SPP        rt samples per pixel (RMBench default 32)
  RMBENCH_RT_DEPTH      rt path depth (RMBench default 8)
  RMBENCH_RT_DENOISER   none | oidn (SAPIEN GPU OIDN; needs a CUDA-visible *Vulkan* GPU, not lavapipe)
  RMBENCH_CPU_DENOISE   1 = CPU OIDN on returned RGB images (default 0)
  RMBENCH_CPU_DENOISE_THIRD_VIEW  1 = also denoise third_view_rgb (video only; default 0)
  RMBENCH_SKIP_FRONT_CAMERA  1 = do not render front_camera and drop it from observation (saves ~20% of
                        get_obs time; OpenWAM uses head/left/right only). Default 0 (= upstream obs).
  RMBENCH_SERIAL_RENDER 1 (default) = in ``Camera.update_picture`` wait for each camera's render to finish
                        before the next ``take_picture`` (fixes a segfault, see below); 0 = upstream behaviour.

Why RMBENCH_SERIAL_RENDER (docs/rmbench-eval-env.md §6 #17): with the rt shader every camera render whose
scene changed calls svulkan2 ``Scene::updateRTResources`` -> ``Scene::updateTLAS``, which
``vkResetCommandBuffer``s, re-records and submits ONE scene-shared AS-update command buffer with no fence
(the scene's access-fence list that should guard it is never populated). RMBench's ``update_picture`` issues
the 4 camera ``take_picture`` calls back to back, so camera k+1 resets that command buffer while camera k's
AS update may still be executing. On a GPU driver this is benign in practice; on lavapipe, once the queue
runs its submit thread, the thread walks a command list that the main thread is freeing -> SIGSEGV in
``lvp_execute_cmd_buffer`` (gdb, swap_T 2026-09-27). Waiting for camera k (``get_picture``: waitForRender +
download) before ``take_picture`` on camera k+1 guarantees the previous AS update has executed (the queue is
in order). The image is downloaded twice (once here, once in get_rgba): negligible next to the render.
"""
from __future__ import annotations

import importlib.abc
import os
import sys
import threading

TARGETS = ("envs._base_task", "envs.camera.camera")
APPLIED: dict = {}
_OIDN = threading.local()


# ------------------------------------------------------------------ render settings
def apply_render_settings() -> dict:
    import sapien

    mode = os.environ.get("RMBENCH_RENDER", "rt").strip().lower()
    cfg = {"mode": mode}
    if mode == "raster":
        sapien.render.set_camera_shader_dir("default")
    else:
        sapien.render.set_camera_shader_dir("rt")
        spp = int(os.environ.get("RMBENCH_RT_SPP", "32"))
        depth = int(os.environ.get("RMBENCH_RT_DEPTH", "8"))
        den = os.environ.get("RMBENCH_RT_DENOISER", "none").strip().lower()
        sapien.render.set_ray_tracing_samples_per_pixel(spp)
        sapien.render.set_ray_tracing_path_depth(depth)
        sapien.render.set_ray_tracing_denoiser(den)
        cfg.update(spp=spp, depth=depth, denoiser=den)
    cfg["cpu_denoise"] = _cpu_denoise_enabled()
    cfg["serial_render"] = os.environ.get("RMBENCH_SERIAL_RENDER", "1") == "1"
    if cfg != APPLIED:
        APPLIED.clear()
        APPLIED.update(cfg)
        print(f"[rmbench_render_patch] render settings: {cfg}", flush=True)
    return cfg


# ------------------------------------------------------------------ CPU OIDN
def _cpu_denoise_enabled() -> bool:
    return os.environ.get("RMBENCH_CPU_DENOISE", "0") == "1"


def denoise_uint8(img):
    """CPU OIDN (RT filter, LDR input in [0,1], srgb=False) on an HxWx3/4 uint8 image."""
    import numpy as np
    import pyoidn

    if getattr(_OIDN, "dev", None) is None:
        dev = pyoidn.Device(pyoidn.OIDN_DEVICE_TYPE_CPU)
        dev.commit()
        _OIDN.dev = dev
    x = np.ascontiguousarray(img[..., :3], dtype=np.float32) / 255.0
    out = np.empty_like(x)
    f = pyoidn.Filter(_OIDN.dev, "RT")
    f.set_image(pyoidn.OIDN_IMAGE_COLOR, x, pyoidn.OIDN_FORMAT_FLOAT3)
    f.set_image(pyoidn.OIDN_IMAGE_OUTPUT, out, pyoidn.OIDN_FORMAT_FLOAT3)
    f.set_bool("hdr", False)
    f.set_bool("srgb", False)
    f.commit()
    f.execute()
    f.release()
    res = img.copy()
    res[..., :3] = (np.clip(out, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    return res


# ------------------------------------------------------------------ patches
def _patch_base_task(module) -> None:
    cls = getattr(module, "Base_Task", None)
    if cls is None or getattr(cls.setup_scene, "_rmbench_render_patched", False):
        return
    orig = cls.setup_scene

    def setup_scene(self, **kwargs):
        out = orig(self, **kwargs)
        apply_render_settings()
        return out

    setup_scene._rmbench_render_patched = True
    cls.setup_scene = setup_scene


def _patch_camera(module) -> None:
    cls = getattr(module, "Camera", None)
    if cls is None or getattr(cls.get_rgba, "_rmbench_render_patched", False):
        return
    orig_rgba = cls.get_rgba
    orig_third = cls.get_third_view_rgb
    orig_update = cls.update_picture
    orig_config = cls.get_config

    def _skip_front() -> bool:
        return os.environ.get("RMBENCH_SKIP_FRONT_CAMERA", "0") == "1"

    def _serial() -> bool:
        return os.environ.get("RMBENCH_SERIAL_RENDER", "1") == "1"

    def update_picture(self):
        skip_front, serial = _skip_front(), _serial()
        if not skip_front and not serial:
            return orig_update(self)
        cams = [self.left_camera, self.right_camera] if self.collect_wrist_camera else []
        cams += [c for c, n in zip(self.static_camera_list, self.static_camera_name)
                 if not (skip_front and n == "front_camera")]
        for cam in cams:  # same cameras and order as upstream update_picture
            cam.take_picture()
            if serial:
                cam.get_picture("Color")  # block until this render (and the AS update before it) has executed

    def get_config(self):
        res = orig_config(self)
        if _skip_front():
            res.pop("front_camera", None)
        return res

    def get_rgba(self):
        if _skip_front():
            saved = (self.static_camera_list, self.static_camera_name)
            keep = [(c, n) for c, n in zip(*saved) if n != "front_camera"]
            self.static_camera_list, self.static_camera_name = [c for c, _ in keep], [n for _, n in keep]
            try:
                res = orig_rgba(self)
            finally:
                self.static_camera_list, self.static_camera_name = saved
        else:
            res = orig_rgba(self)
        if _cpu_denoise_enabled():
            for d in res.values():
                d["rgba"] = denoise_uint8(d["rgba"])
        return res

    def get_third_view_rgb(self):
        img = orig_third(self)
        if _cpu_denoise_enabled() and os.environ.get("RMBENCH_CPU_DENOISE_THIRD_VIEW", "0") == "1":
            img = denoise_uint8(img)
        return img

    get_rgba._rmbench_render_patched = True
    cls.get_rgba = get_rgba
    cls.get_third_view_rgb = get_third_view_rgb
    cls.update_picture = update_picture
    cls.get_config = get_config


_PATCHERS = {"envs._base_task": _patch_base_task, "envs.camera.camera": _patch_camera}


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
