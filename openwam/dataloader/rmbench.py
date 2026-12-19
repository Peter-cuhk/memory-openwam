"""RMBench reader with episode memory (Memory-OpenWAM).

RMBench (``TianxingChen/RMBench``, memory-dependent RoboTwin 2.0 tasks) ships
its demos as RoboTwin 2.0 episode HDF5 files (``data/<task>/demo_clean/data/
episode<N>.hdf5`` + ``instructions/``), so all per-window reading is
:class:`RoboTwinDataset`'s: 3-camera L-shape canvas, 20-D eef
(``[xyz, rot6d, gripper] x 2``), ``proprio = pose[start]``,
``action = pose[start+1 : start+33]``. The multi-task reader expects the
RoboTwin layout ``<dataset_dir>/<task>/<embodiment>_<variant>/data``;
``scripts/make_rmbench_view.py`` builds it as symlinks onto the RMBench tree.

On top of that this adds the episode memory exactly as ``MemMimicDataset``
does it: with memory enabled a window may only start on a latent boundary
(``start = 16 c`` at ``video_stride=4``), so the window's clean frame
``s_{4c}`` is also the last frame of history chunk ``c`` -- the streaming write
cadence at deployment (one gist per 16 executed control steps). Each sample
additionally carries

  memory_latents        (z, c+1, h, w) from the per-episode latent cache
                        (``scripts/precompute_rmbench_latents.py``), or
  memory_video          list[PIL] the stride-sampled canvases s_0 .. s_{4c}
  memory_times          absolute latent times of the kept slots (anchor 0 first,
                        then the most recent ``memory_max_latents - 1``)
  memory_context_index  c
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional, Sequence

import h5py
import torch
from PIL import Image

from openwam.dataloader.robotwin import MultiTaskRoboTwinDataset, RoboTwinDataset
from openwam.dataloader.transforms.multiview import assemble_multiview_layout, crop_and_resize

VAE_TEMPORAL_FACTOR = 4

# The eight tasks MemoryWAM trains and evaluates on (RMBench also has
# classify_blocks, observe_and_pickup, place_block_mat, storage_blocks).
RMBENCH_MEMORYWAM_TASKS = (
    "battery_try",
    "blocks_ranking_try",
    "cover_blocks",
    "press_button",
    "put_back_block",
    "rearrange_blocks",
    "swap_T",
    "swap_blocks",
)


def memory_times(c: int, max_latents: int) -> List[int]:
    """Anchor 0 plus the most recent ``max_latents - 1`` latents up to ``c``."""
    if c + 1 <= max_latents:
        return list(range(c + 1))
    return [0] + list(range(c - max_latents + 2, c + 1))


class RMBenchMemoryDataset(RoboTwinDataset):
    """Single-task RoboTwin HDF5 reader + Memory-OpenWAM episode memory."""

    def __init__(
        self,
        data_root: str,
        *,
        memory_enabled: bool = True,
        memory_max_latents: int = 64,
        memory_latent_cache_dir: Optional[str] = None,
        min_window_offset: int = 0,
        **kwargs,
    ):
        super().__init__(data_root, **kwargs)
        self._memory_enabled = bool(memory_enabled)
        self._memory_max_latents = int(memory_max_latents)
        self._latent_stride = self.video_stride * VAE_TEMPORAL_FACTOR  # source steps per latent
        if self._memory_max_latents <= 0:
            raise ValueError("memory_max_latents must be positive.")
        if self._memory_enabled and self.window_stride % self._latent_stride != 0:
            raise ValueError(
                f"memory_enabled requires window_stride to be a multiple of video_stride*{VAE_TEMPORAL_FACTOR}="
                f"{self._latent_stride} (window starts must sit on latent boundaries), got {self.window_stride}."
            )
        if self._color_jitter is not None and self._memory_enabled:
            raise ValueError("color_jitter would jitter the window but not the memory history; disable it.")
        # <dataset_dir>/<task>/<embodiment>_<variant>/data -> <task>
        self.task_key = os.path.basename(os.path.dirname(os.path.dirname(os.path.normpath(data_root))))
        self._cache_dir = Path(memory_latent_cache_dir) / self.task_key if memory_latent_cache_dir else None
        if int(min_window_offset) > 0:
            # Longest-memory windows only: used to probe peak GPU memory.
            self._window_index = [(e, s) for e, s in self._window_index if s >= int(min_window_offset)]

    # --------------------------------------------------------------- history
    def episode_name(self, ep_idx: int) -> str:
        return os.path.splitext(os.path.basename(self._episode_files[ep_idx]))[0]

    def _frames_at(self, f, indices: Sequence[int]) -> List[Image.Image]:
        """Canvases (or single-camera frames) at the given raw indices, like the window video."""
        idx = list(indices)
        if not self.multiview:
            raw = f[f"observation/{self.target_camera}/rgb"][idx]
            return [crop_and_resize(self._decode_jpeg(b), self.height, self.width) for b in raw]
        per_camera = {}
        for cam in self.cameras:
            path = f"observation/{cam}/rgb"
            if path in f:
                per_camera[cam] = [self._decode_jpeg(b) for b in f[path][idx]]
            else:
                ph, pw = self._obs_image_size or (self.height, self.width)
                per_camera[cam] = [Image.new("RGB", (pw, ph), (0, 0, 0)) for _ in idx]
        return [
            assemble_multiview_layout(
                {cam: per_camera[cam][t] for cam in self.cameras}, self.camera_layout, self.height, self.width
            )
            for t in range(len(idx))
        ]

    def episode_history_frames(self, ep_idx: int) -> List[Image.Image]:
        """All stride-sampled frames of an episode (for the latent cache script)."""
        n = (self._episode_lengths[ep_idx] - 1) // self.video_stride + 1
        with h5py.File(self._episode_files[ep_idx], "r") as f:
            return self._frames_at(f, [j * self.video_stride for j in range(n)])

    def _memory_payload(self, ep_idx: int, c: int) -> dict:
        out = {"memory_times": memory_times(c, self._memory_max_latents), "memory_context_index": int(c)}
        if self._cache_dir is not None:
            cache_file = self._cache_dir / f"{self.episode_name(ep_idx)}.pt"
            if not cache_file.is_file():
                raise FileNotFoundError(f"memory latent cache missing: {cache_file}")
            lat = torch.load(cache_file, map_location="cpu", weights_only=True)
            if lat.ndim != 4 or lat.shape[1] <= c:
                raise ValueError(f"{cache_file}: expected (z, T_lat>{c}, h, w), got {tuple(lat.shape)}")
            out["memory_latents"] = lat[:, : c + 1].clone()
            return out
        # Contiguous stride-sampled history s_0 .. s_{4c}; the architecture
        # VAE-encodes it causally and keeps the slots in ``memory_times``.
        with h5py.File(self._episode_files[ep_idx], "r") as f:
            out["memory_video"] = self._frames_at(
                f, [j * self.video_stride for j in range(c * VAE_TEMPORAL_FACTOR + 1)]
            )
        return out

    def __getitem__(self, idx):
        sample = super().__getitem__(idx)
        if self._memory_enabled:
            ep_idx, start = self._window_index[idx]
            sample.update(self._memory_payload(ep_idx, start // self._latent_stride))
        return sample


class MultiTaskRMBenchDataset(MultiTaskRoboTwinDataset):
    """RMBench tasks (RoboTwin layout view) with shared eef stats and episode memory."""

    _sub_dataset_cls = RMBenchMemoryDataset
    _MEMORY_KEYS = ("memory_enabled", "memory_max_latents", "memory_latent_cache_dir", "min_window_offset")

    @classmethod
    def _kwargs_from_config(cls, config, split: str = "train") -> dict:
        from openwam.dataloader.utils import get_cfg

        kwargs = super()._kwargs_from_config(config, split)
        tasks = get_cfg(config, "tasks", None)
        kwargs["tasks"] = list(tasks) if tasks is not None else list(RMBENCH_MEMORYWAM_TASKS)
        for key in cls._MEMORY_KEYS:
            v = get_cfg(config, key, None)
            if v is not None:
                kwargs[key] = v
        return kwargs

    def iter_task_datasets(self):
        """``(task, RMBenchMemoryDataset)`` pairs (for the latent cache script)."""
        for ds in self._sub_datasets:
            yield ds.task_key, ds


__all__ = ["RMBenchMemoryDataset", "MultiTaskRMBenchDataset", "RMBENCH_MEMORYWAM_TASKS", "memory_times"]
