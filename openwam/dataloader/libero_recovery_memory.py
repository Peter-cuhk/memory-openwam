"""LIBERO-Recover reader with episode memory (Memory-OpenWAM, librecov line).

Training set built by ``scripts/build_librecov_data.py``: a ``manifest.jsonl`` whose episodes are sequences of
segment slices ``[hdf5, start, end, action_loss_weight]``. Three kinds (see the build script):

  normal         LIBERO no_noops demonstration, weight 1;
  recovery_only  human recovery from a failure state, weight 1 -- memory starts at the failure state;
  spliced        failed rollout frames 0..t*-1 (weight 0: context only) + the same recovery (weight 1),
                 so the episode memory contains the failure that led to the recovery.

Representation: the official OpenWAM-Alpha-Sim-LIBERO contract ``native_delta_eef10`` --
  state  = [eef xyz, rot6d(axis-angle state), gripper open-scale 2*(q0-q1)/0.08-1]
  action = [native delta xyz, rot6d(Exp(native delta axis-angle)), gripper command 2g-1 (+1 open)]
mapped onto α slots 0:10 and min-max normalized with the checkpoint's own stats (rot6d kept raw). Over the
v3 LIBERO data this conversion reproduces the checkpoint's stats quantiles to 1e-8 on all 10 dims.

Frames: agentview on top (256x320), wrist bottom-left (128x160), bottom-right black -- the 384x320 L-shape of
``assemble_multiview_layout``, as the LIBERO v3 reader builds it.

Windows follow the α contract (33 source steps -> 9 frames, 32 actions, proprio at the window start) and, with
memory, start on latent boundaries (16 steps) exactly like ``MemMimicDataset``. Every sample carries
``action_step_weight`` (the per-step segment weight), and windows whose 32 weights are all zero (pure failure
history) are skipped by default.
"""

from __future__ import annotations

import io
import json
import logging
import os
from collections import OrderedDict
from pathlib import Path
from typing import Any, ClassVar, Dict, List, Optional, Sequence, Tuple

import h5py
import numpy as np
import torch
from PIL import Image
from scipy.spatial.transform import Rotation

from openwam.dataloader.bases import BaseDataset
from openwam.dataloader.transforms.multiview import assemble_multiview_layout
from openwam.dataloader.utils.eef import build_action_mask_2d, build_proprio_mask_2d
from openwam.dataloader.utils.normalization import apply_normalization
from openwam.dataloader.utils.unify_action import UNIFY_DIM, map_to_unify, parse_unify_spec

logger = logging.getLogger(__name__)

EEF10_DIM = 10
ROT6D_DIMS = tuple(range(3, 9))
GRIPPER_WIDTH_OPEN = 0.08  # benchmarks.utils.action_conversion.LIBERO_GRIPPER_WIDTH_OPEN
REPRESENTATION = "native_delta_eef10"
VAE_TEMPORAL_FACTOR = 4
CAMERA_LAYOUT = ("head", "wrist", None)
DEFAULT_KINDS = ("normal", "recovery_only", "spliced")


def rotvec_to_rot6d(rotvec: np.ndarray) -> np.ndarray:
    """``(T, 3)`` rotation vectors -> ``(T, 6)`` first two rotation-matrix columns (col0, col1)."""
    mats = Rotation.from_rotvec(np.asarray(rotvec, np.float64).reshape(-1, 3)).as_matrix()
    return np.concatenate([mats[:, :, 0], mats[:, :, 1]], axis=1).astype(np.float32)


def libero_state8_to_eef10(state: np.ndarray) -> np.ndarray:
    """LIBERO ``[xyz, axis-angle, q0, q1]`` -> ``[xyz, rot6d, open-scale]`` (matches ``libero_obs_to_eef10``)."""
    s = np.asarray(state, np.float64).reshape(-1, 8)
    grip = np.clip(2.0 * (s[:, 6] - s[:, 7]) / GRIPPER_WIDTH_OPEN - 1.0, -1.0, 1.0)
    return np.concatenate([s[:, :3], rotvec_to_rot6d(s[:, 3:6]), grip[:, None]], axis=1).astype(np.float32)


def libero_action7_to_eef10(action: np.ndarray) -> np.ndarray:
    """LIBERO no_noops action ``[Δxyz, Δaxis-angle, g∈{0 close,1 open}]`` -> native delta EEF10 (+1 = open)."""
    a = np.asarray(action, np.float64).reshape(-1, 7)
    return np.concatenate([a[:, :3], rotvec_to_rot6d(a[:, 3:6]), 2.0 * a[:, 6:7] - 1.0], axis=1).astype(np.float32)


def memory_times(c: int, max_latents: int) -> List[int]:
    """Anchor 0 plus the most recent ``max_latents - 1`` latents up to ``c``."""
    if c + 1 <= max_latents:
        return list(range(c + 1))
    return [0] + list(range(c - max_latents + 2, c + 1))


class LiberoRecoveryMemoryDataset(BaseDataset):
    DATASET_NAME = "LIBERO-Recover-memory"
    ACTION_DIM = EEF10_DIM
    STATE_DIM = EEF10_DIM

    CONFIG_KEYS: ClassVar[Tuple[str, ...]] = (
        "num_frames",
        "video_stride",
        "window_stride",
        "height",
        "width",
        "normalize_mode",
        "normalization_stats_path",
        "unify_action",
        "unify_action_map",
        "unify_state_map",
        "kinds",
        "suites",
        "memory_enabled",
        "memory_max_latents",
        "memory_latent_cache_dir",
        "skip_zero_weight_windows",
        "min_window_offset",
    )

    def __init__(
        self,
        dataset_dir: str,
        *,
        split: str = "train",
        num_frames: int = 33,
        video_stride: int = 4,
        window_stride: int = 16,
        height: int = 384,
        width: int = 320,
        normalize_mode: Optional[str] = "min-max",
        normalization_stats_path: Optional[str] = None,
        unify_action: bool = True,
        unify_action_map: Any = ("0-9",),
        unify_state_map: Any = None,
        kinds: Sequence[str] = DEFAULT_KINDS,
        suites: Sequence[str] = ("spatial", "object"),
        memory_enabled: bool = True,
        memory_max_latents: int = 64,
        memory_latent_cache_dir: Optional[str] = None,
        skip_zero_weight_windows: bool = True,
        min_window_offset: int = 0,
    ):
        super().__init__()
        self._dir = Path(dataset_dir)
        self._split = str(split)
        self._num_frames = int(num_frames)
        self._video_stride = max(1, int(video_stride))
        self._window_stride = max(1, int(window_stride))
        self._height, self._width = int(height), int(width)
        if (self._height, self._width) != (384, 320):
            raise ValueError("LIBERO L-shape multiview requires height=384, width=320.")
        self._normalize_mode = None if normalize_mode in (None, "none", "null") else str(normalize_mode)
        self._memory_enabled = bool(memory_enabled)
        self._memory_max_latents = int(memory_max_latents)
        self._latent_stride = self._video_stride * VAE_TEMPORAL_FACTOR
        self._cache_dir = Path(memory_latent_cache_dir) if memory_latent_cache_dir else None
        if self._memory_enabled and self._window_stride % self._latent_stride != 0:
            raise ValueError(f"memory_enabled requires window_stride % {self._latent_stride} == 0, got {self._window_stride}.")

        self._unify = bool(unify_action)
        if self._unify:
            self._action_dst = parse_unify_spec(unify_action_map, UNIFY_DIM)
            self._state_dst = parse_unify_spec(unify_state_map or unify_action_map, UNIFY_DIM)
            if len(self._action_dst) != EEF10_DIM or len(self._state_dst) != EEF10_DIM:
                raise ValueError("librecov unify maps must cover exactly 10 source dims.")
            self._out_dim = UNIFY_DIM
        else:
            self._action_dst = self._state_dst = None
            self._out_dim = EEF10_DIM

        stats_path = Path(normalization_stats_path) if normalization_stats_path else self._dir / "normalization_stats.npy"
        self.normalization_stats_path = str(stats_path)
        raw = np.load(stats_path, allow_pickle=True).item()
        for key in ("eef", "eef_state"):
            if raw[key].get("representation") != REPRESENTATION:
                raise ValueError(f"{stats_path}:{key} is not {REPRESENTATION}")
        as_arrays = lambda b: {k: (np.asarray(v, np.float32) if isinstance(v, (list, tuple, np.ndarray)) else v) for k, v in b.items()}
        self._action_stats, self._state_stats = as_arrays(raw["eef"]), as_arrays(raw["eef_state"])

        kinds, suites = set(kinds), set(suites)
        episodes = [json.loads(l) for l in open(self._dir / "manifest.jsonl")]
        self._episodes = [e for e in episodes if e["kind"] in kinds and e["suite"] in suites]
        self._segment_cache: "OrderedDict[str, h5py.File]" = OrderedDict()
        self._arrays: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

        self._index: List[Tuple[int, int]] = []
        for i, ep in enumerate(self._episodes):
            last = ep["length"] - self._num_frames
            if last < 0:
                continue
            weights = self._weights(ep)
            for offset in range(0, last + 1, self._window_stride):
                if offset < int(min_window_offset):
                    continue
                if skip_zero_weight_windows and not weights[offset : offset + self._num_frames - 1].any():
                    continue
                self._index.append((i, offset))
        counts: Dict[str, int] = {}
        for i, _ in self._index:
            counts[self._episodes[i]["kind"]] = counts.get(self._episodes[i]["kind"], 0) + 1
        logger.info(
            "librecov(%s): %d episodes, %d windows %s, memory=%s (max_latents=%d), cache=%s",
            self._split, len(self._episodes), len(self._index), counts, self._memory_enabled,
            self._memory_max_latents, self._cache_dir,
        )

    # ------------------------------------------------------------------ io
    @staticmethod
    def _weights(ep: dict) -> np.ndarray:
        return np.concatenate([np.full(e - s, w, np.float32) for _, s, e, w in ep["segments"]])

    def _file(self, rel: str) -> h5py.File:
        key = f"{os.getpid()}:{rel}"
        f = self._segment_cache.get(key)
        if f is None:
            if len(self._segment_cache) >= 64:
                _, old = self._segment_cache.popitem(last=False)
                old.close()
            f = h5py.File(self._dir / rel, "r")
            self._segment_cache[key] = f
        else:
            self._segment_cache.move_to_end(key)
        return f

    def _episode_arrays(self, i: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(state8, action7, weight) over the whole episode."""
        if i not in self._arrays:
            ep = self._episodes[i]
            st, ac = [], []
            for rel, s, e, _ in ep["segments"]:
                f = self._file(rel)
                st.append(f["state"][s:e])
                ac.append(f["action"][s:e])
            self._arrays[i] = (np.concatenate(st), np.concatenate(ac), self._weights(ep))
        return self._arrays[i]

    def _locate(self, i: int, t: int) -> Tuple[str, int]:
        for rel, s, e, _ in self._episodes[i]["segments"]:
            if t < e - s:
                return rel, s + t
            t -= e - s
        raise IndexError(f"frame {t} beyond episode {self._episodes[i]['id']}")

    def _canvases(self, i: int, frame_ids: Sequence[int]) -> List[Image.Image]:
        out = []
        for t in frame_ids:
            rel, j = self._locate(i, int(t))
            f = self._file(rel)
            head = Image.open(io.BytesIO(f["head"][j].tobytes())).convert("RGB")
            wrist = Image.open(io.BytesIO(f["wrist"][j].tobytes())).convert("RGB")
            out.append(assemble_multiview_layout({"head": head, "wrist": wrist}, list(CAMERA_LAYOUT), self._height, self._width))
        return out

    def _normalize(self, arr: np.ndarray, stats: dict) -> np.ndarray:
        out = np.array(apply_normalization(arr, stats, self._normalize_mode), dtype=np.float32, copy=True)
        out[..., list(ROT6D_DIMS)] = arr[..., list(ROT6D_DIMS)]
        return out

    def _memory_payload(self, i: int, c: int) -> dict:
        out = {"memory_times": memory_times(c, self._memory_max_latents), "memory_context_index": int(c)}
        if self._cache_dir is not None:
            cache_file = self._cache_dir / f"{self._episodes[i]['id']}.pt"
            if not cache_file.is_file():
                raise FileNotFoundError(f"memory latent cache missing: {cache_file}")
            lat = torch.load(cache_file, map_location="cpu", weights_only=True)
            if lat.ndim != 4 or lat.shape[1] <= c:
                raise ValueError(f"{cache_file}: expected (z, T_lat>{c}, h, w), got {tuple(lat.shape)}")
            out["memory_latents"] = lat[:, : c + 1].clone()
            return out
        n = c * VAE_TEMPORAL_FACTOR + 1
        out["memory_video"] = self._canvases(i, [j * self._video_stride for j in range(n)])
        return out

    # ---------------------------------------------------------------- dataset
    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, idx: int) -> dict:
        i, offset = self._index[idx]
        ep = self._episodes[i]
        state8, action7, weight = self._episode_arrays(i)
        T_action = self._num_frames - 1
        video = self._canvases(i, range(offset, offset + self._num_frames, self._video_stride))
        action = self._normalize(libero_action7_to_eef10(action7[offset : offset + T_action]), self._action_stats)
        proprio = self._normalize(libero_state8_to_eef10(state8[offset : offset + 1]), self._state_stats)
        if self._unify:
            action, action_dim_mask = map_to_unify(action, self._action_dst, UNIFY_DIM)
            proprio, state_dim_mask = map_to_unify(proprio, self._state_dst, UNIFY_DIM)
        else:
            action_dim_mask = state_dim_mask = None
        sample = {
            "video": video,
            "prompt": ep["prompt"],
            "action": torch.from_numpy(np.ascontiguousarray(action, dtype=np.float32)),
            "action_mask": torch.from_numpy(build_action_mask_2d(T_action, self._out_dim, T_action, dim_mask=action_dim_mask)),
            "proprio": torch.from_numpy(np.ascontiguousarray(proprio, dtype=np.float32)),
            "proprio_mask": torch.from_numpy(build_proprio_mask_2d(self._out_dim, enabled=True, dim_mask=state_dim_mask)),
            "video_mask": torch.ones(len(video), dtype=torch.bool),
            "action_step_weight": torch.from_numpy(np.ascontiguousarray(weight[offset : offset + T_action], dtype=np.float32)),
            "episode_index": int(i),
            "offset": int(offset),
        }
        if self._memory_enabled:
            sample.update(self._memory_payload(i, offset // self._latent_stride))
        return sample

    # ------------------------------------------------------------ metadata
    @property
    def action_dim(self) -> int:
        return self._out_dim

    @property
    def normalization_stats(self) -> Optional[dict]:
        return self._action_stats

    @property
    def episodes(self) -> List[dict]:
        return list(self._episodes)

    def episode_history_frames(self, i: int) -> List[Image.Image]:
        """All stride-sampled canvases of episode ``i`` (for the latent cache script)."""
        n = (self._episodes[i]["length"] - 1) // self._video_stride + 1
        return self._canvases(i, [j * self._video_stride for j in range(n)])

    @classmethod
    def from_config(cls, config, split: str = "train") -> "LiberoRecoveryMemoryDataset":
        from openwam.dataloader.utils import get_cfg

        dataset_dir = get_cfg(config, "dataset_dir")
        if dataset_dir is None:
            raise ValueError("librecov: missing dataset_dir")
        kwargs: Dict[str, Any] = {"split": split}
        for key in cls.CONFIG_KEYS:
            v = get_cfg(config, key, None)
            if v is None:
                continue
            kwargs[key] = list(v) if key in ("kinds", "suites", "unify_action_map", "unify_state_map") else v
        return cls(dataset_dir=str(dataset_dir), **kwargs)


__all__ = [
    "LiberoRecoveryMemoryDataset",
    "libero_action7_to_eef10",
    "libero_state8_to_eef10",
    "memory_times",
    "rotvec_to_rot6d",
]
