"""LFF Bench SFT reader (LeRobot v2.1, the π0.5 training set) for OpenWAM-α fine-tuning.

Data: ``/mnt/cpfs/shared/datasets/lffbench_sft/v1.5-34tasks`` (built by agentic-robotics
``lffbench/scripts/lerobot_sft_dataset.py``; the exact set π0.5 was trained on). One parquet per episode
(``state`` 8, ``actions`` 7) and two AV1 videos per episode (``image``, ``wrist_image``, 256x256, upright,
20 fps, a keyframe every 2 frames).

Source conventions (LFF / robosuite OSC, same meaning as LIBERO's raw data):
  state   = [eef xyz, eef axis-angle, finger_qpos_left, finger_qpos_right]
  actions = [Δxyz, Δaxis-angle (normalized OSC command), gripper -1 open / +1 close]

Target: the OpenWAM-Alpha-Sim-LIBERO contract ``native_delta_eef10`` in α slots 0:10:
  state  = [xyz, rot6d(axis-angle), clip(2*(q0-q1)/0.08 - 1, -1, 1)]    (+1 = open)
  action = [Δxyz, rot6d(Exp(Δaxis-angle)), -g]                          (+1 = open; LFF's +1 = close is flipped)
min-max normalized with LFF's own stats (``scripts/compute_lff_stats.py``), rot6d kept raw.

Frames: ``image`` on top (256x320), ``wrist_image`` bottom-left (128x160), bottom-right black: the 384x320
L-shape of ``assemble_multiview_layout``. Images are NOT rotated (LFF cameras are already upright; the eval
client sends them upright).

Windows follow the α contract: 33 source steps -> 9 frames (stride 4), 32 actions, proprio at the window start;
every start offset with a full window (``window_stride`` 1) is a sample.
"""

from __future__ import annotations

import json
import logging
import os
from fractions import Fraction
from pathlib import Path
from typing import Any, ClassVar, Dict, List, Optional, Sequence, Tuple

import av
import numpy as np
import pandas as pd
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
GRIPPER_WIDTH_OPEN = 0.08
REPRESENTATION = "native_delta_eef10"
CAMERAS = ("image", "wrist_image")
CAMERA_LAYOUT = ("image", "wrist_image", None)


def rotvec_to_rot6d(rotvec: np.ndarray) -> np.ndarray:
    """``(T, 3)`` rotation vectors -> ``(T, 6)`` first two rotation-matrix columns (col0, col1)."""
    mats = Rotation.from_rotvec(np.asarray(rotvec, np.float64).reshape(-1, 3)).as_matrix()
    return np.concatenate([mats[:, :, 0], mats[:, :, 1]], axis=1).astype(np.float32)


def lff_state8_to_eef10(state: np.ndarray) -> np.ndarray:
    s = np.asarray(state, np.float64).reshape(-1, 8)
    grip = np.clip(2.0 * (s[:, 6] - s[:, 7]) / GRIPPER_WIDTH_OPEN - 1.0, -1.0, 1.0)
    return np.concatenate([s[:, :3], rotvec_to_rot6d(s[:, 3:6]), grip[:, None]], axis=1).astype(np.float32)


def lff_action7_to_eef10(action: np.ndarray) -> np.ndarray:
    """LFF ``[Δxyz, Δaxis-angle, g (+1 close)]`` -> native delta EEF10 with +1 = open."""
    a = np.asarray(action, np.float64).reshape(-1, 7)
    return np.concatenate([a[:, :3], rotvec_to_rot6d(a[:, 3:6]), -a[:, 6:7]], axis=1).astype(np.float32)


def eef10_to_lff_action7(eef10: np.ndarray) -> np.ndarray:
    """Inverse of :func:`lff_action7_to_eef10` (rot6d is Gram-Schmidt orthonormalized first)."""
    e = np.asarray(eef10, np.float64).reshape(-1, EEF10_DIM)
    c0 = e[:, 3:6] / np.maximum(np.linalg.norm(e[:, 3:6], axis=1, keepdims=True), 1e-8)
    c1 = e[:, 6:9] - (c0 * e[:, 6:9]).sum(1, keepdims=True) * c0
    c1 = c1 / np.maximum(np.linalg.norm(c1, axis=1, keepdims=True), 1e-8)
    c2 = np.cross(c0, c1)
    rotvec = Rotation.from_matrix(np.stack([c0, c1, c2], axis=2)).as_rotvec()
    return np.concatenate([e[:, :3], rotvec, -e[:, 9:10]], axis=1).astype(np.float32)


def decode_frames(path: str, frame_ids: Sequence[int], fps: int) -> List[np.ndarray]:
    """Decode the given frame indices (sorted, any spacing) of one video as RGB arrays.

    Seeks once to the keyframe at or before the first wanted frame, then decodes forward; a frame's index is
    ``round(pts * time_base * fps)``.
    """
    want = sorted(set(int(i) for i in frame_ids))
    got: Dict[int, np.ndarray] = {}
    with av.open(path) as c:
        s = c.streams.video[0]
        s.thread_type = "NONE"
        tb = s.time_base
        target_pts = int(Fraction(want[0], fps) / tb)
        c.seek(target_pts, stream=s, backward=True, any_frame=False)
        last = want[-1]
        for frame in c.decode(s):
            idx = int(round(float(frame.pts * tb) * fps))
            if idx in want and idx not in got:
                got[idx] = frame.to_ndarray(format="rgb24")
            if idx >= last:
                break
    missing = [i for i in want if i not in got]
    if missing:
        raise IndexError(f"{path}: frames {missing[:5]} not decoded")
    return [got[int(i)] for i in frame_ids]


class LFFDataset(BaseDataset):
    DATASET_NAME = "LFF-Bench-SFT"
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
    )

    def __init__(
        self,
        dataset_dir: str,
        *,
        split: str = "train",
        num_frames: int = 33,
        video_stride: int = 4,
        window_stride: int = 1,
        height: int = 384,
        width: int = 320,
        normalize_mode: Optional[str] = "min-max",
        normalization_stats_path: Optional[str] = None,
        unify_action: bool = True,
        unify_action_map: Any = ("0-9",),
        unify_state_map: Any = None,
    ):
        super().__init__()
        self._dir = Path(dataset_dir)
        self._split = str(split)
        self._num_frames = int(num_frames)
        self._video_stride = max(1, int(video_stride))
        self._window_stride = max(1, int(window_stride))
        self._height, self._width = int(height), int(width)
        if (self._height, self._width) != (384, 320):
            raise ValueError("L-shape multiview requires height=384, width=320.")
        self._normalize_mode = None if normalize_mode in (None, "none", "null") else str(normalize_mode)

        info = json.loads((self._dir / "meta" / "info.json").read_text())
        if info.get("codebase_version") != "v2.1":
            raise ValueError(f"{self._dir}: expected LeRobot v2.1, got {info.get('codebase_version')}")
        self._fps = int(info["fps"])
        self._data_path = info["data_path"]
        self._video_path = info["video_path"]
        self._chunks_size = int(info["chunks_size"])

        self._unify = bool(unify_action)
        if self._unify:
            self._action_dst = parse_unify_spec(unify_action_map, UNIFY_DIM)
            self._state_dst = parse_unify_spec(unify_state_map or unify_action_map, UNIFY_DIM)
            if len(self._action_dst) != EEF10_DIM or len(self._state_dst) != EEF10_DIM:
                raise ValueError("lff unify maps must cover exactly 10 source dims.")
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

        self._episodes = [json.loads(l) for l in open(self._dir / "meta" / "episodes.jsonl")]
        self._index: List[Tuple[int, int]] = []
        for i, ep in enumerate(self._episodes):
            last = int(ep["length"]) - self._num_frames
            for offset in range(0, last + 1, self._window_stride):
                self._index.append((i, offset))
        self._arrays: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        logger.info("lff(%s): %d episodes, %d windows from %s", self._split, len(self._episodes), len(self._index), self._dir)

    # ------------------------------------------------------------------ io
    def _episode_file(self, template: str, ep_idx: int, **kw) -> str:
        return str(self._dir / template.format(episode_chunk=ep_idx // self._chunks_size, episode_index=ep_idx, **kw))

    def episode_arrays(self, i: int) -> Tuple[np.ndarray, np.ndarray]:
        """(state8, action7) over the whole episode (cached per worker; ~900 x 15 floats each)."""
        if i not in self._arrays:
            ep_idx = int(self._episodes[i]["episode_index"])
            df = pd.read_parquet(self._episode_file(self._data_path, ep_idx), columns=["state", "actions", "frame_index"])
            if not (df["frame_index"].to_numpy() == np.arange(len(df))).all():
                raise ValueError(f"episode {ep_idx}: frame_index is not 0..T-1")
            self._arrays[i] = (np.stack(df["state"].to_numpy()).astype(np.float32), np.stack(df["actions"].to_numpy()).astype(np.float32))
        return self._arrays[i]

    def canvases(self, i: int, frame_ids: Sequence[int]) -> List[Image.Image]:
        ep_idx = int(self._episodes[i]["episode_index"])
        frames = {cam: decode_frames(self._episode_file(self._video_path, ep_idx, video_key=cam), frame_ids, self._fps) for cam in CAMERAS}
        return [
            assemble_multiview_layout({cam: Image.fromarray(frames[cam][j]) for cam in CAMERAS}, list(CAMERA_LAYOUT), self._height, self._width)
            for j in range(len(frame_ids))
        ]

    def _normalize(self, arr: np.ndarray, stats: dict) -> np.ndarray:
        out = np.array(apply_normalization(arr, stats, self._normalize_mode), dtype=np.float32, copy=True)
        out[..., list(ROT6D_DIMS)] = arr[..., list(ROT6D_DIMS)]
        return out

    # ---------------------------------------------------------------- dataset
    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, idx: int) -> dict:
        i, offset = self._index[idx]
        ep = self._episodes[i]
        state8, action7 = self.episode_arrays(i)
        T_action = self._num_frames - 1
        video = self.canvases(i, list(range(offset, offset + self._num_frames, self._video_stride)))
        action = self._normalize(lff_action7_to_eef10(action7[offset : offset + T_action]), self._action_stats)
        proprio = self._normalize(lff_state8_to_eef10(state8[offset : offset + 1]), self._state_stats)
        if self._unify:
            action, action_dim_mask = map_to_unify(action, self._action_dst, UNIFY_DIM)
            proprio, state_dim_mask = map_to_unify(proprio, self._state_dst, UNIFY_DIM)
        else:
            action_dim_mask = state_dim_mask = None
        return {
            "video": video,
            "prompt": ep["tasks"][0],
            "action": torch.from_numpy(np.ascontiguousarray(action, dtype=np.float32)),
            "action_mask": torch.from_numpy(build_action_mask_2d(T_action, self._out_dim, T_action, dim_mask=action_dim_mask)),
            "proprio": torch.from_numpy(np.ascontiguousarray(proprio, dtype=np.float32)),
            "proprio_mask": torch.from_numpy(build_proprio_mask_2d(self._out_dim, enabled=True, dim_mask=state_dim_mask)),
            "video_mask": torch.ones(len(video), dtype=torch.bool),
            "episode_index": int(ep["episode_index"]),
            "offset": int(offset),
        }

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

    @classmethod
    def from_config(cls, config, split: str = "train") -> "LFFDataset":
        from openwam.dataloader.utils import get_cfg

        dataset_dir = get_cfg(config, "dataset_dir")
        if dataset_dir is None:
            raise ValueError("lff: missing dataset_dir")
        kwargs: Dict[str, Any] = {"split": split}
        for key in cls.CONFIG_KEYS:
            v = get_cfg(config, key, None)
            if v is None:
                continue
            kwargs[key] = list(v) if key in ("unify_action_map", "unify_state_map") else v
        return cls(dataset_dir=str(dataset_dir), **kwargs)


__all__ = ["LFFDataset", "decode_frames", "eef10_to_lff_action7", "lff_action7_to_eef10", "lff_state8_to_eef10", "rotvec_to_rot6d"]
