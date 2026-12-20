"""LIBERO reader with cross-episode memory (xep): current episode + its own history + other attempts.

Reads the packed cache written by ``scripts/build_libero_xep_cache.py`` (one directory: ``index.json``,
``arrays/<key>.npz`` eef10 state/action, ``lat/<key>.pt`` VAE latents), so a sample never decodes a
video or runs the VAE: the window arrives as ``video_latents`` and the memory as
``memory_slot_latents`` already in slot order.

A sample is a window of a *current* episode (a LIBERO no-noops demo or a LIBERO-Recovery expert
takeover) starting on a latent boundary (step ``16c``), plus

* intra-episode memory: the current episode's anchor and newest history latents (``memory_max_latents``,
  the same anchor + newest rule as MemMimic / the deploy buffer);
* cross-episode memory (``xep_*``): up to ``xep_max_episodes`` failed rollouts of the same task,
  separated from each other and from the current episode by resets. For an expert takeover the most
  recent context episode is, with ``xep_paired_prefix``, its own failed rollout up to the takeover
  step (what an evaluation would inject before taking over from that failure state); the others are
  other failed attempts at the task. Rollouts that host a held-out eval scene of the chosen split are
  never used. Each context episode keeps its anchor plus ``xep_latents_per_episode - 1`` latents
  (``xep_select``: ``uniform`` over the attempt or ``tail``; the paired prefix always keeps its tail,
  the moments before the takeover).

Slot layout handed to the model (see ``build_memory_token_layout(memory_episodes=...)``)::

    slot order : [current anchor | context episodes, oldest first | current history]
    memory_times: one stream axis -- context episode j occupies [start_j + latent index], episodes are
                  separated by ``xep_gap`` empty latent steps, the current episode starts after them
    memory_episodes: age per slot (0 = current, 1 = the most recent context episode, ...)

The slot plan of a sample is a pure function of ``(seed, epoch, index)`` (:meth:`plan`), so a
length-bucketing batch sampler can size every sample without loading it (:meth:`num_slots`,
:class:`XepBucketBatchSampler`).

Actions / proprio follow OpenWAM-Alpha-Sim-LIBERO's ``native_delta_eef10`` contract, min-max
normalized with that checkpoint's statistics (rot6d passed through), mapped to the 80-D unified
layout with ``unify_action_map`` (``["0-9"]``).
"""

from __future__ import annotations

import json
import logging
import math
from collections import OrderedDict
from pathlib import Path
from typing import Any, ClassVar, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch

from openwam.dataloader.bases import BaseDataset
from openwam.dataloader.utils.eef import build_action_mask_2d, build_proprio_mask_2d
from openwam.dataloader.utils.normalization import ROT6D_DIMS_ARM10, apply_normalization, materialize_eef_stats
from openwam.dataloader.utils.unify_action import UNIFY_DIM, map_to_unify, parse_unify_spec

logger = logging.getLogger(__name__)

EEF10_DIM = 10
VIDEO_STRIDE = 4
LATENT_STEPS = 16  # control steps per latent: video_stride * VAE temporal factor 4
NUM_FRAMES = 33
T_ACTION = NUM_FRAMES - 1
DEFAULT_STATS = "/mnt/cpfs/workspace/models/openwam/OpenWAM-Alpha-Sim-LIBERO/normalization_stats.npy"
LATENT_MARKER = "precomputed-latent"  # non-None first_frame_image: TI2V first-frame conditioning stays on


def episode_latents(length: int) -> int:
    """Whole latents the cache stores for an episode of ``length`` steps (s_0..s_{4m})."""
    k = (int(length) - 1) // VIDEO_STRIDE
    return k // 4 + 1


def memory_times(c: int, max_latents: int) -> List[int]:
    """Anchor + newest history (the MemMimic / deploy-buffer rule)."""
    if c + 1 <= max_latents:
        return list(range(c + 1))
    return [0] + list(range(c - max_latents + 2, c + 1))


def select_latents(n_lat: int, budget: int, mode: str) -> List[int]:
    """Anchor (0) + up to ``budget - 1`` more of ``1..n_lat-1``, strictly increasing."""
    if n_lat <= 0:
        return []
    budget = max(1, int(budget))
    if n_lat <= budget:
        return list(range(n_lat))
    k = budget - 1
    if k == 0:
        return [0]
    if mode == "tail":
        return [0] + list(range(n_lat - k, n_lat))
    if mode != "uniform":
        raise ValueError(f"xep_select must be 'uniform' or 'tail', got {mode!r}")
    rest = n_lat - 1  # candidates 1..rest
    if k == 1:
        return [0, rest]
    picks = [1 + round(j * (rest - 1) / (k - 1)) for j in range(k)]
    return [0] + sorted(set(picks))


def assemble_xep_memory(
    cur_mem: torch.Tensor, cur_times: Sequence[int], c: int, ctx: Sequence[Tuple[torch.Tensor, Sequence[int]]], gap: int
) -> dict:
    """Slot layout shared by training (:meth:`LiberoXepDataset._memory`) and deployment.

    ``cur_mem`` ``(z, T, h, w)``: the current episode's latents (index = latent time), ``cur_times`` its kept
    slots (anchor first), ``c`` the window's latent index; ``ctx`` = ``[(latents (z, T_j, h, w), kept
    indices)]`` for the context episodes, oldest first. Returns the ``memory_*`` sample keys.
    """
    cur_times = list(cur_times)
    if not ctx:
        return {
            "memory_slot_latents": cur_mem[:, cur_times].clone(),
            "memory_times": cur_times,
            "memory_context_index": int(c),
        }
    ctx_lat, ctx_times, ctx_eps = [], [], []
    t = 0
    for rank, (mem_o, sel) in enumerate(ctx):  # oldest first
        sel = list(sel)
        ctx_lat.append(mem_o[:, sel])
        ctx_times += [t + s for s in sel]
        ctx_eps += [len(ctx) - rank] * len(sel)
        t += sel[-1] + 1 + int(gap)
    off = t
    slot_lat = torch.cat([cur_mem[:, cur_times[:1]], *ctx_lat, cur_mem[:, cur_times[1:]]], dim=1)
    return {
        "memory_slot_latents": slot_lat.contiguous(),
        "memory_times": [off + cur_times[0]] + ctx_times + [off + x for x in cur_times[1:]],
        "memory_episodes": [0] + ctx_eps + [0] * (len(cur_times) - 1),
        "memory_context_index": int(off + c),
    }


def paired_prefix_latents(rollout_length: int, step: int, budget: int) -> List[int]:
    """Kept latents of a failed rollout's prefix up to a takeover at snapshot ``step`` (raw frame
    ``step + 1``): whole latents only, anchor + tail."""
    n_prefix = min((int(step) + 1) // LATENT_STEPS + 1, episode_latents(rollout_length))
    return select_latents(n_prefix, budget, "tail")


class LiberoXepDataset(BaseDataset):
    DATASET_NAME = "LIBERO-xep"
    DEPLOY_ACTION_MODE = "eef"
    CONFIG_KEYS: ClassVar[Tuple[str, ...]] = (
        "cache_dir",
        "kinds",
        "suites",
        "eval_split",
        "normalization_stats_path",
        "normalize_mode",
        "unify_action",
        "unify_action_map",
        "unify_state_map",
        "memory_enabled",
        "memory_max_latents",
        "xep_enabled",
        "xep_max_episodes",
        "xep_p_empty",
        "xep_latents_per_episode",
        "xep_select",
        "xep_paired_prefix",
        "xep_gap",
        "seed",
        "lat_cache_items",
        "only_cached",
    )

    def __init__(
        self,
        cache_dir: str,
        *,
        split: str = "train",
        kinds: Sequence[str] = ("expert", "demo"),
        suites: Sequence[str] = ("spatial", "object"),
        eval_split: str = "strict",
        normalization_stats_path: Optional[str] = DEFAULT_STATS,
        normalize_mode: Optional[str] = "min-max",
        unify_action: bool = True,
        unify_action_map: Any = ("0-9",),
        unify_state_map: Any = None,
        memory_enabled: bool = True,
        memory_max_latents: int = 40,
        xep_enabled: bool = True,
        xep_max_episodes: int = 2,
        xep_p_empty: float = 0.2,
        xep_latents_per_episode: int = 8,
        xep_select: str = "uniform",
        xep_paired_prefix: bool = True,
        xep_gap: int = 2,
        seed: int = 0,
        lat_cache_items: int = 64,
        only_cached: bool = False,
    ):
        super().__init__()
        self._cache_dir = Path(cache_dir)
        index_path = self._cache_dir / "index.json"
        if not index_path.is_file():
            raise FileNotFoundError(f"xep cache index missing: {index_path} (run scripts/build_libero_xep_cache.py)")
        if eval_split not in ("strict", "balanced"):
            raise ValueError(f"eval_split must be 'strict' or 'balanced', got {eval_split!r}")
        if split not in ("train", "all"):
            raise ValueError(f"LiberoXepDataset split must be 'train' or 'all', got {split!r}")
        if xep_select not in ("uniform", "tail"):
            raise ValueError(f"xep_select must be 'uniform' or 'tail', got {xep_select!r}")
        if not 0.0 <= float(xep_p_empty) <= 1.0:
            raise ValueError("xep_p_empty must be in [0, 1].")
        self._split, self._eval_split = split, eval_split
        self._normalize_mode = None if normalize_mode in (None, "none", "null") else str(normalize_mode)
        self._memory_enabled = bool(memory_enabled)
        self._memory_max_latents = int(memory_max_latents)
        self._xep_enabled = bool(xep_enabled) and self._memory_enabled
        self._xep_max_episodes = int(xep_max_episodes)
        self._xep_p_empty = float(xep_p_empty)
        self._xep_budget = int(xep_latents_per_episode)
        self._xep_select = xep_select
        self._xep_paired_prefix = bool(xep_paired_prefix)
        self._xep_gap = int(xep_gap)
        self._seed = int(seed)
        self._epoch = 0
        self._lat_cache_items = int(lat_cache_items)
        self._lat_cache: "OrderedDict[str, dict]" = OrderedDict()
        self._arr_cache: Dict[str, dict] = {}

        index = json.loads(index_path.read_text())
        self._eps: List[dict] = index["episodes"]
        self._by_key = {ep["key"]: i for i, ep in enumerate(self._eps)}
        kinds, suites = set(kinds), set(suites)
        if only_cached:  # debug / smoke tests on a partially built cache
            have = {p.stem for p in (self._cache_dir / "lat").glob("*.pt")}
            self._cached = {ep["key"] for ep in self._eps if ep["key"].replace("/", "_") in have}
        else:
            self._cached = None
        ok = lambda ep: self._cached is None or ep["key"] in self._cached  # noqa: E731
        test_flag = f"test_{eval_split}"
        # context pool: failed rollouts per (suite, task), never a held-out eval rollout
        self._pool: Dict[Tuple[str, str], List[int]] = {}
        for i, ep in enumerate(self._eps):
            if ep["kind"] == "fail" and ep["suite"] in suites and not ep.get(test_flag, False) and ok(ep):
                self._pool.setdefault((ep["suite"], ep["task"]), []).append(i)
        # current-episode windows
        train_flag = f"train_{eval_split}"
        self._index: List[Tuple[int, int]] = []
        for i, ep in enumerate(self._eps):
            if ep["kind"] not in kinds or ep["kind"] == "fail" or ep["suite"] not in suites:
                continue
            if ep["kind"] == "expert" and split == "train" and not ep.get(train_flag, False):
                continue
            if not ok(ep):
                continue
            for start in ep["windows"]:
                self._index.append((i, int(start) // LATENT_STEPS))
        if not self._index:
            raise ValueError(f"xep: no windows for kinds={sorted(kinds)} suites={sorted(suites)} split={split}")

        self._unify = bool(unify_action)
        if self._unify:
            self._action_dst = parse_unify_spec(unify_action_map, UNIFY_DIM)
            self._state_dst = parse_unify_spec(unify_state_map or unify_action_map, UNIFY_DIM)
            if len(self._action_dst) != EEF10_DIM or len(self._state_dst) != EEF10_DIM:
                raise ValueError("xep unify maps must cover exactly the 10 eef10 dims.")
            self._out_dim = UNIFY_DIM
        else:
            self._action_dst = self._state_dst = None
            self._out_dim = EEF10_DIM
        self._action_stats = self._state_stats = None
        self.normalization_stats_path = None
        if self._normalize_mode is not None:
            stats_path = Path(normalization_stats_path or DEFAULT_STATS)
            raw = np.load(stats_path, allow_pickle=True).item()
            for key in ("eef", "eef_state"):
                rep = raw[key].get("representation")
                if rep != "native_delta_eef10":
                    raise ValueError(f"{stats_path}:{key} representation={rep!r}, expected 'native_delta_eef10'")
            mk = lambda block: materialize_eef_stats(  # noqa: E731
                dict(block), self._normalize_mode, dim=EEF10_DIM, strict_minmax=False,
                source_hint=str(stats_path), force_rot6d_identity=True,
            )
            self._action_stats, self._state_stats = mk(raw["eef"]), mk(raw["eef_state"])
            self.normalization_stats_path = str(stats_path)
        n_ctx = sum(len(v) for v in self._pool.values())
        logger.info(
            "LIBERO-xep(%s/%s): %d windows from %d current episodes; context pool %d failed rollouts over %d tasks; "
            "memory=%s xep=%s (max_eps=%d, per_ep=%d, %s, p_empty=%.2f)",
            split, eval_split, len(self._index), len({e for e, _ in self._index}), n_ctx, len(self._pool),
            self._memory_enabled, self._xep_enabled, self._xep_max_episodes, self._xep_budget, self._xep_select,
            self._xep_p_empty,
        )

    # ------------------------------------------------------------------ epoch / planning
    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def _rng(self, idx: int) -> np.random.Generator:
        return np.random.default_rng([self._seed, self._epoch, int(idx)])

    def plan(self, idx: int) -> dict:
        """Slot plan of sample ``idx`` for the current epoch (index-only, no IO)."""
        e, c = self._index[idx]
        ep = self._eps[e]
        cur = memory_times(c, self._memory_max_latents) if self._memory_enabled else []
        ctx: List[Tuple[int, List[int]]] = []  # (episode id, latent indices), oldest first
        if self._xep_enabled and self._xep_max_episodes > 0:
            rng = self._rng(idx)
            if rng.random() >= self._xep_p_empty:
                paired = None
                if (
                    ep["kind"] == "expert"
                    and self._xep_paired_prefix
                    and ep.get("rollout") in self._by_key
                    and (self._cached is None or ep["rollout"] in self._cached)
                ):
                    r = self._by_key[ep["rollout"]]
                    paired = (r, paired_prefix_latents(self._eps[r]["length"], int(ep["step"]), self._xep_budget))
                pool = [i for i in self._pool.get((ep["suite"], ep["task"]), []) if paired is None or i != paired[0]]
                lo = 0 if paired is not None else 1
                hi = self._xep_max_episodes - (1 if paired is not None else 0)
                n_other = int(rng.integers(lo, hi + 1)) if hi >= lo else 0
                n_other = min(n_other, len(pool))
                if n_other:
                    for o in rng.choice(pool, size=n_other, replace=False).tolist():
                        ctx.append((int(o), select_latents(episode_latents(self._eps[o]["length"]), self._xep_budget, self._xep_select)))
                if paired is not None:
                    ctx.append(paired)
        return {"episode": e, "c": c, "cur": cur, "ctx": ctx}

    def num_slots(self, idx: int) -> int:
        p = self.plan(idx)
        return len(p["cur"]) + sum(len(s) for _, s in p["ctx"])

    # ------------------------------------------------------------------ IO
    def _lat(self, e: int) -> dict:
        key = self._eps[e]["key"]
        hit = self._lat_cache.get(key)
        if hit is not None:
            self._lat_cache.move_to_end(key)
            return hit
        obj = torch.load(self._cache_dir / "lat" / (key.replace("/", "_") + ".pt"), map_location="cpu", weights_only=True)
        self._lat_cache[key] = obj
        while len(self._lat_cache) > self._lat_cache_items:
            self._lat_cache.popitem(last=False)
        return obj

    def _arrays(self, e: int) -> dict:
        key = self._eps[e]["key"]
        hit = self._arr_cache.get(key)
        if hit is None:
            with np.load(self._cache_dir / "arrays" / (key.replace("/", "_") + ".npz")) as z:
                hit = {"state10": z["state10"], "action10": z["action10"]}
            self._arr_cache[key] = hit
        return hit

    def _norm(self, arr: np.ndarray, stats: Optional[dict]) -> np.ndarray:
        raw = np.asarray(arr, dtype=np.float32)
        if self._normalize_mode is None:
            return raw.copy()
        out = np.array(apply_normalization(raw, stats, self._normalize_mode), dtype=np.float32, copy=True)
        out[..., ROT6D_DIMS_ARM10] = raw[..., ROT6D_DIMS_ARM10]
        return out

    # ------------------------------------------------------------------ dataset
    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, idx: int) -> dict:
        p = self.plan(idx)
        e, c = p["episode"], p["c"]
        ep = self._eps[e]
        start = c * LATENT_STEPS
        arrs = self._arrays(e)
        T = len(arrs["action10"])
        n_valid = max(0, min(T_ACTION, T - start))
        rows = np.minimum(np.arange(start, start + T_ACTION), T - 1)
        action = self._norm(arrs["action10"][rows], self._action_stats)
        proprio = self._norm(arrs["state10"][start : start + 1], self._state_stats)
        if self._unify:
            action, a_dim = map_to_unify(action, self._action_dst, UNIFY_DIM)
            proprio, s_dim = map_to_unify(proprio, self._state_dst, UNIFY_DIM)
        else:
            a_dim = s_dim = None
        lat = self._lat(e)
        win = lat["win"]
        if win is None or c >= win.shape[0]:
            raise IndexError(f"{ep['key']}: no cached window {c}")
        video_mask = torch.from_numpy(start + VIDEO_STRIDE * np.arange(9) <= T - 1)
        sample = {
            "video": None,
            "video_latents": win[c].clone(),
            "first_frame_image": [LATENT_MARKER],
            "vace_video": None,
            "prompt": ep["task"],
            "action": torch.from_numpy(np.ascontiguousarray(action, dtype=np.float32)),
            "action_mask": torch.from_numpy(build_action_mask_2d(T_ACTION, self._out_dim, n_valid, dim_mask=a_dim)),
            "proprio": torch.from_numpy(np.ascontiguousarray(proprio, dtype=np.float32)),
            "proprio_mask": torch.from_numpy(build_proprio_mask_2d(self._out_dim, enabled=True, dim_mask=s_dim)),
            "video_mask": video_mask,
            "episode_key": ep["key"],
            "offset": int(start),
        }
        if self._memory_enabled:
            sample.update(self._memory(p, lat["mem"]))
        return sample

    def _memory(self, p: dict, cur_mem: torch.Tensor) -> dict:
        c = p["c"]
        if cur_mem.shape[1] <= c:
            raise ValueError(f"{self._eps[p['episode']]['key']}: memory latents {tuple(cur_mem.shape)} do not reach c={c}")
        ctx = [(self._lat(o)["mem"], sel) for o, sel in p["ctx"]]
        return assemble_xep_memory(cur_mem, p["cur"], c, ctx, self._xep_gap)

    # ------------------------------------------------------------------ metadata
    @property
    def action_dim(self) -> int:
        return self._out_dim

    @property
    def normalization_stats(self) -> Optional[dict]:
        return self._action_stats

    def make_batch_sampler(self, batch_size: int, *, world_size: int, seed: int, drop_last: bool = True):
        return XepBucketBatchSampler(self, batch_size=batch_size, world_size=world_size, seed=seed, drop_last=drop_last)

    @classmethod
    def from_config(cls, config, split: str = "train") -> "LiberoXepDataset":
        from openwam.dataloader.utils import get_cfg

        cache_dir = get_cfg(config, "cache_dir")
        if cache_dir is None:
            raise ValueError("libero_xep: missing cache_dir")
        kwargs: Dict[str, Any] = {"split": split}
        for key in cls.CONFIG_KEYS:
            if key == "cache_dir":
                continue
            v = get_cfg(config, key, None)
            if v is None and key != "normalize_mode":
                continue
            if key in ("kinds", "suites", "unify_action_map", "unify_state_map") and v is not None:
                v = list(v)
            kwargs[key] = v
        return cls(cache_dir=str(cache_dir), **kwargs)


class XepBucketBatchSampler(torch.utils.data.Sampler):
    """Length-bucketed batches that keep every optimizer step's work balanced across ranks.

    Each epoch: size every sample by its memory slot count (``dataset.num_slots``, index-only), shuffle,
    cut into mega-chunks, sort each chunk by length, group ``batch_size * world_size`` consecutive
    samples into one *step* (similar lengths -> little padding inside a per-GPU batch AND no rank
    waiting for a much longer one), shuffle the steps, and emit each step as ``world_size`` per-GPU
    batches in rank order. accelerate's ``BatchSamplerShard`` then hands batch ``i`` to rank
    ``i % world_size``. The order depends only on ``(seed, epoch)``, identical on every rank.
    """

    def __init__(self, dataset: LiberoXepDataset, *, batch_size: int, world_size: int, seed: int, drop_last: bool = True, chunk_steps: int = 64):
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.world_size = max(1, int(world_size))
        self.seed = int(seed)
        self.drop_last = bool(drop_last)
        self.chunk_steps = int(chunk_steps)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)
        self.dataset.set_epoch(epoch)

    def _steps(self) -> List[List[int]]:
        # The trainer sets the epoch on the dataset (workers are re-forked each epoch and inherit it),
        # so read it from there: sampler and workers then plan every sample identically.
        epoch = int(getattr(self.dataset, "_epoch", self.epoch))
        n = len(self.dataset)
        rng = np.random.default_rng([self.seed, epoch, 7])
        order = rng.permutation(n)
        lengths = np.array([self.dataset.num_slots(int(i)) for i in range(n)])
        step = self.batch_size * self.world_size
        chunk = step * self.chunk_steps
        steps: List[List[int]] = []
        for lo in range(0, n, chunk):
            part = order[lo : lo + chunk]
            part = part[np.argsort(lengths[part], kind="stable")]
            for s in range(0, len(part), step):
                grp = part[s : s + step]
                if len(grp) == step or not self.drop_last:
                    steps.append(grp.tolist())
        perm = rng.permutation(len(steps))
        return [steps[i] for i in perm]

    def __iter__(self) -> Iterator[List[int]]:
        for grp in self._steps():
            for r in range(self.world_size):
                b = grp[r * self.batch_size : (r + 1) * self.batch_size]
                if b:
                    yield b

    def __len__(self) -> int:
        n = len(self.dataset)
        step = self.batch_size * self.world_size
        if self.drop_last:
            # full steps only (a chunk's remainder is dropped per chunk)
            chunk = step * self.chunk_steps
            full = (n // chunk) * self.chunk_steps + (n % chunk) // step
            return full * self.world_size
        return math.ceil(n / self.batch_size)


__all__ = [
    "LiberoXepDataset",
    "XepBucketBatchSampler",
    "assemble_xep_memory",
    "episode_latents",
    "memory_times",
    "paired_prefix_latents",
    "select_latents",
]
