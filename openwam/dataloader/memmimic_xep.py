"""MemMimic push_cube with cross-episode memory (xep): the previous episode of a session as context.

The push_cube friction is hidden and only revealed by pushing; within an episode the expert binary-searches the
push speed (GMP heuristic). Here a *session* is two episodes with the same friction (memory-openwam docs/11,
2026-10-06):

* episode 1 = an original MemMimic episode (binary search from scratch);
* episode 2 = a GMP rollout with ``known_friction``: the expert already knows the friction from episode 1 and
  pushes at the right speed from the first trial (``env/modules/tasks/push_cube.py``).

The reader sees a merged zarr (``dataset_dir``) holding both kinds. ``prior_map`` (JSON ``{"<episode>": <prior
episode>}``) marks the episode-2s; their windows carry episode 1 as one context episode (age 1) in front of their
own history, using the slot layout of :func:`openwam.dataloader.libero_xep.assemble_xep_memory`:

    [current anchor | episode-1 anchor + its last (xep_latents_per_episode - 1) latents | current history]

Episodes without a prior (the original 500) are plain MemMimic samples, so the within-episode binary search stays
in the training mix. Both kinds need the per-episode latent cache (``memory_latent_cache_dir``).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, ClassVar, Dict, Optional, Tuple

import torch

from openwam.dataloader.libero_xep import assemble_xep_memory, select_latents
from openwam.dataloader.memmimic import MemMimicDataset

logger = logging.getLogger(__name__)


class MemMimicXepDataset(MemMimicDataset):
    DATASET_NAME = "MemMimicXep"

    CONFIG_KEYS: ClassVar[Tuple[str, ...]] = MemMimicDataset.CONFIG_KEYS + (
        "prior_map",
        "xep_latents_per_episode",
        "xep_select",
        "xep_gap",
    )

    def __init__(
        self,
        dataset_dir: str,
        *,
        prior_map: Optional[str] = None,
        xep_latents_per_episode: int = 16,
        xep_select: str = "tail",
        xep_gap: int = 2,
        **kwargs: Any,
    ):
        super().__init__(dataset_dir, **kwargs)
        if not self._memory_enabled:
            raise ValueError("memmimic_xep needs memory_enabled=true.")
        if self._cache_dir is None:
            raise ValueError("memmimic_xep needs memory_latent_cache_dir (context episodes come from the latent cache).")
        if self._memory_action_history:
            raise ValueError("memmimic_xep does not support memory_action_history.")
        self._prior: Dict[int, int] = {}
        if prior_map:
            raw = json.loads(Path(prior_map).read_text())
            self._prior = {int(k): int(v) for k, v in raw.items()}
        self._xep_budget = int(xep_latents_per_episode)
        if self._xep_budget < 1:
            raise ValueError("xep_latents_per_episode must be >= 1.")
        if xep_select not in ("tail", "uniform"):
            raise ValueError(f"xep_select must be 'tail' or 'uniform', got {xep_select!r}")
        self._xep_select = xep_select
        self._xep_gap = int(xep_gap)
        n_ctx = sum(1 for e in self._episodes if e in self._prior)
        missing = [e for e in self._episodes if e in self._prior and self._prior[e] in self._prior]
        if missing:
            raise ValueError(f"prior episodes must not have priors themselves (chains unsupported): {missing[:5]}")
        logger.info(
            "MemMimicXep(%s): %d episodes, %d with a prior episode (%s %d latents, gap %d)",
            self._split, len(self._episodes), n_ctx, self._xep_select, self._xep_budget, self._xep_gap,
        )

    def _lat(self, e: int) -> torch.Tensor:
        path = self._cache_dir / f"episode_{e}.pt"
        lat = torch.load(path, map_location="cpu", weights_only=True)
        if lat.ndim != 4:
            raise ValueError(f"{path}: expected (z, T_lat, h, w), got {tuple(lat.shape)}")
        return lat

    def prior_of(self, e: int) -> Optional[int]:
        return self._prior.get(int(e))

    def __getitem__(self, idx: int) -> dict:
        sample = super().__getitem__(idx)
        e = int(sample["episode_index"])
        prior = self._prior.get(e)
        if prior is None:
            return sample
        cur_mem = sample.pop("memory_latents", None)
        if cur_mem is None:
            raise ValueError(f"episode {e}: memory_latents missing (latent cache file absent?)")
        prior_lat = self._lat(prior)
        sel = select_latents(int(prior_lat.shape[1]), self._xep_budget, self._xep_select)
        mem = assemble_xep_memory(
            cur_mem, sample["memory_times"], int(sample["memory_context_index"]), [(prior_lat, sel)], self._xep_gap
        )
        sample.update(mem)
        sample["prior_episode_index"] = int(prior)
        return sample

    @classmethod
    def from_config(cls, config, split: str = "train") -> "MemMimicXepDataset":
        from openwam.dataloader.utils import get_cfg

        dataset_dir = get_cfg(config, "dataset_dir")
        if dataset_dir is None:
            raise ValueError("memmimic_xep: missing dataset_dir")
        kwargs: Dict[str, Any] = {"split": split}
        for key in cls.CONFIG_KEYS:
            v = get_cfg(config, key, None)
            if v is None and key != "normalize_mode":
                continue
            if key == "normalize_mode" and not hasattr(config, key) and (not hasattr(config, "get") or key not in config):
                continue
            kwargs[key] = v
        return cls(dataset_dir=str(dataset_dir), **kwargs)


__all__ = ["MemMimicXepDataset"]
