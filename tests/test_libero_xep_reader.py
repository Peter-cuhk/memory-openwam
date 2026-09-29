"""LIBERO-xep reader on the real cache (skipped when the cache is absent)."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import torch

from openwam.dataloader.libero_xep import LiberoXepDataset, XepBucketBatchSampler, select_latents
from openwam.model.architectures.utils.memory_layout import build_memory_token_layout

CACHE = Path(os.environ.get("XEP_CACHE", "/mnt/cpfs/workspace/memory-openwam/cache/libero_xep"))
pytestmark = pytest.mark.skipif(not (CACHE / "index.json").is_file(), reason="xep cache not built")


def _ds(**kw):
    return LiberoXepDataset(str(CACHE), only_cached=True, **kw)


def test_select_latents():
    assert select_latents(5, 8, "uniform") == [0, 1, 2, 3, 4]
    assert select_latents(18, 8, "tail") == [0, 11, 12, 13, 14, 15, 16, 17]
    u = select_latents(18, 8, "uniform")
    assert u[0] == 0 and u[-1] == 17 and len(u) == 8 and u == sorted(set(u))
    assert select_latents(10, 1, "uniform") == [0]


def test_samples_are_consistent_and_layout_valid():
    ds = _ds()
    rng = np.random.default_rng(0)
    n_ctx = 0
    for idx in rng.choice(len(ds), size=min(60, len(ds)), replace=False).tolist():
        s = ds[idx]
        assert s["video_latents"].shape == (48, 3, 24, 20)
        assert s["action"].shape == (32, 80) and s["action_mask"].shape == (32, 80)
        assert s["proprio"].shape == (1, 80)
        assert torch.isfinite(s["action"]).all() and torch.isfinite(s["proprio"]).all()
        assert s["action_mask"][:, 10:].sum() == 0 and s["action_mask"][0, :10].all()
        lat = s["memory_slot_latents"]
        times = s["memory_times"]
        eps = s.get("memory_episodes")
        assert lat.shape[1] == len(times) == ds.num_slots(idx)
        assert max(times) < 1024
        # the model-side layout accepts it (raises on any ordering violation)
        build_memory_token_layout(
            memory_times=[times], context_index=[s["memory_context_index"]], tokens_per_frame=120,
            grid_height=12, grid_width=10, gist_per_latent=8, window_frames=3,
            memory_episodes=None if eps is None else [eps],
        )
        if eps is not None and max(eps) > 0:
            n_ctx += 1
            # current anchor latent is this episode's latent 0; plan is deterministic
            p1, p2 = ds.plan(idx), ds.plan(idx)
            assert p1 == p2
    assert n_ctx > 0


def test_paired_prefix_is_most_recent_context():
    ds = _ds(xep_p_empty=0.0, xep_max_episodes=1)
    found = 0
    for idx in range(len(ds)):
        e, _ = ds._index[idx]
        ep = ds._eps[e]
        if ep["kind"] != "expert":
            continue
        p = ds.plan(idx)
        if not p["ctx"]:
            continue
        r, sel = p["ctx"][-1]
        assert ds._eps[r]["key"] == ep["rollout"]
        assert sel[-1] == min((ep["step"] + 1) // 16, ds._eps[r]["length"])  # tail ends at the takeover latent
        found += 1
        if found > 20:
            break
    assert found > 0


def test_bucket_sampler_balances_ranks():
    ds = _ds()
    bs = XepBucketBatchSampler(ds, batch_size=2, world_size=4, seed=1)
    batches = list(iter(bs))
    assert len(batches) == len(bs) and len(batches) % 4 == 0
    flat = [i for b in batches for i in b]
    assert len(flat) == len(set(flat))
    spreads = []
    for s in range(0, len(batches), 4):
        lens = [ds.num_slots(i) for b in batches[s : s + 4] for i in b]
        spreads.append(max(lens) - min(lens))
    assert np.median(spreads) <= 4
    ds.set_epoch(1)
    assert list(iter(bs)) != batches  # reshuffled per epoch


def test_deploy_context_matches_training_layout():
    """WAMPolicy's memory_context loading + assemble_xep_memory == the reader's sample (paired prefix)."""
    from openwam.dataloader.libero_xep import assemble_xep_memory
    from openwam.deploy.policy import WAMPolicy

    ds = LiberoXepDataset(str(CACHE), xep_p_empty=0.0, xep_max_episodes=1)
    checked = 0
    for idx in range(0, len(ds), 97):
        e, c = ds._index[idx]
        ep = ds._eps[e]
        p = ds.plan(idx)
        if ep["kind"] != "expert" or not p["ctx"]:
            continue
        s = ds[idx]
        ctx = WAMPolicy._load_xep_context(
            {"cache_dir": str(CACHE), "gap": 2, "episodes": [{"key": ep["rollout"], "step": ep["step"], "budget": 8}]}
        )
        cur_mem = ds._lat(e)["mem"]
        d = assemble_xep_memory(cur_mem, p["cur"], c, ctx, 2)
        assert d["memory_times"] == s["memory_times"] and d["memory_episodes"] == s["memory_episodes"]
        assert d["memory_context_index"] == s["memory_context_index"]
        assert torch.equal(d["memory_slot_latents"], s["memory_slot_latents"])
        checked += 1
        if checked >= 10:
            break
    assert checked > 0
