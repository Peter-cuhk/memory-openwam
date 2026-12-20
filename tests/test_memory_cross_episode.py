"""Cross-episode memory: layout / mask rules and parallel == streaming across resets.

Semantics under test (``build_memory_token_layout(memory_episodes=...)``): all slots live on one
stream time axis (older episodes first, a reset gap, then the current episode). Memory-write rows
see the anchor (first slot) and ``F_{t-1}`` of their own episode and every gist up to their time,
whatever episode it came from; readers see the current anchor and every gist. That is exactly a
KV-cache stream that, at each episode reset, drops the old anchor / recent frame and keeps gists.
"""

from __future__ import annotations

import pytest
import torch

from openwam.model.architectures.utils.memory_layout import (
    MemoryRole,
    build_memory_joint_mask,
    build_memory_rope_freqs,
    build_memory_token_layout,
    build_memory_video_mask,
)
from openwam.model.architectures.utils.memory_tokens import MemoryConfig, MemoryTokens

from tests.test_memory_layout import _block_stream, _tiny_backbone

TPF, G, WIN = 4, 3, 3

# slot order: [current anchor, ctx ep2 (oldest), ctx ep1, current history]
TIMES = [9, 0, 1, 4, 5, 6, 10, 11]
EPS = [0, 2, 2, 1, 1, 1, 0, 0]
C = 11


def _layout(times=TIMES, eps=EPS, c=C, **kw):
    return build_memory_token_layout(
        memory_times=[times],
        context_index=[c],
        tokens_per_frame=TPF,
        grid_height=2,
        grid_width=2,
        gist_per_latent=G,
        window_frames=WIN,
        memory_episodes=None if eps is None else [eps],
        **kw,
    )


def _tokens(layout, role, slot):
    return ((layout.role == int(role)) & (layout.slot == slot)).nonzero().flatten()


def _frame(layout, slot):
    role = MemoryRole.ANCHOR if slot == 0 else MemoryRole.HIST_FRAME
    return _tokens(layout, role, slot)


def test_all_zero_episodes_equal_single_episode_layout():
    times = [0, 1, 2, 3]
    a = _layout(times, None, 3)
    b = _layout(times, [0, 0, 0, 0], 3)
    for kw in (dict(), dict(recent_kv=True), dict(f_cur_reads_memory=True)):
        torch.testing.assert_close(build_memory_video_mask(a, **kw), build_memory_video_mask(b, **kw))
    for mode in ("mutual", "action_sees_video"):
        torch.testing.assert_close(build_memory_joint_mask(a, 5, mode=mode), build_memory_joint_mask(b, 5, mode=mode))


def test_cross_episode_visibility_rules():
    lay = _layout()
    m = build_memory_video_mask(lay)[0]
    sees = lambda rows, cols: bool(m[rows][:, cols].all())  # noqa: E731
    none = lambda rows, cols: not bool(m[rows][:, cols].any())  # noqa: E731
    gist = lambda s: _tokens(lay, MemoryRole.GIST, s)  # noqa: E731
    # context rows never see the current anchor (it lies in their future)
    for s in range(1, 6):
        assert none(_frame(lay, s), _frame(lay, 0)) and none(gist(s), _frame(lay, 0))
    # each episode's first slot is the anchor of its own later rows
    assert sees(_frame(lay, 2), _frame(lay, 1))  # ep2: slot 2 sees ep2 start (slot 1)
    assert sees(_frame(lay, 5), _frame(lay, 3)) and sees(gist(5), _frame(lay, 3))  # ep1 start
    assert none(_frame(lay, 3), _frame(lay, 1))  # ep1 start does not see ep2 start
    assert sees(_frame(lay, 7), _frame(lay, 0))  # current history sees current anchor
    assert none(_frame(lay, 7), _frame(lay, 3))  # ... but not an old episode's anchor
    # F_{t-1} only within an episode
    assert sees(_frame(lay, 4), _frame(lay, 3)) and sees(_frame(lay, 5), _frame(lay, 4))
    assert none(_frame(lay, 3), _frame(lay, 2))  # time 4 vs 1: other episode anyway
    # gists are causal in stream time across episodes
    assert sees(_frame(lay, 3), gist(1)) and sees(_frame(lay, 3), gist(2))
    assert sees(_frame(lay, 0), gist(5))  # current anchor reads every older gist
    assert none(_frame(lay, 1), gist(3))  # older episode cannot read a newer one
    # readers: current anchor + every gist, no old anchors / history frames
    win = torch.arange(lay.n_memory, lay.sequence_length)
    noisy = win[TPF:]
    assert sees(noisy, _frame(lay, 0)) and sees(noisy, torch.cat([gist(s) for s in range(8)]))
    for s in range(1, 8):
        assert none(noisy, _frame(lay, s))


def test_layout_rejects_bad_slot_orders():
    with pytest.raises(ValueError):
        _layout([0, 9, 10], [1, 0, 0], 10)  # slot 0 must be the current anchor
    with pytest.raises(ValueError):
        _layout([5, 1, 6], [0, 1, 1], 6)  # context slot after the current anchor
    with pytest.raises(ValueError):
        _layout([9, 0, 4], [0, 1, 2], 9)  # an older episode (2) must come earlier in time than episode 1
    with pytest.raises(ValueError):
        _layout([9, 10], [0, 0], 9)  # current history beyond c


def _episode_order():
    """Slot indices grouped by episode, oldest episode first, each in time order."""
    groups = {}
    for i, (t, e) in enumerate(zip(TIMES, EPS)):
        groups.setdefault(e, []).append((t, i))
    return [[i for _, i in sorted(groups[e])] for e in sorted(groups, reverse=True)]


@pytest.mark.parametrize("episode_embed", [0, 4])
def test_parallel_cross_episode_forward_equals_streaming(episode_embed):
    torch.manual_seed(3)
    vb, dit = _tiny_backbone()
    memory = MemoryTokens(
        MemoryConfig(enabled=True, gist_tokens=G, use_gist_gate=False, episode_embed=episode_embed), dim=64, num_layers=2
    )
    if episode_embed:
        with torch.no_grad():
            memory.episode_embedding.normal_(std=0.3)  # non-trivial, so the test sees it
    B, Cz, Fw, H, W = 1, 4, WIN, 4, 4
    n_slots = len(TIMES)
    window = torch.randn(B, Cz, Fw, H, W)
    history = torch.randn(B, Cz, n_slots, H, W)
    context = torch.randn(B, 5, 16)
    common = dict(
        latents=window,
        timestep=torch.tensor([437.0]),
        context=context,
        fuse_vae_embedding_in_latents=True,
        first_frame_latents=window[:, :, 0:1],
    )
    state = vb.prepare(
        **common,
        memory_latents=history,
        memory_times=[TIMES],
        memory_context_index=[C],
        memory_episodes=[EPS],
        memory_tokens=memory,
    )
    layout = state.extras["memory_layout"]
    state.extras["shared_attention_mask"] = build_memory_joint_mask(layout, 0, mode="mutual")
    for block_id in range(vb.num_layers):
        state = vb.run_block(block_id, state)
    hidden_par = state.hidden_states.clone()
    out_par = vb.finalize(state)

    # --- streaming reference: episode after episode, reset = drop anchor / recent frame, keep gists ---
    from openwam.model.video_backbone.wan.models.dit import sinusoidal_embedding_1d

    plain = vb.prepare(**common)
    freqs_all = build_memory_rope_freqs(dit.freqs, layout, device=torch.device("cpu"))
    n_layers = len(dit.blocks)
    gist_k = [[] for _ in range(n_layers)]
    gist_v = [[] for _ in range(n_layers)]
    text_ctx = dit.text_embedding(context)
    t_mod0 = dit.time_projection(dit.time_embedding(sinusoidal_embedding_1d(dit.freq_dim, torch.zeros(B)))).unflatten(
        1, (6, dit.dim)
    )
    mem_roles = layout.is_role(MemoryRole.ANCHOR) | layout.is_role(MemoryRole.HIST_FRAME) | layout.is_role(MemoryRole.GIST)
    gist_hidden = {}
    anchor_kv = None
    for episode in _episode_order():
        anchor_kv = [None] * n_layers  # reset
        recent_kv = [None] * n_layers
        for local, s in enumerate(episode):
            idx = (mem_roles & (layout.slot == s)).nonzero().flatten()
            frame = dit.patchify(history[:, :, s : s + 1]).flatten(2).transpose(1, 2)
            gist_tok = memory.gist_tokens.expand(B, -1, -1)
            if episode_embed:
                off = memory.episode_embedding[min(EPS[s], episode_embed - 1)]
                frame, gist_tok = frame + off, gist_tok + off
            x = torch.cat([frame, gist_tok], dim=1)
            t_mod = t_mod0[:, None].expand(B, x.shape[1], 6, dit.dim)
            for l, block in enumerate(dit.blocks):
                ks, vs = [], []
                if anchor_kv[l] is not None:
                    ks.append(anchor_kv[l][0])
                    vs.append(anchor_kv[l][1])
                ks.extend(gist_k[l])
                vs.extend(gist_v[l])
                if recent_kv[l] is not None and local - 1 >= 1:
                    ks.append(recent_kv[l][0])
                    vs.append(recent_kv[l][1])
                ck = torch.cat(ks, dim=1) if ks else None
                cv = torch.cat(vs, dim=1) if vs else None
                x, k, v = _block_stream(block, x, text_ctx, t_mod, freqs_all[:, idx], ck, cv)
                if local == 0:
                    anchor_kv[l] = (k[:, :TPF], v[:, :TPF])
                else:
                    recent_kv[l] = (k[:, :TPF], v[:, :TPF])
                gist_k[l].append(k[:, TPF:])
                gist_v[l].append(v[:, TPF:])
            gist_hidden[s] = x[:, TPF:]

    x = plain.hidden_states
    n_win = x.shape[1]
    for l, block in enumerate(dit.blocks):
        ck = torch.cat([anchor_kv[l][0]] + gist_k[l], dim=1)  # current anchor + every gist
        cv = torch.cat([anchor_kv[l][1]] + gist_v[l], dim=1)
        n_cache = ck.shape[1]
        m = torch.ones(n_win, n_cache + n_win, dtype=torch.bool)
        m[:TPF, :] = False
        m[:TPF, n_cache : n_cache + TPF] = True
        x, _, _ = _block_stream(block, x, text_ctx, plain.time_mod, freqs_all[:, layout.window_slice], ck, cv, self_mask=m[None, None])
    out_stream = dit.unpatchify(dit.head(x, plain.extras["time_embed"]), (Fw, H // 2, W // 2))

    for s in range(n_slots):
        idx = _tokens(layout, MemoryRole.GIST, s)
        torch.testing.assert_close(hidden_par[:, idx], gist_hidden[s], atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(out_par, out_stream, atol=1e-4, rtol=1e-4)
