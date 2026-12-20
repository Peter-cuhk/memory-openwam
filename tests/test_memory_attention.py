"""Structured memory attention == dense SDPA over the joint memory mask (values and gradients)."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from einops import rearrange

from openwam.model.architectures.utils.memory_attention import MemoryAttentionPlan
from openwam.model.architectures.utils.memory_layout import (
    bool_mask_to_additive,
    build_gist_gate_selector,
    build_memory_joint_mask,
    build_memory_token_layout,
)

TPF, G, WIN, SA, H, D = 6, 3, 3, 5, 2, 8

CASES = {
    "single": ([[0, 1, 2, 3]], None, [3]),
    "truncated": ([[0, 5, 6, 7]], None, [7]),
    "batch_padded": ([[0, 1, 2, 3, 4], [0, 1], [0]], None, [4, 1, 0]),
    "multi_episode": ([[9, 0, 1, 4, 5, 6, 10, 11]], [[0, 2, 2, 1, 1, 1, 0, 0]], [11]),
    "multi_batch": (
        [[9, 0, 1, 4, 5, 6, 10, 11], [5, 0, 3, 6], [0, 1, 2]],
        [[0, 2, 2, 1, 1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 0]],
        [11, 6, 2],
    ),
}


def _dense(q, k, v, mask):
    heads = lambda x: rearrange(x, "b s (h d) -> b h s d", h=H)  # noqa: E731
    if mask.dtype != torch.bool:
        mask = mask.to(q.dtype)
    out = F.scaled_dot_product_attention(heads(q), heads(k), heads(v), attn_mask=mask)
    return rearrange(out, "b h s d -> b s (h d)")


@pytest.mark.parametrize("case", sorted(CASES))
@pytest.mark.parametrize("recent_kv", [False, True])
@pytest.mark.parametrize("f_cur", [False, True])
@pytest.mark.parametrize("gate", [False, True])
def test_structured_equals_dense(case, recent_kv, f_cur, gate):
    torch.manual_seed(0)
    times, eps, ctx = CASES[case]
    layout = build_memory_token_layout(
        memory_times=times, context_index=ctx, tokens_per_frame=TPF, grid_height=2, grid_width=3,
        gist_per_latent=G, window_frames=WIN, memory_episodes=eps,
    )
    B = len(times)
    S = layout.sequence_length + SA
    sees = torch.tensor([True, False, True])[:B] if B > 1 else None
    kw = dict(mode="mutual", f_cur_reads_memory=f_cur, recent_kv=recent_kv, reader_sees_memory=sees)
    q, k, v = (torch.randn(B, S, H * D, dtype=torch.float64, requires_grad=True) for _ in range(3))
    g = torch.tensor(-0.7, dtype=torch.float64, requires_grad=True)

    mask = build_memory_joint_mask(layout, SA, **kw)
    if gate:
        sel = build_gist_gate_selector(layout, SA, f_cur_reads_memory=f_cur)
        # production (mot_driver): float32 additive mask + float32 gate bias, cast to the query dtype
        mask = bool_mask_to_additive(mask, torch.float32) + g.to(torch.float32) * sel.to(torch.float32)
    ref = _dense(q, k, v, mask)
    plan = MemoryAttentionPlan.build(layout, SA, with_gate=gate, **kw)
    out = plan.for_layer(g if gate else None).attend(q, k, v, H)
    torch.testing.assert_close(out, ref, atol=1e-10, rtol=1e-10)

    w = torch.randn_like(ref)
    grads_ref = torch.autograd.grad((ref * w).sum(), [q, k, v, g] if gate else [q, k, v])
    grads = torch.autograd.grad((out * w).sum(), [q, k, v, g] if gate else [q, k, v])
    for a, b in zip(grads[:3], grads_ref[:3]):
        torch.testing.assert_close(a, b, atol=1e-10, rtol=1e-10)
    if gate:  # the gate bias lives in float32 on both paths; its gradient sums cells in a different order
        torch.testing.assert_close(grads[3], grads_ref[3], atol=1e-6, rtol=1e-5)
