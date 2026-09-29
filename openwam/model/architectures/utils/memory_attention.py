"""Block-structured (exact) joint attention for memory-augmented sequences.

The memory mask (``build_memory_joint_mask``) is very sparse: a memory-write row of slot ``s``
(its ``F_s`` frame tokens and ``G_s`` gists) only ever sees the frame tokens of three slots --
its episode's anchor, the previous slot of its episode, itself -- plus gists; reader rows (window
frames and action tokens) see the current anchor, the gists (+ ``F_c`` with ``recent_kv``), the
window and the action stream. Dense SDPA over the whole ``[memory | window | action]`` sequence
pays ``O(S^2)`` for all the masked-out cells, cannot use the flash kernel (any mask forces the
~2x slower efficient kernel on PPU), and -- with the trainable gist gate -- materializes a fresh
``(B, 1, S, S)`` float mask per layer that stays alive until backward.

:class:`MemoryAttentionPlan` gathers, once per forward, for every memory slot the key columns it
can see (``3 * tpf`` local frame columns + every gist column) and for the readers their compact key
set, and slices the visibility out of the dense bool mask built by the same rule builder -- so the
semantics are the dense mask's by construction. Each layer then runs two small SDPA calls:

* memory rows: batch ``B * n_slots`` of ``(tpf + g)`` queries x ``(3 tpf + n g)`` keys, bool mask;
* reader rows: ``(S - n_memory)`` queries x ``(tpf + n g [+ tpf] + S - n_memory)`` keys, additive mask
  with the per-layer gist gate on the gist columns.

Duplicate local slots (a slot that is its episode's anchor, a previous slot that is the anchor, no
previous slot) are masked, so every visible key is counted exactly once and the result equals dense
SDPA up to float rounding (``tests/test_memory_attention.py``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor

from openwam.model.architectures.utils.memory_layout import (
    MemoryRole,
    MemoryTokenLayout,
    build_gist_gate_selector,
    build_memory_joint_mask,
)


@dataclass
class MemoryAttentionPlan:
    n_slots: int
    tpf: int
    g: int
    n_memory: int
    seq_len: int  # video + action
    mem_keys: Tensor  # (B, n, Km) long, key columns per slot
    mem_mask: Tensor  # (B*n, 1, tpf+g, Km) bool
    rd_keys: Tensor  # (B, Kr) long
    rd_mask: Tensor  # (B, 1, S_r, Kr) bool
    rd_gate_sel: Optional[Tensor]  # (B, 1, S_r, Kr) bool

    @classmethod
    @torch.no_grad()
    def build(
        cls,
        layout: MemoryTokenLayout,
        s_action: int,
        *,
        mode: str,
        f_cur_reads_memory: bool = False,
        recent_kv: bool = False,
        reader_sees_memory: Optional[Tensor] = None,
        with_gate: bool = False,
    ) -> "MemoryAttentionPlan":
        dense = build_memory_joint_mask(
            layout,
            s_action,
            mode=mode,
            f_cur_reads_memory=f_cur_reads_memory,
            recent_kv=recent_kv,
            reader_sees_memory=reader_sees_memory,
        )[:, 0]  # (B, S, S)
        B, S, _ = dense.shape
        dev = dense.device
        n, tpf, g = layout.n_slots, layout.tokens_per_frame, layout.gist_per_latent
        n_frame_mem = n * tpf
        n_mem = layout.n_memory
        t = layout.slot_time.to(dev)
        ep = layout.slot_episode.to(dev)
        valid = layout.slot_valid.to(dev)

        # --- memory rows: local frame slots [episode anchor, previous slot, own slot]
        same = (ep[:, :, None] == ep[:, None, :]) & valid[:, :, None] & valid[:, None, :]  # (B, n, n)
        big = torch.iinfo(torch.long).max
        start = torch.where(same, t[:, None, :], torch.full_like(same, big, dtype=torch.long)).argmin(-1)  # (B, n)
        is_prev = same & (t[:, None, :] == t[:, :, None] - 1)
        has_prev = is_prev.any(-1)
        prev = torch.where(has_prev, is_prev.float().argmax(-1), torch.zeros_like(start))
        own = torch.arange(n, device=dev).expand(B, n)
        keep_start = start != own
        keep_prev = has_prev & (prev != start)
        local = torch.stack([start, prev, own], dim=-1)  # (B, n, 3)
        ar_t = torch.arange(tpf, device=dev)
        local_cols = (local[..., None] * tpf + ar_t).flatten(-2)  # (B, n, 3*tpf)
        local_keep = torch.stack([keep_start, keep_prev, torch.ones_like(keep_start)], -1).repeat_interleave(tpf, -1)
        gist_cols = torch.arange(n_frame_mem, n_mem, device=dev).expand(B, n, n * g)
        mem_keys = torch.cat([local_cols, gist_cols], dim=-1)  # (B, n, Km)
        keep = torch.cat([local_keep, torch.ones_like(gist_cols, dtype=torch.bool)], dim=-1)  # (B, n, Km)
        rows = torch.cat(
            [
                (torch.arange(n, device=dev)[:, None] * tpf + ar_t),
                n_frame_mem + torch.arange(n, device=dev)[:, None] * g + torch.arange(g, device=dev),
            ],
            dim=-1,
        )  # (n, tpf+g)
        bidx = torch.arange(B, device=dev)[:, None, None, None]
        mem_mask = dense[bidx, rows[None, :, :, None], mem_keys[:, :, None, :]]  # (B, n, tpf+g, Km)
        mem_mask = mem_mask & keep[:, :, None, :]
        # Padded slots see only themselves (dense eye); guarantee a non-empty row anyway.
        mem_mask = mem_mask.reshape(B * n, 1, tpf + g, -1)

        # --- reader rows: [anchor frames | gists | (F_c) | window + action]
        rd_rows = torch.arange(n_mem, S, device=dev)
        parts = [torch.arange(0, tpf, device=dev).expand(B, tpf), torch.arange(n_frame_mem, n_mem, device=dev).expand(B, n * g)]
        rd_keep = [torch.ones(B, tpf + n * g, dtype=torch.bool, device=dev)]
        if recent_kv:
            c = layout.context_index.to(dev)[:, None]
            is_fc = valid & (ep == 0) & (t == c) & (own != 0)
            has_fc = is_fc.any(-1)
            fc = torch.where(has_fc, is_fc.float().argmax(-1), torch.zeros_like(has_fc, dtype=torch.long))
            parts.append(fc[:, None] * tpf + ar_t)
            rd_keep.append(has_fc[:, None].expand(B, tpf))
        parts.append(rd_rows.expand(B, -1))
        rd_keep.append(torch.ones(B, S - n_mem, dtype=torch.bool, device=dev))
        rd_keys = torch.cat(parts, dim=-1)  # (B, Kr)
        keep_r = torch.cat(rd_keep, dim=-1)
        b2 = torch.arange(B, device=dev)[:, None, None]
        rd_mask = dense[b2, rd_rows[None, :, None], rd_keys[:, None, :]] & keep_r[:, None, :]
        rd_gate_sel = None
        if with_gate:
            sel = build_gist_gate_selector(layout, s_action, f_cur_reads_memory=f_cur_reads_memory)[:, 0]
            rd_gate_sel = sel[b2, rd_rows[None, :, None], rd_keys[:, None, :]][:, None]
        return cls(
            n_slots=n,
            tpf=tpf,
            g=g,
            n_memory=n_mem,
            seq_len=S,
            mem_keys=mem_keys,
            mem_mask=mem_mask,
            rd_keys=rd_keys,
            rd_mask=rd_mask[:, None],
            rd_gate_sel=rd_gate_sel,
        )

    def for_layer(self, gate: Optional[Tensor]) -> "MemoryAttentionLayer":
        return MemoryAttentionLayer(self, gate)


class MemoryAttentionLayer:
    """One layer's view of a plan (carries that layer's gist-gate scalar)."""

    def __init__(self, plan: MemoryAttentionPlan, gate: Optional[Tensor]):
        self.plan = plan
        self.gate = gate
        # duck-typing guards used by callers that inspect masks
        self.dtype = torch.float32

    def attend(self, q_cat: Tensor, k_cat: Tensor, v_cat: Tensor, n_heads: int) -> Tensor:
        """``(B, S, H*D)`` q/k/v of the joint sequence -> ``(B, S, H*D)`` attention output."""
        p = self.plan
        B, S, HD = q_cat.shape
        if S != p.seq_len:
            raise ValueError(f"memory attention plan built for S={p.seq_len}, got {S}")
        n, tpf, g, n_mem = p.n_slots, p.tpf, p.g, p.n_memory
        n_frame_mem = n * tpf
        bidx = torch.arange(B, device=q_cat.device)[:, None, None]

        # memory rows, one small attention per slot
        q_frames = q_cat[:, :n_frame_mem].reshape(B, n, tpf, HD)
        q_gists = q_cat[:, n_frame_mem:n_mem].reshape(B, n, g, HD)
        q_m = torch.cat([q_frames, q_gists], dim=2).reshape(B * n, tpf + g, HD)
        k_m = k_cat[bidx, p.mem_keys].reshape(B * n, -1, HD)
        v_m = v_cat[bidx, p.mem_keys].reshape(B * n, -1, HD)
        heads = lambda x: rearrange(x, "b s (h d) -> b h s d", h=n_heads)  # noqa: E731
        o_m = F.scaled_dot_product_attention(heads(q_m), heads(k_m), heads(v_m), attn_mask=p.mem_mask)
        o_m = rearrange(o_m, "b h s d -> b s (h d)").reshape(B, n, tpf + g, HD)
        o_frames = o_m[:, :, :tpf].reshape(B, n_frame_mem, HD)
        o_gists = o_m[:, :, tpf:].reshape(B, n * g, HD)

        # reader rows (window + action)
        q_r = q_cat[:, n_mem:]
        k_r = k_cat[torch.arange(B, device=q_cat.device)[:, None], p.rd_keys]
        v_r = v_cat[torch.arange(B, device=q_cat.device)[:, None], p.rd_keys]
        if p.rd_gate_sel is not None and self.gate is not None:
            bias = torch.zeros(p.rd_mask.shape, dtype=torch.float32, device=q_cat.device).masked_fill(~p.rd_mask, float("-inf"))
            bias = bias + self.gate.to(torch.float32) * p.rd_gate_sel.to(torch.float32)
            mask_r = bias.to(q_cat.dtype)
        else:
            mask_r = p.rd_mask
        o_r = F.scaled_dot_product_attention(heads(q_r), heads(k_r), heads(v_r), attn_mask=mask_r)
        o_r = rearrange(o_r, "b h s d -> b s (h d)")
        return torch.cat([o_frames, o_gists, o_r], dim=1)


__all__ = ["MemoryAttentionPlan", "MemoryAttentionLayer"]
