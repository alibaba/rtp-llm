"""PPU overrides; unchanged behavior is inherited from the shared DSV4 implementation."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from rtp_llm.models_py.modules.dsv4.fp8.decode import output_proj as _base

if TYPE_CHECKING:  # pragma: no cover - typing only
    from rtp_llm.models_py.modules.dsv4.ppu.attention.fp8.attention import AttentionFP8


def decode_output_proj(
    attn: "AttentionFP8",
    o: torch.Tensor,
    freqs_cis: torch.Tensor,
    bsz: int,
    q_len: int,
) -> torch.Tensor:
    """Use provider-owned BF16 ``wo_a`` when present, else delegate to shared DSV4."""
    if attn.wo_a is None:
        return _base.decode_output_proj(attn, o, freqs_cis, bsz, q_len)
    out = attn._lin(
        attn.wo_b, attn._wo_a_from_bf16(o, freqs_cis, bsz, q_len).flatten(2)
    )
    if attn.tp_size > 1:
        from rtp_llm.models_py.distributed.collective_torch import Group, all_reduce

        reduced = all_reduce(out, Group.TP, inplace=True)
        if reduced is not out:
            out.copy_(reduced)
    return out
