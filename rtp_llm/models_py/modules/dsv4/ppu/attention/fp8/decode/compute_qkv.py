"""PPU overrides; unchanged behavior is inherited from the shared DSV4 implementation."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from rtp_llm.models_py.modules.dsv4._fused_rmsnorm_rope_triton import fused_rmsnorm_rope
from rtp_llm.models_py.modules.dsv4.fp8.decode.compute_qkv import DecodeQKV

if TYPE_CHECKING:  # pragma: no cover - typing only
    from rtp_llm.models_py.modules.dsv4.ppu.attention.fp8.attention import AttentionFP8


def decode_compute_qkv(
    attn: "AttentionFP8",
    x: torch.Tensor,
    position_ids: torch.Tensor,
) -> DecodeQKV:
    """Decode Q/KV path delegating to granular PPU QKV helpers."""
    freqs_cis = decode_select_freqs(attn, position_ids)
    qr = decode_compute_q_a(attn, x)
    return DecodeQKV(
        qr=qr,
        q=decode_compute_q_b(attn, qr, freqs_cis),
        kv=decode_compute_kv(attn, x, freqs_cis),
        freqs_cis=freqs_cis,
    )


def decode_select_freqs(
    attn: "AttentionFP8", position_ids: torch.Tensor
) -> torch.Tensor:
    pos = position_ids.reshape(-1).to(device=attn.freqs_cis.device, dtype=torch.long)
    return attn.freqs_cis.index_select(0, pos).contiguous()


def decode_compute_q_a(attn: "AttentionFP8", x: torch.Tensor) -> torch.Tensor:
    return attn._rmsnorm_weighted(attn._lin(attn.wq_a, x), attn.q_norm)


def decode_compute_q_b(
    attn: "AttentionFP8", qr: torch.Tensor, freqs_cis: torch.Tensor
) -> torch.Tensor:
    q = attn._lin(attn.wq_b, qr).unflatten(-1, (attn.n_heads, attn.head_dim))
    return fused_rmsnorm_rope(q, None, freqs_cis, attn.rope_head_dim, eps=attn.eps)


def decode_compute_kv(
    attn: "AttentionFP8", x: torch.Tensor, freqs_cis: torch.Tensor
) -> torch.Tensor:
    return fused_rmsnorm_rope(
        attn._lin(attn.wkv, x),
        attn.kv_norm,
        freqs_cis,
        attn.rope_head_dim,
        eps=attn.eps,
    )
