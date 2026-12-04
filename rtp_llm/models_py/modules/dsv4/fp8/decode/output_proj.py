"""DSv4 decode output projection — fused inv-RoPE + FP8 quant + wo_a + wo_b + all-reduce."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from rtp_llm.models_py.kernels.cuda.quant_layouts import dequantize_fp8_weight
from rtp_llm.models_py.modules.dsv4._fused_inv_rope_fp8_quant_triton import (
    fused_inv_rope_fp8_quant,
)
from rtp_llm.models_py.modules.dsv4.rope import (
    apply_rotary_emb,
    apply_rotary_emb_batched,
)

if TYPE_CHECKING:
    from rtp_llm.models_py.modules.dsv4.fp8.attention import AttentionFP8


def decode_output_proj(
    attn: "AttentionFP8",
    o: torch.Tensor,
    freqs_cis: torch.Tensor,
    bsz: int,
    q_len: int,
    position_ids: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    rd, o_flat = attn.rope_head_dim, None
    if o.is_cuda and o.numel() > 0:
        ofp8, osc = fused_inv_rope_fp8_quant(
            o,
            freqs_cis,
            n_groups=attn.n_groups,
            heads_per_group=attn.n_heads // attn.n_groups,
            nope_dim=attn.head_dim - rd,
            rope_head_dim=rd,
            position_ids=position_ids,
        )
        o_flat = attn._wo_a_einsum_from_fp8(ofp8, osc, bsz, q_len).flatten(2)
    elif o.is_cuda and o.numel() == 0:
        wo_a_w = attn.wo_a_w
        if wo_a_w is not None:
            o_flat = torch.empty(
                (bsz, q_len, int(wo_a_w.shape[0])), dtype=o.dtype, device=o.device
            )
    if o_flat is None:
        if position_ids is not None:
            freqs_cis = freqs_cis.index_select(
                0,
                position_ids.reshape(-1).to(device=freqs_cis.device, dtype=torch.long),
            ).contiguous()
        if freqs_cis.dim() == 2 and int(freqs_cis.shape[0]) == bsz:
            apply_rotary_emb_batched(o[..., -rd:], freqs_cis, inverse=True)
        else:
            apply_rotary_emb(
                o[..., -rd:],
                freqs_cis.reshape(-1, freqs_cis.shape[-1]).contiguous(),
                inverse=True,
            )
        wo_a = (
            dequantize_fp8_weight(attn.wo_a_w, attn.wo_a_s)
            .to(o.dtype)
            .view(attn.n_groups, attn.o_lora_rank, -1)
        )
        o_flat = torch.einsum(
            "bsgd,grd->bsgr", o.reshape(bsz, q_len, attn.n_groups, -1), wo_a
        ).flatten(2)
    out = attn._lin(attn.wo_b, o_flat)
    if attn.tp_size > 1:
        from rtp_llm.models_py.distributed.collective_torch import Group, all_reduce

        red = all_reduce(out, Group.TP, inplace=True)
        if red is not out:
            out.copy_(red)
    return out
