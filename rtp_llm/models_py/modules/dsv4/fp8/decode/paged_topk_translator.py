"""Per-step decode topk -> global pool slot id translator."""

from __future__ import annotations

from typing import Optional

import torch

from rtp_llm.models_py.triton_kernels.sparse_mla.block_index_to_global import (
    triton_convert_req_index_to_global_index,
)


def build_req_id_per_token(
    batch_size: int, q_len: int, device: torch.device
) -> torch.Tensor:
    base = torch.arange(batch_size, device=device, dtype=torch.int32)
    return base if q_len == 1 else base.repeat_interleave(q_len)


def translate_local_to_global_slots(
    req_id_per_token: torch.Tensor,
    block_table: torch.Tensor,
    local_idx: torch.Tensor,
    entries_per_block: int,
    tokens_per_block_for_block_table: int,
    *,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    K, bn = local_idx.shape[1], 128
    while bn > 1 and K % bn != 0:
        bn //= 2
    lin = (
        local_idx
        if local_idx.dim() == 2 and local_idx.stride(1) == 1
        else local_idx.contiguous()
    )
    epb, tpb = int(entries_per_block), int(tokens_per_block_for_block_table)
    if not lin.is_cuda:
        tok, mb = lin.to(torch.int64), int(block_table.shape[1])
        if mb == 0:
            res = torch.full(lin.shape, -1, dtype=torch.int32, device=lin.device)
        else:
            bid = tok // tpb
            base = block_table[
                req_id_per_token.to(torch.long).unsqueeze(1), bid.clamp(0, mb - 1)
            ].to(torch.int64)
            ok = (tok >= 0) & (bid >= 0) & (bid < mb) & (base > 0)
            res = torch.where(ok, base * epb + (tok % epb), -1).to(torch.int32)
        if out is not None:
            out.copy_(res)
            return out
        return res
    return triton_convert_req_index_to_global_index(
        req_id_per_token,
        block_table,
        lin,
        ENTRIES_PER_BLOCK=epb,
        TOKENS_PER_BLOCK_FOR_BLOCK_TABLE=tpb,
        NUM_TOPK_TOKENS=K,
        BLOCK_N=bn,
        out=out,
    )


__all__ = ["build_req_id_per_token", "translate_local_to_global_slots"]
