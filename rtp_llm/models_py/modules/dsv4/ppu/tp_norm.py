"""Tensor-parallel normalization helpers for hidden-dimension shards."""

from __future__ import annotations

import torch
import torch.nn as nn


def tp_rms_norm(
    norm: nn.Module,
    x: torch.Tensor,
    *,
    tp_size: int,
    tp_rank: int,
    global_dim: int | None = None,
) -> torch.Tensor:
    """Apply RMSNorm to one contiguous hidden-dimension TP shard."""
    tp_size, tp_rank = int(tp_size), int(tp_rank)
    local_dim, weight = int(x.shape[-1]), norm.weight.data
    w_numel = int(weight.numel())
    decl = None if global_dim is None else int(global_dim)
    if decl is not None and decl < local_dim:
        raise ValueError(
            f"RMSNorm local hidden size={local_dim} exceeds declared global size={decl}"
        )
    if tp_size == 1 or (decl is None and w_numel == local_dim):
        return norm(x)
    if tp_size <= 0 or not 0 <= tp_rank < tp_size:
        raise ValueError(f"invalid RMSNorm TP geometry: size={tp_size}, rank={tp_rank}")
    gdim = decl if decl is not None else local_dim * tp_size
    if local_dim == gdim and w_numel == gdim:
        return norm(x)
    if w_numel == gdim:
        w_shard = weight[tp_rank * local_dim : (tp_rank + 1) * local_dim]
    elif w_numel == local_dim:
        w_shard = weight
    else:
        raise ValueError(
            f"RMSNorm weight size={w_numel} != global={gdim} or local={local_dim}"
        )
    from rtp_llm.models_py.distributed.collective_torch import Group, all_reduce

    ss = all_reduce(x.float().square().sum(-1, keepdim=True), Group.TP)
    rsqrt = torch.rsqrt(ss / gdim + norm.variance_epsilon)
    return (x.float() * rsqrt * w_shard.float()).to(x.dtype)


def tp_gather_hidden(x: torch.Tensor, *, tp_size: int) -> torch.Tensor:
    """Gather contiguous hidden shards and concatenate them on the last axis."""
    tp_size = int(tp_size)
    if tp_size == 1:
        return x
    if tp_size <= 0:
        raise ValueError(f"invalid hidden gather tp_size={tp_size}")
    from rtp_llm.models_py.distributed.collective_torch import Group, all_gather

    local_dim, leading = x.shape[-1], x.shape[:-1]
    shard_major = x.reshape(-1, local_dim).transpose(0, 1).contiguous()
    gathered = all_gather(shard_major, Group.TP)
    return gathered.transpose(0, 1).reshape(*leading, local_dim * tp_size)
