"""Fused top-p prune (+ EPLB map) for a layer's routed top-k slots.

One kernel replaces the ``prune_routes`` + ``EplbLayer.map_ids`` torch chain
(~24 launches per layer). It runs inside CUDA graphs: every shape is fixed by
``K``/``E`` constexprs, it never reads the host, and the tie order matches the
``torch.sort(..., stable=True)`` reference in ``top_p.py`` (descending value,
then slot index).
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
except Exception:  # pragma: no cover - CPU-only import
    triton = None
    tl = None


def prune_topk_supported(
    indices: torch.Tensor, weights: torch.Tensor, predicted_norms: torch.Tensor
) -> bool:
    """Fused path preconditions; anything else falls back to the torch chain."""
    return (
        triton is not None
        and indices.is_cuda
        and indices.dtype == torch.int64
        and weights.dtype == torch.float32
        and predicted_norms.dtype == torch.float32
        and indices.dim() == 2
        and weights.shape == indices.shape
        and predicted_norms.dim() == 2
        and predicted_norms.size(0) == indices.size(0)
        and 0 < indices.size(-1) <= 32
        and indices.is_contiguous()
        and weights.is_contiguous()
        and predicted_norms.is_contiguous()
    )


if triton is not None:

    _TINY = tl.constexpr(1.1754943508222875e-38)  # torch.finfo(torch.float32).tiny
    _ROTATION_STRIDE = tl.constexpr(23333)

    @triton.jit
    def _prune_topk_kernel(
        idx_ptr,
        w_ptr,
        norms_ptr,
        map_ptr,
        count_ptr,
        TOP_P: tl.constexpr,
        K: tl.constexpr,
        E: tl.constexpr,
        NUM_DUP: tl.constexpr,
        EP_OFFSET: tl.constexpr,
        HAS_MAP: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        token = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_K)
        valid = offs < K

        ids = tl.load(idx_ptr + token * K + offs, mask=valid, other=0)
        ws = tl.load(w_ptr + token * K + offs, mask=valid, other=0.0)
        neg = valid & (ids < 0)
        safe = tl.where(neg, 0, ids)
        norms = tl.load(norms_ptr + token * E + safe, mask=valid, other=0.0)

        pos_w = tl.maximum(ws, 0.0)
        contribution = tl.where(neg, 0.0, tl.maximum(ws * norms, 0.0))
        contribution_sum = tl.sum(contribution, axis=0)
        weight_sum = tl.sum(tl.where(valid, pos_w, 0.0), axis=0)
        mass = tl.where(
            contribution_sum > 0,
            contribution / tl.maximum(contribution_sum, _TINY),
            pos_w / tl.maximum(weight_sum, _TINY),
        )
        mass = tl.where(valid, mass, float("-inf"))

        # prefix[i] = mass of slots ranked above i (descending value, then slot),
        # matching torch.sort(..., descending=True, stable=True).
        col = mass[:, None]
        row = mass[None, :]
        valid_col = valid[None, :]
        higher = (row > col) | ((row == col) & (offs[None, :] < offs[:, None]))
        higher = higher & valid_col
        exclusive_prefix = tl.sum(tl.where(higher, mass, 0.0), axis=1)

        keep = valid & (ids >= 0) & (exclusive_prefix < TOP_P)
        new_w = tl.where(keep, ws, 0.0)
        if HAS_MAP:
            count = tl.load(count_ptr + safe, mask=valid, other=1)
            rotation = (EP_OFFSET + token * _ROTATION_STRIDE) & 0xFFFFFFFF
            replica = rotation % count
            physical = tl.load(map_ptr + safe * NUM_DUP + replica, mask=valid, other=0)
            new_idx = tl.where(keep, physical, -1)
        else:
            new_idx = tl.where(keep, ids, -1)

        tl.store(idx_ptr + token * K + offs, new_idx, mask=valid)
        tl.store(w_ptr + token * K + offs, new_w, mask=valid)


def prune_topk_inplace(
    indices: torch.Tensor,
    weights: torch.Tensor,
    predicted_norms: torch.Tensor,
    top_p: float,
    eplb_layer=None,
) -> None:
    """Prune ``indices``/``weights`` in place, optionally mapping to physical ids.

    ``eplb_layer`` supplies the logical->physical map, per-expert replica count
    and replica rotation offset; the resulting ids match ``map_ids`` on the
    pruned logical ids.
    """
    tokens, top_k = indices.shape
    if tokens == 0:
        return
    if eplb_layer is None:
        map_ptr, count_ptr = indices, indices
        num_dup, ep_offset, has_map = 1, 0, False
    else:
        map_ptr = eplb_layer.logical_to_physical
        count_ptr = eplb_layer.logical_count
        num_dup = int(map_ptr.size(1))
        ep_offset = int(eplb_layer.replica_offset)
        has_map = True
    _prune_topk_kernel[(tokens,)](
        indices,
        weights,
        predicted_norms,
        map_ptr,
        count_ptr,
        TOP_P=float(top_p),
        K=int(top_k),
        E=int(predicted_norms.size(1)),
        NUM_DUP=num_dup,
        EP_OFFSET=ep_offset,
        HAS_MAP=has_map,
        BLOCK_K=triton.next_power_of_2(top_k),
    )


__all__ = ["prune_topk_inplace", "prune_topk_supported"]
