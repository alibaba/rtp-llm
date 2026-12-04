"""CUDA/ROCm affine weight-only projection: decode a tile, not a floating model."""

from typing import Optional

import torch
import triton
import triton.language as tl


@triton.jit
def _project(
    X,
    W,
    Z,
    S,
    IDS,
    R,
    Y,
    K: tl.constexpr,
    N: tl.constexpr,
    G: tl.constexpr,
    BITS: tl.constexpr,
    TOP: tl.constexpr,
    WEIGHTED: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    route = tl.program_id(0)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    expert = tl.load(IDS + route).to(tl.int64)
    dst = Y + route.to(tl.int64) * N + n
    if expert < 0:
        tl.store(dst, 0.0, mask=n < N)
        return
    row = (route // TOP).to(tl.int64)
    acc = tl.full((BN,), 0.0, tl.float32)
    for block in range(triton.cdiv(K, BK)):
        k = block * BK + tl.arange(0, BK)
        x = tl.load(X + row * K + k, mask=k < K, other=0.0).to(tl.float32)
        valid = (n[:, None] < N) & (k[None, :] < K)
        if BITS == 4:
            byte = tl.load(
                W + (expert * N + n[:, None]) * (K // 2) + k[None, :] // 2,
                valid,
                other=0,
            )
            q = (byte >> ((k[None, :] % 2) * 4)) & 15
            zp = tl.load(
                Z + (expert * (N // 2) + n[:, None] // 2) * (K // G) + k[None, :] // G,
                valid,
                other=0,
            )
            zero = (zp >> ((n[:, None] % 2) * 4)) & 15
        else:
            q = tl.load(W + (expert * N + n[:, None]) * K + k[None, :], valid, other=0)
            zero = tl.load(
                Z + (expert * N + n[:, None]) * (K // G) + k[None, :] // G,
                valid,
                other=0,
            )
        scale = tl.load(
            S + (expert * N + n[:, None]) * (K // G) + k[None, :] // G, valid, other=0.0
        )
        w = ((q.to(tl.float32) - zero.to(tl.float32)) * scale).to(X.dtype.element_ty)
        acc += tl.sum(w.to(tl.float32) * x[None, :], axis=1)
    if WEIGHTED:
        acc *= tl.load(R + route)
    tl.store(dst, acc, mask=n < N)


_PREFILL_MATMUL_THRESHOLD = 16
_DEQUANT_N_CHUNK = 1024


def _dequant_expert_chunk(
    state, expert_idx: int, n_start: int, n_end: int, out_dtype: torch.dtype
) -> torch.Tensor:
    k = state.layout.input_size
    group = state.layout.group
    n_groups = k // group
    n_chunk = n_end - n_start
    if state.runtime_bits == 4:
        w_packed = state.weight[expert_idx, n_start:n_end]
        q = torch.stack((w_packed & 15, w_packed >> 4), dim=-1).reshape(
            n_chunk, n_groups, group
        ).to(torch.float32)
        z_packed = state.zero[expert_idx, n_start // 2 : n_end // 2]
        z = torch.stack((z_packed & 15, z_packed >> 4), dim=1).reshape(
            n_chunk, n_groups, 1
        ).to(torch.float32)
    else:
        q = state.weight[expert_idx, n_start:n_end].reshape(
            n_chunk, n_groups, group
        ).to(torch.float32)
        z = state.zero[expert_idx, n_start:n_end].unsqueeze(-1).to(torch.float32)
    s = state.scale[expert_idx, n_start:n_end].unsqueeze(-1).to(torch.float32)
    return ((q - z) * s).reshape(n_chunk, k).to(out_dtype)


def _should_use_prefill_matmul(
    state, ids: torch.Tensor, x: Optional[torch.Tensor] = None
) -> bool:
    target = x if x is not None else ids
    if target.is_cuda and torch.cuda.is_current_stream_capturing():
        return False
    num_experts = state.weight.shape[0]
    return ids.numel() >= _PREFILL_MATMUL_THRESHOLD * num_experts


def _project_prefill_matmul(
    state,
    x,
    ids,
    weights,
    input_top_k,
    multiply_weights,
    *,
    all_zero_expert: bool = False,
):
    n = state.layout.output_size
    out = x.new_zeros((*ids.shape, n))
    flat_out = out.view(-1, n)
    flat_ids = ids.reshape(-1)
    flat_weights = weights.reshape(-1)
    num_experts = state.weight.shape[0]
    if num_experts == 1 and input_top_k == 1 and all_zero_expert:
        x_contig = x.contiguous()
        w_scale = flat_weights.float().unsqueeze(-1) if multiply_weights else None
        for n_start in range(0, n, _DEQUANT_N_CHUNK):
            n_end = min(n_start + _DEQUANT_N_CHUNK, n)
            w_chunk = _dequant_expert_chunk(state, 0, n_start, n_end, x.dtype)
            y_chunk = torch.matmul(x_contig, w_chunk.t())
            if w_scale is not None:
                y_chunk = (y_chunk.float() * w_scale).to(x.dtype)
            flat_out[:, n_start:n_end].copy_(y_chunk)
        return out
    valid_mask = (flat_ids >= 0) & (flat_ids < num_experts)
    valid_pos = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)
    if valid_pos.numel() == 0:
        return out
    valid_ids = flat_ids.index_select(0, valid_pos)
    order = torch.argsort(valid_ids, stable=True)
    sorted_pos = valid_pos.index_select(0, order)
    sorted_ids = valid_ids.index_select(0, order)
    counts = torch.bincount(sorted_ids.to(torch.int64), minlength=num_experts).tolist()
    offset = 0
    for expert_idx, count in enumerate(counts):
        if count == 0:
            continue
        route_indices = sorted_pos[offset : offset + count]
        offset += count
        row_indices = (
            route_indices
            if input_top_k == 1
            else torch.div(route_indices, input_top_k, rounding_mode="floor")
        )
        x_e = x.index_select(0, row_indices)
        w_scale = (
            flat_weights.index_select(0, route_indices).float().unsqueeze(-1)
            if multiply_weights
            else None
        )
        y_e = x.new_empty((count, n))
        for n_start in range(0, n, _DEQUANT_N_CHUNK):
            n_end = min(n_start + _DEQUANT_N_CHUNK, n)
            w_chunk = _dequant_expert_chunk(state, expert_idx, n_start, n_end, x.dtype)
            y_chunk = torch.matmul(x_e, w_chunk.t())
            if w_scale is not None:
                y_chunk = (y_chunk.float() * w_scale).to(x.dtype)
            y_e[:, n_start:n_end].copy_(y_chunk)
        flat_out.index_copy_(0, route_indices, y_e)
    return out


def project(
    state,
    x,
    ids,
    weights,
    input_top_k,
    multiply_weights,
    *,
    all_zero_expert: bool = False,
):
    k, n = state.layout.input_size, state.layout.output_size
    if not ids.numel():
        return x.new_empty((*ids.shape, n))
    if x.shape[0] * input_top_k != ids.numel():
        raise ValueError("Integer projection route/activation count mismatch")
    if _should_use_prefill_matmul(state, ids, x):
        return _project_prefill_matmul(
            state,
            x,
            ids,
            weights,
            input_top_k,
            multiply_weights,
            all_zero_expert=all_zero_expert,
        )
    out = x.new_empty((*ids.shape, n))
    with torch.cuda.device(x.device):
        _project[(ids.numel(), triton.cdiv(n, 16))](
            x.contiguous(),
            state.weight,
            state.zero,
            state.scale,
            ids.contiguous(),
            weights.contiguous(),
            out,
            k,
            n,
            state.layout.group,
            state.runtime_bits,
            input_top_k,
            multiply_weights,
            16,
            64,
        )
    return out
