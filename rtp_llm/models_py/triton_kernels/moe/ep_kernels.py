# Adapt from https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/layers/moe/ep_moe/kernels.py
# Licensed under the Apache License, Version 2.0

import logging
from typing import Optional

import torch
import triton
import triton.language as tl

from rtp_llm.models_py.utils.math import ceil_div

logger = logging.getLogger(__name__)


@triton.jit
def _count_tokens_per_expert_kernel(
    recv_topk, recv_topk_stride0, recv_topk_stride1, num_tokens_per_expert, total_entries,
    topk_num: tl.constexpr, num_experts: tl.constexpr, BLOCK_SIZE: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    expert_ids = tl.load(recv_topk + (offsets // topk_num) * recv_topk_stride0 + (offsets % topk_num) * recv_topk_stride1, mask=offsets < total_entries, other=-1)
    tl.atomic_add(num_tokens_per_expert + expert_ids, 1, mask=(offsets < total_entries) & (expert_ids >= 0) & (expert_ids < num_experts))


@triton.jit
def _fwd_kernel_ep_scatter_1(
    num_recv_tokens_per_expert, expert_start_loc, m_indices, m_indices_size,
    num_experts: tl.constexpr, BLOCK_E: tl.constexpr, BLOCK_EXPERT_NUM: tl.constexpr, ALIGN_M: tl.constexpr,
):
    cur_expert = tl.program_id(0).to(tl.int64)
    offset_cumsum = tl.arange(0, BLOCK_EXPERT_NUM)
    raw = tl.load(num_recv_tokens_per_expert + offset_cumsum, mask=offset_cumsum < num_experts, other=0)
    aligned = ((raw + ALIGN_M - 1) // ALIGN_M) * ALIGN_M
    cumsum = tl.cumsum(aligned) - aligned
    if tl.program_id(0) == 0:
        tl.store(expert_start_loc + offset_cumsum, cumsum, mask=offset_cumsum < num_experts)
    cur_expert_start = tl.sum(tl.where(offset_cumsum == cur_expert, cumsum, 0)).to(tl.int64)
    cur_tok = tl.load(num_recv_tokens_per_expert + cur_expert)
    cur_aligned = cur_tok if ALIGN_M == 1 else ((cur_tok + ALIGN_M - 1) // ALIGN_M) * ALIGN_M
    m_indices_start_ptr = m_indices + cur_expert_start
    off_expert = tl.arange(0, BLOCK_E).to(tl.int64)
    for start_m in tl.range(0, cur_aligned, BLOCK_E, num_stages=4):
        offs = start_m.to(tl.int64) + off_expert
        val = cur_expert.to(tl.int32) if ALIGN_M == 1 else tl.where(offs < cur_tok, cur_expert.to(tl.int32), -1)
        tl.store(m_indices_start_ptr + offs, val, mask=(offs < cur_aligned) & (cur_expert_start + offs < m_indices_size))


@triton.jit
def _fwd_kernel_ep_scatter_2_chunked(
    total_token_num, expert_start_loc, recv_x, recv_x_stride0, recv_x_scale, recv_x_scale_stride0, recv_x_scale_stride1,
    recv_topk, recv_topk_stride0, output_tensor, output_tensor_stride0, output_tensor_scale,
    output_tensor_scale_stride0, output_tensor_scale_stride1, output_index, output_index_stride0, output_capacity,
    topk_num: tl.constexpr, num_experts: tl.constexpr, H_CHUNK0: tl.constexpr, H_CHUNK1: tl.constexpr,
    SCALE_HIDDEN_SIZE: tl.constexpr, SCALE_HIDDEN_SIZE_PAD: tl.constexpr, EVEN_SCALE: tl.constexpr,
):
    start_token_id, grid_num = tl.program_id(0), tl.num_programs(0)
    off0 = tl.arange(0, H_CHUNK0)
    if H_CHUNK1 > 0:
        off1 = H_CHUNK0 + tl.arange(0, H_CHUNK1)
    index_in_s = tl.arange(0, SCALE_HIDDEN_SIZE_PAD)
    if not EVEN_SCALE:
        mask_s = index_in_s < SCALE_HIDDEN_SIZE
    invalid_idx = tl.cast(-1, output_index.dtype.element_ty)

    for token_id_int32 in range(start_token_id, total_token_num, grid_num):
        token_id = token_id_int32.to(tl.int64)
        rx_ptr = recv_x + token_id * recv_x_stride0
        to_copy0 = tl.load(rx_ptr + off0)
        if H_CHUNK1 > 0:
            to_copy1 = tl.load(rx_ptr + off1)
        rxs_ptr = recv_x_scale + token_id * recv_x_scale_stride0 + index_in_s * recv_x_scale_stride1
        to_copy_s = tl.load(rxs_ptr) if EVEN_SCALE else tl.load(rxs_ptr, mask=mask_s)
        rtk_row, oidx_row = recv_topk + token_id * recv_topk_stride0, output_index + token_id * output_index_stride0
        for topk_index in tl.static_range(topk_num):
            expert_id = tl.load(rtk_row + topk_index)
            if expert_id >= 0 and expert_id < num_experts:
                dest_i32 = tl.atomic_add(expert_start_loc + expert_id, 1)
                dest_i64 = dest_i32.to(tl.int64)
                valid_dest = dest_i64 < output_capacity
                tl.store(oidx_row + topk_index, tl.where(valid_dest, tl.cast(dest_i32, output_index.dtype.element_ty), invalid_idx))
                if valid_dest:
                    out_p = output_tensor + dest_i64 * output_tensor_stride0
                    out_sp = output_tensor_scale + dest_i64 * output_tensor_scale_stride0 + index_in_s * output_tensor_scale_stride1
                    tl.store(out_p + off0, to_copy0)
                    if H_CHUNK1 > 0:
                        tl.store(out_p + off1, to_copy1)
                    if EVEN_SCALE:
                        tl.store(out_sp, to_copy_s)
                    else:
                        tl.store(out_sp, to_copy_s, mask=mask_s)
            else:
                tl.store(oidx_row + topk_index, invalid_idx)


@triton.jit
def _fwd_kernel_ep_scatter_2(
    total_token_num, expert_start_loc, recv_x, recv_x_stride0, recv_x_stride1, recv_x_scale,
    recv_x_scale_stride0, recv_x_scale_stride1, recv_topk, recv_topk_stride0, recv_topk_stride1,
    output_tensor, output_tensor_stride0, output_tensor_stride1, output_tensor_scale,
    output_tensor_scale_stride0, output_tensor_scale_stride1, output_index, output_index_stride0, output_index_stride1,
    output_capacity, expert_token_counts, topk_num: tl.constexpr, num_experts: tl.constexpr, HIDDEN_SIZE: tl.constexpr,
    HIDDEN_SIZE_PAD: tl.constexpr, SCALE_HIDDEN_SIZE: tl.constexpr, SCALE_HIDDEN_SIZE_PAD: tl.constexpr,
):
    start_token_id, grid_num = tl.program_id(0), tl.num_programs(0)
    offset_in, index_in_s = tl.arange(0, HIDDEN_SIZE_PAD), tl.arange(0, SCALE_HIDDEN_SIZE_PAD)
    mask, mask_s = offset_in < HIDDEN_SIZE, index_in_s < SCALE_HIDDEN_SIZE
    invalid_idx = tl.cast(-1, output_index.dtype.element_ty)

    for token_id_int32 in range(start_token_id, total_token_num, grid_num):
        token_id = token_id_int32.to(tl.int64)
        to_copy = tl.load(recv_x + token_id * recv_x_stride0 + offset_in * recv_x_stride1, mask=mask)
        to_copy_s = tl.load(recv_x_scale + token_id * recv_x_scale_stride0 + index_in_s * recv_x_scale_stride1, mask=mask_s)
        rtk_row, oidx_row = recv_topk + token_id * recv_topk_stride0, output_index + token_id * output_index_stride0
        for topk_index in tl.static_range(topk_num):
            expert_id = tl.load(rtk_row + topk_index * recv_topk_stride1)
            if expert_id >= 0 and expert_id < num_experts:
                if expert_token_counts is not None:
                    tl.atomic_add(expert_token_counts + expert_id, 1)
                dest_i32 = tl.atomic_add(expert_start_loc + expert_id, 1)
                dest_i64 = dest_i32.to(tl.int64)
                valid_dest = dest_i64 < output_capacity
                tl.store(oidx_row + topk_index * output_index_stride1, tl.where(valid_dest, tl.cast(dest_i32, output_index.dtype.element_ty), invalid_idx))
                if valid_dest:
                    tl.store(output_tensor + dest_i64 * output_tensor_stride0 + offset_in * output_tensor_stride1, to_copy, mask=mask)
                    tl.store(output_tensor_scale + dest_i64 * output_tensor_scale_stride0 + index_in_s * output_tensor_scale_stride1, to_copy_s, mask=mask_s)
            else:
                tl.store(oidx_row + topk_index * output_index_stride1, invalid_idx)


def _decompose_hidden_two_pow2(hidden_size: int):
    if hidden_size <= 0:
        return None
    if (hidden_size & (hidden_size - 1)) == 0 and hidden_size <= 4096:
        return hidden_size, 0
    msb = 1 << (hidden_size.bit_length() - 1)
    rem = hidden_size - msb
    return (msb, rem) if (msb <= 4096 and rem > 0 and (rem & (rem - 1)) == 0) else None


@torch.no_grad()
def ep_scatter(
    recv_x: torch.Tensor,
    recv_x_scale: torch.Tensor,
    recv_topk: torch.Tensor,
    num_recv_tokens_per_expert: torch.Tensor,
    expert_start_loc: torch.Tensor,
    output_tensor: torch.Tensor,
    output_tensor_scale: torch.Tensor,
    m_indices: torch.Tensor,
    output_index: torch.Tensor,
    expert_token_counts: Optional[torch.Tensor] = None,
    scale_ue8m0: bool = False,
    align_m: int = 128,
    derive_counts_from_topk: bool = False,
):
    num_experts, hidden_size = num_recv_tokens_per_expert.shape[0], recv_x.shape[1]
    scale_hidden_size = ceil_div(hidden_size // 128, 4) if scale_ue8m0 else (hidden_size // 128)
    assert m_indices.shape[0] % align_m == 0
    assert recv_x_scale.dtype == output_tensor_scale.dtype
    assert recv_x_scale.shape[1] == output_tensor_scale.shape[1] == scale_hidden_size
    layout_counts = num_recv_tokens_per_expert
    if derive_counts_from_topk:
        layout_counts = torch.zeros_like(num_recv_tokens_per_expert)
        total_entries = recv_topk.numel()
        if total_entries > 0:
            _count_tokens_per_expert_kernel[(triton.cdiv(total_entries, 256),)](
                recv_topk, recv_topk.stride(0), recv_topk.stride(1), layout_counts, total_entries,
                topk_num=recv_topk.shape[1], num_experts=num_experts, BLOCK_SIZE=256,
            )
    _fwd_kernel_ep_scatter_1[(num_experts,)](
        layout_counts, expert_start_loc, m_indices, m_indices.shape[0],
        num_experts=num_experts, num_warps=4, BLOCK_E=128, BLOCK_EXPERT_NUM=triton.next_power_of_2(num_experts), ALIGN_M=align_m,
    )
    total_tokens = recv_topk.shape[0]
    if total_tokens == 0:
        return
    grid = min(total_tokens, 65535)
    scale_hidden_size_pad = triton.next_power_of_2(scale_hidden_size)
    chunks = (
        _decompose_hidden_two_pow2(hidden_size)
        if (recv_x.stride(1) == 1 and output_tensor.stride(1) == 1 and recv_topk.stride(1) == 1 and output_index.stride(1) == 1)
        else None
    )
    if chunks is not None and expert_token_counts is None:
        _fwd_kernel_ep_scatter_2_chunked[(grid,)](
            total_tokens, expert_start_loc, recv_x, recv_x.stride(0), recv_x_scale, recv_x_scale.stride(0), recv_x_scale.stride(1),
            recv_topk, recv_topk.stride(0), output_tensor, output_tensor.stride(0), output_tensor_scale,
            output_tensor_scale.stride(0), output_tensor_scale.stride(1), output_index, output_index.stride(0),
            output_tensor.shape[0], topk_num=recv_topk.shape[1], num_experts=num_experts, num_warps=4,
            H_CHUNK0=chunks[0], H_CHUNK1=chunks[1], SCALE_HIDDEN_SIZE=scale_hidden_size,
            SCALE_HIDDEN_SIZE_PAD=scale_hidden_size_pad, EVEN_SCALE=(scale_hidden_size == scale_hidden_size_pad),
        )
    else:
        _fwd_kernel_ep_scatter_2[(grid,)](
            total_tokens, expert_start_loc, recv_x, recv_x.stride(0), recv_x.stride(1),
            recv_x_scale, recv_x_scale.stride(0), recv_x_scale.stride(1), recv_topk, recv_topk.stride(0), recv_topk.stride(1),
            output_tensor, output_tensor.stride(0), output_tensor.stride(1),
            output_tensor_scale, output_tensor_scale.stride(0), output_tensor_scale.stride(1),
            output_index, output_index.stride(0), output_index.stride(1), output_tensor.shape[0],
            expert_token_counts,
            topk_num=recv_topk.shape[1], num_experts=num_experts, num_warps=4, HIDDEN_SIZE=hidden_size,
            HIDDEN_SIZE_PAD=triton.next_power_of_2(hidden_size), SCALE_HIDDEN_SIZE=scale_hidden_size,
            SCALE_HIDDEN_SIZE_PAD=scale_hidden_size_pad,
        )


@triton.jit
def _fwd_kernel_ep_scatter_1_v2(
    alignment,
    expert_start_loc,
    num_experts: tl.constexpr,
    BLOCK_EXPERT_NUM: tl.constexpr,
):
    offset = tl.arange(0, BLOCK_EXPERT_NUM)
    mask = offset < num_experts
    tl.store(expert_start_loc + offset, offset * alignment, mask=mask)


@triton.jit
def _fwd_kernel_ep_scatter_2_v2(
    total_token_num,
    expert_start_loc,
    recv_x,
    recv_x_stride0,
    recv_x_stride1,
    recv_x_scale,
    recv_x_scale_stride0,
    recv_x_scale_stride1,
    recv_topk,
    recv_topk_stride0,
    recv_topk_stride1,
    output_tensor,
    output_tensor_stride0,
    output_tensor_stride1,
    output_tensor_scale,
    output_tensor_scale_stride0,
    output_tensor_scale_stride1,
    output_tensor_scale_stride2,
    output_index,
    output_index_stride0,
    output_index_stride1,
    expert_token_counts,
    topk_num: tl.constexpr,
    num_experts: tl.constexpr,
    alignment: tl.constexpr,
    HIDDEN_SIZE: tl.constexpr,
    HIDDEN_SIZE_PAD: tl.constexpr,
    SCALE_HIDDEN_SIZE: tl.constexpr,
    SCALE_HIDDEN_SIZE_PAD: tl.constexpr,
):
    start_token_id = tl.program_id(0)
    grid_num = tl.num_programs(0)
    offset_in = tl.arange(0, HIDDEN_SIZE_PAD)
    mask = offset_in < HIDDEN_SIZE
    index_in_s = tl.arange(0, SCALE_HIDDEN_SIZE_PAD)
    mask_s = index_in_s < SCALE_HIDDEN_SIZE
    invalid_idx = tl.cast(-1, output_index.dtype.element_ty)

    for token_id_int32 in range(start_token_id, total_token_num, grid_num):
        token_id = token_id_int32.to(tl.int64)
        to_copy = tl.load(
            recv_x + token_id * recv_x_stride0 + offset_in * recv_x_stride1, mask=mask
        )
        to_copy_s = tl.load(
            recv_x_scale
            + token_id * recv_x_scale_stride0
            + index_in_s * recv_x_scale_stride1,
            mask=mask_s,
        )
        rtk_row = recv_topk + token_id * recv_topk_stride0
        oidx_row = output_index + token_id * output_index_stride0
        for topk_index in tl.static_range(topk_num):
            expert_id = tl.load(rtk_row + topk_index * recv_topk_stride1)
            if expert_id >= 0 and expert_id < num_experts:
                if expert_token_counts is not None:
                    tl.atomic_add(expert_token_counts + expert_id, 1)
                dest_token_index_int32 = tl.atomic_add(expert_start_loc + expert_id, 1)
                dest_token_index = dest_token_index_int32.to(tl.int64)
                tl.store(
                    oidx_row + topk_index * output_index_stride1,
                    tl.cast(dest_token_index_int32, output_index.dtype.element_ty),
                )
                output_tensor_ptr = (
                    output_tensor + dest_token_index * output_tensor_stride0
                )
                token_idx = dest_token_index % alignment
                expert_id_i64 = expert_id.to(tl.int64)
                output_tensor_scale_ptr = (
                    output_tensor_scale
                    + expert_id_i64 * output_tensor_scale_stride0
                    + token_idx * output_tensor_scale_stride1
                )
                tl.store(
                    output_tensor_ptr + offset_in * output_tensor_stride1,
                    to_copy,
                    mask=mask,
                )
                tl.store(
                    output_tensor_scale_ptr + index_in_s * output_tensor_scale_stride2,
                    to_copy_s,
                    mask=mask_s,
                )
            else:
                tl.store(
                    oidx_row + topk_index * output_index_stride1,
                    invalid_idx,
                )


@torch.no_grad()
def ep_scatter_v2(
    recv_x: torch.Tensor,
    recv_x_scale: torch.Tensor,
    recv_topk: torch.Tensor,
    alignment: int,
    expert_start_loc: torch.Tensor,
    output_tensor: torch.Tensor,
    output_tensor_scale: torch.Tensor,
    output_index: torch.Tensor,
    expert_token_counts: Optional[torch.Tensor],
    scale_ue8m0: bool = False,
):
    BLOCK_D = 128  # block size of quantization
    num_warps = 4
    num_experts = expert_start_loc.shape[0]
    hidden_size = recv_x.shape[1]
    scale_hidden_size = hidden_size // BLOCK_D
    if scale_ue8m0:
        # ue8m0 scales are packed here (4 scales per int32),
        # hence the effective size of this dimension is divided by 4.
        scale_hidden_size = ceil_div(scale_hidden_size, 4)

    assert recv_x_scale.dtype == output_tensor_scale.dtype
    assert recv_x_scale.shape[1] == output_tensor_scale.shape[2] == scale_hidden_size
    _fwd_kernel_ep_scatter_1_v2[(1,)](
        alignment,
        expert_start_loc,
        num_experts=num_experts,
        num_warps=num_warps,
        BLOCK_EXPERT_NUM=triton.next_power_of_2(num_experts),
    )
    total_tokens = recv_topk.shape[0]
    if total_tokens == 0:
        return
    grid = min(total_tokens, 65535)
    _fwd_kernel_ep_scatter_2_v2[(grid,)](
        total_tokens,
        expert_start_loc,
        recv_x,
        recv_x.stride(0),
        recv_x.stride(1),
        recv_x_scale,
        recv_x_scale.stride(0),
        recv_x_scale.stride(1),
        recv_topk,
        recv_topk.stride(0),
        recv_topk.stride(1),
        output_tensor,
        output_tensor.stride(0),
        output_tensor.stride(1),
        output_tensor_scale,
        output_tensor_scale.stride(0),
        output_tensor_scale.stride(1),
        output_tensor_scale.stride(2),
        output_index,
        output_index.stride(0),
        output_index.stride(1),
        expert_token_counts,
        topk_num=recv_topk.shape[1],
        num_experts=num_experts,
        alignment=alignment,
        num_warps=num_warps,
        HIDDEN_SIZE=hidden_size,
        HIDDEN_SIZE_PAD=triton.next_power_of_2(hidden_size),
        SCALE_HIDDEN_SIZE=scale_hidden_size,
        SCALE_HIDDEN_SIZE_PAD=triton.next_power_of_2(scale_hidden_size),
    )
    return


@triton.jit
def _fwd_kernel_ep_gather(
    total_token_num,
    total_input_tokens,
    input_tensor,
    input_tensor_stride0,
    input_tensor_stride1,
    recv_topk_ids,
    recv_topk_ids_stride0,
    recv_topk_ids_stride1,
    recv_topk_weight,
    recv_topk_weight_stride0,
    recv_topk_weight_stride1,
    input_index,
    input_index_stride0,
    input_index_stride1,
    output_tensor,
    output_tensor_stride0,
    output_tensor_stride1,
    topk_num: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HIDDEN_SIZE: tl.constexpr = 0,
    EVEN_D: tl.constexpr = True,
):
    cur_block = tl.program_id(0).to(tl.int64)
    start_cur_token_int32 = tl.program_id(1)
    grid_num = tl.num_programs(1)
    d_offsets = cur_block * BLOCK_D + tl.arange(0, BLOCK_D)
    in_d_offsets = d_offsets * input_tensor_stride1
    out_d_offsets = d_offsets * output_tensor_stride1
    if not EVEN_D:
        mask = d_offsets < HIDDEN_SIZE

    for cur_token_int32 in range(start_cur_token_int32, total_token_num, grid_num):
        cur_token = cur_token_int32.to(tl.int64)
        ids_row = recv_topk_ids + cur_token * recv_topk_ids_stride0
        idx_row = input_index + cur_token * input_index_stride0
        w_row = recv_topk_weight + cur_token * recv_topk_weight_stride0
        accumulator = tl.zeros([BLOCK_D], dtype=tl.float32)

        for topk_index in tl.static_range(topk_num):
            expert_id = tl.load(ids_row + topk_index * recv_topk_ids_stride1)
            src_index = tl.load(idx_row + topk_index * input_index_stride1).to(tl.int64)
            if (expert_id >= 0) and (src_index >= 0) and (src_index < total_input_tokens):
                weigh_scale = tl.load(w_row + topk_index * recv_topk_weight_stride1).to(tl.float32)
                input_ptr = input_tensor + src_index * input_tensor_stride0 + in_d_offsets
                if EVEN_D:
                    in_data = tl.load(input_ptr, eviction_policy="evict_first")
                else:
                    in_data = tl.load(input_ptr, mask=mask, other=0.0, eviction_policy="evict_first")
                accumulator += in_data.to(tl.float32) * weigh_scale

        out_ptr = output_tensor + cur_token * output_tensor_stride0 + out_d_offsets
        if EVEN_D:
            tl.store(out_ptr, accumulator.to(output_tensor.dtype.element_ty))
        else:
            tl.store(out_ptr, accumulator.to(output_tensor.dtype.element_ty), mask=mask)


@torch.no_grad()
def ep_gather(
    input_tensor: torch.Tensor,
    recv_topk_ids: torch.Tensor,
    recv_topk_weight: torch.Tensor,
    input_index: torch.Tensor,
    output_tensor: torch.Tensor,
):
    num_tokens = output_tensor.shape[0]
    if num_tokens == 0:
        return
    if input_tensor.shape[0] == 0:
        output_tensor.zero_()
        return

    hidden_size = input_tensor.shape[1]
    assert input_tensor.stride(1) == 1 and output_tensor.stride(1) == 1
    if hidden_size % 1024 == 0:
        if num_tokens <= 64 and hidden_size % 256 == 0:
            BLOCK_D, num_warps = 256, 2
        elif num_tokens <= 256 and hidden_size % 512 == 0:
            BLOCK_D, num_warps = 512, 4
        else:
            BLOCK_D, num_warps = 1024, 4
        even_d = True
    elif hidden_size % 512 == 0:
        BLOCK_D = 256 if (num_tokens <= 64 and hidden_size % 256 == 0) else 512
        num_warps = 2 if num_tokens <= 64 else 4
        even_d = True
    else:
        BLOCK_D = min(1024, triton.next_power_of_2(hidden_size))
        num_warps = 4
        even_d = (hidden_size % BLOCK_D) == 0

    _fwd_kernel_ep_gather[(triton.cdiv(hidden_size, BLOCK_D), min(num_tokens, 65535))](
        num_tokens,
        input_tensor.shape[0],
        input_tensor,
        input_tensor.stride(0),
        input_tensor.stride(1),
        recv_topk_ids,
        recv_topk_ids.stride(0),
        recv_topk_ids.stride(1),
        recv_topk_weight,
        recv_topk_weight.stride(0),
        recv_topk_weight.stride(1),
        input_index,
        input_index.stride(0),
        input_index.stride(1),
        output_tensor,
        output_tensor.stride(0),
        output_tensor.stride(1),
        topk_num=recv_topk_ids.shape[1],
        num_warps=num_warps,
        BLOCK_D=BLOCK_D,
        HIDDEN_SIZE=hidden_size,
        EVEN_D=even_d,
    )


def get_tma_aligned_size(x: int, element_size: int) -> int:
    """
    Global memory address of TMA must be 16-byte aligned.
    Since we use column-major layout for the LHS scaling tensor,
        the M-axis of the LHS scaling tensor needs to be padded to a multiple of 16 bytes.
    Arguments:
        x: original M-axis shape of the LHS scaling tensor.
        element_size: element size of the LHS scaling tensor.
    Returns:
        M-axis shape of the LHS scaling tensor after padding.
    """
    tma_alignment_bytes = 16
    assert tma_alignment_bytes % element_size == 0
    alignment = tma_alignment_bytes // element_size
    return ceil_div(x, alignment) * alignment


@triton.jit
def _tma_align_input_scale_kernel(
    input_scale_ptr,
    output_ptr,
    g,
    m,
    k_div_block_size,
    input_scale_stride_g,
    input_scale_stride_m,
    input_scale_stride_k,
    output_stride_g,
    output_stride_m,
    output_stride_k,
    BLOCK_SIZE_K: tl.constexpr,
):
    pid_m = tl.program_id(axis=0)
    pid_g = tl.program_id(axis=1).to(tl.int64)
    grid_m = tl.num_programs(0)
    k_offsets = tl.arange(0, BLOCK_SIZE_K)
    for m_base in range(pid_m, m, grid_m):
        m_base_i64 = m_base.to(tl.int64)
        input_offset = (
            input_scale_ptr
            + pid_g * input_scale_stride_g
            + m_base_i64 * input_scale_stride_m
            + k_offsets * input_scale_stride_k
        )
        input_data = tl.load(input_offset, mask=k_offsets < k_div_block_size)
        output_offset = (
            output_ptr
            + pid_g * output_stride_g
            + k_offsets * output_stride_k
            + m_base_i64 * output_stride_m
        )
        tl.store(output_offset, input_data, mask=k_offsets < k_div_block_size)


# copy from https://github.com/ModelTC/lightllm/blob/main/lightllm/common/quantization/triton_quant/fp8/fp8act_quant_kernel.py
def tma_align_input_scale(input_scale: torch.Tensor):
    assert input_scale.dim() in [2, 3], "Input must be 2D or 3D tensor"

    if input_scale.dim() == 2:
        m, k_div_block_size = input_scale.shape
        g = 1
        input_view = input_scale.unsqueeze(0)
    else:
        g, m, k_div_block_size = input_scale.shape
        input_view = input_scale

    padded_m = get_tma_aligned_size(m, input_scale.element_size())
    output = torch.empty(
        (g, k_div_block_size, padded_m),
        dtype=input_scale.dtype,
        device=input_scale.device,
    )
    grid_m = min(m, 8192)
    BLOCK_SIZE_K = triton.next_power_of_2(k_div_block_size)
    _tma_align_input_scale_kernel[(grid_m, g)](
        input_scale_ptr=input_view,
        output_ptr=output,
        g=g,
        m=m,
        k_div_block_size=k_div_block_size,
        input_scale_stride_g=input_view.stride(0),
        input_scale_stride_m=input_view.stride(1),
        input_scale_stride_k=input_view.stride(2),
        output_stride_g=output.stride(0),
        output_stride_m=output.stride(2),  # Note: these are swapped
        output_stride_k=output.stride(1),  # for column-major
        BLOCK_SIZE_K=BLOCK_SIZE_K,
    )

    if input_scale.dim() == 2:
        output = output.squeeze(0)
        return output.t()[:m].contiguous()

    return output.transpose(1, 2)[:, :m, :].contiguous()


@triton.jit
def recompute_topk_ids_triton_kernel(
    topk_ids_ptr,
    adjusted_topk_ids_ptr,
    expert_count_ptr,
    current_expert_start_id,
    num_local_experts,
    num_total,
    BLOCK_SIZE: tl.constexpr,
):
    token_indices = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(
        0, BLOCK_SIZE
    ).to(tl.int64)
    mask = token_indices < num_total  # Mask out-of-bounds threads

    # 1. Load
    expert_id = tl.load(topk_ids_ptr + token_indices, mask=mask, other=-1)

    # 2. Adjust expert index
    adjusted = expert_id - current_expert_start_id
    valid = mask & (adjusted >= 0) & (adjusted < num_local_experts)

    # 3. Store
    out = tl.where(valid, adjusted, -1)
    tl.store(adjusted_topk_ids_ptr + token_indices, out, mask=mask)

    # 4. Atomic add - use scalar value for efficiency
    tl.atomic_add(expert_count_ptr + adjusted, 1, mask=valid)


@triton.jit
def _recompute_topk_ids_hist_kernel(
    topk_ids_ptr,
    adjusted_topk_ids_ptr,
    expert_count_ptr,
    current_expert_start_id,
    num_local_experts,
    num_total,
    BLOCK_SIZE: tl.constexpr,
    NUM_BINS: tl.constexpr,
):
    token_indices = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE).to(tl.int64)
    mask = token_indices < num_total
    expert_id = tl.load(topk_ids_ptr + token_indices, mask=mask, other=-1)
    adjusted = expert_id - current_expert_start_id
    valid = mask & (adjusted >= 0) & (adjusted < num_local_experts)
    tl.store(adjusted_topk_ids_ptr + token_indices, tl.where(valid, adjusted, -1), mask=mask)
    hist = tl.histogram(tl.where(valid, adjusted.to(tl.int32), 0), NUM_BINS, mask=valid)
    bin_offsets = tl.arange(0, NUM_BINS)
    tl.atomic_add(expert_count_ptr + bin_offsets, hist, mask=(bin_offsets < num_local_experts) & (hist > 0))


def recompute_topk_ids_sum_expert_count(
    topk_ids: torch.Tensor, current_expert_start_id: int, num_local_experts: int
):
    """Subtract current_expert_start_id, preserve -1 sentinels, and count tokens per local expert."""
    num_tokens, topk = topk_ids.shape
    num_total = num_tokens * topk
    adjusted_topk_ids = torch.empty_like(topk_ids)
    expert_count = torch.zeros(num_local_experts, device=topk_ids.device, dtype=torch.int32)
    if num_total == 0:
        return adjusted_topk_ids, expert_count

    if 0 < num_local_experts <= 1024 and num_total >= 16384:
        BLOCK_SIZE = 1024
        _recompute_topk_ids_hist_kernel[(triton.cdiv(num_total, BLOCK_SIZE),)](
            topk_ids,
            adjusted_topk_ids,
            expert_count,
            current_expert_start_id,
            num_local_experts,
            num_total,
            BLOCK_SIZE=BLOCK_SIZE,
            NUM_BINS=max(2, triton.next_power_of_2(num_local_experts)),
            num_warps=4,
        )
        return adjusted_topk_ids, expert_count

    BLOCK_SIZE = triton.next_power_of_2(min(256, 1024 // max(topk, 1)))
    recompute_topk_ids_triton_kernel[(triton.cdiv(num_total, BLOCK_SIZE),)](
        topk_ids,
        adjusted_topk_ids,
        expert_count,
        current_expert_start_id,
        num_local_experts,
        num_total,
        BLOCK_SIZE=BLOCK_SIZE,
    )
    return adjusted_topk_ids, expert_count


@triton.jit
def pre_reorder_moe_tokenwise_fp8_triton_kernel(
    input_ptr,
    permuted_input_ptr,
    input_scale_ptr,
    permuted_scale_ptr,
    src2dst_ptr,
    topk_ids_ptr,
    num_local_experts,
    topk,
    num_tokens,
    hidden_size,
    BLOCK_SIZE: tl.constexpr,
    NUM_STAGES: tl.constexpr,
):
    block_id = tl.program_id(1).to(tl.int64)
    offset = BLOCK_SIZE * block_id + tl.arange(0, BLOCK_SIZE).to(tl.int64)
    mask = offset < hidden_size
    start_src_idx = tl.program_id(0)
    step = tl.num_programs(0)

    for src_idx_int32 in tl.range(
        start_src_idx, num_tokens, step, num_stages=NUM_STAGES
    ):
        src_idx = src_idx_int32.to(tl.int64)
        token_src2dst_ptr = src2dst_ptr + src_idx * topk
        token_topk_ids_ptr = topk_ids_ptr + src_idx * topk

        src_ptr_offs = input_ptr + src_idx * hidden_size + offset
        dst_ptr_offs = permuted_input_ptr + offset
        # Load input data
        in_data = tl.load(src_ptr_offs, mask=mask)

        if block_id == 0:
            a1_scale = tl.load(input_scale_ptr + src_idx)
        else:
            a1_scale = 1.0

        for idx in range(topk):
            expert_id = tl.load(token_topk_ids_ptr + idx)
            if expert_id >= 0 and expert_id < num_local_experts:
                dst_idx = tl.load(token_src2dst_ptr + idx).to(tl.int64)
                # Store reordered input data
                tl.store(dst_ptr_offs + dst_idx * hidden_size, in_data, mask=mask)
                # Store reordered scale
                if block_id == 0:
                    tl.store(permuted_scale_ptr + dst_idx, a1_scale)


@triton.jit
def compute_src2dst_triton_kernel(
    reorder_ids, src2dst, num_toks, BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(axis=0).to(tl.int64)
    dst_id = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE).to(tl.int64)
    mask = dst_id < num_toks
    src_id = tl.load(reorder_ids + dst_id, mask=mask)
    tl.store(src2dst + src_id, dst_id.to(tl.int32), mask=mask)


# moe pre reorder with token-wise fp8 scale
def cutlass_moe_pre_reorder(
    input,  # [num_tokens, hidden_size]
    permuted_input,  # [num_tokens * topk, hidden_size]
    input_scale,  # [num_tokens]
    permuted_scale,  # [num_tokens * topk]
    topk_ids,  # [num_tokens, topk]
    num_local_experts: int,
    topk: int,
    num_tokens: int,
    hidden_size: int,
):
    assert num_tokens == input.shape[0]
    assert hidden_size == input.shape[1]

    _, reorder_ids = torch.sort(topk_ids.view(-1), stable=True)

    device = input.device
    # 1. get src to dst map
    grid = (triton.cdiv(topk_ids.numel(), 512),)
    src2dst = torch.empty(topk_ids.numel(), device=device, dtype=torch.int32)
    compute_src2dst_triton_kernel[grid](reorder_ids, src2dst, topk_ids.numel(), 512)

    # 2. reorder input tokens and per token input scale
    MAX_THREADS_PER_BLOCK = 1024
    MIN_THREADS_PER_BLOCK = 512
    MAX_WAVES = 8

    props = torch.cuda.get_device_properties(device)
    sm_count = props.multi_processor_count
    max_threads_per_sm = props.max_threads_per_multi_processor
    max_num_blocks = sm_count * max_threads_per_sm // MAX_THREADS_PER_BLOCK

    min_block_dim_needed = triton.cdiv(num_tokens * hidden_size, max_num_blocks)
    block_dim = triton.next_power_of_2(min_block_dim_needed)
    block_dim = max(MIN_THREADS_PER_BLOCK, min(block_dim, MAX_THREADS_PER_BLOCK))

    grid_dim_x = triton.cdiv(hidden_size, block_dim)
    grid_dim_y = max(min(num_tokens, max_num_blocks * MAX_WAVES // grid_dim_x), 1)

    grid = (grid_dim_y, grid_dim_x)

    pre_reorder_moe_tokenwise_fp8_triton_kernel[grid](
        input_ptr=input,
        permuted_input_ptr=permuted_input,
        input_scale_ptr=input_scale,
        permuted_scale_ptr=permuted_scale,
        src2dst_ptr=src2dst,
        topk_ids_ptr=topk_ids,
        num_local_experts=num_local_experts,
        topk=topk,
        num_tokens=num_tokens,
        hidden_size=hidden_size,
        BLOCK_SIZE=block_dim,
        NUM_STAGES=3,
    )

    return src2dst


# A generic post reorder implementation where invalid expert_ids are padded with -1
@triton.jit
def post_reorder_triton_kernel(
    down_output_ptr,
    output_ptr,
    src2dst_ptr,
    topk_ids_ptr,
    topk_weights_ptr,
    topk,
    hidden_size,
    num_local_experts,
    total_dst_tokens,
    BLOCK_SIZE: tl.constexpr,
):
    InDtype = down_output_ptr.dtype.element_ty

    src_idx = tl.program_id(0).to(tl.int64)

    src2dst_ptr = src2dst_ptr + src_idx * topk
    topk_ids_ptr = topk_ids_ptr + src_idx * topk
    topk_weights_ptr = topk_weights_ptr + src_idx * topk

    store_ptr = output_ptr + src_idx * hidden_size

    for start_offset in tl.range(0, hidden_size, BLOCK_SIZE):
        offset = start_offset + tl.arange(0, BLOCK_SIZE)
        mask = offset < hidden_size
        sum_vec = tl.zeros([BLOCK_SIZE], dtype=InDtype)
        for idx in range(topk):
            expert_id = tl.load(topk_ids_ptr + idx)
            if expert_id >= 0 and expert_id < num_local_experts:
                dst_idx = tl.load(src2dst_ptr + idx).to(tl.int64)
                if dst_idx >= 0 and dst_idx < total_dst_tokens:
                    weigh_scale = tl.load(topk_weights_ptr + idx).to(InDtype)
                    load_ptr = down_output_ptr + dst_idx * hidden_size
                    in_data = tl.load(load_ptr + offset, mask=mask)
                    sum_vec += in_data * weigh_scale
        tl.store(store_ptr + offset, sum_vec, mask=mask)


@triton.jit
def _compute_problem_sizes_kernel(
    topk_ids_ptr,
    problem_sizes1_ptr,
    problem_sizes2_ptr,
    expert_token_counts_ptr,
    topk_length,
    n,
    k,
    problem_1_swap_ab: tl.constexpr,
    problem_2_swap_ab: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    expert_id = tl.program_id(0).to(tl.int64)

    occurrences = tl.full((), 0, tl.int32)
    for start in range(0, topk_length, BLOCK_SIZE):
        offsets = start.to(tl.int64) + tl.arange(0, BLOCK_SIZE).to(tl.int64)
        mask = offsets < topk_length
        ids = tl.load(topk_ids_ptr + offsets, mask=mask, other=-1)
        occurrences += tl.sum((ids == expert_id).to(tl.int32))

    if expert_token_counts_ptr is not None:
        count = occurrences.to(expert_token_counts_ptr.dtype.element_ty)
        tl.atomic_add(expert_token_counts_ptr + expert_id, count)

    base = expert_id * 3
    n2 = 2 * n
    if problem_1_swap_ab:
        tl.store(problem_sizes1_ptr + base, n2)
        tl.store(problem_sizes1_ptr + base + 1, occurrences)
        tl.store(problem_sizes1_ptr + base + 2, k)
    else:
        tl.store(problem_sizes1_ptr + base, occurrences)
        tl.store(problem_sizes1_ptr + base + 1, n2)
        tl.store(problem_sizes1_ptr + base + 2, k)

    if problem_2_swap_ab:
        tl.store(problem_sizes2_ptr + base, k)
        tl.store(problem_sizes2_ptr + base + 1, occurrences)
        tl.store(problem_sizes2_ptr + base + 2, n)
    else:
        tl.store(problem_sizes2_ptr + base, occurrences)
        tl.store(problem_sizes2_ptr + base + 1, k)
        tl.store(problem_sizes2_ptr + base + 2, n)


@triton.jit
def _compute_expert_offsets_kernel(
    problem_sizes1_ptr,
    expert_offsets_ptr,
    num_experts,
    swap_ab: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    offsets = tl.arange(0, BLOCK_E)
    mask = offsets < num_experts

    if swap_ab:
        sizes = tl.load(problem_sizes1_ptr + offsets * 3 + 1, mask=mask, other=0)
    else:
        sizes = tl.load(problem_sizes1_ptr + offsets * 3, mask=mask, other=0)

    cum_sizes = tl.cumsum(sizes)
    expert_starts = cum_sizes - sizes
    tl.store(expert_offsets_ptr + offsets, expert_starts, mask=mask)


@torch.no_grad()
def get_cutlass_moe_mm_without_permute_info(
    topk_ids: torch.Tensor,
    expert_offsets: torch.Tensor,
    problem_sizes1: torch.Tensor,
    problem_sizes2: torch.Tensor,
    num_experts: int,
    n: int,
    k: int,
    problem_1_swap_ab: bool,
    problem_2_swap_ab: bool,
    expert_token_counts: torch.Tensor | None,
):
    topk_length = topk_ids.numel()
    BLOCK_SIZE = min(1024, triton.next_power_of_2(max(1, topk_length)))

    _compute_problem_sizes_kernel[(num_experts,)](
        topk_ids,
        problem_sizes1,
        problem_sizes2,
        expert_token_counts,
        topk_length,
        n,
        k,
        problem_1_swap_ab=problem_1_swap_ab,
        problem_2_swap_ab=problem_2_swap_ab,
        BLOCK_SIZE=BLOCK_SIZE,
    )

    BLOCK_E = triton.next_power_of_2(num_experts)
    _compute_expert_offsets_kernel[(1,)](
        problem_sizes1,
        expert_offsets,
        num_experts,
        swap_ab=problem_1_swap_ab,
        BLOCK_E=BLOCK_E,
    )
