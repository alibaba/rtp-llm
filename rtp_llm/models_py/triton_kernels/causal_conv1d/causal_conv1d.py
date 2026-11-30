# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# Copyright (c) 2024, Tri Dao.
# Adapted from https://github.com/Dao-AILab/causal-conv1d/blob/main/causal_conv1d/causal_conv1d_interface.py
# Adapted from https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/mamba/ops/causal_conv1d.py

from dataclasses import dataclass
from typing import Optional, Union

import numpy as np
import torch
import triton
import triton.language as tl

PAD_SLOT_ID = -1
BLOCK_M = 8
BLOCK_N = 256

from rtp_llm.models_py.triton_kernels.causal_conv1d.op import cal_block_idx


@dataclass
class CausalConv1dMetadata:
    """Metadata for causal_conv1d_fn kernel launch.

    This class holds precomputed metadata that can be reused across multiple
    calls to causal_conv1d_fn with the same sequence configuration.
    """

    batch_ptr: torch.Tensor
    token_chunk_offset_ptr: torch.Tensor
    total: int


def prepare_causal_conv1d_metadata(
    query_start_loc: torch.Tensor,
    device: torch.device,
) -> CausalConv1dMetadata:
    """Prepare metadata for causal_conv1d_fn.

    This function precomputes the batch_ptr and token_chunk_offset_ptr tensors
    that are needed for the kernel launch. By calling this function ahead of time,
    you can avoid the overhead of computing these values during each kernel call.

    Args:
        query_start_loc: (batch + 1) int32 tensor containing cumulative sequence lengths.
            For example, if sequences have lengths [5, 1, 1, 1], then
            query_start_loc = [0, 5, 6, 7, 8].
        device: The device to place the output tensors on.
        block_m: Block size for BLOCK_M parameter (default: 8).

    Returns:
        CausalConv1dMetadata containing precomputed batch_ptr, token_chunk_offset_ptr,
        total number of programs, and block_m value.

    Example:
        >>> query_start_loc = torch.tensor([0, 5, 6, 7, 8], dtype=torch.int32)
        >>> metadata = prepare_causal_conv1d_metadata(query_start_loc, device='cuda')
        >>> output = causal_conv1d_fn(x, weight, bias, ..., metadata=metadata)
    """
    seqlens = np.diff(query_start_loc.cpu().numpy())

    # Calculate number of chunks per sequence
    nums = -(-seqlens // BLOCK_M)  # Ceiling division
    total = int(nums.sum())

    # Build mlist: which sequence each program handles
    mlist = np.repeat(np.arange(len(nums)), nums)

    # Build offsetlist: which chunk within the sequence each program handles
    offsetlist = []
    for num in nums:
        offsetlist.extend(range(num))

    if total > 0 and torch.device(device).type == "cuda" and torch.version.hip is None:
        # Both arrays are host-generated. Transfer them together without
        # blocking the CUDA stream for each copy; retain the trailing PAD slot.
        # Empty batches have no host payload to upload.
        host_metadata = torch.full(
            (2, total + 1),
            PAD_SLOT_ID,
            dtype=torch.int32,
            device="cpu",
            pin_memory=True,
        )
        host_metadata[0, : len(mlist)].copy_(torch.from_numpy(mlist.astype(np.int32)))
        host_metadata[1, : len(offsetlist)].copy_(
            torch.from_numpy(np.array(offsetlist, dtype=np.int32))
        )
        metadata = host_metadata.to(device=device, non_blocking=True)
        return CausalConv1dMetadata(
            batch_ptr=metadata[0],
            token_chunk_offset_ptr=metadata[1],
            total=total,
        )

    # Create tensors
    batch_ptr = torch.full((total + 1,), PAD_SLOT_ID, dtype=torch.int32, device=device)
    token_chunk_offset_ptr = torch.full(
        (total + 1,), PAD_SLOT_ID, dtype=torch.int32, device=device
    )

    batch_ptr[: len(mlist)].copy_(torch.from_numpy(mlist.astype(np.int32)))
    token_chunk_offset_ptr[: len(offsetlist)].copy_(
        torch.from_numpy(np.array(offsetlist, dtype=np.int32))
    )

    return CausalConv1dMetadata(
        batch_ptr=batch_ptr,
        token_chunk_offset_ptr=token_chunk_offset_ptr,
        total=total,
    )


@triton.jit(do_not_specialize=["stride_block_map"])
def _causal_conv1d_fwd_kernel(  # continuous batching
    # Pointers to matrices
    x_ptr,  # (dim, cu_seqlen) holding `batch` of actual sequences + padded sequences
    w_ptr,  # (dim, width)
    bias_ptr,
    initial_states_ptr,  # conv_states_ptr
    block_map_ptr,  # conv_state_indices_ptr
    prefix_lengths_ptr,
    query_start_loc_ptr,
    batch_ptr,
    token_chunk_offset_ptr,
    o_ptr,  # (dim, seqlen) - actually pointing to x_ptr
    # Matrix dimensions
    batch: tl.int32,  # actually padded_batch
    dim: tl.constexpr,
    stride_block_map: tl.int64,
    # Strides
    stride_x_seq: tl.constexpr,  # stride to get to next sequence,
    stride_x_dim: tl.constexpr,  # stride to get to next feature-value,
    stride_x_token: tl.constexpr,  # stride to get to next token (same feature-index, same sequence-index)
    stride_w_dim: tl.constexpr,  # stride to get to next dim-axis value
    stride_w_width: tl.constexpr,  # stride to get to next width-axis value
    stride_istate_seq: tl.constexpr,
    stride_istate_dim: tl.constexpr,
    stride_istate_token: tl.constexpr,
    stride_o_seq: tl.constexpr,
    stride_o_dim: tl.constexpr,
    stride_o_token: tl.constexpr,
    # others
    pad_slot_id: tl.constexpr,
    # Meta-parameters
    HAS_BIAS: tl.constexpr,
    KERNEL_WIDTH: tl.constexpr,
    SILU_ACTIVATION: tl.constexpr,
    HAS_CACHE: tl.constexpr,
    IS_CONTINUOUS_BATCHING: tl.constexpr,
    USE_PAD_SLOT: tl.constexpr,
    NP2_STATELEN: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SEQ_SIZE_PER_BLOCK: tl.constexpr,
):
    conv_states_ptr = initial_states_ptr
    stride_conv_state_seq = stride_istate_seq
    stride_conv_state_dim = stride_istate_dim
    stride_conv_state_tok = stride_istate_token
    state_len = (
        KERNEL_WIDTH - 1
    )  # can be passed via argument if it's not the same as this value

    # one program handles one chunk in a single sequence
    # rather than mixing sequences - to make updating initial_states across sequences efficiently

    # single-sequence id
    idx_seq = tl.load(batch_ptr + tl.program_id(0))
    chunk_offset = tl.load(token_chunk_offset_ptr + tl.program_id(0)).to(tl.int64)
    prefix_length = tl.load(prefix_lengths_ptr + idx_seq).to(tl.int32)

    # BLOCK_N elements along the feature-dimension (channel)
    idx_feats = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)

    if idx_seq == pad_slot_id:
        return

    sequence_start_index = tl.load(query_start_loc_ptr + idx_seq).to(tl.int64)
    sequence_end_index = tl.load(query_start_loc_ptr + idx_seq + 1).to(tl.int64)
    # find the actual sequence length
    seqlen = sequence_end_index - sequence_start_index

    token_offset = BLOCK_M * chunk_offset.to(tl.int64)
    segment_len = min(BLOCK_M, seqlen - token_offset)

    # base of the sequence
    x_base = (
        x_ptr + sequence_start_index * stride_x_token + idx_feats * stride_x_dim
    )  # [BLOCK_N,]

    w_base = w_ptr + (idx_feats * stride_w_dim)  # [BLOCK_N,]

    # Does 2 things:
    # 1. READ prior-block init-state data - [done by every Triton programs]
    # 2. update conv_state with new data [only by the Triton program handles chunk_offset=0]
    if chunk_offset == 0:
        # read from conv_states
        if HAS_CACHE and prefix_length > 0:
            init_state_block_pos = (prefix_length - 1) // SEQ_SIZE_PER_BLOCK
            init_state_block_idx = tl.load(
                block_map_ptr + idx_seq * stride_block_map + init_state_block_pos
            ).to(tl.int64)
            tl.device_assert(
                init_state_block_idx >= 0,
                "causal_conv1d: init_state_block_idx must be non-negative",
            )
            conv_states_base = (
                conv_states_ptr
                + (init_state_block_idx * stride_conv_state_seq)
                + (idx_feats * stride_conv_state_dim)
            )  # [BLOCK_N,]
            # load from conv_states
            prior_tokens = conv_states_base + (state_len - 1) * stride_conv_state_tok
            mask_w = idx_feats < dim
            if KERNEL_WIDTH == 2:
                conv_states_ptrs = prior_tokens  # [BLOCK_N]
                col0 = tl.load(conv_states_ptrs, mask_w, 0.0)
            if KERNEL_WIDTH == 3:
                conv_states_ptrs = prior_tokens  # [BLOCK_N]
                col1 = tl.load(conv_states_ptrs, mask_w, 0.0)
                conv_states_ptrs = prior_tokens - 1 * stride_conv_state_tok  # [BLOCK_N]
                col0 = tl.load(conv_states_ptrs, mask_w, 0.0)
            if KERNEL_WIDTH == 4:
                conv_states_ptrs = prior_tokens  # [BLOCK_N]
                col2 = tl.load(conv_states_ptrs, mask_w, 0.0)
                conv_states_ptrs = prior_tokens - 1 * stride_conv_state_tok  # [BLOCK_N]
                col1 = tl.load(conv_states_ptrs, mask_w, 0.0)
                conv_states_ptrs = prior_tokens - 2 * stride_conv_state_tok  # [BLOCK_N]
                col0 = tl.load(conv_states_ptrs, mask_w, 0.0)
            if KERNEL_WIDTH == 5:
                conv_states_ptrs = prior_tokens  # [BLOCK_N]
                col3 = tl.load(conv_states_ptrs, mask_w, 0.0)
                conv_states_ptrs = prior_tokens - 1 * stride_conv_state_tok  # [BLOCK_N]
                col2 = tl.load(conv_states_ptrs, mask_w, 0.0)
                conv_states_ptrs = prior_tokens - 2 * stride_conv_state_tok  # [BLOCK_N]
                col1 = tl.load(conv_states_ptrs, mask_w, 0.0)
                conv_states_ptrs = prior_tokens - 3 * stride_conv_state_tok  # [BLOCK_N]
                col0 = tl.load(conv_states_ptrs, mask_w, 0.0)
        else:
            # prior-tokens are zeros
            if KERNEL_WIDTH >= 2:  # STRATEGY1
                # first chunk and does not have prior-token, so just set to 0
                col0 = tl.zeros((BLOCK_N,), dtype=x_ptr.dtype.element_ty)
            if KERNEL_WIDTH >= 3:  # STRATEGY1
                col1 = tl.zeros((BLOCK_N,), dtype=x_ptr.dtype.element_ty)
            if KERNEL_WIDTH >= 4:  # STRATEGY1
                col2 = tl.zeros((BLOCK_N,), dtype=x_ptr.dtype.element_ty)
            if KERNEL_WIDTH >= 5:  # STRATEGY1
                col3 = tl.zeros((BLOCK_N,), dtype=x_ptr.dtype.element_ty)

    else:  # chunk_offset > 0
        # read prior-token data from `x`
        prior_tokens = x_base + (token_offset - 1) * stride_x_token
        mask_w = idx_feats < dim
        if KERNEL_WIDTH == 2:
            conv_states_ptrs = prior_tokens  # [BLOCK_N]
            col0 = tl.load(conv_states_ptrs, mask_w, 0.0, cache_modifier=".ca")
        if KERNEL_WIDTH == 3:
            conv_states_ptrs = prior_tokens  # [BLOCK_N]
            col1 = tl.load(conv_states_ptrs, mask_w, 0.0, cache_modifier=".ca")
            conv_states_ptrs = prior_tokens - 1 * stride_x_token  # [BLOCK_N]
            col0 = tl.load(conv_states_ptrs, mask_w, 0.0, cache_modifier=".ca")
        if KERNEL_WIDTH == 4:
            conv_states_ptrs = prior_tokens  # [BLOCK_N]
            col2 = tl.load(conv_states_ptrs, mask_w, 0.0, cache_modifier=".ca")
            conv_states_ptrs = prior_tokens - 1 * stride_x_token  # [BLOCK_N]
            col1 = tl.load(conv_states_ptrs, mask_w, 0.0, cache_modifier=".ca")
            conv_states_ptrs = prior_tokens - 2 * stride_x_token  # [BLOCK_N]
            col0 = tl.load(conv_states_ptrs, mask_w, 0.0, cache_modifier=".ca")
        if KERNEL_WIDTH == 5:
            # ruff: noqa: F841
            conv_states_ptrs = prior_tokens  # [BLOCK_N]
            col3 = tl.load(conv_states_ptrs, mask_w, 0.0, cache_modifier=".ca")
            conv_states_ptrs = prior_tokens - 1 * stride_x_token  # [BLOCK_N]
            col2 = tl.load(conv_states_ptrs, mask_w, 0.0, cache_modifier=".ca")
            conv_states_ptrs = prior_tokens - 2 * stride_x_token  # [BLOCK_N]
            col1 = tl.load(conv_states_ptrs, mask_w, 0.0, cache_modifier=".ca")
            conv_states_ptrs = prior_tokens - 3 * stride_x_token  # [BLOCK_N]
            col0 = tl.load(conv_states_ptrs, mask_w, 0.0, cache_modifier=".ca")

    if HAS_BIAS:
        bias = bias_ptr + idx_feats
        mask_bias = idx_feats < dim
        acc_preload = tl.load(bias, mask=mask_bias, other=0.0).to(
            tl.float32
        )  # [BLOCK_N]
    else:
        acc_preload = tl.zeros((BLOCK_N,), dtype=tl.float32)

    x_base_1d = x_base + token_offset * stride_x_token  # starting of chunk

    # PRE-LOAD WEIGHTS
    mask_w = idx_feats < dim
    if KERNEL_WIDTH >= 2:
        w_ptrs = w_base + (0 * stride_w_width)  # [BLOCK_N] tensor
        w_col0 = tl.load(w_ptrs, mask_w, other=0.0)
        w_ptrs = w_base + (1 * stride_w_width)  # [BLOCK_N] tensor
        w_col1 = tl.load(w_ptrs, mask_w, other=0.0)
    if KERNEL_WIDTH >= 3:
        w_ptrs = w_base + (2 * stride_w_width)  # [BLOCK_N] tensor
        w_col2 = tl.load(w_ptrs, mask_w, other=0.0)
    if KERNEL_WIDTH >= 4:
        w_ptrs = w_base + (3 * stride_w_width)  # [BLOCK_N] tensor
        w_col3 = tl.load(w_ptrs, mask_w, other=0.0)
    mask_x_1d = idx_feats < dim
    for idx_token in range(segment_len):
        acc = acc_preload

        matrix_w = w_col0
        matrix_x = col0
        for j in tl.static_range(KERNEL_WIDTH):

            if KERNEL_WIDTH == 2:
                if j == 1:  # KERNEL_WIDTH-1:
                    matrix_w = w_col1
                    x_ptrs_1d = x_base_1d + idx_token * stride_x_token  # [BLOCK_N]
                    matrix_x = tl.load(x_ptrs_1d, mask=mask_x_1d)
            elif KERNEL_WIDTH == 3:
                if j == 1:
                    matrix_w = w_col1
                    matrix_x = col1
                elif j == 2:
                    matrix_w = w_col2
                    x_ptrs_1d = x_base_1d + idx_token * stride_x_token  # [BLOCK_N]
                    matrix_x = tl.load(x_ptrs_1d, mask=mask_x_1d)
            elif KERNEL_WIDTH == 4:
                if j == 1:
                    matrix_w = w_col1
                    matrix_x = col1
                elif j == 2:
                    matrix_w = w_col2
                    matrix_x = col2
                elif j == 3:
                    matrix_w = w_col3
                    x_ptrs_1d = x_base_1d + idx_token * stride_x_token  # [BLOCK_N]
                    matrix_x = tl.load(x_ptrs_1d, mask=mask_x_1d)

            acc += matrix_x * matrix_w  # [BLOCK_N]

        if KERNEL_WIDTH == 2:
            col0 = matrix_x
        elif KERNEL_WIDTH == 3:
            col0 = col1
            col1 = matrix_x
        elif KERNEL_WIDTH == 4:
            col0 = col1
            col1 = col2
            col2 = matrix_x

        if SILU_ACTIVATION:
            acc = acc / (1 + tl.exp(-acc))
        mask_1d = (idx_token < segment_len) & (
            idx_feats < dim
        )  # token-index  # feature-index
        o_ptrs = (
            o_ptr
            + (sequence_start_index + token_offset + idx_token) * stride_o_token
            + (idx_feats * stride_o_dim)
        )

        tl.store(o_ptrs, acc, mask=mask_1d)

        dest_idx = prefix_length + idx_token + token_offset
        # when token is the last token of the block or the last token of the sequence, write back
        # currently, prefix_legth % seq_size_per_block should be zero, otherwise there maybe conflict between block read/write
        write_to_block = HAS_CACHE and (
            (dest_idx + 1) % SEQ_SIZE_PER_BLOCK == 0
            or idx_token + token_offset + 1 == seqlen
        )

        write_page_idx = tl.full([], -1, tl.int64)
        if write_to_block:
            write_page_idx = tl.load(
                block_map_ptr
                + idx_seq * stride_block_map
                + dest_idx // SEQ_SIZE_PER_BLOCK
            ).to(tl.int64)

        if write_to_block and write_page_idx >= 0:
            # tl.device_print("idx_seq:", idx_seq)
            # tl.device_print("stride_block_map:", stride_block_map)
            # tl.device_print("dest_idx:", dest_idx)
            # tl.device_print("SEQ_SIZE_PER_BLOCK:", SEQ_SIZE_PER_BLOCK)

            if KERNEL_WIDTH == 2:
                tl.store(
                    conv_states_ptr
                    + write_page_idx * stride_conv_state_seq
                    + idx_feats * stride_conv_state_dim,
                    col0,
                    mask_1d,
                )
            elif KERNEL_WIDTH == 3:
                tl.store(
                    conv_states_ptr
                    + write_page_idx * stride_conv_state_seq
                    + idx_feats * stride_conv_state_dim,
                    col0,
                    mask_1d,
                )
                tl.store(
                    conv_states_ptr
                    + write_page_idx * stride_conv_state_seq
                    + idx_feats * stride_conv_state_dim
                    + 1 * stride_conv_state_tok,
                    col1,
                    mask_1d,
                )
            elif KERNEL_WIDTH == 4:
                tl.store(
                    conv_states_ptr
                    + write_page_idx * stride_conv_state_seq
                    + idx_feats * stride_conv_state_dim,
                    col0,
                    mask_1d,
                )
                tl.store(
                    conv_states_ptr
                    + write_page_idx * stride_conv_state_seq
                    + idx_feats * stride_conv_state_dim
                    + 1 * stride_conv_state_tok,
                    col1,
                    mask_1d,
                )
                tl.store(
                    conv_states_ptr
                    + write_page_idx * stride_conv_state_seq
                    + idx_feats * stride_conv_state_dim
                    + 2 * stride_conv_state_tok,
                    col2,
                    mask_1d,
                )
            elif KERNEL_WIDTH == 5:
                tl.store(
                    conv_states_ptr
                    + write_page_idx * stride_conv_state_seq
                    + idx_feats * stride_conv_state_dim,
                    col0,
                    mask_1d,
                )
                tl.store(
                    conv_states_ptr
                    + write_page_idx * stride_conv_state_seq
                    + idx_feats * stride_conv_state_dim
                    + 1 * stride_conv_state_tok,
                    col1,
                    mask_1d,
                )
                tl.store(
                    conv_states_ptr
                    + write_page_idx * stride_conv_state_seq
                    + idx_feats * stride_conv_state_dim
                    + 2 * stride_conv_state_tok,
                    col2,
                    mask_1d,
                )
                tl.store(
                    conv_states_ptr
                    + write_page_idx * stride_conv_state_seq
                    + idx_feats * stride_conv_state_dim
                    + 3 * stride_conv_state_tok,
                    col3,
                    mask_1d,
                )


def causal_conv1d_fn(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Union[torch.Tensor, None],
    conv_states: Optional[torch.Tensor],
    query_start_loc: torch.Tensor,
    block_map: Optional[torch.Tensor],
    prefix_lengths: torch.Tensor,
    seq_size_per_block: int,
    activation: Optional[str] = "silu",
    pad_slot_id: int = PAD_SLOT_ID,
    metadata: Optional[CausalConv1dMetadata] = None,
    validate_data=False,
):
    """support varlen + continuous batching when x is 2D tensor

    x: (dim,cu_seq_len)
        cu_seq_len = total tokens of all seqs in that batch
        sequences are concatenated from left to right for varlen
    weight: (dim, width)
    conv_states: (...,dim,width - 1) itype
        updated inplace if provided
        [it use `cache_indices` to get the index to the cache of conv_state for that sequence

        conv_state[cache_indices[i]] for seq-i - to be used as initial_state when has_initial_state[i] = True
             and after that conv_state[cache_indices[i]] need to be shift-left and updated with values from 'x'
        ]
    query_start_loc: (batch + 1) int32
        The cumulative sequence lengths of the sequences in
        the batch, used to index into sequence. prepended by 0.
        if
        x = [5, 1, 1, 1] <- continuous batching (batch=4)
        then
        query_start_loc = [0, 5, 6, 7, 8] <- the starting index of the next sequence; while the last value is
           the ending index of the last sequence
        [length(query_start_loc)-1 == batch]
        for example: query_start_loc = torch.Tensor([0,10,16,17]),
        x.shape=(dim,17)
    block_map: (batch, max_num_block)  int32
        indicates the corresponding state index, padding with -1
    prefix_lengths: (batch) int32
        if prefix_lenths = 0, means not inital_state, otherwise should read initial_state from conv_states
    seq_size_per_block: int
        seq step to record conv state in each block
    bias: (dim,)
    activation: either None or "silu" or "swish" or True
    pad_slot_id: int
        if cache_indices is passed, lets the kernel identify padded
        entries that will not be processed,
        for example: cache_indices = [pad_slot_id, 1, 20, pad_slot_id]
        in this case, the kernel will not process entries at
        indices 0 and 3
    metadata: Optional[CausalConv1dMetadata]
        Precomputed metadata from prepare_causal_conv1d_metadata().
        If None, metadata will be computed on-the-fly.
        Providing precomputed metadata can improve performance when
        calling this function multiple times with the same sequence configuration.

    out: same shape as `x`
    """
    if isinstance(activation, bool) and activation:
        activation = "silu"

    # Store original dtype to cast back at the end
    original_x_dtype = x.dtype
    x = x.to(weight.dtype)
    out = torch.empty_like(x)

    # Prepare metadata if not provided
    if metadata is None:
        metadata = prepare_causal_conv1d_metadata(
            query_start_loc=query_start_loc,
            device=x.device,
        )

    batch_ptr = metadata.batch_ptr
    token_chunk_offset_ptr = metadata.token_chunk_offset_ptr
    grid_x = metadata.total

    is_channel_last = (x.stride(0) == 1) & (x.stride(1) > 1)
    dim, cu_seqlen = x.shape
    _, width = weight.shape
    state_len = width - 1
    np2_statelen = triton.next_power_of_2(state_len)

    padded_batch = query_start_loc.size(0) - 1
    stride_x_seq = 0
    stride_x_dim = x.stride(0)
    stride_x_token = x.stride(1)
    stride_w_dim = weight.stride(0)
    stride_w_width = weight.stride(1)
    stride_istate_seq = 0
    stride_istate_dim = 0
    stride_istate_token = 0
    stride_block_map = block_map.stride(0) if block_map is not None else 0
    if conv_states is not None:
        # extensions to support vLLM:
        # 1. conv_states is used to replaced initial_states
        # 2. conv_states serve as a cache with num cache lines can be larger than batch size
        # 3. mapping from sequence x[idx] to a cache line at index as specified via cache_indices[idx]
        # 4. computation can be skipped if cache_indices[idx] == pad_slot_id
        assert dim == conv_states.shape[1] and width - 1 <= conv_states.shape[2]
        stride_istate_seq = conv_states.stride(0)
        stride_istate_dim = conv_states.stride(1)
        stride_istate_token = conv_states.stride(2)
        assert stride_istate_dim == 1
    if out.dim() == 2:
        stride_o_seq = 0
        stride_o_dim = out.stride(0)
        stride_o_token = out.stride(1)
    else:
        stride_o_seq = out.stride(0)
        stride_o_dim = out.stride(1)
        stride_o_token = out.stride(2)

    if validate_data:
        assert x.dim() == 2
        assert query_start_loc is not None
        assert query_start_loc.dim() == 1
        assert x.stride(0) == 1 or x.stride(1) == 1
        if bias is not None:
            assert bias.dim() == 1
            assert dim == bias.size(0)
        if block_map is not None:
            assert block_map.dim() == 2
            assert block_map.size(1) == padded_batch
        assert prefix_lengths.dim() == 1
        assert prefix_lengths.dim() == padded_batch
        assert weight.stride(1) == 1
        assert (dim, width) == weight.shape
        assert is_channel_last, "Need to run in channel-last layout"

    if batch_ptr.device != x.device:
        batch_ptr = batch_ptr.to(x.device)
        token_chunk_offset_ptr = token_chunk_offset_ptr.to(x.device)

    grid = (grid_x, triton.cdiv(dim, BLOCK_N))
    _causal_conv1d_fwd_kernel[grid](
        # Pointers to matrices
        x,
        weight,
        bias,
        (
            torch.empty([0], device=x.device, dtype=x.dtype)
            if conv_states is None
            else conv_states
        ),
        (
            torch.empty([0], device=x.device, dtype=torch.int32)
            if block_map is None
            else block_map
        ),
        prefix_lengths,
        query_start_loc,
        batch_ptr,
        token_chunk_offset_ptr,
        out,
        # Matrix dimensions
        padded_batch,
        dim,
        stride_block_map,
        # stride
        stride_x_seq,
        stride_x_dim,
        stride_x_token,
        stride_w_dim,
        stride_w_width,
        stride_istate_seq,
        stride_istate_dim,
        stride_istate_token,
        stride_o_seq,
        stride_o_dim,
        stride_o_token,
        # others
        pad_slot_id,
        # META
        HAS_BIAS=bias is not None,
        KERNEL_WIDTH=width,
        SILU_ACTIVATION=activation in ["silu", "swish"],
        HAS_CACHE=block_map is not None and conv_states is not None,
        SEQ_SIZE_PER_BLOCK=seq_size_per_block,
        IS_CONTINUOUS_BATCHING=True,
        USE_PAD_SLOT=pad_slot_id is not None,
        NP2_STATELEN=np2_statelen,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
    )
    return out.to(original_x_dtype)


@triton.jit()
def _load_x_token(
    x_base_1d,
    tok_idx,
    stride_x_token: tl.constexpr,
    mask_w,
    IS_DIM_DIVISIBLE: tl.constexpr,
):
    x_ptrs_1d = x_base_1d + tok_idx * stride_x_token
    if IS_DIM_DIVISIBLE:
        return tl.load(x_ptrs_1d)
    return tl.load(x_ptrs_1d, mask=mask_w, other=0.0)


@triton.jit()
def _load_write_block_id(
    block_map_ptr,
    idx_seq64,
    stride_block_map: tl.int64,
    base_write_offset,
    tok_idx,
    KERNEL_WIDTH: tl.constexpr,
    DEFER_STATE_COMMIT: tl.constexpr,
):
    if KERNEL_WIDTH >= 2 and not DEFER_STATE_COMMIT:
        return tl.load(
            block_map_ptr
            + idx_seq64 * stride_block_map
            + base_write_offset
            + tok_idx
        ).to(tl.int64)
    return tl.cast(-1, tl.int64)


@triton.jit()
def _conv1d_update_token_step(
    x_curr,
    write_block_id,
    idx_token,
    acc_preload,
    col0,
    col1,
    col2,
    col3,
    col4,
    w_col0,
    w_col1,
    w_col2,
    w_col3,
    w_col4,
    w_col5,
    conv_state_ptr,
    o_base_1d,
    stash_x_base_1d,
    idx_feats,
    mask_w,
    stride_conv_state_seq: tl.constexpr,
    stride_conv_state_dim: tl.constexpr,
    stride_conv_state_tok: tl.constexpr,
    stride_o_token: tl.constexpr,
    stride_stash_x_tok: tl.int64,
    KERNEL_WIDTH: tl.constexpr,
    SILU_ACTIVATION: tl.constexpr,
    IS_DIM_DIVISIBLE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    DEFER_STATE_COMMIT: tl.constexpr,
    HAS_STASH_X: tl.constexpr,
):
    acc = acc_preload
    if KERNEL_WIDTH == 1:
        acc += x_curr * w_col0
    elif KERNEL_WIDTH == 2:
        acc += col0 * w_col0
        acc += x_curr * w_col1
        col0 = x_curr
    elif KERNEL_WIDTH == 3:
        acc += col0 * w_col0
        acc += col1 * w_col1
        acc += x_curr * w_col2
        col0 = col1
        col1 = x_curr
    elif KERNEL_WIDTH == 4:
        acc += col0 * w_col0
        acc += col1 * w_col1
        acc += col2 * w_col2
        acc += x_curr * w_col3
        col0 = col1
        col1 = col2
        col2 = x_curr
    elif KERNEL_WIDTH == 5:
        acc += col0 * w_col0
        acc += col1 * w_col1
        acc += col2 * w_col2
        acc += col3 * w_col3
        acc += x_curr * w_col4
        col0 = col1
        col1 = col2
        col2 = col3
        col3 = x_curr
    elif KERNEL_WIDTH == 6:
        acc += col0 * w_col0
        acc += col1 * w_col1
        acc += col2 * w_col2
        acc += col3 * w_col3
        acc += col4 * w_col4
        acc += x_curr * w_col5
        col0 = col1
        col1 = col2
        col2 = col3
        col3 = col4
        col4 = x_curr

    if SILU_ACTIVATION:
        acc = acc / (1 + tl.exp(-acc))

    o_ptrs = o_base_1d + idx_token * stride_o_token
    if IS_DIM_DIVISIBLE:
        tl.store(o_ptrs, acc)
    else:
        tl.store(o_ptrs, acc, mask=mask_w)

    if HAS_STASH_X:
        sx_ptrs = stash_x_base_1d + idx_token * stride_stash_x_tok
        if IS_DIM_DIVISIBLE:
            tl.store(sx_ptrs, x_curr.to(stash_x_base_1d.dtype.element_ty))
        else:
            tl.store(sx_ptrs, x_curr.to(stash_x_base_1d.dtype.element_ty), mask=mask_w)

    if KERNEL_WIDTH >= 2 and not DEFER_STATE_COMMIT:
        valid_wb = write_block_id >= 0
        safe_wb = tl.maximum(write_block_id, 0)
        conv_state_base = (
            conv_state_ptr
            + (safe_wb * stride_conv_state_seq)
            + (idx_feats * stride_conv_state_dim)
        )
        mask_wb = (
            tl.broadcast_to(valid_wb, (BLOCK_N,))
            if IS_DIM_DIVISIBLE
            else (mask_w & valid_wb)
        )
        tl.store(conv_state_base, col0, mask=mask_wb)
        if KERNEL_WIDTH >= 3:
            tl.store(
                conv_state_base + 1 * stride_conv_state_tok,
                col1,
                mask=mask_wb,
            )
        if KERNEL_WIDTH >= 4:
            tl.store(
                conv_state_base + 2 * stride_conv_state_tok,
                col2,
                mask=mask_wb,
            )
        if KERNEL_WIDTH >= 5:
            tl.store(
                conv_state_base + 3 * stride_conv_state_tok,
                col3,
                mask=mask_wb,
            )
        if KERNEL_WIDTH >= 6:
            tl.store(
                conv_state_base + 4 * stride_conv_state_tok,
                col4,
                mask=mask_wb,
            )
    return col0, col1, col2, col3, col4


@triton.jit()
def _causal_conv1d_update_kernel(
    # Pointers to matrices
    x_ptr,  # (batch, dim, seqlen) or (batch, seqlen, dim) via explicit strides
    w_ptr,  # (dim, width)
    bias_ptr,
    conv_state_ptr,
    cache_seqlens_ptr,  # circular buffer (unused, kept for ABI symmetry)
    block_map_ptr,
    stride_block_map: tl.int64,
    sequence_lengths_ptr,
    query_start_loc_ptr,  # (batch + 1)
    o_ptr,  # (batch, dim, seqlen) or (batch, seqlen, dim) via explicit strides
    # Matrix dimensions
    batch: int,
    dim: tl.constexpr,
    seqlen: tl.constexpr,
    state_len: tl.constexpr,
    # Strides
    stride_x_seq: tl.constexpr,
    stride_x_dim: tl.constexpr,
    stride_x_token: tl.constexpr,
    stride_w_dim: tl.constexpr,
    stride_w_width: tl.constexpr,
    stride_conv_state_seq: tl.constexpr,
    stride_conv_state_dim: tl.constexpr,
    stride_conv_state_tok: tl.constexpr,
    stride_o_seq: tl.constexpr,
    stride_o_dim: tl.constexpr,
    stride_o_token: tl.constexpr,
    # others
    pad_slot_id: tl.constexpr,
    # Meta-parameters
    HAS_BIAS: tl.constexpr,
    KERNEL_WIDTH: tl.constexpr,
    SILU_ACTIVATION: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SEQ_SIZE_PER_BLOCK: tl.constexpr,
    IS_DIM_DIVISIBLE: tl.constexpr = False,
    STATIC_SEQLEN: tl.constexpr = 0,
    stash_x_ptr=None,  # optional [cap_batch, cap_seq, dim] verify pre-conv input stash
    stride_stash_x_seq: tl.int64 = 0,
    stride_stash_x_tok: tl.int64 = 0,
    stride_stash_x_dim: tl.constexpr = 1,
    DEFER_STATE_COMMIT: tl.constexpr = False,
    HAS_STASH_X: tl.constexpr = False,
):
    # ruff: noqa: E501
    idx_seq = tl.program_id(0)
    if idx_seq >= batch:
        return

    # [BLOCK_N,] elements along the feature-dimension (channel)
    idx_feats = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_w = idx_feats < dim

    idx_seq64 = tl.cast(idx_seq, tl.int64)
    x_offset = idx_seq64 * stride_x_seq
    o_offset = idx_seq64 * stride_o_seq

    sequence_length = tl.load(sequence_lengths_ptr + idx_seq).to(tl.int32)
    # CUDA graph replay rounds a live batch up to the next captured bucket and
    # marks the extra rows with sequence_length == 0.  Do not derive a page
    # offset for those rows: cal_block_idx(sequence_length - 1, ...) would be
    # negative and read before the row's block-map storage.
    if sequence_length <= 0:
        return

    dummy_col = tl.zeros((1,), dtype=conv_state_ptr.dtype.element_ty)
    dummy_w = tl.zeros((1,), dtype=w_ptr.dtype.element_ty)
    col0 = dummy_col
    col1 = dummy_col
    col2 = dummy_col
    col3 = dummy_col
    col4 = dummy_col
    w_col1 = dummy_w
    w_col2 = dummy_w
    w_col3 = dummy_w
    w_col4 = dummy_w
    w_col5 = dummy_w

    # STEP 1: Branchless predicated prior conv_state read (avoids CFG phi moves)
    # Note: Triton // is truncating sdiv, so guard sequence_length >= 2 explicitly.
    has_prior = sequence_length >= 2
    safe_prev_offset = cal_block_idx(
        tl.maximum(sequence_length - 1, 0), SEQ_SIZE_PER_BLOCK
    )
    read_block_id = tl.load(
        block_map_ptr + idx_seq64 * stride_block_map + safe_prev_offset,
        mask=has_prior,
        other=-1,
    ).to(tl.int64)
    if has_prior & (read_block_id < 0):
        return
    valid_prior = has_prior & (read_block_id >= 0)
    safe_read_bid = tl.maximum(read_block_id, 0)
    prior_tokens = (
        conv_state_ptr
        + (safe_read_bid * stride_conv_state_seq)
        + (idx_feats * stride_conv_state_dim)
    )
    mask_prior = (
        tl.broadcast_to(valid_prior, (BLOCK_N,))
        if IS_DIM_DIVISIBLE
        else (mask_w & valid_prior)
    )
    if KERNEL_WIDTH >= 2:
        col0 = tl.load(prior_tokens, mask=mask_prior, other=0.0)
    if KERNEL_WIDTH >= 3:
        col1 = tl.load(prior_tokens + 1 * stride_conv_state_tok, mask=mask_prior, other=0.0)
    if KERNEL_WIDTH >= 4:
        col2 = tl.load(prior_tokens + 2 * stride_conv_state_tok, mask=mask_prior, other=0.0)
    if KERNEL_WIDTH >= 5:
        col3 = tl.load(prior_tokens + 3 * stride_conv_state_tok, mask=mask_prior, other=0.0)
    if KERNEL_WIDTH >= 6:
        col4 = tl.load(prior_tokens + 4 * stride_conv_state_tok, mask=mask_prior, other=0.0)

    # STEP 2: init accumulator and preload weights
    if HAS_BIAS:
        bias = bias_ptr + idx_feats
        acc_preload = (
            tl.load(bias) if IS_DIM_DIVISIBLE else tl.load(bias, mask=mask_w, other=0.0)
        ).to(tl.float32)  # [BLOCK_N]
    else:
        acc_preload = tl.zeros((BLOCK_N,), dtype=tl.float32)

    w_base = w_ptr + (idx_feats * stride_w_dim)  # [BLOCK_N,]
    w_ptrs0 = w_base + (0 * stride_w_width)
    w_col0 = tl.load(w_ptrs0) if IS_DIM_DIVISIBLE else tl.load(w_ptrs0, mask_w, other=0.0)
    if KERNEL_WIDTH >= 2:
        w_ptrs1 = w_base + (1 * stride_w_width)
        w_col1 = tl.load(w_ptrs1) if IS_DIM_DIVISIBLE else tl.load(w_ptrs1, mask_w, other=0.0)
    if KERNEL_WIDTH >= 3:
        w_ptrs2 = w_base + (2 * stride_w_width)
        w_col2 = tl.load(w_ptrs2) if IS_DIM_DIVISIBLE else tl.load(w_ptrs2, mask_w, other=0.0)
    if KERNEL_WIDTH >= 4:
        w_ptrs3 = w_base + (3 * stride_w_width)
        w_col3 = tl.load(w_ptrs3) if IS_DIM_DIVISIBLE else tl.load(w_ptrs3, mask_w, other=0.0)
    if KERNEL_WIDTH >= 5:
        w_ptrs4 = w_base + (4 * stride_w_width)
        w_col4 = tl.load(w_ptrs4) if IS_DIM_DIVISIBLE else tl.load(w_ptrs4, mask_w, other=0.0)
    if KERNEL_WIDTH >= 6:
        w_ptrs5 = w_base + (5 * stride_w_width)
        w_col5 = tl.load(w_ptrs5) if IS_DIM_DIVISIBLE else tl.load(w_ptrs5, mask_w, other=0.0)

    x_base_1d = x_ptr + x_offset + (idx_feats * stride_x_dim)  # [BLOCK_N]
    o_base_1d = o_ptr + o_offset + (idx_feats * stride_o_dim)  # [BLOCK_N]
    if HAS_STASH_X:
        stash_x_base_1d = (
            stash_x_ptr
            + (idx_seq64 * stride_stash_x_seq)
            + (idx_feats * stride_stash_x_dim)
        )
    else:
        stash_x_base_1d = o_base_1d
    base_write_offset = cal_block_idx(sequence_length, SEQ_SIZE_PER_BLOCK)

    # STEP 3: For small static seqlen (decode / EAGLE MTP verify), preload all x
    # tokens and write block IDs into registers before emitting stores so every
    # HBM load overlaps into one memory wave.
    if STATIC_SEQLEN > 0:
        if STATIC_SEQLEN >= 1:
            x0 = _load_x_token(x_base_1d, 0, stride_x_token, mask_w, IS_DIM_DIVISIBLE)
            wb0 = _load_write_block_id(block_map_ptr, idx_seq64, stride_block_map, base_write_offset, 0, KERNEL_WIDTH, DEFER_STATE_COMMIT)
        if STATIC_SEQLEN >= 2:
            x1 = _load_x_token(x_base_1d, 1, stride_x_token, mask_w, IS_DIM_DIVISIBLE)
            wb1 = _load_write_block_id(block_map_ptr, idx_seq64, stride_block_map, base_write_offset, 1, KERNEL_WIDTH, DEFER_STATE_COMMIT)
        if STATIC_SEQLEN >= 3:
            x2 = _load_x_token(x_base_1d, 2, stride_x_token, mask_w, IS_DIM_DIVISIBLE)
            wb2 = _load_write_block_id(block_map_ptr, idx_seq64, stride_block_map, base_write_offset, 2, KERNEL_WIDTH, DEFER_STATE_COMMIT)
        if STATIC_SEQLEN >= 4:
            x3 = _load_x_token(x_base_1d, 3, stride_x_token, mask_w, IS_DIM_DIVISIBLE)
            wb3 = _load_write_block_id(block_map_ptr, idx_seq64, stride_block_map, base_write_offset, 3, KERNEL_WIDTH, DEFER_STATE_COMMIT)
        if STATIC_SEQLEN >= 5:
            x4 = _load_x_token(x_base_1d, 4, stride_x_token, mask_w, IS_DIM_DIVISIBLE)
            wb4 = _load_write_block_id(block_map_ptr, idx_seq64, stride_block_map, base_write_offset, 4, KERNEL_WIDTH, DEFER_STATE_COMMIT)
        if STATIC_SEQLEN >= 6:
            x5 = _load_x_token(x_base_1d, 5, stride_x_token, mask_w, IS_DIM_DIVISIBLE)
            wb5 = _load_write_block_id(block_map_ptr, idx_seq64, stride_block_map, base_write_offset, 5, KERNEL_WIDTH, DEFER_STATE_COMMIT)
        if STATIC_SEQLEN >= 7:
            x6 = _load_x_token(x_base_1d, 6, stride_x_token, mask_w, IS_DIM_DIVISIBLE)
            wb6 = _load_write_block_id(block_map_ptr, idx_seq64, stride_block_map, base_write_offset, 6, KERNEL_WIDTH, DEFER_STATE_COMMIT)
        if STATIC_SEQLEN >= 8:
            x7 = _load_x_token(x_base_1d, 7, stride_x_token, mask_w, IS_DIM_DIVISIBLE)
            wb7 = _load_write_block_id(block_map_ptr, idx_seq64, stride_block_map, base_write_offset, 7, KERNEL_WIDTH, DEFER_STATE_COMMIT)
        if STATIC_SEQLEN >= 9:
            x8 = _load_x_token(x_base_1d, 8, stride_x_token, mask_w, IS_DIM_DIVISIBLE)
            wb8 = _load_write_block_id(block_map_ptr, idx_seq64, stride_block_map, base_write_offset, 8, KERNEL_WIDTH, DEFER_STATE_COMMIT)
        if STATIC_SEQLEN >= 10:
            x9 = _load_x_token(x_base_1d, 9, stride_x_token, mask_w, IS_DIM_DIVISIBLE)
            wb9 = _load_write_block_id(block_map_ptr, idx_seq64, stride_block_map, base_write_offset, 9, KERNEL_WIDTH, DEFER_STATE_COMMIT)
        if STATIC_SEQLEN >= 11:
            x10 = _load_x_token(x_base_1d, 10, stride_x_token, mask_w, IS_DIM_DIVISIBLE)
            wb10 = _load_write_block_id(block_map_ptr, idx_seq64, stride_block_map, base_write_offset, 10, KERNEL_WIDTH, DEFER_STATE_COMMIT)
        if STATIC_SEQLEN >= 12:
            x11 = _load_x_token(x_base_1d, 11, stride_x_token, mask_w, IS_DIM_DIVISIBLE)
            wb11 = _load_write_block_id(block_map_ptr, idx_seq64, stride_block_map, base_write_offset, 11, KERNEL_WIDTH, DEFER_STATE_COMMIT)
        if STATIC_SEQLEN >= 13:
            x12 = _load_x_token(x_base_1d, 12, stride_x_token, mask_w, IS_DIM_DIVISIBLE)
            wb12 = _load_write_block_id(block_map_ptr, idx_seq64, stride_block_map, base_write_offset, 12, KERNEL_WIDTH, DEFER_STATE_COMMIT)
        if STATIC_SEQLEN >= 14:
            x13 = _load_x_token(x_base_1d, 13, stride_x_token, mask_w, IS_DIM_DIVISIBLE)
            wb13 = _load_write_block_id(block_map_ptr, idx_seq64, stride_block_map, base_write_offset, 13, KERNEL_WIDTH, DEFER_STATE_COMMIT)
        if STATIC_SEQLEN >= 15:
            x14 = _load_x_token(x_base_1d, 14, stride_x_token, mask_w, IS_DIM_DIVISIBLE)
            wb14 = _load_write_block_id(block_map_ptr, idx_seq64, stride_block_map, base_write_offset, 14, KERNEL_WIDTH, DEFER_STATE_COMMIT)
        if STATIC_SEQLEN >= 16:
            x15 = _load_x_token(x_base_1d, 15, stride_x_token, mask_w, IS_DIM_DIVISIBLE)
            wb15 = _load_write_block_id(block_map_ptr, idx_seq64, stride_block_map, base_write_offset, 15, KERNEL_WIDTH, DEFER_STATE_COMMIT)

        if STATIC_SEQLEN >= 1:
            col0, col1, col2, col3, col4 = _conv1d_update_token_step(
                x0, wb0, 0, acc_preload, col0, col1, col2, col3, col4,
                w_col0, w_col1, w_col2, w_col3, w_col4, w_col5,
                conv_state_ptr, o_base_1d, stash_x_base_1d, idx_feats, mask_w,
                stride_conv_state_seq, stride_conv_state_dim, stride_conv_state_tok,
                stride_o_token, stride_stash_x_tok, KERNEL_WIDTH, SILU_ACTIVATION, IS_DIM_DIVISIBLE, BLOCK_N,
                DEFER_STATE_COMMIT, HAS_STASH_X,
            )
        if STATIC_SEQLEN >= 2:
            col0, col1, col2, col3, col4 = _conv1d_update_token_step(
                x1, wb1, 1, acc_preload, col0, col1, col2, col3, col4,
                w_col0, w_col1, w_col2, w_col3, w_col4, w_col5,
                conv_state_ptr, o_base_1d, stash_x_base_1d, idx_feats, mask_w,
                stride_conv_state_seq, stride_conv_state_dim, stride_conv_state_tok,
                stride_o_token, stride_stash_x_tok, KERNEL_WIDTH, SILU_ACTIVATION, IS_DIM_DIVISIBLE, BLOCK_N,
                DEFER_STATE_COMMIT, HAS_STASH_X,
            )
        if STATIC_SEQLEN >= 3:
            col0, col1, col2, col3, col4 = _conv1d_update_token_step(
                x2, wb2, 2, acc_preload, col0, col1, col2, col3, col4,
                w_col0, w_col1, w_col2, w_col3, w_col4, w_col5,
                conv_state_ptr, o_base_1d, stash_x_base_1d, idx_feats, mask_w,
                stride_conv_state_seq, stride_conv_state_dim, stride_conv_state_tok,
                stride_o_token, stride_stash_x_tok, KERNEL_WIDTH, SILU_ACTIVATION, IS_DIM_DIVISIBLE, BLOCK_N,
                DEFER_STATE_COMMIT, HAS_STASH_X,
            )
        if STATIC_SEQLEN >= 4:
            col0, col1, col2, col3, col4 = _conv1d_update_token_step(
                x3, wb3, 3, acc_preload, col0, col1, col2, col3, col4,
                w_col0, w_col1, w_col2, w_col3, w_col4, w_col5,
                conv_state_ptr, o_base_1d, stash_x_base_1d, idx_feats, mask_w,
                stride_conv_state_seq, stride_conv_state_dim, stride_conv_state_tok,
                stride_o_token, stride_stash_x_tok, KERNEL_WIDTH, SILU_ACTIVATION, IS_DIM_DIVISIBLE, BLOCK_N,
                DEFER_STATE_COMMIT, HAS_STASH_X,
            )
        if STATIC_SEQLEN >= 5:
            col0, col1, col2, col3, col4 = _conv1d_update_token_step(
                x4, wb4, 4, acc_preload, col0, col1, col2, col3, col4,
                w_col0, w_col1, w_col2, w_col3, w_col4, w_col5,
                conv_state_ptr, o_base_1d, stash_x_base_1d, idx_feats, mask_w,
                stride_conv_state_seq, stride_conv_state_dim, stride_conv_state_tok,
                stride_o_token, stride_stash_x_tok, KERNEL_WIDTH, SILU_ACTIVATION, IS_DIM_DIVISIBLE, BLOCK_N,
                DEFER_STATE_COMMIT, HAS_STASH_X,
            )
        if STATIC_SEQLEN >= 6:
            col0, col1, col2, col3, col4 = _conv1d_update_token_step(
                x5, wb5, 5, acc_preload, col0, col1, col2, col3, col4,
                w_col0, w_col1, w_col2, w_col3, w_col4, w_col5,
                conv_state_ptr, o_base_1d, stash_x_base_1d, idx_feats, mask_w,
                stride_conv_state_seq, stride_conv_state_dim, stride_conv_state_tok,
                stride_o_token, stride_stash_x_tok, KERNEL_WIDTH, SILU_ACTIVATION, IS_DIM_DIVISIBLE, BLOCK_N,
                DEFER_STATE_COMMIT, HAS_STASH_X,
            )
        if STATIC_SEQLEN >= 7:
            col0, col1, col2, col3, col4 = _conv1d_update_token_step(
                x6, wb6, 6, acc_preload, col0, col1, col2, col3, col4,
                w_col0, w_col1, w_col2, w_col3, w_col4, w_col5,
                conv_state_ptr, o_base_1d, stash_x_base_1d, idx_feats, mask_w,
                stride_conv_state_seq, stride_conv_state_dim, stride_conv_state_tok,
                stride_o_token, stride_stash_x_tok, KERNEL_WIDTH, SILU_ACTIVATION, IS_DIM_DIVISIBLE, BLOCK_N,
                DEFER_STATE_COMMIT, HAS_STASH_X,
            )
        if STATIC_SEQLEN >= 8:
            col0, col1, col2, col3, col4 = _conv1d_update_token_step(
                x7, wb7, 7, acc_preload, col0, col1, col2, col3, col4,
                w_col0, w_col1, w_col2, w_col3, w_col4, w_col5,
                conv_state_ptr, o_base_1d, stash_x_base_1d, idx_feats, mask_w,
                stride_conv_state_seq, stride_conv_state_dim, stride_conv_state_tok,
                stride_o_token, stride_stash_x_tok, KERNEL_WIDTH, SILU_ACTIVATION, IS_DIM_DIVISIBLE, BLOCK_N,
                DEFER_STATE_COMMIT, HAS_STASH_X,
            )
        if STATIC_SEQLEN >= 9:
            col0, col1, col2, col3, col4 = _conv1d_update_token_step(
                x8, wb8, 8, acc_preload, col0, col1, col2, col3, col4,
                w_col0, w_col1, w_col2, w_col3, w_col4, w_col5,
                conv_state_ptr, o_base_1d, stash_x_base_1d, idx_feats, mask_w,
                stride_conv_state_seq, stride_conv_state_dim, stride_conv_state_tok,
                stride_o_token, stride_stash_x_tok, KERNEL_WIDTH, SILU_ACTIVATION, IS_DIM_DIVISIBLE, BLOCK_N,
                DEFER_STATE_COMMIT, HAS_STASH_X,
            )
        if STATIC_SEQLEN >= 10:
            col0, col1, col2, col3, col4 = _conv1d_update_token_step(
                x9, wb9, 9, acc_preload, col0, col1, col2, col3, col4,
                w_col0, w_col1, w_col2, w_col3, w_col4, w_col5,
                conv_state_ptr, o_base_1d, stash_x_base_1d, idx_feats, mask_w,
                stride_conv_state_seq, stride_conv_state_dim, stride_conv_state_tok,
                stride_o_token, stride_stash_x_tok, KERNEL_WIDTH, SILU_ACTIVATION, IS_DIM_DIVISIBLE, BLOCK_N,
                DEFER_STATE_COMMIT, HAS_STASH_X,
            )
        if STATIC_SEQLEN >= 11:
            col0, col1, col2, col3, col4 = _conv1d_update_token_step(
                x10, wb10, 10, acc_preload, col0, col1, col2, col3, col4,
                w_col0, w_col1, w_col2, w_col3, w_col4, w_col5,
                conv_state_ptr, o_base_1d, stash_x_base_1d, idx_feats, mask_w,
                stride_conv_state_seq, stride_conv_state_dim, stride_conv_state_tok,
                stride_o_token, stride_stash_x_tok, KERNEL_WIDTH, SILU_ACTIVATION, IS_DIM_DIVISIBLE, BLOCK_N,
                DEFER_STATE_COMMIT, HAS_STASH_X,
            )
        if STATIC_SEQLEN >= 12:
            col0, col1, col2, col3, col4 = _conv1d_update_token_step(
                x11, wb11, 11, acc_preload, col0, col1, col2, col3, col4,
                w_col0, w_col1, w_col2, w_col3, w_col4, w_col5,
                conv_state_ptr, o_base_1d, stash_x_base_1d, idx_feats, mask_w,
                stride_conv_state_seq, stride_conv_state_dim, stride_conv_state_tok,
                stride_o_token, stride_stash_x_tok, KERNEL_WIDTH, SILU_ACTIVATION, IS_DIM_DIVISIBLE, BLOCK_N,
                DEFER_STATE_COMMIT, HAS_STASH_X,
            )
        if STATIC_SEQLEN >= 13:
            col0, col1, col2, col3, col4 = _conv1d_update_token_step(
                x12, wb12, 12, acc_preload, col0, col1, col2, col3, col4,
                w_col0, w_col1, w_col2, w_col3, w_col4, w_col5,
                conv_state_ptr, o_base_1d, stash_x_base_1d, idx_feats, mask_w,
                stride_conv_state_seq, stride_conv_state_dim, stride_conv_state_tok,
                stride_o_token, stride_stash_x_tok, KERNEL_WIDTH, SILU_ACTIVATION, IS_DIM_DIVISIBLE, BLOCK_N,
                DEFER_STATE_COMMIT, HAS_STASH_X,
            )
        if STATIC_SEQLEN >= 14:
            col0, col1, col2, col3, col4 = _conv1d_update_token_step(
                x13, wb13, 13, acc_preload, col0, col1, col2, col3, col4,
                w_col0, w_col1, w_col2, w_col3, w_col4, w_col5,
                conv_state_ptr, o_base_1d, stash_x_base_1d, idx_feats, mask_w,
                stride_conv_state_seq, stride_conv_state_dim, stride_conv_state_tok,
                stride_o_token, stride_stash_x_tok, KERNEL_WIDTH, SILU_ACTIVATION, IS_DIM_DIVISIBLE, BLOCK_N,
                DEFER_STATE_COMMIT, HAS_STASH_X,
            )
        if STATIC_SEQLEN >= 15:
            col0, col1, col2, col3, col4 = _conv1d_update_token_step(
                x14, wb14, 14, acc_preload, col0, col1, col2, col3, col4,
                w_col0, w_col1, w_col2, w_col3, w_col4, w_col5,
                conv_state_ptr, o_base_1d, stash_x_base_1d, idx_feats, mask_w,
                stride_conv_state_seq, stride_conv_state_dim, stride_conv_state_tok,
                stride_o_token, stride_stash_x_tok, KERNEL_WIDTH, SILU_ACTIVATION, IS_DIM_DIVISIBLE, BLOCK_N,
                DEFER_STATE_COMMIT, HAS_STASH_X,
            )
        if STATIC_SEQLEN >= 16:
            col0, col1, col2, col3, col4 = _conv1d_update_token_step(
                x15, wb15, 15, acc_preload, col0, col1, col2, col3, col4,
                w_col0, w_col1, w_col2, w_col3, w_col4, w_col5,
                conv_state_ptr, o_base_1d, stash_x_base_1d, idx_feats, mask_w,
                stride_conv_state_seq, stride_conv_state_dim, stride_conv_state_tok,
                stride_o_token, stride_stash_x_tok, KERNEL_WIDTH, SILU_ACTIVATION, IS_DIM_DIVISIBLE, BLOCK_N,
                DEFER_STATE_COMMIT, HAS_STASH_X,
            )
    else:
        for idx_token in tl.range(seqlen):
            x_curr = _load_x_token(
                x_base_1d, idx_token, stride_x_token, mask_w, IS_DIM_DIVISIBLE
            )
            write_block_id = _load_write_block_id(
                block_map_ptr,
                idx_seq64,
                stride_block_map,
                base_write_offset,
                idx_token,
                KERNEL_WIDTH,
                DEFER_STATE_COMMIT,
            )
            col0, col1, col2, col3, col4 = _conv1d_update_token_step(
                x_curr, write_block_id, idx_token, acc_preload,
                col0, col1, col2, col3, col4,
                w_col0, w_col1, w_col2, w_col3, w_col4, w_col5,
                conv_state_ptr, o_base_1d, stash_x_base_1d, idx_feats, mask_w,
                stride_conv_state_seq, stride_conv_state_dim, stride_conv_state_tok,
                stride_o_token, stride_stash_x_tok, KERNEL_WIDTH, SILU_ACTIVATION, IS_DIM_DIVISIBLE, BLOCK_N,
                DEFER_STATE_COMMIT, HAS_STASH_X,
            )


def causal_conv1d_update(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    activation: Union[bool, str, None] = None,
    cache_seqlens: Optional[torch.Tensor] = None,
    block_map: Optional[torch.Tensor] = None,
    seq_size_per_block: int = 1,
    sequence_lengths: Optional[torch.Tensor] = None,
    query_start_loc: Optional[torch.Tensor] = None,
    max_query_len: int = -1,
    pad_slot_id: int = PAD_SLOT_ID,
    metadata=None,
    validate_data=False,
    channel_last: bool = False,
    defer_state_commit: bool = False,
    stash_x: Optional[torch.Tensor] = None,
):
    """
    x: Input tensor which can take the following shapes:

    - `[batch, dim]` - single token prediction
    - `[batch, dim, seqlen]` - single or multiple tokens prediction (when `channel_last=False`)
    - `[batch, seqlen, dim]` - single or multiple tokens prediction (when `channel_last=True`)

    conv_state:
    - `(..., dim, state_len)` when `channel_last=False`
    - `(..., state_len, dim)` (or `(..., dim, state_len)`) when `channel_last=True`
    where state_len >= width - 1
    weight: (dim, width)
    bias: (dim,)
    cache_seqlens: (batch,), dtype int32.
        If not None, the conv_state is treated as a circular buffer.
        The conv_state will be updated by copying x to the conv_state
        starting at the index
        @cache_seqlens % state_len.
    conv_state_indices: (batch,), dtype int32
        If not None, the conv_state is a larger tensor along the batch dim,
        and we are selecting the batch coords specified by conv_state_indices.
        Useful for a continuous batching scenario.
    num_accepted_tokens: (batch,), dtype int32
        If not None, it indicates the number of accepted tokens for each
        sequence in the batch.
        This is used in speculative decoding, where the conv_state is updated
        in a sliding window manner.
    query_start_loc: (batch + 1,) int32
        If not None, the inputs is given in a varlen fashion and this indicates
        the starting index of each sequence in the batch.
    max_query_len: int
        If query_start_loc is not None, this indicates the maximum query
        length in the batch.
    pad_slot_id: int
            if cache_indices is passed, lets the kernel identify padded
            entries that will not be processed,
            for example: cache_indices = [pad_slot_id, 1 ,20 ,pad_slot_id]
            in this case, the kernel will not process entries at
            indices 0 and 3
    channel_last: bool
            If True, accepts native channel-last `x` `[batch, seqlen, dim]` (or `[batch, dim]`)
            and `conv_state` `[..., state_len, dim]`, returning `[batch, seqlen, dim]` (or `[batch, dim]`)
            without `.transpose(1, 2)` view overhead.
    out: same shape as `x`
    """
    if validate_data:
        assert (
            cache_seqlens is None
        ), "cache_seqlens is not supported for speculative decoding"
        assert (
            pad_slot_id is not None
        ), "pad_slot_id is required for speculative decoding"
        assert (
            x.stride(-1) == 1 if channel_last else x.stride(1) == 1
        ), "x is expected to be contiguous along the feature-dimension"
        assert block_map is not None, "block_map is required for speculative decoding"
        assert (
            query_start_loc is None
        ), "query_start_loc is not supported for speculative decoding"

    if isinstance(activation, bool):
        activation = "silu" if activation is True else None
    elif activation is not None:
        assert activation in ["silu", "swish"]

    original_x_dtype = x.dtype
    if x.dtype != conv_state.dtype:
        x = x.to(conv_state.dtype)
    unsqueeze = query_start_loc is None and x.dim() == 2
    if channel_last:
        if unsqueeze:
            x = x.unsqueeze(1)
        batch, seqlen, dim = x.shape
        out = torch.empty([batch, seqlen, dim], device=x.device, dtype=x.dtype)
        stride_x_seq, stride_x_token, stride_x_dim = x.stride()
        stride_o_seq, stride_o_token, stride_o_dim = out.stride()
    else:
        if unsqueeze:
            # make it (batch, dim, seqlen) with seqlen == 1
            x = x.unsqueeze(-1)
        batch, dim, seqlen = x.shape
        out = torch.empty(
            [batch, seqlen, dim], device=x.device, dtype=x.dtype
        ).transpose(1, 2)
        stride_x_seq, stride_x_dim, stride_x_token = x.stride()
        stride_o_seq, stride_o_dim, stride_o_token = out.stride()

    _, width = weight.shape
    assert 1 <= width <= 6, f"Unsupported causal_conv1d_update width={width}, expected 1..6"

    if channel_last and (
        conv_state.shape[2] == dim and conv_state.stride(2) == 1
    ):
        num_cache_lines, state_len_arg, cs_dim = conv_state.size()
        stride_istate_seq, stride_istate_token, stride_istate_dim = conv_state.stride()
    else:
        # (..., dim, state_len), where state_len >= width - 1
        num_cache_lines, cs_dim, state_len_arg = conv_state.size()
        stride_istate_seq, stride_istate_dim, stride_istate_token = conv_state.stride()

    if validate_data:
        assert dim == weight.size(0)
        assert (
            stride_istate_dim == 1
        ), f"ERROR: expect contiguous along feat-dim of conv_state (currently stride={conv_state.stride()})"
        assert state_len_arg >= width - 1
        # when above happens, we don't shift-left to keep any records in conv_state
        assert dim == cs_dim
        assert num_cache_lines >= batch
        assert weight.stride(1) == 1  # Need this
        assert cache_seqlens is None  # not needed for vLLM - circular buffer

    stride_w_dim, stride_w_width = weight.stride()
    state_len = width - 1
    if torch.version.hip is None and seqlen > 8:
        block_n = 64
        num_warps = 2 if batch == 1 else 1
    else:
        block_n = 128
        num_warps = 2 if (batch > 8 and seqlen > 1) else 4
    is_dim_divisible = dim % block_n == 0
    static_seqlen = seqlen if 1 <= seqlen <= 16 else 0

    stride_block_map = block_map.stride(0) if block_map is not None else 0
    has_stash_x = stash_x is not None
    if has_stash_x:
        assert (
            stash_x.ndim == 3
            and stash_x.shape[0] >= batch
            and stash_x.shape[1] >= seqlen
            and stash_x.shape[2] == dim
            and stash_x.stride(2) == 1
        ), f"Invalid stash_x shape/stride: shape={tuple(stash_x.shape)} stride={stash_x.stride()} expected >=({batch}, {seqlen}, {dim})"
        stride_stash_x_seq = stash_x.stride(0)
        stride_stash_x_tok = stash_x.stride(1)
        stride_stash_x_dim = stash_x.stride(2)
    else:
        stride_stash_x_seq = 0
        stride_stash_x_tok = 0
        stride_stash_x_dim = 1

    grid = (batch, (dim + block_n - 1) // block_n)

    _causal_conv1d_update_kernel[grid](
        # Pointers to matrices
        x,
        weight,
        bias,
        conv_state,
        cache_seqlens,
        block_map,
        stride_block_map,
        sequence_lengths,
        query_start_loc,
        out,
        # Matrix dimensions
        batch,
        dim,
        seqlen,
        state_len,
        # stride
        stride_x_seq,
        stride_x_dim,
        stride_x_token,
        stride_w_dim,
        stride_w_width,
        stride_istate_seq,
        stride_istate_dim,
        stride_istate_token,
        stride_o_seq,
        stride_o_dim,
        stride_o_token,
        # others
        pad_slot_id,
        # META
        HAS_BIAS=bias is not None,
        KERNEL_WIDTH=width,
        SILU_ACTIVATION=activation in ["silu", "swish"],
        BLOCK_N=block_n,
        SEQ_SIZE_PER_BLOCK=seq_size_per_block,
        IS_DIM_DIVISIBLE=is_dim_divisible,
        STATIC_SEQLEN=static_seqlen,
        stash_x_ptr=stash_x,
        stride_stash_x_seq=stride_stash_x_seq,
        stride_stash_x_tok=stride_stash_x_tok,
        stride_stash_x_dim=stride_stash_x_dim,
        DEFER_STATE_COMMIT=defer_state_commit,
        HAS_STASH_X=has_stash_x,
        num_warps=num_warps,
    )
    if unsqueeze:
        out = out.squeeze(1 if channel_last else -1)
    return out if out.dtype == original_x_dtype else out.to(original_x_dtype)
