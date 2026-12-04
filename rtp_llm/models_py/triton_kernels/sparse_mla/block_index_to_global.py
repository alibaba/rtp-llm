# Adapted from https://github.com/vllm-project/vllm/blob/dc917cceb877dfd13f98c538c4c96158047d98bd/vllm/v1/attention/backends/mla/flashmla_sparse.py
import torch
import triton
import triton.language as tl


# Kernel with prefill workspace support
@triton.jit(
    do_not_specialize=[
        "num_requests",
        "max_num_blocks_per_req",
        "bt_stride0",
        "bt_stride1",
        "ti_stride0",
        "ti_stride1",
        "out_stride0",
        "out_stride1",
    ]
)
def _convert_req_index_to_global_index_kernel(
    req_id_ptr,  # int32 [num_tokens]
    block_table_ptr,  # int32 [num_requests, max_num_blocks_per_req]
    token_indices_ptr,  # int32 [num_tokens, NUM_TOPK_TOKENS]
    out_ptr,  # int32 [num_tokens, NUM_TOPK_TOKENS]
    prefill_request_id_ptr,  # int32 [num_tokens], -1 for decode, >=0 for prefill
    workspace_starts_ptr,  # int32 [num_prefill_reqs+1] or nullptr
    # shapes (dynamic ints in do_not_specialize; compile-time constants remain tl.constexpr)
    num_requests,
    max_num_blocks_per_req,
    TOKENS_PER_BLOCK_FOR_BLOCK_TABLE: tl.constexpr,
    ENTRIES_PER_BLOCK: tl.constexpr,
    BLOCK_N: tl.constexpr,  # tile width along columns
    HAS_PREFILL: tl.constexpr,
    # strides (in elements)
    bt_stride0,
    bt_stride1,
    ti_stride0,
    ti_stride1,
    out_stride0,
    out_stride1,
):
    # program_id(0) -> token_id (row)
    # program_id(1) -> tile index along columns
    token_id = tl.program_id(0).to(tl.int64)
    tile_id = tl.program_id(1).to(tl.int64)

    # Each program covers BLOCK_N consecutive columns
    indice_id = tile_id * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)

    # Load request id for this token (no mask: grid is exact)
    req = tl.load(req_id_ptr + token_id).to(tl.int64)

    # Load token indices for this tile
    ti_ptr = (
        token_indices_ptr
        + token_id * ti_stride0.to(tl.int64)
        + indice_id * ti_stride1.to(tl.int64)
    )
    tok = tl.load(ti_ptr)  # int32

    # Invalid local indices and unallocated block-table entries propagate as -1.
    valid_tok = tok >= 0
    is_invalid_tok = ~valid_tok
    is_prefill = False
    prefill_req_id = 0
    if HAS_PREFILL:
        prefill_req_id = tl.load(prefill_request_id_ptr + token_id)
        is_prefill = prefill_req_id >= 0

    # Guard tok >= 0 before floor-div/mod because Triton divsi(-1, B) == 0.
    safe_tok = tl.where(valid_tok, tok, 0)
    block_id = safe_tok // TOKENS_PER_BLOCK_FOR_BLOCK_TABLE
    inblock_off = safe_tok % ENTRIES_PER_BLOCK

    # Guard block_table access strictly for decode tokens with in-bounds req & block_id.
    valid_req = (req >= 0) & (req < num_requests)
    valid_block = (
        valid_tok & valid_req & (block_id >= 0) & (block_id < max_num_blocks_per_req)
    )
    safe_req = tl.where(valid_req, req, 0)
    safe_block = tl.where(valid_block, block_id.to(tl.int64), 0)
    bt_ptr = (
        block_table_ptr
        + safe_req * bt_stride0.to(tl.int64)
        + safe_block * bt_stride1.to(tl.int64)
    )
    base = tl.load(bt_ptr, mask=valid_block & ~is_prefill, other=0)
    is_invalid_tok |= (~valid_block | (base <= 0)) & ~is_prefill
    out_val = base * ENTRIES_PER_BLOCK + inblock_off

    # Override with prefill output if prefill is enabled
    if HAS_PREFILL:
        workspace_start = tl.load(
            workspace_starts_ptr + prefill_req_id.to(tl.int64),
            mask=is_prefill,
            other=0,
        )
        prefill_out = workspace_start + tok
        out_val = tl.where(is_prefill, prefill_out, out_val)
    out_val = tl.where(is_invalid_tok, -1, out_val)

    # Store results
    out_ptr_ij = (
        out_ptr
        + token_id * out_stride0.to(tl.int64)
        + indice_id * out_stride1.to(tl.int64)
    )
    tl.store(out_ptr_ij, out_val)


def triton_convert_req_index_to_global_index(
    req_id: torch.Tensor,  # int32 [num_tokens]
    block_table: torch.Tensor,  # int32 [num_requests, max_num_blocks_per_req]
    token_indices: torch.Tensor,  # int32 [num_tokens, NUM_TOPK_TOKENS]
    TOKENS_PER_BLOCK_FOR_BLOCK_TABLE: int,
    ENTRIES_PER_BLOCK: int,
    NUM_TOPK_TOKENS: int = 2048,
    BLOCK_N: int = 128,  # tile width along columns
    HAS_PREFILL_WORKSPACE: bool = False,
    prefill_workspace_request_ids: torch.Tensor | None = None,
    prefill_workspace_starts: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
):
    """
    out[token_id, indice_id] =
        block_table[req_id[token_id],
            token_indices[token_id, indice_id] // TOKENS_PER_BLOCK_FOR_BLOCK_TABLE]
            * ENTRIES_PER_BLOCK
        + token_indices[token_id, indice_id] % ENTRIES_PER_BLOCK

    Negative token_indices propagate as -1. For safety, we also output -1
        if the derived block_id would be out-of-bounds, or if the block-table
        entry is unallocated (<= 0; block 0 is reserved by the framework
        BlockPool).

    When HAS_PREFILL_WORKSPACE is True, prefill tokens are mapped to workspace offsets
    instead of global cache slots. prefill_workspace_request_ids and
    prefill_workspace_starts must be provided.

    prefill_workspace_request_ids: int32 [num_tokens], -1 for decode else
        prefill request index (maps to prefill_workspace_starts)
    prefill_workspace_starts: int32 [num_prefills], 0-indexed workspace
        starts for each prefill request
    """
    assert req_id.dtype == torch.int32
    assert block_table.dtype == torch.int32
    assert token_indices.dtype == torch.int32
    assert token_indices.shape[1] == NUM_TOPK_TOKENS
    ENTRIES_PER_BLOCK = int(ENTRIES_PER_BLOCK)
    TOKENS_PER_BLOCK_FOR_BLOCK_TABLE = int(TOKENS_PER_BLOCK_FOR_BLOCK_TABLE)
    assert ENTRIES_PER_BLOCK > 0
    assert TOKENS_PER_BLOCK_FOR_BLOCK_TABLE > 0
    assert (
        NUM_TOPK_TOKENS % BLOCK_N == 0
    ), f"NUM_TOPK_TOKENS ({NUM_TOPK_TOKENS}) must be divisible by BLOCK_N ({BLOCK_N})"

    if HAS_PREFILL_WORKSPACE:
        assert prefill_workspace_request_ids is not None
        assert prefill_workspace_starts is not None
        assert prefill_workspace_request_ids.dtype == torch.int32
        assert prefill_workspace_starts.dtype == torch.int32

    assert block_table.dim() == 2
    num_tokens = int(req_id.shape[0])
    num_requests = int(block_table.shape[0])
    max_num_blocks_per_req = int(block_table.shape[1])
    tiles_per_row = NUM_TOPK_TOKENS // BLOCK_N

    # Keep contiguous-row 2D inputs (stride(1) == 1) zero-copy: the kernel uses
    # ti_stride0 / ti_stride1 directly.
    req_id_c = req_id.contiguous()
    block_table_c = (
        block_table if block_table.stride(1) == 1 else block_table.contiguous()
    )
    token_indices_c = (
        token_indices
        if token_indices.dim() == 2 and token_indices.stride(1) == 1
        else token_indices.contiguous()
    )
    assert token_indices_c.shape[0] == num_tokens
    if out is None:
        out = torch.empty(
            (num_tokens, NUM_TOPK_TOKENS),
            dtype=torch.int32,
            device=token_indices_c.device,
        )
    else:
        assert (
            out.dim() == 2
            and out.shape[0] == num_tokens
            and out.shape[1] == NUM_TOPK_TOKENS
            and out.dtype == torch.int32
            and out.device == token_indices_c.device
            and out.stride(1) == 1
        )
    if num_tokens == 0:
        return out

    # Strides in elements
    bt_stride0, bt_stride1 = block_table_c.stride()
    ti_stride0, ti_stride1 = token_indices_c.stride()
    out_stride0, out_stride1 = out.stride()

    # Prepare prefill pointers
    if HAS_PREFILL_WORKSPACE:
        assert prefill_workspace_request_ids is not None  # for mypy
        assert prefill_workspace_starts is not None  # for mypy
        assert prefill_workspace_request_ids.is_contiguous()
        assert prefill_workspace_starts.is_contiguous()

    # Exact 2D grid: tokens × column tiles
    grid = (num_tokens, tiles_per_row)

    _convert_req_index_to_global_index_kernel[grid](
        req_id_c,
        block_table_c,
        token_indices_c,
        out,
        prefill_workspace_request_ids,
        prefill_workspace_starts,
        # shapes / constexprs
        num_requests,
        max_num_blocks_per_req,
        TOKENS_PER_BLOCK_FOR_BLOCK_TABLE,
        ENTRIES_PER_BLOCK,
        BLOCK_N,
        HAS_PREFILL_WORKSPACE,
        # strides
        bt_stride0,
        bt_stride1,
        ti_stride0,
        ti_stride1,
        out_stride0,
        out_stride1,
    )
    return out
