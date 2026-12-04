"""Bounded BF16 attention over GLM5.4's tile-scaled FP8 MLA cache."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from rtp_llm.models_py.utils.flash_mla_legacy import get_legacy_flash_mla

LATENT_WIDTH = 512
ROPE_WIDTH = 64
ROW_BYTES = 656
SPLIT_DECODE_MAX_ROWS = 64
SELECTED_QUERY_TILE = 16
SELECTED_DECODE_QUERY_TILE = 128


@triton.jit
def _read_selected_rows(
    cache,
    slots,
    output,
    remapped,
    total_slots,
    page_stride,
    slot_stride,
    count,
    PAGE_SIZE: tl.constexpr,
    ROWS_PER_BLOCK: tl.constexpr,
):
    # Amortize CTA scheduling over four independent rows. Preserve the exact
    # FP8 -> FP32 scale multiply -> BF16 conversion used by the scalar-row path.
    output_row = tl.program_id(0).to(tl.int64) * ROWS_PER_BLOCK + tl.arange(0, ROWS_PER_BLOCK)
    present = output_row < count
    slot = tl.load(slots + output_row, mask=present, other=-1).to(tl.int64)
    valid = present & (slot >= 0) & (slot < total_slots)
    row = slot // PAGE_SIZE * page_stride + slot % PAGE_SIZE * slot_stride

    latent = tl.arange(0, 512)
    raw = tl.load(cache + row[:, None] + latent[None, :], mask=valid[:, None], other=0)
    fp8 = raw.to(tl.float8e4nv, bitcast=True).to(tl.float32)
    scales = (cache + row[:, None] + 512).to(tl.pointer_type(tl.float32))
    scale = tl.load(scales + latent[None, :] // 128, mask=valid[:, None], other=0.0)
    tl.store(output + output_row[:, None] * 576 + latent[None, :],
             (fp8 * scale).to(tl.bfloat16), mask=present[:, None])

    rope = tl.arange(0, 64)
    rope_ptr = (cache + row[:, None] + 528).to(tl.pointer_type(tl.bfloat16))
    pos = tl.load(rope_ptr + rope[None, :], mask=valid[:, None], other=0)
    tl.store(output + output_row[:, None] * 576 + 512 + rope[None, :], pos, mask=present[:, None])
    tl.store(remapped + output_row, tl.where(valid, output_row, -1), mask=present)



@triton.jit
def _valid_selected_rows_kernel(
    a, b, out, a_row_stride, a_col_stride, b_row_stride, b_col_stride,
    A_COLS: tl.constexpr, B_COLS: tl.constexpr,
    A_SLOTS: tl.constexpr, B_SLOTS: tl.constexpr,
    A_BLOCK: tl.constexpr, B_BLOCK: tl.constexpr, HAS_B: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, A_BLOCK)
    slots = tl.load(a + row * a_row_stride + cols * a_col_stride,
                    mask=cols < A_COLS, other=-1).to(tl.int64)
    valid = tl.sum(((slots >= 0) & (slots < A_SLOTS)).to(tl.int32), axis=0) > 0
    if HAS_B:
        b_cols = tl.arange(0, B_BLOCK)
        b_slots = tl.load(b + row * b_row_stride + b_cols * b_col_stride,
                         mask=b_cols < B_COLS, other=-1).to(tl.int64)
        valid = valid | (tl.sum(((b_slots >= 0) & (b_slots < B_SLOTS)).to(tl.int32), axis=0) > 0)
    tl.store(out + row, valid)


def _valid_selected_rows(indices, total_slots, window_indices=None, window_slots=0):
    """Fuse integer bounds checks and the per-query any reduction for Decode."""
    if indices.ndim != 2 or (window_indices is not None and (
        window_indices.ndim != 2 or window_indices.shape[0] != indices.shape[0]
        or window_indices.device != indices.device
    )):
        raise ValueError("selected row masks require same-device two-dimensional banks")
    banks = ((indices, total_slots),) if window_indices is None else (
        (indices, total_slots), (window_indices, window_slots)
    )
    # PyTorch converts scalar bounds to the index dtype. Preserve that behavior
    # through the reference path when a bound is not representable in that dtype.
    if not all(x.is_cuda and x.dtype in (torch.int32, torch.int64)
               and x.shape[1] <= 16384
               and torch.iinfo(x.dtype).min <= limit <= torch.iinfo(x.dtype).max
               for x, limit in banks):
        valid = ((indices >= 0) & (indices < total_slots)).any(dim=1)
        if window_indices is not None:
            valid |= ((window_indices >= 0) & (window_indices < window_slots)).any(dim=1)
        return valid
    out = torch.empty(indices.shape[0], device=indices.device, dtype=torch.bool)
    if out.numel():
        b = indices if window_indices is None else window_indices
        _valid_selected_rows_kernel[(out.numel(),)](
            indices, b, out, indices.stride(0), indices.stride(1), b.stride(0), b.stride(1),
            A_COLS=indices.shape[1], B_COLS=b.shape[1],
            A_SLOTS=total_slots, B_SLOTS=window_slots,
            A_BLOCK=triton.next_power_of_2(max(1, indices.shape[1])),
            B_BLOCK=triton.next_power_of_2(max(1, b.shape[1])),
            HAS_B=window_indices is not None,
        )
    return out


def dequantize_selected_rows(
    cache: torch.Tensor, slots: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode valid physical slots in query/key order, retaining -1 masks."""
    if cache.ndim == 4 and cache.shape[2] == 1:
        cache = cache.squeeze(2)
    if (
        cache.ndim != 3
        or cache.shape[-1] != ROW_BYTES
        or cache.stride(-1) != 1
        or cache.stride(-2) % 4
        or cache.stride(0) % 4
        or not cache.is_cuda
        or cache.element_size() != 1
        or cache.dtype not in (torch.uint8, torch.float8_e4m3fn)
        or cache.device != slots.device
        or slots.ndim != 2
        or slots.dtype != torch.int32
    ):
        raise ValueError("GLM5.4 selected attention requires packed FP8 pages and int32 slots")
    pages, page_size, _ = cache.shape
    if not page_size:
        raise ValueError("GLM5.4 packed attention requires nonempty pages")
    slots = slots.contiguous()
    count = slots.numel()
    rows = torch.empty(
        (count, 1, LATENT_WIDTH + ROPE_WIDTH),
        dtype=torch.bfloat16,
        device=cache.device,
    )
    remapped = torch.empty_like(slots)
    if count:
        _read_selected_rows[(triton.cdiv(count, 4),)](
            cache.view(torch.uint8),
            slots,
            rows,
            remapped,
            pages * page_size,
            cache.stride(0),
            cache.stride(1),
            count,
            PAGE_SIZE=page_size,
            ROWS_PER_BLOCK=4,
        )
    return rows, remapped


@triton.jit
def _merge_bf16_banks(
    output,
    a_output,
    a_lse,
    b_output,
    b_lse,
    a_stride_t,
    a_stride_h,
    a_lse_stride_t,
    a_lse_stride_h,
    b_stride_t,
    b_stride_h,
    b_lse_stride_t,
    b_lse_stride_h,
    heads: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    cols = tl.arange(0, 512)
    a = tl.load(a_lse + token * a_lse_stride_t + head * a_lse_stride_h)
    b = tl.load(b_lse + token * b_lse_stride_t + head * b_lse_stride_h)
    a_live = (a > float("-inf")) & (a < float("inf"))
    b_live = (b > float("-inf")) & (b < float("inf"))
    a = tl.where(a_live, a, float("-inf"))
    b = tl.where(b_live, b, float("-inf"))
    max_lse = tl.where(a_live | b_live, tl.maximum(a, b), 0.0)
    a_exp = libdevice.exp(a - max_lse)
    b_exp = libdevice.exp(b - max_lse)
    denom = tl.where(a_live | b_live, a_exp + b_exp, 1.0)
    a_weight = tl.math.div_rn(a_exp, denom)
    b_weight = tl.math.div_rn(b_exp, denom)
    a_value = tl.load(a_output + token * a_stride_t + head * a_stride_h + cols).to(tl.float32)
    b_value = tl.load(b_output + token * b_stride_t + head * b_stride_h + cols).to(tl.float32)
    merged = tl.fma(
        tl.where(a_live, a_value, 0.0), a_weight,
        tl.where(b_live, b_value, 0.0) * b_weight,
    )
    tl.store(output + (token * heads + head) * 512 + cols, merged.to(tl.bfloat16))


def merge_flashmla_banks(
    left: tuple[torch.Tensor, torch.Tensor],
    right: tuple[torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    """Merge BF16 bank outputs and natural-log FP32 LSEs as on the provider SM10x path."""
    a_out, a_lse = left
    b_out, b_lse = right
    rows, heads, _ = a_out.shape
    out = a_out.new_empty(a_out.shape)
    if rows:
        _merge_bf16_banks[(rows, heads)](
            out,
            a_out,
            a_lse,
            b_out,
            b_lse,
            a_out.stride(0),
            a_out.stride(1),
            a_lse.stride(0),
            a_lse.stride(1),
            b_out.stride(0),
            b_out.stride(1),
            b_lse.stride(0),
            b_lse.stride(1),
            heads=heads,
        )
    return out



@triton.jit
def _mask_bf16_bank_kernel(
    values, lse, valid, output, output_lse,
    stride_t, stride_h, stride_d, lse_stride_t, lse_stride_h,
    HEADS: tl.constexpr,
):
    row = tl.program_id(0)
    head = tl.program_id(1)
    live = tl.load(valid + row)
    cols = tl.arange(0, 512)
    # Copy bits so valid NaN payloads, infinities, and signed zero are unchanged.
    bits = tl.load(values.to(tl.pointer_type(tl.uint16)) + row * stride_t + head * stride_h + cols * stride_d)
    tl.store(output.to(tl.pointer_type(tl.uint16)) + (row * HEADS + head) * 512 + cols,
             tl.where(live, bits, 0))
    lse_bits = tl.load(lse.to(tl.pointer_type(tl.uint32)) + row * lse_stride_t + head * lse_stride_h)
    tl.store(output_lse.to(tl.pointer_type(tl.uint32)) + row * HEADS + head,
             tl.where(live, lse_bits, tl.full((), 0xFF800000, tl.uint32)))


def _normalize_bf16_bank(out, lse, valid):
    if not (
        out.is_cuda and out.dtype == torch.bfloat16 and out.ndim == 3 and out.shape[-1] == 512
        and lse.device == out.device == valid.device and lse.dtype == torch.float32
        and lse.shape == out.shape[:2] and valid.dtype == torch.bool
        and valid.shape == (out.shape[0],) and valid.is_contiguous()
    ):
        return (out.masked_fill(~valid[:, None, None], 0),
                lse.masked_fill(~valid[:, None], float("-inf")))
    result = torch.empty(out.shape, device=out.device, dtype=out.dtype)
    result_lse = torch.empty(lse.shape, device=lse.device, dtype=lse.dtype)
    if out.shape[0] and out.shape[1]:
        _mask_bf16_bank_kernel[out.shape[:2]](
            out, lse, valid, result, result_lse,
            *out.stride(), *lse.stride(), HEADS=out.shape[1],
        )
    return result, result_lse


def flashmla_bf16_bank(
    query: torch.Tensor,
    rows: torch.Tensor,
    indices: torch.Tensor,
    scale: float,
    *,
    sparse_fwd=None,
    fuse_row_mask=False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Call sparse Prefill and normalize its undefined all-masked rows."""
    if query.size(0) == 0:
        return (
            query.new_empty((0, query.size(1), LATENT_WIDTH)),
            query.new_empty((0, query.size(1)), dtype=torch.float32),
        )
    if rows.size(0) == 0:
        return (
            query.new_zeros((*query.shape[:2], LATENT_WIDTH)),
            query.new_full(query.shape[:2], float("-inf"), dtype=torch.float32),
        )
    # The RTP wheel returns natural-log LSE (SGLang explicitly requests base 2).
    if sparse_fwd is None:
        sparse_fwd = get_legacy_flash_mla().flash_mla_sparse_fwd
    out, _, lse = sparse_fwd(
        query,
        rows,
        indices.unsqueeze(1).contiguous(),
        scale,
        d_v=LATENT_WIDTH,
    )
    valid = (
        _valid_selected_rows(indices, rows.size(0)) if fuse_row_mask else
        ((indices >= 0) & (indices < rows.size(0))).any(dim=1)
    )
    if fuse_row_mask:
        return _normalize_bf16_bank(out, lse, valid)
    return (
        out.masked_fill(~valid[:, None, None], 0),
        lse.masked_fill(~valid[:, None], float("-inf")),
    )


def fresh_mla_indices(
    request_indices: torch.Tensor,
    request_ids: torch.Tensor,
    query_indptr: torch.Tensor,
) -> torch.Tensor:
    """Translate request-local TopK into this Prefill call's unpadded BF16 rows."""
    if query_indptr.numel() <= 1:
        return torch.full_like(request_indices, -1, dtype=torch.int32)
    request_ids = request_ids.long()
    active = (request_ids >= 0) & (request_ids < query_indptr.numel() - 1)
    safe_ids = request_ids.clamp(0, query_indptr.numel() - 2)
    starts = query_indptr[safe_ids]
    lengths = query_indptr[safe_ids + 1] - starts
    valid = active[:, None] & (request_indices >= 0) & (request_indices < lengths[:, None])
    return (request_indices + starts[:, None]).masked_fill(~valid, -1).to(torch.int32)


class Glm54PackedAttention:
    def __init__(self):
        self._split_workspace = None

    def attend(
        self,
        query: torch.Tensor,
        global_cache: torch.Tensor,
        global_slots: torch.Tensor,
        scale: float,
        *,
        decode_phase: bool,
        window_cache: torch.Tensor | None = None,
        window_slots: torch.Tensor | None = None,
    ) -> torch.Tensor:
        rows, heads, width = query.shape
        if width != LATENT_WIDTH + ROPE_WIDTH or query.dtype != torch.bfloat16:
            raise ValueError("GLM5.4 packed attention requires BF16 576-wide queries")
        if (window_cache is None) != (window_slots is None):
            raise ValueError("GLM5.4 window cache and slots must be supplied together")
        use_split = decode_phase and 0 < rows <= SPLIT_DECODE_MAX_ROWS
        # Resolve once per forward. On installations without flash_mla_legacy,
        # each resolution searches sys.path before falling back to flash_mla.
        sparse_fwd = (
            get_legacy_flash_mla().flash_mla_sparse_fwd if rows and not use_split else None
        )
        # Queries are independent. Larger Decode tiles reduce serial launches;
        # split partitions still use schedule_rows and keep their reduction order.
        # Keep the original bounded Prefill tile and its memory behavior.
        query_tile = SELECTED_DECODE_QUERY_TILE if decode_phase else SELECTED_QUERY_TILE
        result = query.new_empty((rows, heads, LATENT_WIDTH)) if not 0 < rows <= query_tile else None
        for begin in range(0, rows, query_tile):
            end = min(begin + query_tile, rows)
            keys, indices = dequantize_selected_rows(global_cache, global_slots[begin:end])
            if window_cache is not None:
                window_keys, window_indices = dequantize_selected_rows(
                    window_cache, window_slots[begin:end]
                )
            else:
                window_keys = window_indices = None
            if use_split:
                out = self._split(
                    query[begin:end], keys, indices, window_keys, window_indices,
                    scale, schedule_rows=rows,
                )
            else:
                out = attend_bf16_banks(
                    query[begin:end],
                    keys,
                    indices,
                    scale,
                    window_keys,
                    window_indices,
                    sparse_fwd=sparse_fwd,
                    fuse_row_mask=decode_phase,
                )
            # One tile already owns the complete output. Return it directly
            # instead of capturing a redundant device-to-device copy per layer.
            if begin == 0 and end == rows:
                return out
            assert result is not None
            result[begin:end].copy_(out)
        assert result is not None
        return result

    def _split(
        self, query, keys, indices, window_keys, window_indices, scale, *, schedule_rows
    ):
        from rtp_llm.models_py.triton_kernels.sparse_mla.glm54_packed_split_decode import (
            SparseDecodeWorkspace,
            max_workspace_entries,
            sparse_mla_decode,
        )

        heads = query.shape[1]
        if self._split_workspace is None:
            self._split_workspace = SparseDecodeWorkspace()
            self._split_workspace.reserve(
                entries=max(
                    max_workspace_entries(rows=rows, num_heads=heads)
                    for rows in range(1, SPLIT_DECODE_MAX_ROWS + 1)
                ),
                d_v=LATENT_WIDTH,
                device=query.device,
            )
        valid = _valid_selected_rows(
            indices, keys.size(0), window_indices,
            window_keys.size(0) if window_keys is not None else 0,
        )
        return sparse_mla_decode(
            q=query,
            num_heads=heads,
            kv_a=keys,
            idx_a=indices,
            kv_b=window_keys,
            idx_b=window_indices,
            sm_scale=scale,
            d_v=LATENT_WIDTH,
            workspace=self._split_workspace,
            valid_rows=valid,
            schedule_rows=schedule_rows,
        )


def attend_bf16_banks(
    query,
    global_keys,
    global_indices,
    scale,
    window_keys=None,
    window_indices=None,
    *,
    sparse_fwd=None,
    fuse_row_mask=False,
):
    first = flashmla_bf16_bank(
        query, global_keys, global_indices, scale, sparse_fwd=sparse_fwd,
        fuse_row_mask=fuse_row_mask,
    )
    if window_keys is None:
        return first[0]
    second = flashmla_bf16_bank(
        query, window_keys, window_indices, scale, sparse_fwd=sparse_fwd,
        fuse_row_mask=fuse_row_mask,
    )
    return merge_flashmla_banks(first, second)
