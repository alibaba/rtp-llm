"""CUDA/Triton NVFP4 MLA KV cache codecs for FlashMLA prefill and decode.

MLA KV cache layout (336B/token, 16-byte aligned, single-level block-16 NVFP4
``nvfp4_block16_no_gsf`` with ``tensor_scale=1``):
- kv_c (512): 256B E2M1 + 32B E4M3 block-16 scales = 288B
- k_pe  (64):  32B E2M1 +  4B E4M3 block-16 scales =  36B
- 12B zero alignment padding -> 336B.

Read paths:
- Prefill unique-row path: decode NVFP4 + QAD FP8-group128 Q/DQ on kv_c into
  layer-local BF16 ``[N, 576]`` for ``flash_mla_sparse_fwd``.
- Decode / selected-row path: transcode addressed slots into 656B FlashMLA FP8
  staging pages for ``flash_mla_with_kvcache(is_fp8_kvcache=True)``.
"""

import torch
import triton
import triton.language as tl

from rtp_llm.ops import (
    NVFP4_MLA_NOPE_BYTES,
    NVFP4_MLA_ROW_BYTES,
)

__all__ = [
    "MLA_NOPE_DIM",
    "MLA_ROPE_DIM",
    "MLA_BF16_DIM",
    "MLA_NOPE_BYTES",
    "MLA_ROPE_BYTES",
    "MLA_ROW_BYTES",
    "FP8_MLA_ROW_BYTES",
    "write_nvfp4_mla_cache",
    "gather_padded_nvfp4_mla_rows",
    "gather_selected_mla_fp8",
    "transcode_paged_nvfp4_mla_to_bf16",
    "transcode_flat_nvfp4_mla_to_bf16",
]

MLA_NOPE_DIM = 512
MLA_ROPE_DIM = 64
MLA_BF16_DIM = MLA_NOPE_DIM + MLA_ROPE_DIM

MLA_NOPE_BYTES = NVFP4_MLA_NOPE_BYTES  # 288 = 256B E2M1 + 32B E4M3 scales
MLA_ROPE_BYTES = 36  # 32B E2M1 + 4B E4M3 scales
MLA_ROW_BYTES = NVFP4_MLA_ROW_BYTES  # 336 = 288B + 36B + 12B zero pad
FP8_MLA_ROW_BYTES = 656

_FLASH_MLA_PAGE_SIZE = 64
_MULTI_ROW_CTA_ROWS = 4

# Triton requires globals read inside @triton.jit functions to be tl.constexpr,
# while the public layout constants above stay plain ints for PyTorch APIs.
_TL_ROWS_PER_CTA = tl.constexpr(_MULTI_ROW_CTA_ROWS)
_TL_NOPE_DIM = tl.constexpr(MLA_NOPE_DIM)
_TL_BF16_DIM = tl.constexpr(MLA_BF16_DIM)
_TL_ROW_WORDS = tl.constexpr(MLA_ROW_BYTES // 4)
_TL_NOPE_SCALE_OFFSET = tl.constexpr(256)
_TL_ROPE_PACKED_OFFSET = tl.constexpr(MLA_NOPE_BYTES)
_TL_ROPE_SCALE_OFFSET = tl.constexpr(MLA_NOPE_BYTES + 32)
_TL_PAD_OFFSET = tl.constexpr(MLA_NOPE_BYTES + MLA_ROPE_BYTES)
_TL_PAD_BYTES = tl.constexpr(MLA_ROW_BYTES - MLA_NOPE_BYTES - MLA_ROPE_BYTES)

_TL_FP8_ROW_BYTES = tl.constexpr(FP8_MLA_ROW_BYTES)
_TL_FP8_ROW_WORDS = tl.constexpr(FP8_MLA_ROW_BYTES // 4)
_TL_FP8_ROW_BF16S = tl.constexpr(FP8_MLA_ROW_BYTES // 2)
_TL_FP8_SCALE_WORD_OFFSET = tl.constexpr(512 // 4)
_TL_FP8_ROPE_BF16_OFFSET = tl.constexpr((512 + 16) // 2)


def _paged_mla_rows(cache: torch.Tensor) -> torch.Tensor:
    # LayerKVCache can expose a singleton head dimension in the workspace.
    if cache.ndim == 4 and cache.shape[2] == 1:
        cache = cache.squeeze(2)
    if (
        not cache.is_cuda
        or cache.ndim != 3
        or cache.shape[-1] != MLA_ROW_BYTES
        or cache.dtype != torch.uint8
        or cache.stride(-1) != 1
        or cache.stride(0) % 4 != 0
        or cache.stride(1) % 4 != 0
    ):
        raise ValueError(
            "NVFP4 MLA cache must be 4-byte aligned CUDA uint8 "
            f"[pages, slots, {MLA_ROW_BYTES}]"
        )
    return cache


@triton.jit
def _encode_nvfp4_block16_no_gsf(vals_f32, NUM_BLOCKS: tl.constexpr):
    """Single-level block-16 NVFP4 encoder without outer scale (tensor_scale=1).

    Matches Megatron-Bridge ``nvfp4_block16_no_gsf`` /
    ``_nvfp4_block16_no_gsf_qdq_kernel`` bit-exact.
    """
    abs_vals = tl.abs(vals_f32)
    is_neg = vals_f32 < 0.0
    block_amax = tl.maximum(tl.max(abs_vals, axis=1), 1e-12)
    # Match PyTorch CUDA aten::div.Scalar: block_amax / 6.0 == block_amax * float32(1/6).
    sf_raw = tl.minimum(
        tl.maximum(block_amax * 0.1666666716337204, 1.0 / 512.0), 448.0
    )
    group_scale = sf_raw.to(tl.float8e4nv)
    scaled_abs = tl.minimum(
        tl.div_rn(abs_vals, group_scale.to(tl.float32)[:, None]), 6.0
    )

    bins = tl.where(scaled_abs > 5.0, 7, 6)
    bins = tl.where(scaled_abs < 3.5, 5, bins)
    bins = tl.where(scaled_abs <= 2.5, 4, bins)
    bins = tl.where(scaled_abs < 1.75, 3, bins)
    bins = tl.where(scaled_abs <= 1.25, 2, bins)
    bins = tl.where(scaled_abs < 0.75, 1, bins)
    bins = tl.where(scaled_abs <= 0.25, 0, bins).to(tl.uint8)
    sign_bits = tl.where(is_neg & (bins != 0), 8, 0).to(tl.uint8)
    codes = tl.reshape(bins | sign_bits, (NUM_BLOCKS * 8, 2))
    lo, hi = tl.split(codes)
    packed = lo | (hi << 4)
    return packed, group_scale.to(tl.uint8, bitcast=True)


@triton.jit
def _ceil_ue8m0_and_inv_f32(raw_scale):
    """Exact UE8M0 ceiling 2^e and reciprocal 2^-e for positive normal raw_scale.

    For finite kv_c inputs clamped below at 1e-4 / 448.0, ``ceil_exp`` lies in
    ``[105, 247]``, so both ``2^e`` and ``2^-e`` are always normal FP32 values.
    """
    bits = raw_scale.to(tl.int32, bitcast=True)
    ceil_exp = ((bits >> 23) & 0xFF) + tl.where((bits & 0x007FFFFF) != 0, 1, 0)
    scale = (ceil_exp << 23).to(tl.float32, bitcast=True)
    inv_scale = ((254 - ceil_exp) << 23).to(tl.float32, bitcast=True)
    return scale, inv_scale


@triton.jit
def _find_req_for_rows(
    Starts,
    r,
    in_bounds,
    batch_size,
    SEARCH_ITERS: tl.constexpr,
):
    """Binary-search per-request start offsets to map row ids to (req, req_start)."""
    r_safe = tl.where(in_bounds, r, 0)
    lo = tl.zeros([_TL_ROWS_PER_CTA], dtype=tl.int32)
    hi = tl.zeros([_TL_ROWS_PER_CTA], dtype=tl.int32) + batch_size
    for _ in tl.static_range(0, SEARCH_ITERS):
        mid = (lo + hi) >> 1
        start_val = tl.load(Starts + mid, mask=in_bounds, other=0).to(tl.int64)
        cond = start_val <= r_safe
        lo = tl.where(cond, mid, lo)
        hi = tl.where(cond, hi, mid)
    req_start = tl.load(Starts + lo, mask=in_bounds, other=0).to(tl.int64)
    return lo.to(tl.int64), req_start


@triton.jit
def _pack_and_write_mla_rows(
    CompressedKv,
    KeyPe,
    Slots,
    Cache,
    kv_stride_0,
    kv_stride_1,
    kpe_stride_0,
    kpe_stride_1,
    page_stride,
    slot_stride,
    PAGE_SIZE: tl.constexpr,
    DEINTERLEAVE_ROPE: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    slot = tl.load(Slots + token).to(tl.int64)
    if slot < 0:
        return
    base = (slot // PAGE_SIZE) * page_stride + (slot % PAGE_SIZE) * slot_stride

    kv_vals = tl.load(
        CompressedKv + token * kv_stride_0 + tl.arange(0, 512) * kv_stride_1
    ).to(tl.float32)
    kv_packed, kv_scale = _encode_nvfp4_block16_no_gsf(
        tl.reshape(kv_vals, (32, 16)), 32
    )
    tl.store(Cache + base + tl.arange(0, _TL_NOPE_SCALE_OFFSET), kv_packed)
    tl.store(Cache + base + _TL_NOPE_SCALE_OFFSET + tl.arange(0, 32), kv_scale)

    d = tl.arange(0, 64)
    src_d = tl.where(d < 32, d * 2, (d - 32) * 2 + 1) if DEINTERLEAVE_ROPE else d
    kpe_vals = tl.load(KeyPe + token * kpe_stride_0 + src_d * kpe_stride_1).to(
        tl.float32
    )
    kpe_packed, kpe_scale = _encode_nvfp4_block16_no_gsf(
        tl.reshape(kpe_vals, (4, 16)), 4
    )
    tl.store(Cache + base + _TL_ROPE_PACKED_OFFSET + tl.arange(0, 32), kpe_packed)
    tl.store(Cache + base + _TL_ROPE_SCALE_OFFSET + tl.arange(0, 4), kpe_scale)
    pad_off = tl.arange(0, 16)
    tl.store(
        Cache + base + _TL_PAD_OFFSET + pad_off,
        tl.zeros((16,), dtype=tl.uint8),
        mask=pad_off < _TL_PAD_BYTES,
    )


def write_nvfp4_mla_cache(
    compressed_kv: torch.Tensor,
    key_pe: torch.Tensor,
    cache: torch.Tensor,
    slots: torch.Tensor,
    *,
    deinterleave_rope: bool = True,
) -> None:
    cache = _paged_mla_rows(cache)
    num_tokens = slots.numel()
    if num_tokens == 0:
        return
    if compressed_kv.shape != (num_tokens, MLA_NOPE_DIM) or key_pe.shape != (
        num_tokens,
        MLA_ROPE_DIM,
    ):
        raise ValueError("NVFP4 MLA cache writes require NoPE 512 and RoPE 64")
    slots = slots.flatten().contiguous()
    _pack_and_write_mla_rows[(num_tokens,)](
        compressed_kv,
        key_pe,
        slots,
        cache,
        compressed_kv.stride(0),
        compressed_kv.stride(1),
        key_pe.stride(0),
        key_pe.stride(1),
        cache.stride(0),
        cache.stride(1),
        PAGE_SIZE=cache.shape[1],
        DEINTERLEAVE_ROPE=deinterleave_rope,
        num_warps=4,
    )


@triton.jit(do_not_specialize=["total_rows", "bt_stride_0", "max_blocks", "batch_size"])
def _gather_mla_rows(
    Cache,
    BlockTable,
    ActualLengths,
    Starts,
    Rows,
    total_rows,
    page_stride_words,
    slot_stride_words,
    bt_stride_0,
    bt_stride_1,
    max_blocks,
    batch_size,
    PAGE_SIZE: tl.constexpr,
    SEARCH_ITERS: tl.constexpr,
):
    r = tl.program_id(0).to(tl.int64) * _TL_ROWS_PER_CTA + tl.arange(
        0, _TL_ROWS_PER_CTA
    )
    in_bounds = r < total_rows
    req, req_start = _find_req_for_rows(Starts, r, in_bounds, batch_size, SEARCH_ITERS)
    pos = r - req_start
    actual_len = tl.load(ActualLengths + req, mask=in_bounds, other=0).to(tl.int64)
    page_col = pos // PAGE_SIZE
    in_actual = in_bounds & (pos >= 0) & (pos < actual_len) & (page_col < max_blocks)
    phys_block = tl.load(
        BlockTable + req * bt_stride_0 + page_col * bt_stride_1,
        mask=in_actual,
        other=-1,
    ).to(tl.int64)
    slot = tl.where(
        in_actual & (phys_block >= 0),
        phys_block * PAGE_SIZE + (pos % PAGE_SIZE),
        -1,
    )
    valid = slot >= 0
    safe_slot = tl.where(valid, slot, 0)
    src_words = (safe_slot // PAGE_SIZE) * page_stride_words + (
        safe_slot % PAGE_SIZE
    ) * slot_stride_words
    cache_u32 = tl.cast(Cache, tl.pointer_type(tl.uint32))
    rows_u32 = tl.cast(Rows, tl.pointer_type(tl.uint32))
    w = tl.arange(0, 128)
    w_in_row = w < _TL_ROW_WORDS
    values = tl.load(
        cache_u32 + src_words[:, None] + w[None, :],
        mask=valid[:, None] & w_in_row[None, :],
        other=0,
    )
    tl.store(
        rows_u32 + r[:, None] * _TL_ROW_WORDS + w[None, :],
        values,
        mask=in_bounds[:, None] & w_in_row[None, :],
    )


def gather_padded_nvfp4_mla_rows(
    cache: torch.Tensor,
    block_table: torch.Tensor,
    actual_lengths: torch.Tensor,
    starts: torch.Tensor,
    total_rows: int,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Gather valid owned CP tokens and leave each request's padding zero."""
    cache = _paged_mla_rows(cache)
    if out is None:
        output = torch.empty(
            (total_rows, MLA_ROW_BYTES), dtype=torch.uint8, device=block_table.device
        )
    else:
        if (
            tuple(out.shape) != (total_rows, MLA_ROW_BYTES)
            or out.dtype != torch.uint8
            or out.device != block_table.device
            or not out.is_contiguous()
        ):
            raise ValueError(
                "NVFP4 MLA gather output must be contiguous uint8 "
                f"[{total_rows}, {MLA_ROW_BYTES}]"
            )
        output = out
    if total_rows == 0:
        return output
    batch_size = int(block_table.shape[0])
    if block_table.shape[1] == 0:
        return output.zero_()
    _gather_mla_rows[(triton.cdiv(total_rows, _MULTI_ROW_CTA_ROWS),)](
        cache,
        block_table,
        actual_lengths.contiguous(),
        starts.contiguous(),
        output,
        total_rows,
        cache.stride(0) // 4,
        cache.stride(1) // 4,
        block_table.stride(0),
        block_table.stride(1),
        block_table.shape[1],
        batch_size,
        PAGE_SIZE=cache.shape[1],
        SEARCH_ITERS=(max(1, batch_size) - 1).bit_length(),
        num_warps=4,
    )
    return output


@triton.jit
def _decode_nvfp4_segment(
    Packed,
    base,
    valid,
    PACKED_OFFSET: tl.constexpr,
    SCALE_OFFSET: tl.constexpr,
    NUM_BLOCKS: tl.constexpr,
):
    """Unpack a [_TL_ROWS_PER_CTA, NUM_BLOCKS, 16] NVFP4 segment into FP32."""
    packed_u8 = tl.load(
        Packed
        + base[:, None]
        + PACKED_OFFSET
        + tl.arange(0, NUM_BLOCKS * 8)[None, :],
        mask=valid[:, None],
        other=0,
    )
    nibbles = tl.reshape(
        tl.join(packed_u8 & 0x0F, packed_u8 >> 4),
        (_TL_ROWS_PER_CTA, NUM_BLOCKS * 16),
    )
    code = (nibbles & 7).to(tl.float32)
    mag = tl.where(code < 4.0, code * 0.5, tl.where(code < 7.0, code - 2.0, 6.0))
    vals = tl.reshape(
        tl.where((nibbles & 8) != 0, -mag, mag), (_TL_ROWS_PER_CTA, NUM_BLOCKS, 16)
    )
    s_u8 = tl.load(
        Packed + base[:, None] + SCALE_OFFSET + tl.arange(0, NUM_BLOCKS)[None, :],
        mask=valid[:, None],
        other=0,
    )
    b_scale = s_u8.to(tl.float8e4nv, bitcast=True).to(tl.float32)
    return vals * b_scale[:, :, None]


@triton.jit
def _decode_mla_slots_qad(
    Packed,
    slot,
    in_bounds,
    page_stride,
    slot_stride,
    PAGE_SIZE: tl.constexpr,
):
    """Decode _TL_ROWS_PER_CTA NVFP4 MLA slots and apply QAD FP8-group128 Q to kv_c.

    Returns ``(valid, quantized, scale, r_out)`` in registers so FP8 staging
    and BF16 prefill kernels share one decode pipeline without dummy pointers.
    """
    valid = in_bounds & (slot >= 0)
    safe_slot = tl.where(valid, slot, 0)
    base = (safe_slot // PAGE_SIZE) * page_stride + (
        safe_slot % PAGE_SIZE
    ) * slot_stride

    val_f32 = (
        _decode_nvfp4_segment(Packed, base, valid, 0, _TL_NOPE_SCALE_OFFSET, 32)
        .to(tl.bfloat16)
        .to(tl.float32)
    )
    groups_4x128 = tl.reshape(val_f32, (_TL_ROWS_PER_CTA, 4, 128))

    # Match Megatron-Bridge fp8_group128_activation (IEEE-754 div_rn so exact
    # 448 * 2^k maxima do not gain +1 ULP from div.approx.f32 and double scale).
    raw_scale = tl.div_rn(
        tl.maximum(tl.max(tl.abs(groups_4x128), axis=2), 1.0e-4), 448.0
    )
    scale, inv_scale = _ceil_ue8m0_and_inv_f32(raw_scale)
    quantized = tl.clamp(groups_4x128 * inv_scale[:, :, None], -448.0, 448.0).to(
        tl.float8e4nv
    )

    r_deq = tl.reshape(
        _decode_nvfp4_segment(
            Packed, base, valid, _TL_ROPE_PACKED_OFFSET, _TL_ROPE_SCALE_OFFSET, 4
        ),
        (_TL_ROWS_PER_CTA, 64),
    )
    r_out = tl.where(valid[:, None], r_deq, 0.0).to(tl.bfloat16)
    return valid, quantized, scale, r_out


@triton.jit
def _store_mla_rows_bf16(
    OutBf16,
    r,
    in_bounds,
    valid,
    quantized,
    scale,
    r_out,
    DEINTERLEAVE_ROPE: tl.constexpr,
):
    """Dequantize FP8 kv_c in registers and store BF16 [N, 576] rows."""
    kv_bf16 = tl.where(
        valid[:, None, None], quantized.to(tl.float32) * scale[:, :, None], 0.0
    ).to(tl.bfloat16)
    col = tl.arange(0, 512)
    tl.store(
        OutBf16 + r[:, None] * _TL_BF16_DIM + col[None, :],
        tl.reshape(kv_bf16, (_TL_ROWS_PER_CTA, 512)),
        mask=in_bounds[:, None],
    )
    j = tl.arange(0, 64)
    dst_j = ((j & 31) * 2 + (j >> 5)) if DEINTERLEAVE_ROPE else j
    tl.store(
        OutBf16 + r[:, None] * _TL_BF16_DIM + _TL_NOPE_DIM + dst_j[None, :],
        r_out,
        mask=in_bounds[:, None],
    )


@triton.jit(do_not_specialize=["num_rows"])
def _transcode_selected_mla_rows_to_fp8_kernel(
    Packed,
    Indices,
    Out,
    Remapped,
    num_rows,
    page_stride,
    slot_stride,
    PAGE_SIZE: tl.constexpr,
    DEINTERLEAVE_ROPE: tl.constexpr,
):
    r = tl.program_id(0).to(tl.int64) * _TL_ROWS_PER_CTA + tl.arange(
        0, _TL_ROWS_PER_CTA
    )
    in_bounds = r < num_rows
    slot = tl.load(Indices + r, mask=in_bounds, other=-1).to(tl.int64)
    valid, quantized, scale, r_out = _decode_mla_slots_qad(
        Packed, slot, in_bounds, page_stride, slot_stride, PAGE_SIZE
    )
    col = tl.arange(0, 512)
    tl.store(
        Out + r[:, None] * _TL_FP8_ROW_BYTES + col[None, :],
        tl.reshape(quantized, (_TL_ROWS_PER_CTA, 512)).to(tl.uint8, bitcast=True),
        mask=valid[:, None],
    )
    out_f32 = tl.cast(Out, tl.pointer_type(tl.float32))
    grp = tl.arange(0, 4)
    tl.store(
        out_f32
        + r[:, None] * _TL_FP8_ROW_WORDS
        + _TL_FP8_SCALE_WORD_OFFSET
        + grp[None, :],
        scale,
        mask=valid[:, None],
    )
    out_bf16 = tl.cast(Out, tl.pointer_type(tl.bfloat16))
    j = tl.arange(0, 64)
    dst_j = ((j & 31) * 2 + (j >> 5)) if DEINTERLEAVE_ROPE else j
    tl.store(
        out_bf16
        + r[:, None] * _TL_FP8_ROW_BF16S
        + _TL_FP8_ROPE_BF16_OFFSET
        + dst_j[None, :],
        r_out,
        mask=valid[:, None],
    )
    tl.store(Remapped + r, tl.where(valid, r, -1).to(tl.int32), mask=in_bounds)


@triton.jit(do_not_specialize=["num_rows", "bt_stride_0", "max_blocks", "batch_size"])
def _transcode_paged_mla_rows_to_bf16_kernel(
    Packed,
    Starts,
    BlockTable,
    OutBf16,
    num_rows,
    page_stride,
    slot_stride,
    bt_stride_0,
    bt_stride_1,
    max_blocks,
    batch_size,
    PAGE_SIZE: tl.constexpr,
    DEINTERLEAVE_ROPE: tl.constexpr,
    SEARCH_ITERS: tl.constexpr,
):
    r = tl.program_id(0).to(tl.int64) * _TL_ROWS_PER_CTA + tl.arange(
        0, _TL_ROWS_PER_CTA
    )
    in_bounds = r < num_rows
    req, req_start = _find_req_for_rows(Starts, r, in_bounds, batch_size, SEARCH_ITERS)
    pos = r - req_start
    page_col = pos // PAGE_SIZE
    valid_page = in_bounds & (page_col >= 0) & (page_col < max_blocks)
    phys_block = tl.load(
        BlockTable + req * bt_stride_0 + page_col * bt_stride_1,
        mask=valid_page,
        other=-1,
    ).to(tl.int64)
    # Valid HBM pages (> 0) and layered_prefill_cache staging pages (>= 0) both
    # satisfy phys_block >= 0; unallocated columns carry -1.
    slot = tl.where(
        valid_page & (phys_block >= 0),
        phys_block * PAGE_SIZE + (pos % PAGE_SIZE),
        -1,
    )
    valid, quantized, scale, r_out = _decode_mla_slots_qad(
        Packed, slot, in_bounds, page_stride, slot_stride, PAGE_SIZE
    )
    _store_mla_rows_bf16(
        OutBf16, r, in_bounds, valid, quantized, scale, r_out, DEINTERLEAVE_ROPE
    )


@triton.jit(do_not_specialize=["num_rows"])
def _transcode_flat_mla_rows_to_bf16_kernel(
    Packed,
    OutBf16,
    num_rows,
    page_stride,
    slot_stride,
    PAGE_SIZE: tl.constexpr,
    DEINTERLEAVE_ROPE: tl.constexpr,
):
    r = tl.program_id(0).to(tl.int64) * _TL_ROWS_PER_CTA + tl.arange(
        0, _TL_ROWS_PER_CTA
    )
    in_bounds = r < num_rows
    slot = tl.where(in_bounds, r, -1)
    valid, quantized, scale, r_out = _decode_mla_slots_qad(
        Packed, slot, in_bounds, page_stride, slot_stride, PAGE_SIZE
    )
    _store_mla_rows_bf16(
        OutBf16, r, in_bounds, valid, quantized, scale, r_out, DEINTERLEAVE_ROPE
    )


def gather_selected_mla_fp8(
    cache: torch.Tensor,
    physical_indices: torch.Tensor,
    *,
    deinterleave_rope: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Transcode only the addressed rows into layer-local FP8 pages and remap indices."""
    cache = _paged_mla_rows(cache)
    physical_indices = physical_indices.contiguous()
    selected = physical_indices.numel()
    remapped = torch.empty_like(physical_indices, dtype=torch.int32)
    pages = triton.cdiv(selected, _FLASH_MLA_PAGE_SIZE)
    output = torch.empty(
        (pages, _FLASH_MLA_PAGE_SIZE, 1, FP8_MLA_ROW_BYTES),
        dtype=torch.uint8,
        device=physical_indices.device,
    )
    _transcode_selected_mla_rows_to_fp8_kernel[
        (triton.cdiv(selected, _MULTI_ROW_CTA_ROWS),)
    ](
        cache,
        physical_indices,
        output,
        remapped,
        selected,
        cache.stride(0),
        cache.stride(1),
        PAGE_SIZE=cache.shape[1],
        DEINTERLEAVE_ROPE=deinterleave_rope,
        num_warps=8,
    )
    return output, remapped


def transcode_paged_nvfp4_mla_to_bf16(
    cache: torch.Tensor,
    block_table: torch.Tensor,
    starts: torch.Tensor,
    total_kv_len: int,
    *,
    deinterleave_rope: bool = True,
) -> torch.Tensor:
    """Decode each unique paged NVFP4 KV row once into layer-local BF16 [N, 576].

    Applies QAD FP8-group128 UE8M0 Q/DQ to kv_c (512) while keeping k_pe (64)
    in BF16, matching Megatron-Bridge ``mla_cache_backend`` bit-exact.
    """
    cache = _paged_mla_rows(cache)
    output = torch.empty(
        (total_kv_len, MLA_BF16_DIM),
        dtype=torch.bfloat16,
        device=block_table.device,
    )
    if total_kv_len == 0:
        return output
    batch_size = int(block_table.shape[0])
    _transcode_paged_mla_rows_to_bf16_kernel[
        (triton.cdiv(total_kv_len, _MULTI_ROW_CTA_ROWS),)
    ](
        cache,
        starts.contiguous(),
        block_table,
        output,
        total_kv_len,
        cache.stride(0),
        cache.stride(1),
        block_table.stride(0),
        block_table.stride(1),
        block_table.shape[1],
        batch_size,
        PAGE_SIZE=cache.shape[1],
        DEINTERLEAVE_ROPE=deinterleave_rope,
        SEARCH_ITERS=(max(1, batch_size) - 1).bit_length(),
        num_warps=8,
    )
    return output


def transcode_flat_nvfp4_mla_to_bf16(
    packed_rows: torch.Tensor,
    *,
    deinterleave_rope: bool = True,
) -> torch.Tensor:
    """Decode dense [N, 1, 336] NVFP4 rows once into layer-local BF16 [N, 576].

    Applies QAD FP8-group128 UE8M0 Q/DQ to kv_c (512) while keeping k_pe (64)
    in BF16, matching Megatron-Bridge ``mla_cache_backend`` bit-exact.
    """
    cache = _paged_mla_rows(packed_rows)
    total_rows = int(cache.shape[0]) * int(cache.shape[1])
    output = torch.empty(
        (total_rows, MLA_BF16_DIM), dtype=torch.bfloat16, device=cache.device
    )
    if total_rows > 0:
        _transcode_flat_mla_rows_to_bf16_kernel[
            (triton.cdiv(total_rows, _MULTI_ROW_CTA_ROWS),)
        ](
            cache,
            output,
            total_rows,
            cache.stride(0),
            cache.stride(1),
            PAGE_SIZE=cache.shape[1],
            DEINTERLEAVE_ROPE=deinterleave_rope,
            num_warps=8,
        )
    return output
