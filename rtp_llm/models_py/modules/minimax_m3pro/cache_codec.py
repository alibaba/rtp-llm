"""MiniMax-M3Pro main-K and index-K cache codecs.

The checkpoint reuses main K channels ``[:192]`` as V.  Main K therefore owns
one E4M3 vector and one FP32 scale per token.  Both pools are planar per page:
payload rows first, then scale rows.  This preserves the descriptor byte count
while giving attention and score kernels contiguous payload and scale planes.
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

PAGE_SIZE = 16
MAIN_DIM = 256
MAIN_ENTRY_BYTES = MAIN_DIM + 4
INDEX_DIM = 128
INDEX_GROUP_SIZE = 16
INDEX_PAYLOAD_BYTES = INDEX_DIM // 2
INDEX_SCALE_BYTES = INDEX_DIM // INDEX_GROUP_SIZE
INDEX_ENTRY_BYTES = INDEX_PAYLOAD_BYTES + INDEX_SCALE_BYTES
PACKED_KV_ROW_BYTES = MAIN_ENTRY_BYTES + INDEX_ENTRY_BYTES

_PAGE_SIZE = tl.constexpr(PAGE_SIZE)
_MAIN_DIM = tl.constexpr(MAIN_DIM)
_MAIN_ENTRY_BYTES = tl.constexpr(MAIN_ENTRY_BYTES)
_INDEX_DIM = tl.constexpr(INDEX_DIM)
_INDEX_GROUP_SIZE = tl.constexpr(INDEX_GROUP_SIZE)
_INDEX_PAYLOAD_BYTES = tl.constexpr(INDEX_PAYLOAD_BYTES)
_INDEX_SCALE_BYTES = tl.constexpr(INDEX_SCALE_BYTES)
_INDEX_ENTRY_BYTES = tl.constexpr(INDEX_ENTRY_BYTES)
_PACKED_KV_ROW_BYTES = tl.constexpr(PACKED_KV_ROW_BYTES)


@triton.jit
def _round_e2m1(values):
    magnitude = tl.abs(values)
    code = (magnitude > 0.25).to(tl.uint8)
    code += (magnitude >= 0.75).to(tl.uint8)
    code += (magnitude > 1.25).to(tl.uint8)
    code += (magnitude >= 1.75).to(tl.uint8)
    code += (magnitude > 2.5).to(tl.uint8)
    code += (magnitude >= 3.5).to(tl.uint8)
    code += (magnitude > 5.0).to(tl.uint8)
    sign = ((values.to(tl.uint32, bitcast=True) >> 28) & 8).to(tl.uint8)
    return code | sign


@triton.jit
def _e2m1_to_float(code):
    magnitude = code & 7
    normal = tl.exp2((magnitude >> 1).to(tl.float32) - 1.0)
    normal *= 1.0 + (magnitude & 1).to(tl.float32) * 0.5
    value = tl.where(magnitude < 2, magnitude.to(tl.float32) * 0.5, normal)
    return tl.where((code & 8) != 0, -value, value)


@triton.jit
def _quantize_main_row(x):
    maximum = tl.max(tl.abs(x), axis=0)
    scale = tl.maximum(maximum / 448.0, 1.0e-12)
    q = tl.minimum(tl.maximum(x / scale, -448.0), 448.0).to(
        tl.float8e4nv, fp_downcast_rounding="rtne"
    )
    return q, scale


@triton.jit
def _main_insert_kernel(values, slots, cache, rows: tl.constexpr, blocks):
    row = tl.program_id(0).to(tl.int64)
    slot = tl.load(slots + row).to(tl.int64)
    page = slot // _PAGE_SIZE
    offset = slot % _PAGE_SIZE
    present = (slot >= 0) & (page < blocks)
    channels = tl.arange(0, _MAIN_DIM)
    x = tl.load(values + row * _MAIN_DIM + channels).to(tl.float32)
    q, scale = _quantize_main_row(x)
    page_base = cache + page * (_PAGE_SIZE * _MAIN_ENTRY_BYTES)
    tl.store(
        page_base + offset * _MAIN_DIM + channels,
        q.to(tl.uint8, bitcast=True),
        mask=present,
    )
    tl.store(
        (page_base + _PAGE_SIZE * _MAIN_DIM + offset * 4).to(
            tl.pointer_type(tl.float32)
        ),
        scale,
        mask=present,
    )


@triton.jit
def _main_quantize_kernel(values, quantized, scales, rows: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    channels = tl.arange(0, _MAIN_DIM)
    x = tl.load(values + row * _MAIN_DIM + channels).to(tl.float32)
    maximum = tl.max(tl.abs(x), axis=0)
    scale = tl.maximum(maximum / 448.0, 1.0e-12)
    q = tl.minimum(tl.maximum(x / scale, -448.0), 448.0).to(
        tl.float8e4nv, fp_downcast_rounding="rtne"
    )
    tl.store(quantized + row * _MAIN_DIM + channels, q)
    tl.store(scales + row, scale)


@triton.jit
def _prepare_and_store_main_k_kernel(values, raw_weight, freqs, slots, cache, blocks, EPS: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    slot = tl.load(slots + row).to(tl.int64)
    page = slot // 16
    if (slot >= 0) & (page < blocks):
        c = tl.arange(0, 256)
        x = tl.load(values + row * 256 + c).to(tl.float32)
        weight = tl.load(raw_weight + c).to(tl.float32)
        rrms = tl.rsqrt(tl.sum(x * x, axis=0) / 256 + EPS)
        y = (x * rrms * (1.0 + weight)).to(tl.bfloat16).to(tl.float32)
        partner = tl.gather(y, c ^ 32, axis=0)
        pair = freqs + row * 64 + (c % 32) * 2
        cos = tl.load(pair, mask=c < 64, other=1.0)
        sin = tl.load(pair + 1, mask=c < 64, other=0.0)
        rotate = tl.where(c < 32, y * cos - partner * sin, partner * sin + y * cos)
        z = tl.where(c < 64, rotate, y).to(tl.bfloat16).to(tl.float32)
        maximum = tl.max(tl.abs(z), axis=0)
        scale = tl.maximum(maximum / 448.0, 1.0e-12)
        encoded = tl.minimum(tl.maximum(z / scale, -448.0), 448.0).to(
            tl.float8e4nv, fp_downcast_rounding="rtne"
        )
        physical = cache + page * (16 * 260)
        offset = slot % 16
        tl.store(physical + offset * 256 + (c + 192) % 256, encoded.to(tl.uint8, bitcast=True))
        tl.store((physical + 16 * 256 + offset * 4).to(tl.pointer_type(tl.float32)), scale)


@triton.jit
def _fused_main_q_kernel(values, raw_weight, freqs, quantized, scales, HEADS: tl.constexpr, EPS: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    channels = tl.arange(0, _MAIN_DIM)
    x = tl.load(values + row * _MAIN_DIM + channels).to(tl.float32)
    weight = tl.load(raw_weight + channels).to(tl.float32)
    inverse_rms = tl.rsqrt(tl.sum(x * x, axis=0) / _MAIN_DIM + EPS)
    # The original norm writes BF16 before the rotary multiplication.
    normalized = (x * inverse_rms * (1.0 + weight)).to(tl.bfloat16).to(tl.float32)
    partner = tl.gather(normalized, channels ^ 32, axis=0)
    pair_freq = freqs + (row // HEADS) * 64 + (channels % 32) * 2
    cos = tl.load(pair_freq, mask=channels < 64, other=1.0)
    sin = tl.load(pair_freq + 1, mask=channels < 64, other=0.0)
    rotated = tl.where(
        channels < 32,
        normalized * cos - partner * sin,
        partner * sin + normalized * cos,
    )
    # Match the second BF16 store performed by the stand-alone RoPE kernel.
    prepared = tl.where(channels < 64, rotated, normalized).to(tl.bfloat16).to(tl.float32)
    q, scale = _quantize_main_row(prepared)
    reordered = (channels + 192) % _MAIN_DIM
    tl.store(quantized + row * _MAIN_DIM + reordered, q)
    tl.store(scales + row, scale)


@triton.jit
def _main_dequant_kernel(cache, slots, out, rows: tl.constexpr, blocks):
    row = tl.program_id(0).to(tl.int64)
    slot = tl.load(slots + row).to(tl.int64)
    page = slot // _PAGE_SIZE
    offset = slot % _PAGE_SIZE
    present = (slot >= 0) & (page < blocks)
    safe_page = tl.where(present, page, 0)
    safe_offset = tl.where(present, offset, 0)
    channels = tl.arange(0, _MAIN_DIM)
    page_base = cache + safe_page * (_PAGE_SIZE * _MAIN_ENTRY_BYTES)
    raw = tl.load(
        page_base + safe_offset * _MAIN_DIM + channels, mask=present, other=0
    ).to(tl.float8e4nv, bitcast=True)
    scale = tl.load(
        (page_base + _PAGE_SIZE * _MAIN_DIM + safe_offset * 4).to(
            tl.pointer_type(tl.float32)
        ),
        mask=present,
        other=0.0,
    )
    tl.store(out + row * _MAIN_DIM + channels, raw.to(tl.float32) * scale)


@triton.jit
def _quantize_index_row(x):
    groups = x.reshape((_INDEX_SCALE_BYTES, _INDEX_GROUP_SIZE))
    maximum = tl.max(tl.abs(groups), axis=1)
    maximum = tl.maximum(maximum, 6.0 * (2.0**-9))
    scale_fp8 = (maximum / 6.0).to(tl.float8e4nv, fp_downcast_rounding="rtne")
    scale = scale_fp8.to(tl.float32)
    normalized = tl.minimum(
        tl.maximum(tl.div_rn(groups, scale[:, None]), -6.0), 6.0
    ).reshape((_INDEX_DIM,))
    codes = _round_e2m1(normalized).reshape((_INDEX_PAYLOAD_BYTES, 2))
    even, odd = tl.split(codes)
    payload = even | (odd << 4)
    return payload, scale_fp8


@triton.jit
def _index_insert_kernel(values, slots, cache, rows: tl.constexpr, blocks):
    row = tl.program_id(0).to(tl.int64)
    slot = tl.load(slots + row).to(tl.int64)
    page = slot // _PAGE_SIZE
    offset = slot % _PAGE_SIZE
    present = (slot >= 0) & (page < blocks)
    channels = tl.arange(0, _INDEX_DIM)
    x = tl.load(values + row * _INDEX_DIM + channels).to(tl.float32)
    payload, scale_fp8 = _quantize_index_row(x)

    page_base = cache + page * (_PAGE_SIZE * _INDEX_ENTRY_BYTES)
    payload_offsets = tl.arange(0, _INDEX_PAYLOAD_BYTES)
    scale_offsets = tl.arange(0, _INDEX_SCALE_BYTES)
    tl.store(
        page_base + offset * _INDEX_PAYLOAD_BYTES + payload_offsets,
        payload,
        mask=present,
    )
    tl.store(
        page_base
        + _PAGE_SIZE * _INDEX_PAYLOAD_BYTES
        + offset * _INDEX_SCALE_BYTES
        + scale_offsets,
        scale_fp8.to(tl.uint8, bitcast=True),
        mask=present,
    )


@triton.jit
def _pack_kv_rows_kernel(main, index, packed):
    row = tl.program_id(0).to(tl.int64)
    main_channels = tl.arange(0, _MAIN_DIM)
    index_channels = tl.arange(0, _INDEX_DIM)
    main_x = tl.load(main + row * _MAIN_DIM + main_channels).to(tl.float32)
    index_x = tl.load(index + row * _INDEX_DIM + index_channels).to(tl.float32)
    main_payload, main_scale = _quantize_main_row(main_x)
    index_payload, index_scales = _quantize_index_row(index_x)

    row_out = packed + row * _PACKED_KV_ROW_BYTES
    tl.store(row_out + main_channels, main_payload.to(tl.uint8, bitcast=True))
    tl.store((row_out + _MAIN_DIM).to(tl.pointer_type(tl.float32)), main_scale)
    index_base = row_out + _MAIN_ENTRY_BYTES
    tl.store(index_base + tl.arange(0, _INDEX_PAYLOAD_BYTES), index_payload)
    tl.store(
        index_base + _INDEX_PAYLOAD_BYTES + tl.arange(0, _INDEX_SCALE_BYTES),
        index_scales.to(tl.uint8, bitcast=True),
    )


@triton.jit
def _write_packed_kv_rows_kernel(
    packed, main_slots, index_slots, main_cache, index_cache, main_blocks, index_blocks,
    restore_rows, HAS_RESTORE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    src_row = tl.load(restore_rows + row).to(tl.int64) if HAS_RESTORE else row
    src = packed + src_row * _PACKED_KV_ROW_BYTES
    main_slot = tl.load(main_slots + row).to(tl.int64)
    main_page = main_slot // _PAGE_SIZE
    main_offset = main_slot % _PAGE_SIZE
    main_valid = (main_slot >= 0) & (main_page < main_blocks)
    main_dest = main_cache + main_page * (_PAGE_SIZE * _MAIN_ENTRY_BYTES)
    main_channels = tl.arange(0, _MAIN_DIM)
    main_payload = tl.load(src + main_channels)
    main_scale = tl.load((src + _MAIN_DIM).to(tl.pointer_type(tl.float32)))
    tl.store(main_dest + main_offset * _MAIN_DIM + main_channels, main_payload, mask=main_valid)
    tl.store(
        (main_dest + _PAGE_SIZE * _MAIN_DIM + main_offset * 4).to(tl.pointer_type(tl.float32)),
        main_scale,
        mask=main_valid,
    )

    index_slot = tl.load(index_slots + row).to(tl.int64)
    index_page = index_slot // _PAGE_SIZE
    index_offset = index_slot % _PAGE_SIZE
    index_valid = (index_slot >= 0) & (index_page < index_blocks)
    index_dest = index_cache + index_page * (_PAGE_SIZE * _INDEX_ENTRY_BYTES)
    index_src = src + _MAIN_ENTRY_BYTES
    index_channels = tl.arange(0, _INDEX_PAYLOAD_BYTES)
    scale_channels = tl.arange(0, _INDEX_SCALE_BYTES)
    tl.store(
        index_dest + index_offset * _INDEX_PAYLOAD_BYTES + index_channels,
        tl.load(index_src + index_channels),
        mask=index_valid,
    )
    tl.store(
        index_dest + _PAGE_SIZE * _INDEX_PAYLOAD_BYTES + index_offset * _INDEX_SCALE_BYTES + scale_channels,
        tl.load(index_src + _INDEX_PAYLOAD_BYTES + scale_channels),
        mask=index_valid,
    )


@triton.jit
def _index_dequant_kernel(cache, slots, out, rows: tl.constexpr, blocks):
    row = tl.program_id(0).to(tl.int64)
    slot = tl.load(slots + row).to(tl.int64)
    page = slot // _PAGE_SIZE
    offset = slot % _PAGE_SIZE
    present = (slot >= 0) & (page < blocks)
    safe_page = tl.where(present, page, 0)
    safe_offset = tl.where(present, offset, 0)
    channels = tl.arange(0, _INDEX_DIM)
    page_base = cache + safe_page * (_PAGE_SIZE * _INDEX_ENTRY_BYTES)
    packed = tl.load(
        page_base + safe_offset * _INDEX_PAYLOAD_BYTES + channels // 2,
        mask=present,
        other=0,
    )
    code = (packed.to(tl.int32) >> ((channels % 2) * 4)) & 15
    scale_raw = tl.load(
        page_base
        + _PAGE_SIZE * _INDEX_PAYLOAD_BYTES
        + safe_offset * _INDEX_SCALE_BYTES
        + channels // _INDEX_GROUP_SIZE,
        mask=present,
        other=0,
    )
    scale = scale_raw.to(tl.float8e4nv, bitcast=True).to(tl.float32)
    value = _e2m1_to_float(code) * scale
    tl.store(out + row * _INDEX_DIM + channels, tl.where(present, value, 0.0))


def _validate(
    values: torch.Tensor,
    slots: torch.Tensor,
    cache: torch.Tensor,
    width: int,
    entry_bytes: int,
) -> None:
    if not values.is_cuda or values.ndim != 2 or values.shape[1] != width:
        raise ValueError(f"values must be a CUDA tensor [tokens, {width}]")
    if values.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise TypeError("values must be BF16, FP16, or FP32")
    if not values.is_contiguous():
        raise ValueError("values must be contiguous")
    _validate_slots_and_cache(slots, cache, values.shape[0], entry_bytes, values.device)


def _validate_slots_and_cache(
    slots: torch.Tensor, cache: torch.Tensor, rows: int, entry_bytes: int, device: torch.device
) -> None:
    if (
        not slots.is_cuda
        or slots.ndim != 1
        or slots.numel() != rows
        or slots.dtype not in (torch.int32, torch.int64)
        or not slots.is_contiguous()
    ):
        raise ValueError("slots must be a matching CUDA int32/int64 vector")
    if (
        not cache.is_cuda
        or cache.dtype != torch.uint8
        or cache.ndim != 3
        or tuple(cache.shape[1:]) != (PAGE_SIZE, entry_bytes)
        or not cache.is_contiguous()
    ):
        raise ValueError(
            f"cache must be contiguous CUDA uint8 [blocks, {PAGE_SIZE}, {entry_bytes}]"
        )
    if device != slots.device or device != cache.device:
        raise ValueError("values, slots, and cache must be on one device")


@torch.no_grad()
def pack_kv_rows_for_cp(main: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """Encode the two BF16 K rows into the exact cache bytes for a bytewise CP gather."""
    if (
        main.ndim != 2 or index.ndim != 2
        or main.shape != (index.shape[0], MAIN_DIM) or index.shape[1] != INDEX_DIM
        or not main.is_cuda or main.device != index.device
        or main.dtype != torch.bfloat16 or index.dtype != torch.bfloat16
        or not main.is_contiguous() or not index.is_contiguous()
    ):
        raise ValueError("expected contiguous CUDA BF16 main and index K with matching rows")
    rows = main.shape[0]
    packed = torch.empty((rows, PACKED_KV_ROW_BYTES), dtype=torch.uint8, device=main.device)
    if rows:
        _pack_kv_rows_kernel[(rows,)](main, index, packed, num_warps=4)
    return packed


@torch.no_grad()
def write_packed_kv_rows(
    packed: torch.Tensor,
    main_slots: torch.Tensor,
    index_slots: torch.Tensor,
    main_cache: torch.Tensor,
    index_cache: torch.Tensor,
    *,
    restore_rows: Optional[torch.Tensor] = None,
) -> None:
    """Scatter logical rows, optionally reading CP rank-major source rows.

    CP owns the restore map. Each element must be a valid index into packed;
    slot tensors are always in logical order and may independently mask rows.
    """
    if (
        not packed.is_cuda or packed.dtype != torch.uint8
        or packed.ndim != 2 or packed.shape[1] != PACKED_KV_ROW_BYTES
        or not packed.is_contiguous() or packed.storage_offset() % 4
    ):
        raise ValueError("expected four-byte-aligned contiguous CUDA packed KV rows")
    rows = packed.shape[0]
    if restore_rows is not None:
        if (
            restore_rows.ndim != 1 or not restore_rows.is_contiguous()
            or restore_rows.dtype not in (torch.int32, torch.int64)
            or restore_rows.device != packed.device
            or restore_rows.numel() > rows
        ):
            raise ValueError("expected a contiguous CUDA CP restore map for packed KV")
        rows = restore_rows.numel()
    _validate_slots_and_cache(main_slots, main_cache, rows, MAIN_ENTRY_BYTES, packed.device)
    _validate_slots_and_cache(index_slots, index_cache, rows, INDEX_ENTRY_BYTES, packed.device)
    if rows:
        _write_packed_kv_rows_kernel[(rows,)](
            packed, main_slots, index_slots, main_cache, index_cache,
            main_cache.shape[0], index_cache.shape[0], restore_rows,
            HAS_RESTORE=restore_rows is not None, num_warps=4,
        )



@torch.no_grad()
def quantize_main_q(
    values: torch.Tensor,
    *,
    quantized_out: Optional[torch.Tensor] = None,
    scale_out: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize ``[...,256]`` main Q with the exact main-cache E4M3 rule."""
    if (
        not values.is_cuda
        or values.ndim < 2
        or values.shape[-1] != MAIN_DIM
        or values.dtype not in (torch.bfloat16, torch.float16, torch.float32)
        or not values.is_contiguous()
    ):
        raise ValueError("main Q must be contiguous CUDA BF16/FP16/FP32 [...,256]")
    scale_shape = values.shape[:-1]
    if quantized_out is None:
        quantized_out = torch.empty_like(values, dtype=torch.float8_e4m3fn)
    if scale_out is None:
        scale_out = torch.empty(scale_shape, dtype=torch.float32, device=values.device)
    if (
        quantized_out.shape != values.shape
        or quantized_out.dtype != torch.float8_e4m3fn
        or quantized_out.device != values.device
        or not quantized_out.is_contiguous()
    ):
        raise ValueError("quantized_out must be contiguous E4M3 with the input shape")
    if (
        scale_out.shape != scale_shape
        or scale_out.dtype != torch.float32
        or scale_out.device != values.device
        or not scale_out.is_contiguous()
    ):
        raise ValueError(
            "scale_out must be contiguous FP32 with shape values.shape[:-1]"
        )
    rows = values.numel() // MAIN_DIM
    if rows:
        _main_quantize_kernel[(rows,)](
            values, quantized_out, scale_out, rows=rows, num_warps=4
        )
    return quantized_out, scale_out


def can_fuse_main_q(values: torch.Tensor, raw_weight: torch.Tensor, freqs: torch.Tensor) -> bool:
    return (
        values.is_cuda and values.dtype == raw_weight.dtype == torch.bfloat16
        and values.ndim == 3 and values.shape[1:] == (128, MAIN_DIM)
        and raw_weight.numel() == MAIN_DIM
        and values.device == raw_weight.device == freqs.device
        and freqs.dtype == torch.complex64 and freqs.shape == (values.shape[0], 32)
        and values.is_contiguous() and raw_weight.is_contiguous() and freqs.is_contiguous()
    )


@torch.no_grad()
def fuse_main_q(
    values: torch.Tensor, raw_weight: torch.Tensor, eps: float, freqs: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute BF16 Gemma norm, [value192, RoPE64] and FP8 Q scales."""
    if not can_fuse_main_q(values, raw_weight, freqs):
        raise ValueError("expected contiguous BF16 [tokens,128,256] Q and complex64 RoPE rows")
    quantized = torch.empty_like(values, dtype=torch.float8_e4m3fn)
    scales = torch.empty(values.shape[:-1], dtype=torch.float32, device=values.device)
    rows = values.shape[0] * values.shape[1]
    if rows:
        _fused_main_q_kernel[(rows,)](
            values, raw_weight, torch.view_as_real(freqs), quantized, scales,
            HEADS=values.shape[1], EPS=eps, num_warps=4,
        )
    return quantized, scales


@torch.no_grad()
def write_main_k(
    values: torch.Tensor, slots: torch.Tensor, cache: torch.Tensor
) -> None:
    _validate(values, slots, cache, MAIN_DIM, MAIN_ENTRY_BYTES)
    if values.shape[0]:
        _main_insert_kernel[(values.shape[0],)](
            values, slots, cache, rows=values.shape[0], blocks=cache.shape[0]
        )


def prepare_and_store_main_k(
    values: torch.Tensor, weight: torch.Tensor, eps: float,
    freqs: torch.Tensor, slots: torch.Tensor, cache: torch.Tensor,
) -> None:
    """Normalize BF16 K, rotate the prefix and write the existing FP8 KV layout."""
    _validate(values, slots, cache, MAIN_DIM, MAIN_ENTRY_BYTES)
    if values.shape[0]:
        _prepare_and_store_main_k_kernel[(values.shape[0],)](
            values, weight, torch.view_as_real(freqs), slots, cache,
            cache.shape[0], eps, num_warps=4,
        )


def main_k_views(cache: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return zero-copy contiguous ``(E4M3 K, FP32 scales)`` page views."""
    if (
        not cache.is_cuda
        or cache.dtype != torch.uint8
        or cache.ndim != 3
        or tuple(cache.shape[1:]) != (PAGE_SIZE, MAIN_ENTRY_BYTES)
        or not cache.is_contiguous()
    ):
        raise ValueError("invalid MiniMax-M3Pro main cache")
    flat = cache.view(cache.shape[0], PAGE_SIZE * MAIN_ENTRY_BYTES)
    values = (
        flat[:, : PAGE_SIZE * MAIN_DIM]
        .view(torch.float8_e4m3fn)
        .view(cache.shape[0], PAGE_SIZE, MAIN_DIM)
    )
    scales = flat[:, PAGE_SIZE * MAIN_DIM :].view(torch.float32)
    return values, scales


@torch.no_grad()
def read_main_k(
    cache: torch.Tensor,
    slots: torch.Tensor,
    *,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if (
        not cache.is_cuda
        or cache.dtype != torch.uint8
        or cache.ndim != 3
        or tuple(cache.shape[1:]) != (PAGE_SIZE, MAIN_ENTRY_BYTES)
        or not cache.is_contiguous()
    ):
        raise ValueError("invalid MiniMax-M3Pro main cache")
    if (
        not slots.is_cuda
        or slots.ndim != 1
        or slots.dtype not in (torch.int32, torch.int64)
        or slots.device != cache.device
        or not slots.is_contiguous()
    ):
        raise ValueError("slots must be a CUDA int32/int64 vector on the cache device")
    if out is None:
        out = torch.empty(
            (slots.numel(), MAIN_DIM), dtype=torch.float32, device=cache.device
        )
    if (
        out.shape != (slots.numel(), MAIN_DIM)
        or out.dtype != torch.float32
        or out.device != cache.device
        or not out.is_contiguous()
    ):
        raise ValueError("main cache output must be FP32 [slots, 256]")
    if slots.numel():
        _main_dequant_kernel[(slots.numel(),)](
            cache, slots, out, rows=slots.numel(), blocks=cache.shape[0]
        )
    return out


@torch.no_grad()
def write_index_k(
    values: torch.Tensor, slots: torch.Tensor, cache: torch.Tensor
) -> None:
    _validate(values, slots, cache, INDEX_DIM, INDEX_ENTRY_BYTES)
    if values.shape[0]:
        _index_insert_kernel[(values.shape[0],)](
            values, slots, cache, rows=values.shape[0], blocks=cache.shape[0]
        )


@torch.no_grad()
def read_index_k(
    cache: torch.Tensor,
    slots: torch.Tensor,
    *,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if (
        not cache.is_cuda
        or cache.dtype != torch.uint8
        or cache.ndim != 3
        or tuple(cache.shape[1:]) != (PAGE_SIZE, INDEX_ENTRY_BYTES)
        or not cache.is_contiguous()
    ):
        raise ValueError("invalid MiniMax-M3Pro index cache")
    if (
        not slots.is_cuda
        or slots.ndim != 1
        or slots.dtype not in (torch.int32, torch.int64)
        or slots.device != cache.device
        or not slots.is_contiguous()
    ):
        raise ValueError("slots must be a CUDA int32/int64 vector on the cache device")
    if out is None:
        out = torch.empty(
            (slots.numel(), INDEX_DIM), dtype=torch.float32, device=cache.device
        )
    if (
        out.shape != (slots.numel(), INDEX_DIM)
        or out.dtype != torch.float32
        or out.device != cache.device
        or not out.is_contiguous()
    ):
        raise ValueError("index cache output must be FP32 [slots, 128]")
    if slots.numel():
        _index_dequant_kernel[(slots.numel(),)](
            cache, slots, out, rows=slots.numel(), blocks=cache.shape[0]
        )
    return out
