"""PPU FlashMLA pool validation and scheduler identity."""

import torch

from rtp_llm.models_py.modules.dsv4.ppu.attention.fp8.decode import (
    decode_attn_metadata as _dm,
)
from rtp_llm.models_py.modules.dsv4.ppu.attention.fp8.decode.decode_attn_metadata import (
    RICH_CSA_BUCKET,
    RICH_HCA_BUCKET,
    RICH_SCHED_BUCKETS,
)


def _validate_model1_cache_tensor(pool, *, block_size):
    ok = (
        pool.dtype == torch.uint8
        and pool.ndim == 3
        and tuple(pool.shape[1:]) == (block_size, 584)
    )
    if not ok:
        raise ValueError("MODEL1 cache must be uint8 [blocks, block_size, 584]")
    s0, s1, s2 = pool.stride(0), pool.stride(1), pool.stride(2)
    if s2 != 1 or s1 != 584 or s0 < block_size * 584:
        raise ValueError("MODEL1 cache requires dense token bytes and valid stride")


def _validate_rich_pool_page(
    *, actual_page: int, expected_page: int, allow_ring_extension: bool, name: str
) -> None:
    ap, ep = int(actual_page), int(expected_page)
    if ap != ep and not (allow_ring_extension and ep < ap <= 2 * ep and ap % 2 == 0):
        raise ValueError(f"{name}: unsupported MODEL1 page {ap}; expected {ep}")


def _validate_rich_pool(
    q, pool, indices, sink, page, iw, name, widths=None, mult=None, ring=False
) -> None:
    """Validate the declared cache geometry and sparse attention ABI."""
    if q.ndim != 4 or int(q.shape[1]) < 1 or int(q.shape[-1]) != 512:
        raise ValueError(f"{name}: q must be [B, q_len, H, 512]")
    if q.dtype != torch.bfloat16:
        raise TypeError(f"{name}: q must be BF16")
    dev, idx = q.device, indices
    if pool.device != dev or idx.device != dev or sink.device != dev:
        raise ValueError(f"{name}: pool, indices, and attn_sink must share q device")
    ap = int(pool.shape[1]) if pool.ndim >= 2 else 0
    _validate_rich_pool_page(
        actual_page=ap, expected_page=page, allow_ring_extension=ring, name=name
    )
    _validate_model1_cache_tensor(pool, block_size=ap)
    if int(pool.stride(0)) % 576:
        raise ValueError(f"{name}: physical block stride must be 576-byte aligned")
    if (
        idx.ndim != 3
        or tuple(idx.shape[:2]) != tuple(q.shape[:2])
        or not idx.is_contiguous()
    ):
        raise ValueError(f"{name}: indices must be contiguous [B, q_len, W]")
    w = int(idx.shape[-1])
    w_ok = (
        (w in widths)
        if widths is not None
        else (w > 0 and w % mult == 0 if mult is not None else w == iw)
    )
    if not w_ok or idx.dtype != torch.int32:
        raise ValueError(f"{name}: indices have unsupported width {w}")
    if sink.ndim != 1 or sink.shape[0] != q.shape[2]:
        raise ValueError(f"{name}: attn_sink must be [num_heads]")
    if sink.dtype not in (torch.float32, torch.bfloat16):
        raise TypeError(f"{name}: attn_sink must be FP32 or BF16")


def _validate_lengths(length, *, q: torch.Tensor, name: str) -> None:
    if length is None:
        return
    if length.ndim != 1 or int(length.shape[0]) != int(q.shape[0]):
        raise ValueError(f"{name}: effective lengths must have shape [B]")
    if length.dtype != torch.int32:
        raise TypeError(f"{name}: effective lengths must be int32")
    if length.device != q.device:
        raise ValueError(f"{name}: effective lengths must share q device")


def _check_swa(q, pool, topk, sink, topk_len, name, widths):
    p, iw = _dm.RICH_SWA_PAGE, _dm.RICH_SWA_INDEX_WIDTH
    _validate_rich_pool(q, pool, topk, sink, p, iw, name, widths, None, True)
    _validate_lengths(topk_len, q=q, name=f"{name}.topk_length")


def validate_swa_pool(*, q, swa_pool_3d, swa_topk_3d, attn_sink, topk_length):
    w = (_dm.RICH_SWA_INDEX_WIDTH,)
    _check_swa(q, swa_pool_3d, swa_topk_3d, attn_sink, topk_length, "swa", w)


def validate_dual_pool(
    *,
    q,
    swa_pool_3d,
    swa_topk_3d,
    cmp_pool_3d,
    cmp_topk_3d,
    attn_sink,
    topk_length,
    extra_topk_length,
    compress_ratio,
    cmp_tokens_per_block,
):
    _check_swa(q, swa_pool_3d, swa_topk_3d, attn_sink, topk_length, "dual", None)
    _validate_lengths(extra_topk_length, q=q, name="dual.extra_topk_length")
    r, tpb = compress_ratio, cmp_tokens_per_block
    if r not in (4, 128) or tpb <= 0 or tpb % r:
        raise ValueError(
            "Compressed attention requires ratio 4 or 128 and divisible block size"
        )
    csa = r == 4
    iw = _dm.RICH_CSA_INDEX_WIDTH if csa else _dm.RICH_HCA_INDEX_WIDTH
    widths, mult = ((512, 1024), None) if csa else (None, 64)
    _validate_rich_pool(
        q, cmp_pool_3d, cmp_topk_3d, attn_sink, tpb // r, iw, "dual.extra", widths, mult
    )


def scheduler_key(batch_size, q_len, topk, extra_attn_type, extra_index_width):
    ql, tk, et, ew = int(q_len), int(topk), extra_attn_type, extra_index_width
    if et not in RICH_SCHED_BUCKETS or ql < 1 or tk <= 0 or tk % 64:
        raise ValueError("Invalid FlashMLA rich scheduler parameters")
    if et is None:
        if ew not in (None, 0):
            raise ValueError("SWA-only scheduler cannot carry extra index width")
    elif ew is None or int(ew) <= 0:
        raise ValueError("dual scheduler requires a positive extra index width")
    elif et == RICH_CSA_BUCKET and int(ew) not in (512, 1024):
        raise ValueError("CSA scheduler extra index width must be 512 or 1024")
    elif et == RICH_HCA_BUCKET and int(ew) % 64:
        raise ValueError("HCA scheduler extra index width must be 64-byte aligned")
    return (batch_size, ql, tk, et, int(ew or 0))
