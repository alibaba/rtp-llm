"""ERNIE-5.5 D-layer FP8-KV sparse decode (``flash_mla_with_kvcache``).

Port of the dsv4 ``fp8_sparse_attn_decode_op`` pattern for the ERNIE D layer.
Reads the packed 656 B ``d_kv`` pool directly (no dequant on the read path):
512 e4m3 NoPE + 4 x fp32 128-block scales + 64 bf16 RoPE — exactly the
``concat_and_cache_mla("fp8_ds_mla")`` write layout and the
``flash_mla_with_kvcache(is_fp8_kvcache=True)`` read contract (see the
pinned wheel's ``flash_mla_interface`` docstring).

The legacy bf16 ``flash_mla_sparse_fwd`` path stays the default (fp8_kv off);
this op is selected by the caller only when the pool carries the FP8
container AND the device is sm9x/sm10x (sm12x keeps the in-repo SparseMLA
kernel). The FP8 sparse decode kernel delivers ~1.5x speedup over the legacy
bf16 sparse path on the D-layer shapes.
"""

from __future__ import annotations

import logging
from collections import OrderedDict
from typing import Any, Dict, Optional, Tuple

import torch

from rtp_llm.models_py.modules.ernie55.sparse_attn.d_indexer_attn import (
    _ensure_l2_persist_configured,
    is_sm12x,
)
from rtp_llm.models_py.utils.arch import is_sm90

_FLASH_MLA_FP8_AVAILABLE = False
try:
    if torch.version.cuda:
        major, minor = map(int, torch.version.cuda.split(".")[:2])
        if (major, minor) >= (12, 9):
            from rtp_llm.models_py.utils.flash_mla_legacy import (
                flash_mla_with_kvcache,  # type: ignore[import-not-found]
            )
            from rtp_llm.models_py.utils.flash_mla_legacy import (
                get_mla_metadata,  # type: ignore[import-not-found]
            )

            _FLASH_MLA_FP8_AVAILABLE = True
except (ImportError, AttributeError, ValueError) as e:
    logging.warning(
        "[ernie55-fp8-d] flash_mla not available (%s); D-layer FP8 sparse "
        "decode fast path unavailable, the bf16 legacy path stays",
        e,
    )

# Container contract (mirrors kv_cache.py's fp8_kv branch):
_NOPE_DIM = 512
_ROPE_DIM = 64
_ENTRY_BYTES = _NOPE_DIM + 16 + 2 * _ROPE_DIM  # 656

# get_mla_metadata is a graph-safe stub on this wheel (returns empty
# scheduler structures; the first with_kvcache call initializes them), so a
# bounded module-level LRU keyed on small decode/CG (B, q_len, H, topk) keeps
# replays allocation-free while preventing unbounded variable-T prefill leaks.
_SCHED_META_CACHE: OrderedDict = OrderedDict()
_SCHED_META_CACHE_MAX = 64
_SCHED_META_MAX_CACHE_ROWS = 128
# flash_mla get_decoding_sched_meta computes dynamic SMEM = 4 * (5 * B + 1) B,
# which overflows SM103's 232448 B opt-in limit for B > ~11622. Chunk large
# 3D [T, H, 576] invocations cleanly so non-paged callers never trigger it.
_FP8_DECODE_MAX_Q_CHUNK = 4096


def fp8_sparse_decode_available(q: torch.Tensor, kv_packed: torch.Tensor) -> bool:
    """Gate: wheel present, CUDA tensors, sm9x/sm10x (sm12x has its own path)."""
    return (
        _FLASH_MLA_FP8_AVAILABLE
        and q.is_cuda
        and kv_packed.is_cuda
        and not is_sm12x(q.device)
    )


def pack_d_kv_fp8(latent_bf16: torch.Tensor) -> torch.Tensor:
    """Pack a D-layer latent ``[T, 576]`` bf16 into the 656 B FP8 container.

    Eager/test-path packer (torch ops); the fused production path uses the
    same layout. Scales are POWERS OF TWO (``exp2(ceil(log2(amax/448)))``,
    the dsv4 ue8m0 convention): the flash_mla fp8 kernel applies
    ``2^floor(log2(s))`` — an arbitrary float scale is floored and silently
    shrinks the dequantized values (measured 0.648x systematic deviation);
    a power-of-two scale is applied exactly. Rounding UP keeps
    ``|q| = |v|/s <= 448`` in range.
    """
    if latent_bf16.ndim != 2 or latent_bf16.shape[-1] != _NOPE_DIM + _ROPE_DIM:
        raise ValueError(
            f"latent_bf16 must be [T, {_NOPE_DIM + _ROPE_DIM}], got {tuple(latent_bf16.shape)}"
        )
    nope = latent_bf16[..., :_NOPE_DIM].float()
    rope = latent_bf16[..., _NOPE_DIM:].contiguous()
    T = latent_bf16.shape[0]
    out = torch.empty(T, _ENTRY_BYTES, device=latent_bf16.device, dtype=torch.uint8)
    scales = torch.empty(T, 4, device=latent_bf16.device, dtype=torch.float32)
    for i in range(4):
        seg = nope[:, i * 128 : (i + 1) * 128]
        amax = seg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
        s = torch.exp2(torch.ceil(torch.log2(amax / 448.0)))
        s = torch.maximum(s, torch.full_like(s, 2.0**-40))
        scales[:, i] = s.squeeze(-1)
        q = (seg / s).clamp(-448, 448).to(torch.float8_e4m3fn)
        out[:, i * 128 : (i + 1) * 128].copy_(q.view(torch.uint8))
    out[:, _NOPE_DIM : _NOPE_DIM + 16].copy_(scales.view(torch.uint8))
    out[:, _NOPE_DIM + 16 :].copy_(rope.view(torch.uint16).view(torch.uint8))
    return out


def unpack_d_kv_fp8(packed: torch.Tensor) -> torch.Tensor:
    """Inverse of :func:`pack_d_kv_fp8`: ``[T, 656]`` uint8 -> ``[T, 576]`` bf16.

    Reference-path dequantization (the eager einsum path); the fused decode
    reads the packed pool directly via flash_mla_with_kvcache.
    """
    if (
        packed.ndim != 2
        or packed.shape[-1] != _ENTRY_BYTES
        or packed.dtype
        not in (
            torch.uint8,
            torch.float8_e4m3fn,
        )
    ):
        raise ValueError(
            f"packed must be [T, {_ENTRY_BYTES}] uint8/e4m3, got {packed.dtype}/{tuple(packed.shape)}"
        )
    u8 = packed.view(torch.uint8) if packed.dtype != torch.uint8 else packed
    nope_q = u8[:, :512].view(torch.float8_e4m3fn).float()
    scales = u8[:, 512:528].view(torch.float32).float()
    rope = u8[:, 528:656].view(torch.bfloat16)
    nope = torch.empty_like(nope_q)
    for i in range(4):
        nope[:, i * 128 : (i + 1) * 128] = (
            nope_q[:, i * 128 : (i + 1) * 128] * scales[:, i : i + 1]
        )
    return torch.cat([nope.to(torch.bfloat16), rope], dim=-1)


def d_kv_pool_is_fp8(pool_view: Optional[torch.Tensor]) -> bool:
    """True when the D-layer pool view carries the 656 B FP8 container."""
    return (
        pool_view is not None
        and pool_view.dim() >= 2
        and pool_view.shape[-1] == _ENTRY_BYTES
        and pool_view.dtype in (torch.uint8, torch.float8_e4m3fn)
    )


def _meta_compatible(
    meta: object,
    device: Optional[torch.device],
    page_block_size: Optional[int],
) -> bool:
    try:
        if not meta.have_initialized:
            return True
    except AttributeError:
        return True
    if device is not None:
        try:
            tsm = meta.tile_scheduler_metadata
            if tsm is not None and tsm.device != device:
                return False
        except AttributeError:
            pass
    if page_block_size is not None:
        try:
            cfg = meta.config
            if cfg is not None and cfg.page_block_size != int(page_block_size):
                return False
        except AttributeError:
            pass
    return True


def _sched_meta(
    q_shape: Tuple[int, ...],
    topk: int,
    *,
    cache_entry: bool = True,
    device: Optional[torch.device] = None,
    page_block_size: Optional[int] = None,
):
    num_q_tokens = int(q_shape[0]) * int(q_shape[1])
    if (not cache_entry) or num_q_tokens > _SCHED_META_MAX_CACHE_ROWS:
        return get_mla_metadata(
            cache_seqlens=None,
            num_q_tokens_per_head_k=num_q_tokens * int(q_shape[2]),
            topk=topk,
            num_heads_q=q_shape[2],
            num_heads_k=1,
            is_fp8_kvcache=True,
        )[0]
    key = (tuple(q_shape), topk)
    meta = _SCHED_META_CACHE[key] if key in _SCHED_META_CACHE else None
    if meta is not None:
        if _meta_compatible(meta, device, page_block_size):
            _SCHED_META_CACHE.move_to_end(key)
            return meta
        return get_mla_metadata(
            cache_seqlens=None,
            num_q_tokens_per_head_k=num_q_tokens * int(q_shape[2]),
            topk=topk,
            num_heads_q=q_shape[2],
            num_heads_k=1,
            is_fp8_kvcache=True,
        )[0]
    # The stub accepts cache_seqlens=None / per-head-k token counts; the
    # first kernel invocation initializes the real tile scheduler.
    meta = get_mla_metadata(
        cache_seqlens=None,
        num_q_tokens_per_head_k=num_q_tokens * int(q_shape[2]),
        topk=topk,
        num_heads_q=q_shape[2],
        num_heads_k=1,
        is_fp8_kvcache=True,
    )[0]
    _SCHED_META_CACHE[key] = meta
    if len(_SCHED_META_CACHE) > _SCHED_META_CACHE_MAX:
        _SCHED_META_CACHE.popitem(last=False)
    return meta


def prewarm_sched_meta(
    batch_size: int,
    q_len: int,
    num_heads: int,
    topk: int,
    device: torch.device,
    *,
    page_size: int = 64,
) -> None:
    """Initialize the flash_mla tile-scheduler metadata OUTSIDE graph capture.

    The first ``flash_mla_with_kvcache`` call initializes the scheduler (a
    host-visible ``num_splits`` round-trip — a stream sync that is ILLEGAL
    during CUDA graph capture and aborts the backend). ``prepare_fmha_impl``
    (the engine's pre-capture hook) calls this with the capture shapes so the
    graph replay's first call reuses the cached, already-initialized meta
    keyed on ``((batch_size * q_len, 1, num_heads), k_pad64)`` matching
    :func:`ernie_d_fp8_sparse_decode`.
    """
    if not _FLASH_MLA_FP8_AVAILABLE or is_sm12x(device):
        return
    total_q = max(int(batch_size) * max(int(q_len), 1), 1)
    k_pad64 = max(((int(topk) + 63) // 64) * 64, 64)
    pg = max(int(page_size), 64)
    q_shape = (total_q, 1, int(num_heads))
    key = (q_shape, k_pad64)
    existing = _SCHED_META_CACHE[key] if key in _SCHED_META_CACHE else None
    if existing is not None:
        try:
            if existing.have_initialized and _meta_compatible(existing, device, pg):
                _SCHED_META_CACHE.move_to_end(key)
                return
        except AttributeError:
            pass
    meta = _sched_meta(
        q_shape, k_pad64, cache_entry=True, device=device, page_block_size=pg
    )
    try:
        q = torch.zeros(
            (total_q, 1, int(num_heads), 576), dtype=torch.bfloat16, device=device
        )
        nb = max(1, (k_pad64 + pg - 1) // pg)
        k_cache = torch.zeros(
            (nb, pg, 1, _ENTRY_BYTES), dtype=torch.float8_e4m3fn, device=device
        )
        idx = torch.zeros((total_q, 1, k_pad64), dtype=torch.int32, device=device)
        _ensure_l2_persist_configured()
        flash_mla_with_kvcache(
            q=q,
            k_cache=k_cache,
            block_table=None,
            cache_seqlens=None,
            head_dim_v=512,
            tile_scheduler_metadata=meta,
            num_splits=None,
            softmax_scale=576**-0.5,
            causal=False,
            is_fp8_kvcache=True,
            indices=idx,
            attn_sink=None,
        )
        torch.cuda.synchronize(device)
    except Exception:
        _SCHED_META_CACHE.pop(key, None)
        raise


def ernie_d_fp8_sparse_decode(
    q_abs_bf16: torch.Tensor,
    kv_packed: torch.Tensor,
    indices: torch.Tensor,
    page_size: int,
    attn_sink: Optional[torch.Tensor] = None,
    topk_length: Optional[torch.Tensor] = None,
    sm_scale: Optional[float] = None,
    out: Optional[torch.Tensor] = None,
    *,
    step_sched_cache: Optional[Dict[Tuple[int, ...], Any]] = None,
    step_sched_tag: Tuple[int, ...] = (),
) -> torch.Tensor:
    """D-layer absorbed-MLA sparse attention over the packed FP8 d_kv pool.

    Args:
        q_abs_bf16: ``[T, H, 576]`` (flat, one row per query token) or
            ``[B, q_len, H, 576]`` bf16 absorbed queries.
        kv_packed: ``[num_tokens, 656]`` / ``[num_blocks, page, 656]`` uint8 —
            the d_kv FP8 container written by ``concat_and_cache_mla``.
        indices: ``[T, 1, topk]`` (flat, h_kv=1) or ``[B, q_len, topk]``
            int32 sparse indices (flat token positions; -1/>=num_tokens skip).
        page_size: physical pool block size (tokens per block).
        attn_sink: optional ``[H]`` fp32 per-head sink (ERNIE softmax offset).
        topk_length: optional ``[T]``/``[B]`` int32 live prefix per query.
        sm_scale: defaults to ``576 ** -0.5`` (the D-layer contract).
        out: optional ``[T, H, 512]`` bf16 output buffer.

    Returns:
        ``[T, H, 512]`` bf16 attention output.
    """
    _ensure_l2_persist_configured()
    if q_abs_bf16.dim() == 3:
        total_t = int(q_abs_bf16.shape[0])
        if total_t > _FP8_DECODE_MAX_Q_CHUNK:
            out_buf = (
                out
                if out is not None
                else torch.empty(
                    (total_t, int(q_abs_bf16.shape[1]), 512),
                    dtype=q_abs_bf16.dtype,
                    device=q_abs_bf16.device,
                )
            )
            for s in range(0, total_t, _FP8_DECODE_MAX_Q_CHUNK):
                e = min(s + _FP8_DECODE_MAX_Q_CHUNK, total_t)
                ernie_d_fp8_sparse_decode(
                    q_abs_bf16[s:e],
                    kv_packed,
                    indices[s:e],
                    page_size,
                    attn_sink=attn_sink,
                    topk_length=topk_length[s:e] if topk_length is not None else None,
                    sm_scale=sm_scale,
                    out=out_buf[s:e],
                    step_sched_cache=step_sched_cache,
                    step_sched_tag=step_sched_tag,
                )
            return out_buf
        q = q_abs_bf16.unsqueeze(1)  # [T, H, 576] -> [B=T, 1, H, 576]
    elif q_abs_bf16.dim() == 4:
        q = q_abs_bf16
    else:
        raise ValueError(
            f"q_abs_bf16 must be [T, H, 576] or [B, q_len, H, 576], got {tuple(q_abs_bf16.shape)}"
        )

    if kv_packed.dim() == 2:
        if kv_packed.shape[0] % page_size != 0:
            raise ValueError(
                f"flat kv_packed token count {kv_packed.shape[0]} not divisible by page_size {page_size}"
            )
        kv_3d = kv_packed.view(-1, page_size, _ENTRY_BYTES)
    elif kv_packed.dim() == 3:
        kv_3d = kv_packed
    else:
        raise ValueError(f"kv_packed must be 2D or 3D, got {tuple(kv_packed.shape)}")
    if kv_3d.shape[-1] != _ENTRY_BYTES or kv_3d.dtype not in (
        torch.uint8,
        torch.float8_e4m3fn,
    ):
        raise ValueError(
            f"kv_packed must be uint8/e4m3 with last dim {_ENTRY_BYTES}, got "
            f"{kv_3d.dtype}/{tuple(kv_3d.shape)}"
        )

    # FlashMLA k_cache: [num_blocks, page, num_heads_k=1, 656] e4m3.
    k_cache = kv_3d.unsqueeze(2)
    if k_cache.dtype == torch.uint8:
        k_cache = k_cache.view(torch.float8_e4m3fn)

    if indices.dim() == 3:  # [T, 1, topk] -> [B=T, 1, topk]
        idx = indices
    elif indices.dim() == 4:
        idx = indices.squeeze(2)
    else:
        raise ValueError(f"indices must be 3D or 4D, got {tuple(indices.shape)}")
    if idx.dtype != torch.int32:
        idx = idx.to(torch.int32)
    if not idx.is_contiguous():
        idx = idx.contiguous()

    topk_len = None
    if topk_length is not None:
        topk_len = (
            topk_length
            if (topk_length.dtype == torch.int32 and topk_length.is_contiguous())
            else topk_length.to(torch.int32).contiguous()
        )

    B, q_len, H, D = q.shape
    # The sm90 flash_mla fp8 sparse kernel asserts topk_length == nullptr
    # (splitkv_mla.cuh:701 — no variable-length top-k support). On sm90 we
    # pass the full padded topk: the -1 invalid entries get zero attention
    # weight in the softmax, so the result is identical, just less efficient.
    if q.device.type == "cuda" and is_sm90(q.device):
        topk_len = None
    # FlashMLA builds and freezes the tile schedule inside sched_meta on its
    # first call, keyed on the exact topk_length VALUES (flash_mla_interface.py:80),
    # and reusing a prewarmed topk_length=None or warmup schedule across varying
    # replay topk_length values causes stale scheduling / IMA under CUDA Graph
    # replay. Only fixed topk_length=None invocations may share _SCHED_META_CACHE;
    # when topk_length is provided, return a fresh FlashMLASchedMeta so
    # sparse_decode_fwd runs get_mla_metadata_kernel on GPU (including inside
    # captured CUDA graphs so each replay recomputes its schedule cleanly).
    capturing = bool(q.is_cuda and torch.cuda.is_current_stream_capturing())
    if topk_len is not None and step_sched_cache is not None and not capturing:
        s_key = (
            B,
            q_len,
            H,
            int(idx.shape[-1]),
            int(k_cache.shape[1]),
            int(topk_len.data_ptr()),
            *step_sched_tag,
        )
        if s_key not in step_sched_cache:
            step_sched_cache[s_key] = _sched_meta(
                (B, q_len, H),
                idx.shape[-1],
                cache_entry=False,
                device=q.device,
                page_block_size=int(k_cache.shape[1]),
            )
        meta = step_sched_cache[s_key]
    else:
        meta = _sched_meta(
            (B, q_len, H),
            idx.shape[-1],
            cache_entry=(topk_len is None),
            device=q.device,
            page_block_size=int(k_cache.shape[1]),
        )
    q_c = q if q.is_contiguous() else q.contiguous()
    _ensure_l2_persist_configured()
    attn_out, _ = flash_mla_with_kvcache(
        q=q_c,
        k_cache=k_cache,
        block_table=None,
        cache_seqlens=None,
        head_dim_v=512,
        tile_scheduler_metadata=meta,
        num_splits=None,
        softmax_scale=sm_scale if sm_scale is not None else D**-0.5,
        causal=False,
        is_fp8_kvcache=True,
        indices=idx,
        attn_sink=attn_sink,
        topk_length=topk_len,
    )
    result = attn_out.view(B * q_len, H, 512)
    if out is not None:
        out.copy_(result)
        return out
    return result
