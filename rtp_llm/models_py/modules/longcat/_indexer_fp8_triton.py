"""LongCat-2.5 FP8 DSA indexer kernels on DeepGEMM (sm90+).

Ports the production FP8 MQA-logits indexer pattern (vLLM/SGLang Engram +
DSv4 IndexerFP8) to LongCat's semantics:

- K path: RMSNorm + interleaved RoPE in bf16 (``fused_indexer_q_k_norm_rope``),
  then per-token FP8 quantization into the packed 132B/token cache (128 FP8 +
  4B fp32 scale) via the shared DSV4 ``quantize_indexer_k`` kernel.
- Q path: per-(token, head) FP8 quantization with the Q scale folded into the
  head-gate weights (``indexer_q_fp8_quant_fold``), reusing the DSV4 kernel.
- Score: ``deep_gemm.fp8_paged_mqa_logits`` (decode / target-verify /
  CUDA-graph) and ``deep_gemm.fp8_mqa_logits`` (ragged prefill), computing
  ``sum_h w_fold[h] * relu(q . k)`` with ReLU built in.
- Window semantics (causal mask, init/local forced +inf) are reapplied after
  the logits with a Triton mask kernel, then :func:`select_indexer_topk` runs.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
import triton
import triton.language as tl

from rtp_llm.models_py.modules.dsv4.fp8._indexer_q_quant_triton import (
    indexer_q_fp8_quant_fold as _dsv4_q_fp8_quant_fold,
)
from rtp_llm.models_py.modules.dsv4.fp8._indexer_quant_triton import (
    quantize_indexer_k as _dsv4_quantize_indexer_k,
)
from rtp_llm.models_py.modules.longcat._indexer_common_triton import (
    _get_fast_topk_v2,
    fused_indexer_q_k_norm_rope,
    select_indexer_topk,
)

FP8_E4M3_MAX = 448.0
INDEXER_HEAD_DIM = 128
INDEXER_ENTRY_BYTES = 132  # 128 FP8 + 4B fp32 scale per token
_FP8_INDEXER_HEAD_NUMS = (8, 16, 32, 64)
_DEEP_GEMM_BLOCK_CHOICES = (128, 64, 32)

try:
    import deep_gemm as _deep_gemm

    _ = (
        _deep_gemm.fp8_mqa_logits,
        _deep_gemm.fp8_paged_mqa_logits,
        _deep_gemm.get_paged_mqa_logits_metadata,
    )

    _HAS_DEEP_GEMM = True
except (ImportError, AttributeError):  # pragma: no cover - deep_gemm wheel missing
    _deep_gemm = None
    _HAS_DEEP_GEMM = False


_AVAIL_CACHE: Optional[bool] = None


def indexer_fp8_available(device: Optional[torch.device] = None) -> bool:
    """True when the FP8 indexer route can run (deep_gemm + sm90+).

    On by default wherever the hardware/software stack supports it; the bf16
    class remains the exact fallback for unsupported shapes.
    """
    global _AVAIL_CACHE
    if _AVAIL_CACHE is not None:
        return _AVAIL_CACHE
    ok = False
    if _HAS_DEEP_GEMM:
        try:
            if torch.cuda.is_available():
                dev = device or torch.cuda.current_device()
                major, _ = torch.cuda.get_device_capability(dev)
                ok = major >= 9
        except Exception:
            ok = False
    _AVAIL_CACHE = ok
    return ok


def use_fp8_indexer(attn_config) -> bool:
    """Unified FP8 indexer check shared by KV-cache spec building and attention."""
    return (
        indexer_fp8_available()
        and int(attn_config.indexer_head_dim or 0) == INDEXER_HEAD_DIM
        and int(attn_config.indexer_head_num or 0) in _FP8_INDEXER_HEAD_NUMS
    )


def indexer_sub_block_size(engine_block_size: int) -> int:
    """DeepGEMM grouping unit for the FP8 cache (must divide engine blocks)."""
    for choice in _DEEP_GEMM_BLOCK_CHOICES:
        if engine_block_size % choice == 0:
            return choice
    raise ValueError(
        f"indexer cache block_size {engine_block_size} not divisible by any "
        f"of {_DEEP_GEMM_BLOCK_CHOICES}"
    )


def packed_kv_view(kv_cache) -> torch.Tensor:
    """View the opaque indexer KV pool as sub-block-grouped uint8 rows.

    Returns ``[num_sub_blocks, sub_bs, 132]``: each sub-block holds the
    DeepGEMM layout ``[K rows (sub_bs*128B) || scales (sub_bs*4B)]``.
    """
    base = kv_cache.kv_cache_base
    engine_bs = int(kv_cache.seq_size_per_block)
    sub_bs = indexer_sub_block_size(engine_bs)
    return base.view(torch.uint8).view(-1, sub_bs, INDEXER_ENTRY_BYTES)


# ---------------------------------------------------------------------------
# Q / K quantization helpers
# ---------------------------------------------------------------------------


def quantize_q_fold(
    q_bf16: torch.Tensor,  # [T, H, D] bf16 (post norm+RoPE)
    weights: torch.Tensor,  # [T, H] fp32/bf16 head-gate weights
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-(token, head) FP8 quant of Q with the Q scale folded into weights.

    Returns ``(q_fp8 [T, H, D] float8_e4m3fn, w_fold [T, H] fp32)``.
    """
    assert q_bf16.dim() == 3 and q_bf16.shape[-1] == INDEXER_HEAD_DIM
    assert q_bf16.is_cuda and q_bf16.dtype == torch.bfloat16
    q_fp8, w_fold = _dsv4_q_fp8_quant_fold(
        q_bf16.unsqueeze(0).contiguous(),
        weights.unsqueeze(0).contiguous(),
    )
    return q_fp8.squeeze(0), w_fold.squeeze(0)


@triton.jit(do_not_specialize=["T"])
def _quantize_k_rows_kernel(
    k_ptr,  # [T, D] bf16/fp16/fp32
    out_fp8_ptr,  # [T, D] float8_e4m3fn
    out_scale_ptr,  # [T] fp32
    T,
    stride_kt,
    stride_ot,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    FP8_MAX: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    r_mask = rows < T
    d_offs = tl.arange(0, D)

    k_f32 = tl.load(
        k_ptr + rows[:, None] * stride_kt + d_offs[None, :],
        mask=r_mask[:, None],
        other=0.0,
    ).to(tl.float32)

    amax = tl.max(tl.abs(k_f32), axis=1)
    scale = tl.maximum(amax / FP8_MAX, 1e-12)
    q_f32 = tl.minimum(tl.maximum(k_f32 / scale[:, None], -FP8_MAX), FP8_MAX)
    q_fp8 = q_f32.to(tl.float8e4nv)

    tl.store(
        out_fp8_ptr + rows[:, None] * stride_ot + d_offs[None, :],
        q_fp8,
        mask=r_mask[:, None],
    )
    tl.store(out_scale_ptr + rows, scale, mask=r_mask)


def _eager_quantize_k_rows(
    k_bf16: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    k_f = k_bf16.float()
    amax = k_f.abs().amax(dim=-1)
    scale = (amax / FP8_E4M3_MAX).clamp(min=1e-12)
    k_fp8 = (
        (k_f / scale.unsqueeze(-1))
        .clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX)
        .to(torch.float8_e4m3fn)
    )
    return k_fp8, scale


def quantize_k_rows(
    k_bf16: torch.Tensor,  # [T, D] bf16 (post norm+RoPE)
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Single-pass per-token FP8 quant of standalone K rows (ragged prefill path).

    Fuses cast -> absmax -> scale -> divide/clamp -> FP8 cast into one Triton
    kernel. Returns ``(k_fp8 [T, D] float8_e4m3fn, k_scale [T] fp32)``.
    """
    assert k_bf16.dim() == 2 and k_bf16.shape[-1] == INDEXER_HEAD_DIM
    t_rows = int(k_bf16.shape[0])
    if t_rows == 0:
        return (
            torch.empty(
                (0, INDEXER_HEAD_DIM), device=k_bf16.device, dtype=torch.float8_e4m3fn
            ),
            torch.empty((0,), device=k_bf16.device, dtype=torch.float32),
        )
    if (
        not k_bf16.is_cuda
        or k_bf16.stride(-1) != 1
        or k_bf16.dtype not in (torch.bfloat16, torch.float16, torch.float32)
    ):
        return _eager_quantize_k_rows(k_bf16)

    out_fp8 = torch.empty(
        (t_rows, INDEXER_HEAD_DIM), device=k_bf16.device, dtype=torch.float8_e4m3fn
    )
    out_scale = torch.empty((t_rows,), device=k_bf16.device, dtype=torch.float32)
    block_m = 16
    grid = (triton.cdiv(t_rows, block_m),)
    _quantize_k_rows_kernel[grid](
        k_bf16,
        out_fp8,
        out_scale,
        t_rows,
        k_bf16.stride(0),
        out_fp8.stride(0),
        D=INDEXER_HEAD_DIM,
        BLOCK_M=block_m,
        FP8_MAX=FP8_E4M3_MAX,
        num_warps=4,
    )
    return out_fp8, out_scale


@triton.jit(
    do_not_specialize=[
        "total_kv_len",
        "num_reqs",
        "max_num_blocks",
        "stride_bt_r",
        "engine_block_size",
        "reps",
    ]
)
def _gather_full_k_fp8_kernel(
    packed_ptr,  # uint8 ptr to [num_sub, sub_bs, 132]
    block_table_ptr,  # [B, max_num_blocks] int32/int64
    cu_kv_ptr,  # [B+1] int32/int64
    out_k_ptr,  # uint8 ptr to [total_kv_len, 128]
    out_scale_ptr,  # fp32 ptr to [total_kv_len]
    total_kv_len,
    num_reqs,
    max_num_blocks,
    stride_bt_r,
    engine_block_size,
    reps,
    SUB_BS: tl.constexpr,
    D: tl.constexpr,
    ENTRY_BYTES: tl.constexpr,
):
    tok_idx = tl.program_id(0).to(tl.int32)
    if tok_idx >= total_kv_len:
        return

    # Binary search: smallest r in [0, num_reqs - 1] with cu_kv[r + 1] > tok_idx.
    lo = 0
    hi = num_reqs - 1
    while lo < hi:
        mid = (lo + hi) >> 1
        end_val = tl.load(cu_kv_ptr + mid + 1).to(tl.int32)
        if end_val <= tok_idx:
            lo = mid + 1
        else:
            hi = mid
    req_id = lo

    req_start = tl.load(cu_kv_ptr + req_id).to(tl.int32)
    local_pos = tok_idx - req_start
    eng_blk_col = local_pos // engine_block_size
    eng_off = local_pos - eng_blk_col * engine_block_size

    d_off = tl.arange(0, D)
    out_k_row = out_k_ptr + tok_idx.to(tl.int64) * D + d_off
    if eng_blk_col < 0 or eng_blk_col >= max_num_blocks:
        tl.store(out_k_row, tl.zeros([D], dtype=tl.uint8))
        tl.store(out_scale_ptr + tok_idx.to(tl.int64), 1e-12)
        return

    eng_blk = tl.load(
        block_table_ptr + req_id.to(tl.int64) * stride_bt_r + eng_blk_col
    ).to(tl.int64)
    if eng_blk < 0:
        tl.store(out_k_row, tl.zeros([D], dtype=tl.uint8))
        tl.store(out_scale_ptr + tok_idx.to(tl.int64), 1e-12)
        return

    sub_in_eng = eng_off // SUB_BS
    off = eng_off - sub_in_eng * SUB_BS
    sub_id = eng_blk * reps + sub_in_eng
    block_base = packed_ptr + sub_id * (SUB_BS * ENTRY_BYTES)

    k_bytes = tl.load(block_base + off.to(tl.int64) * D + d_off)
    tl.store(out_k_row, k_bytes)

    scale_ptr = (block_base + SUB_BS * D + off.to(tl.int64) * 4).to(
        tl.pointer_type(tl.float32)
    )
    scale_val = tl.load(scale_ptr)
    tl.store(out_scale_ptr + tok_idx.to(tl.int64), scale_val)


def _eager_gather_full_k_fp8(
    packed_view: torch.Tensor,
    block_table: torch.Tensor,
    cu_kv_seqlens: torch.Tensor,
    total_kv_len: int,
    engine_block_size: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if total_kv_len == 0:
        return (
            packed_view.new_empty((0, INDEXER_HEAD_DIM), dtype=torch.float8_e4m3fn),
            packed_view.new_empty((0,), dtype=torch.float32),
        )
    device = packed_view.device
    sub_bs = int(packed_view.shape[1])
    entry = int(packed_view.shape[-1])
    tok_idx = torch.arange(total_kv_len, device=device, dtype=torch.int64)
    req_ids = torch.searchsorted(cu_kv_seqlens[1:].contiguous(), tok_idx, right=True)
    local_pos = tok_idx - cu_kv_seqlens[req_ids].to(torch.int64)
    reps = max(1, engine_block_size // sub_bs)
    eng_blk = block_table[req_ids, local_pos // engine_block_size].to(torch.int64)
    eng_off = local_pos % engine_block_size
    sub_id = eng_blk * reps + eng_off // sub_bs
    off = eng_off % sub_bs
    base = (sub_id * sub_bs * entry).unsqueeze(1)
    flat = packed_view.view(-1)
    d128 = torch.arange(INDEXER_HEAD_DIM, device=device, dtype=torch.int64)
    k_fp8 = flat[base + off.unsqueeze(1) * INDEXER_HEAD_DIM + d128].view(
        torch.float8_e4m3fn
    )
    sc_base = (sub_id * sub_bs * entry + sub_bs * INDEXER_HEAD_DIM + off * 4).unsqueeze(
        1
    )
    d4 = torch.arange(4, device=device, dtype=torch.int64)
    k_scale = flat[sc_base + d4].view(torch.float32).squeeze(-1)
    return k_fp8, k_scale


def gather_full_k_fp8(
    packed_view: torch.Tensor,  # [num_sub, sub_bs, 132] uint8
    block_table: torch.Tensor,  # [B, max_num_blocks] int32/int64
    cu_kv_seqlens: torch.Tensor,  # [B+1] int32/int64
    total_kv_len: int,
    engine_block_size: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Coalesced Triton gather of ``(k_fp8 [T, 128], k_scale [T])`` from packed cache.

    Replaces the multi-kernel int64 index-table gather with a single CUDA-graph-safe
    Triton kernel using int32 token/request indices and int64 byte offsets.
    """
    if total_kv_len == 0:
        return (
            packed_view.new_empty((0, INDEXER_HEAD_DIM), dtype=torch.float8_e4m3fn),
            packed_view.new_empty((0,), dtype=torch.float32),
        )
    sub_bs = int(packed_view.shape[1])
    entry = int(packed_view.shape[-1])
    num_reqs = int(cu_kv_seqlens.numel()) - 1
    if (
        not packed_view.is_cuda
        or not block_table.is_cuda
        or not cu_kv_seqlens.is_cuda
        or not packed_view.is_contiguous()
        or entry != INDEXER_ENTRY_BYTES
        or block_table.stride(-1) != 1
        or num_reqs <= 0
    ):
        return _eager_gather_full_k_fp8(
            packed_view, block_table, cu_kv_seqlens, total_kv_len, engine_block_size
        )

    device = packed_view.device
    cu_contig = cu_kv_seqlens.contiguous()
    reps = max(1, int(engine_block_size) // sub_bs)
    max_num_blocks = int(block_table.shape[1])
    out_k_u8 = torch.empty(
        (total_kv_len, INDEXER_HEAD_DIM), device=device, dtype=torch.uint8
    )
    out_scale = torch.empty((total_kv_len,), device=device, dtype=torch.float32)

    _gather_full_k_fp8_kernel[(total_kv_len,)](
        packed_view,
        block_table,
        cu_contig,
        out_k_u8,
        out_scale,
        total_kv_len,
        num_reqs,
        max_num_blocks,
        block_table.stride(0),
        int(engine_block_size),
        reps,
        SUB_BS=sub_bs,
        D=INDEXER_HEAD_DIM,
        ENTRY_BYTES=INDEXER_ENTRY_BYTES,
        num_warps=2,
    )
    return out_k_u8.view(torch.float8_e4m3fn), out_scale


def quantize_k_into_cache(
    k_bf16: torch.Tensor,  # [T, D] bf16 contiguous (post norm+RoPE)
    slot_mapping: torch.Tensor,
    packed_cache: torch.Tensor,  # [num_blocks, block_size, 132] uint8
) -> None:
    """Write per-token FP8 K rows into the packed cache at ``slot_mapping``."""
    _dsv4_quantize_indexer_k(k_bf16.contiguous(), slot_mapping, packed_cache)


# ---------------------------------------------------------------------------
# Super-fused Q/K norm + interleaved RoPE + FP8 quant + cache write + Q fold
# ---------------------------------------------------------------------------


@triton.jit(
    do_not_specialize=[
        "t_q",
        "t_k",
        "max_pos",
        "num_sub_blocks",
        "stride_qt",
        "stride_kt",
        "stride_wt",
        "stride_qft",
        "stride_wft",
        "stride_kct",
    ]
)
def _fused_indexer_qk_norm_rope_fp8_kernel(
    q_ptr,  # [T_q, H, 128] bf16
    k_ptr,  # [T_k, 128] bf16
    k_norm_w_ptr,  # [128] bf16/fp32
    cos_sin_ptr,  # [max_pos+1, 64] fp32/bf16
    q_pos_ptr,  # [T_q] int32/int64
    k_pos_ptr,  # [T_k] int32/int64
    w_ptr,  # [T_q, H] fp32/bf16
    slot_ptr,  # [T_k] int32/int64
    q_fp8_ptr,  # [T_q, H, 128] uint8 view of float8_e4m3fn
    w_fold_ptr,  # [T_q, H] fp32
    cache_ptr,  # [num_sub, sub_bs, 132] uint8
    k_contig_fp8_ptr,  # [T_k, 128] uint8 view of float8_e4m3fn
    k_contig_sc_ptr,  # [T_k] fp32
    t_q,
    t_k,
    max_pos,
    num_sub_blocks,
    stride_qt,
    stride_qh: tl.constexpr,
    stride_kt,
    stride_cs: tl.constexpr,
    stride_wt,
    stride_wh: tl.constexpr,
    stride_qft,
    stride_qfh: tl.constexpr,
    stride_wft,
    stride_wfh: tl.constexpr,
    stride_kct,
    sub_bs: tl.constexpr,
    cache_stride_b: tl.constexpr,
    eps,
    num_heads: tl.constexpr,
    HEADS_PER_CTA: tl.constexpr,
    FP8_MAX: tl.constexpr,
    HAS_Q: tl.constexpr,
    WRITE_CACHE: tl.constexpr,
    WRITE_CONTIG_K: tl.constexpr,
    HAS_W_TRIPLET: tl.constexpr,
):
    tok_idx = tl.program_id(0).to(tl.int64)
    blk_h = tl.program_id(1).to(tl.int64)
    num_q_blks: tl.constexpr = num_heads // HEADS_PER_CTA

    d_off = tl.arange(0, 128)
    pair_offs = tl.arange(0, 64)
    rope_mask = pair_offs < 32

    if HAS_Q and blk_h < num_q_blks:
        if tok_idx >= t_q:
            return
        pos_raw = tl.load(q_pos_ptr + tok_idx).to(tl.int64)
        pos = tl.minimum(tl.maximum(pos_raw, 0), max_pos)
        cs_base = cos_sin_ptr + pos * stride_cs
        cos_v = tl.load(cs_base + pair_offs, mask=rope_mask, other=1.0).to(tl.float32)
        sin_v = tl.load(cs_base + 32 + pair_offs, mask=rope_mask, other=0.0).to(
            tl.float32
        )

        h0 = blk_h * HEADS_PER_CTA
        h_offs = h0 + tl.arange(0, HEADS_PER_CTA)
        q_ptrs = (
            q_ptr + tok_idx * stride_qt + h_offs[:, None] * stride_qh + d_off[None, :]
        )
        q_raw = tl.load(q_ptrs)
        q_e_raw, q_o_raw = tl.split(tl.reshape(q_raw, (HEADS_PER_CTA, 64, 2)))
        q_e = q_e_raw.to(tl.float32)
        q_o = q_o_raw.to(tl.float32)
        # Preserve exact BF16 boundary rounding between interleaved RoPE and FP8 quant.
        rot_e = (q_e * cos_v[None, :] - q_o * sin_v[None, :]).to(tl.bfloat16)
        rot_o = (q_o * cos_v[None, :] + q_e * sin_v[None, :]).to(tl.bfloat16)
        q_128 = tl.interleave(rot_e, rot_o).to(tl.float32)

        q_absmax = tl.max(tl.abs(q_128), axis=1)
        q_scale = tl.maximum(q_absmax / FP8_MAX, 1e-12)
        q_fp8 = (q_128 / q_scale[:, None]).to(tl.float8e4nv)

        qf_ptrs = (
            q_fp8_ptr
            + tok_idx * stride_qft
            + h_offs[:, None] * stride_qfh
            + d_off[None, :]
        )
        tl.store(qf_ptrs, q_fp8.to(tl.uint8, bitcast=True))

        w_base = w_ptr + tok_idx * stride_wt + h_offs * stride_wh
        if HAS_W_TRIPLET:
            w_vals = (
                tl.load(w_base).to(tl.float32)
                + tl.load(w_base + num_heads * stride_wh).to(tl.float32)
                + tl.load(w_base + (2 * num_heads) * stride_wh).to(tl.float32)
            )
        else:
            w_vals = tl.load(w_base).to(tl.float32)
        tl.store(
            w_fold_ptr + tok_idx * stride_wft + h_offs * stride_wfh,
            w_vals * q_scale,
        )
    else:
        if tok_idx >= t_k:
            return
        pos_raw = tl.load(k_pos_ptr + tok_idx).to(tl.int64)
        pos = tl.minimum(tl.maximum(pos_raw, 0), max_pos)
        cs_base = cos_sin_ptr + pos * stride_cs
        cos_v = tl.load(cs_base + pair_offs, mask=rope_mask, other=1.0).to(tl.float32)
        sin_v = tl.load(cs_base + 32 + pair_offs, mask=rope_mask, other=0.0).to(
            tl.float32
        )

        k_raw = tl.load(k_ptr + tok_idx * stride_kt + d_off)
        w_raw = tl.load(k_norm_w_ptr + d_off).to(tl.float32)
        k_f32 = k_raw.to(tl.float32)
        rstd = tl.rsqrt(tl.sum(k_f32 * k_f32, axis=0) / 128.0 + eps)
        kn_bf16 = (k_f32 * rstd * w_raw).to(tl.bfloat16)

        kn_e, kn_o = tl.split(tl.reshape(kn_bf16, (64, 2)))
        kn_ef = kn_e.to(tl.float32)
        kn_of = kn_o.to(tl.float32)
        out_e = (kn_ef * cos_v - kn_of * sin_v).to(tl.bfloat16)
        out_o = (kn_of * cos_v + kn_ef * sin_v).to(tl.bfloat16)
        k_128 = tl.interleave(out_e, out_o).to(tl.float32)

        k_absmax = tl.max(tl.abs(k_128), axis=0)
        k_scale = tl.maximum(k_absmax / FP8_MAX, 1e-12)
        k_u8 = (k_128 / k_scale).to(tl.float8e4nv).to(tl.uint8, bitcast=True)

        if WRITE_CACHE:
            slot = tl.load(slot_ptr + tok_idx).to(tl.int64)
            if slot >= 0:
                blk = slot // sub_bs
                if blk < num_sub_blocks:
                    blk_off = slot - blk * sub_bs
                    block_base = cache_ptr + blk * cache_stride_b
                    tl.store(block_base + blk_off * 128 + d_off, k_u8)
                    scale_dst = (block_base + sub_bs * 128 + blk_off * 4).to(
                        tl.pointer_type(tl.float32)
                    )
                    tl.store(scale_dst, k_scale)

        if WRITE_CONTIG_K:
            tl.store(k_contig_fp8_ptr + tok_idx * stride_kct + d_off, k_u8)
            tl.store(k_contig_sc_ptr + tok_idx, k_scale)


def fused_indexer_qk_norm_rope_fp8_quant_cache(
    q: Optional[torch.Tensor],  # [T_q, H, 128] bf16 or None (K-only fast path)
    k: torch.Tensor,  # [T_k, 128] bf16
    k_norm_weight: torch.Tensor,  # [128]
    cos_sin_cache: torch.Tensor,  # [max_pos+1, 64]
    q_positions: Optional[torch.Tensor],  # [T_q] int32/int64 or None
    weights: Optional[torch.Tensor],  # [T_q, H] fp32/bf16 or None
    packed_cache: Optional[torch.Tensor],  # [num_sub, sub_bs, 132] uint8 or None
    slot_mapping: Optional[torch.Tensor],  # [T_k] int32/int64 or None
    *,
    eps: float = 1e-5,
    k_positions: Optional[torch.Tensor] = None,
    return_contig_k: bool = False,
    weights_triplet: Optional[torch.Tensor] = None,
) -> Tuple[
    Optional[torch.Tensor],
    Optional[torch.Tensor],
    Optional[torch.Tensor],
    Optional[torch.Tensor],
]:
    """Single-kernel Q/K RMSNorm + interleaved RoPE + FP8 quant + cache write + Q scale fold.

    Replaces ``positions.clamp`` + ``fused_indexer_q_k_norm_rope`` + ``slot_mapping``
    cast + ``quantize_k_into_cache`` + ``quantize_q_fold`` (+ ``quantize_k_rows``)
    with one register-resident Triton kernel, eliminating the BF16 ``q_out`` and
    ``k_out`` HBM round-trips while preserving exact BF16 boundary rounding.

    Returns ``(q_fp8, w_fold, k_fp8_or_None, k_scale_or_None)``.
    """
    has_q = q is not None and int(q.shape[0]) > 0
    t_q = int(q.shape[0]) if q is not None else 0
    num_heads = int(q.shape[1]) if q is not None else 0
    t_k = int(k.shape[0])
    k_pos_use = k_positions if k_positions is not None else q_positions

    if t_q == 0 and t_k == 0:
        q_fp8_empty = (
            torch.empty(
                (0, num_heads, INDEXER_HEAD_DIM),
                device=k.device,
                dtype=torch.float8_e4m3fn,
            )
            if q is not None
            else None
        )
        w_fold_empty = (
            torch.empty((0, num_heads), device=k.device, dtype=torch.float32)
            if q is not None
            else None
        )
        k_fp8_empty = (
            torch.empty(
                (0, INDEXER_HEAD_DIM), device=k.device, dtype=torch.float8_e4m3fn
            )
            if return_contig_k
            else None
        )
        k_sc_empty = (
            torch.empty((0,), device=k.device, dtype=torch.float32)
            if return_contig_k
            else None
        )
        return q_fp8_empty, w_fold_empty, k_fp8_empty, k_sc_empty

    has_w_triplet = weights is None and weights_triplet is not None
    w_src = weights_triplet if has_w_triplet else weights
    expected_w_cols = 3 * num_heads if has_w_triplet else num_heads
    write_cache = packed_cache is not None and slot_mapping is not None and t_k > 0
    can_triton = (
        k.is_cuda
        and k_norm_weight.is_cuda
        and cos_sin_cache.is_cuda
        and k.dtype == torch.bfloat16
        and k.dim() == 2
        and k.shape[1] == INDEXER_HEAD_DIM
        and k.stride(-1) == 1
        and k_norm_weight.shape == (INDEXER_HEAD_DIM,)
        and k_norm_weight.stride(0) == 1
        and cos_sin_cache.dim() == 2
        and cos_sin_cache.shape[1] == 64
        and cos_sin_cache.stride(-1) == 1
        and (
            t_k == 0
            or (
                k_pos_use is not None
                and k_pos_use.is_cuda
                and k_pos_use.dim() == 1
                and k_pos_use.shape[0] == t_k
                and k_pos_use.stride(0) == 1
            )
        )
        and (
            not has_q
            or (
                q is not None
                and w_src is not None
                and q_positions is not None
                and q.is_cuda
                and w_src.is_cuda
                and q_positions.is_cuda
                and q.dtype == torch.bfloat16
                and q.dim() == 3
                and q.shape[2] == INDEXER_HEAD_DIM
                and q.stride(-1) == 1
                and w_src.dim() == 2
                and w_src.shape == (t_q, expected_w_cols)
                and w_src.stride(-1) == 1
                and q_positions.dim() == 1
                and q_positions.shape[0] == t_q
                and q_positions.stride(0) == 1
                and num_heads > 0
            )
        )
        and (
            not write_cache
            or (
                packed_cache is not None
                and slot_mapping is not None
                and packed_cache.is_cuda
                and slot_mapping.is_cuda
                and packed_cache.dtype == torch.uint8
                and packed_cache.dim() == 3
                and packed_cache.shape[-1] == INDEXER_ENTRY_BYTES
                and packed_cache.is_contiguous()
                and slot_mapping.dim() == 1
                and slot_mapping.shape[0] == t_k
                and slot_mapping.stride(0) == 1
            )
        )
    )

    if not can_triton:
        max_pos = cos_sin_cache.shape[0] - 1
        q_in = (
            q if q is not None else k.new_empty((0, 0, INDEXER_HEAD_DIM), dtype=k.dtype)
        )
        q_pos_in = (
            q_positions.clamp(min=0, max=max_pos)
            if q_positions is not None
            else k.new_empty((0,), dtype=torch.int64)
        )
        k_pos_in = (
            k_pos_use.clamp(min=0, max=max_pos) if k_pos_use is not None else None
        )
        q_out, k_out = fused_indexer_q_k_norm_rope(
            q_in,
            k,
            k_norm_weight,
            cos_sin_cache,
            q_pos_in,
            eps=eps,
            k_positions=k_pos_in,
        )
        if write_cache:
            assert packed_cache is not None and slot_mapping is not None
            quantize_k_into_cache(k_out, slot_mapping, packed_cache)
        w_fb = (
            weights_triplet[:, :num_heads]
            + weights_triplet[:, num_heads : 2 * num_heads]
            + weights_triplet[:, 2 * num_heads :]
            if has_w_triplet and weights_triplet is not None
            else weights
        )
        q_fp8_fb, w_fold_fb = (
            quantize_q_fold(q_out, w_fb)
            if (has_q and w_fb is not None)
            else (
                (
                    torch.empty(
                        (0, num_heads, INDEXER_HEAD_DIM),
                        device=k.device,
                        dtype=torch.float8_e4m3fn,
                    ),
                    torch.empty((0, num_heads), device=k.device, dtype=torch.float32),
                )
                if q is not None
                else (None, None)
            )
        )
        k_fp8_fb, k_sc_fb = quantize_k_rows(k_out) if return_contig_k else (None, None)
        return q_fp8_fb, w_fold_fb, k_fp8_fb, k_sc_fb

    dev = k.device
    max_pos = int(cos_sin_cache.shape[0]) - 1

    if has_q:
        assert q is not None and w_src is not None and q_positions is not None
        q_fp8_u8 = torch.empty(
            (t_q, num_heads, INDEXER_HEAD_DIM), device=dev, dtype=torch.uint8
        )
        w_fold = torch.empty((t_q, num_heads), device=dev, dtype=torch.float32)
        if t_q > 64 and num_heads % 8 == 0:
            heads_per_cta = 8
            num_warps = 4
        elif num_heads % 4 == 0:
            heads_per_cta = 4
            num_warps = 4
        else:
            heads_per_cta = 1
            num_warps = 2
        q_ptr_arg = q
        q_pos_arg = q_positions
        w_ptr_arg = w_src
        stride_qt, stride_qh = q.stride(0), q.stride(1)
        stride_wt, stride_wh = w_src.stride(0), w_src.stride(1)
        stride_qft, stride_qfh = q_fp8_u8.stride(0), q_fp8_u8.stride(1)
        stride_wft, stride_wfh = w_fold.stride(0), w_fold.stride(1)
        grid_h = (num_heads // heads_per_cta) + (1 if t_k > 0 else 0)
    else:
        q_fp8_u8 = (
            torch.empty((0, num_heads, INDEXER_HEAD_DIM), device=dev, dtype=torch.uint8)
            if q is not None
            else None
        )
        w_fold = (
            torch.empty((0, num_heads), device=dev, dtype=torch.float32)
            if q is not None
            else None
        )
        heads_per_cta = 1
        num_warps = 4 if t_k > 0 else 2
        q_ptr_arg = k
        q_pos_arg = k_pos_use if k_pos_use is not None else k
        w_ptr_arg = k
        stride_qt, stride_qh = 0, 1
        stride_wt, stride_wh = 0, 1
        stride_qft, stride_qfh = 0, 1
        stride_wft, stride_wfh = 0, 1
        grid_h = 1

    if return_contig_k:
        k_contig_u8 = torch.empty(
            (t_k, INDEXER_HEAD_DIM), device=dev, dtype=torch.uint8
        )
        k_contig_sc = torch.empty((t_k,), device=dev, dtype=torch.float32)
        stride_kct = k_contig_u8.stride(0)
    else:
        k_contig_u8 = None
        k_contig_sc = None
        stride_kct = 0

    sub_bs = int(packed_cache.shape[1]) if write_cache else 1
    num_sub_blocks = int(packed_cache.shape[0]) if write_cache else 0
    cache_stride_b = sub_bs * INDEXER_ENTRY_BYTES
    cache_ptr_arg = packed_cache if write_cache else k
    slot_ptr_arg = slot_mapping if write_cache else k_pos_use
    qf_ptr_arg = q_fp8_u8 if q_fp8_u8 is not None else k
    wf_ptr_arg = w_fold if w_fold is not None else k
    kc_ptr_arg = k_contig_u8 if k_contig_u8 is not None else qf_ptr_arg
    ksc_ptr_arg = k_contig_sc if k_contig_sc is not None else wf_ptr_arg

    grid = (max(t_q, t_k), grid_h)
    _fused_indexer_qk_norm_rope_fp8_kernel[grid](
        q_ptr_arg,
        k,
        k_norm_weight,
        cos_sin_cache,
        q_pos_arg,
        k_pos_use if k_pos_use is not None else q_pos_arg,
        w_ptr_arg,
        slot_ptr_arg if slot_ptr_arg is not None else q_pos_arg,
        qf_ptr_arg,
        wf_ptr_arg,
        cache_ptr_arg,
        kc_ptr_arg,
        ksc_ptr_arg,
        t_q,
        t_k,
        max_pos,
        num_sub_blocks,
        stride_qt,
        stride_qh,
        k.stride(0),
        cos_sin_cache.stride(0),
        stride_wt,
        stride_wh,
        stride_qft,
        stride_qfh,
        stride_wft,
        stride_wfh,
        stride_kct,
        sub_bs=sub_bs,
        cache_stride_b=cache_stride_b,
        eps=float(eps),
        num_heads=max(num_heads, 1),
        HEADS_PER_CTA=heads_per_cta,
        FP8_MAX=FP8_E4M3_MAX,
        HAS_Q=has_q,
        WRITE_CACHE=write_cache,
        WRITE_CONTIG_K=return_contig_k and t_k > 0,
        HAS_W_TRIPLET=has_w_triplet and has_q,
        num_warps=num_warps,
    )

    q_fp8_out = q_fp8_u8.view(torch.float8_e4m3fn) if q_fp8_u8 is not None else None
    k_fp8_out = (
        k_contig_u8.view(torch.float8_e4m3fn) if k_contig_u8 is not None else None
    )
    return q_fp8_out, w_fold, k_fp8_out, k_contig_sc


# ---------------------------------------------------------------------------
# Window mask (causal + init/local forced semantics, matching the bf16 path)
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["T", "max_cols"])
def _indexer_window_mask_kernel(
    logits_ptr,  # [T, max_cols] fp32, in/out
    q_pos_ptr,  # [T] int32/int64: request-local position of each query row
    kv_len_ptr,  # [T] int32/int64: live K length for each query row
    k_off_ptr,  # [T] int32/int64: request-local position of column 0 for each row
    T,
    max_cols,
    stride_lt,
    num_init_tokens,
    num_local_tokens,
    BLOCK_C: tl.constexpr,
    HAS_K_OFF: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= T:
        return
    q_pos = tl.load(q_pos_ptr + row).to(tl.int64)
    kv_len = tl.load(kv_len_ptr + row).to(tl.int64)
    k_off = (
        tl.load(k_off_ptr + row).to(tl.int64) if HAS_K_OFF else tl.full((), 0, tl.int64)
    )

    cols = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = cols < max_cols
    val = tl.load(logits_ptr + row * stride_lt + cols, mask=mask, other=0.0)

    k_pos = k_off + cols.to(tl.int64)
    valid = (cols.to(tl.int64) < kv_len) & (k_pos <= q_pos)
    forced = valid & ((k_pos < num_init_tokens) | (k_pos > q_pos - num_local_tokens))
    # Invalid columns use a FINITE, per-column-distinct sentinel instead of
    # -inf so tie-breaking across top-k backends is deterministic and matches
    # torch's lowest-index tie rule.
    invalid_sentinel = -1048576.0 - cols.to(tl.float32)
    out = tl.where(forced, float("inf"), tl.where(valid, val, invalid_sentinel))
    tl.store(logits_ptr + row * stride_lt + cols, out, mask=mask)


def apply_indexer_window_mask(
    logits: torch.Tensor,  # [T, max_cols] fp32
    q_pos: torch.Tensor,  # [T] int32/int64
    kv_len: torch.Tensor,  # [T] int32/int64
    k_off: Optional[torch.Tensor],  # [T] int32/int64 or None (all zero)
    num_init_tokens: int,
    num_local_tokens: int,
) -> torch.Tensor:
    """Apply LongCat indexer window semantics to raw DeepGEMM logits (in-place)."""
    t, max_cols = logits.shape
    if t == 0 or max_cols == 0:
        return logits
    dev = logits.device
    int_dtypes = (torch.int32, torch.int64)
    q_pos_t = (
        q_pos
        if (q_pos.device == dev and q_pos.dtype in int_dtypes and q_pos.is_contiguous())
        else q_pos.to(device=dev, dtype=torch.int32).contiguous()
    )
    kv_len_t = (
        kv_len
        if (
            kv_len.device == dev
            and kv_len.dtype in int_dtypes
            and kv_len.is_contiguous()
        )
        else kv_len.to(device=dev, dtype=torch.int32).contiguous()
    )
    has_k_off = k_off is not None
    if has_k_off:
        assert k_off is not None
        k_off_t = (
            k_off
            if (
                k_off.device == dev
                and k_off.dtype in int_dtypes
                and k_off.is_contiguous()
            )
            else k_off.to(device=dev, dtype=torch.int32).contiguous()
        )
    else:
        k_off_t = q_pos_t
    block_c = min(1024, max(256, triton.next_power_of_2(max_cols)))
    grid = (t, triton.cdiv(max_cols, block_c))
    _indexer_window_mask_kernel[grid](
        logits,
        q_pos_t,
        kv_len_t,
        k_off_t,
        t,
        max_cols,
        logits.stride(0),
        num_init_tokens,
        num_local_tokens,
        BLOCK_C=block_c,
        HAS_K_OFF=has_k_off,
        num_warps=8 if block_c >= 1024 else 4,
    )
    return logits


def _row_window_metadata(
    kv_lens: torch.Tensor,  # [B] live K length per request
    cu_seqlens_q: Optional[torch.Tensor],  # [B+1] or None (decode: 1 row/req)
    t_rows: Optional[int] = None,  # total query rows (from tensor shape)
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-row ``(req_id, q_pos, kv_len, row_in_req, is_pad)`` (CUDA-graph safe)."""
    dev = kv_lens.device
    kv = kv_lens.to(device=dev, dtype=torch.int32)
    if cu_seqlens_q is None:
        req = torch.arange(kv.shape[0], device=dev, dtype=torch.int32)
        q_pos = kv - 1
        is_pad = torch.zeros(kv.shape[0], device=dev, dtype=torch.bool)
        return req, q_pos, kv, torch.zeros_like(req), is_pad
    cu = cu_seqlens_q.to(device=dev, dtype=torch.int32)
    t = int(t_rows) if t_rows is not None else int(cu[-1].item())
    rows = torch.arange(t, device=dev, dtype=torch.int32)
    req = torch.searchsorted(cu[1:].contiguous(), rows, right=True)
    # Rows past the last cu boundary are CUDA-graph padding rows: clamp req for
    # gather safety and report is_pad so callers mask them to invalid.
    is_pad = req >= kv.shape[0]
    req = req.clamp_(max=kv.shape[0] - 1)
    n_rows_per_req = cu[1:] - cu[:-1]
    row_in_req = rows - cu[req]
    q_pos = kv[req] - n_rows_per_req[req] + row_in_req
    return req, q_pos, kv[req], row_in_req, is_pad


@triton.jit(do_not_specialize=["b_rows", "nb_sub"])
def _remap_block_table_kernel(
    src_ptr,
    dst_ptr,
    b_rows,
    nb_sub,
    stride_sb,
    stride_db,
    reps: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    if b >= b_rows:
        return
    cols = tl.program_id(1).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = cols < nb_sub
    orig_col = cols // reps
    sub_off = cols - orig_col * reps
    orig_id = tl.load(src_ptr + b * stride_sb + orig_col, mask=mask, other=0).to(
        tl.int64
    )
    out_id = (orig_id * reps + sub_off).to(tl.int32)
    tl.store(dst_ptr + b * stride_db + cols, out_id, mask=mask)


def _remap_block_table(
    block_table: torch.Tensor,  # [B, Nb] int (engine cache block ids)
    cache_block_size: int,
    sub_bs: int,
) -> Tuple[torch.Tensor, int]:
    """Remap engine cache blocks to DeepGEMM sub-blocks of ``sub_bs`` tokens."""
    assert cache_block_size % sub_bs == 0
    if sub_bs == cache_block_size:
        if block_table.dtype == torch.int32 and block_table.is_contiguous():
            return block_table, sub_bs
        return block_table.to(torch.int32).contiguous(), sub_bs
    reps = cache_block_size // sub_bs
    b_rows, nb_orig = int(block_table.shape[0]), int(block_table.shape[1])
    nb_sub = nb_orig * reps
    if (
        block_table.is_cuda
        and block_table.dim() == 2
        and block_table.dtype in (torch.int32, torch.int64)
        and b_rows > 0
        and nb_sub > 0
    ):
        bt_out = torch.empty(
            (b_rows, nb_sub), device=block_table.device, dtype=torch.int32
        )
        block_n = min(512, max(64, triton.next_power_of_2(nb_sub)))
        _remap_block_table_kernel[(b_rows, triton.cdiv(nb_sub, block_n))](
            block_table,
            bt_out,
            b_rows,
            nb_sub,
            block_table.stride(0),
            bt_out.stride(0),
            reps=reps,
            BLOCK_N=block_n,
            num_warps=4,
        )
        return bt_out, sub_bs
    bt = block_table.repeat_interleave(reps, dim=1)
    pattern = torch.arange(reps, device=bt.device, dtype=torch.int64)
    pattern = pattern.repeat(nb_orig).view(1, -1)
    bt = bt * reps + pattern
    return bt.to(torch.int32).contiguous(), sub_bs


@triton.jit(do_not_specialize=["t_rows", "max_ctx"])
def _decode_paged_prep_kernel(
    kv_lens_ptr,
    vlens_ptr,
    q_pos_ptr,
    row_kv_len_ptr,
    ctx_ptr,
    eff_vlens_ptr,
    t_rows,
    max_ctx,
    HAS_VLENS: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    mask = rows < t_rows
    kv_v = tl.load(kv_lens_ptr + rows, mask=mask, other=0).to(tl.int32)
    q_pos_raw = kv_v - 1
    if HAS_VLENS:
        v_raw = tl.load(vlens_ptr + rows, mask=mask, other=0).to(tl.int32)
        row_kv = tl.minimum(tl.maximum(v_raw, 0), max_ctx)
        q_pos = tl.minimum(q_pos_raw, row_kv - 1)
        eff_v = tl.minimum(
            tl.maximum(tl.minimum(row_kv, tl.maximum(q_pos + 1, 0)), 0), max_ctx
        )
    else:
        row_kv = tl.minimum(tl.maximum(kv_v, 0), max_ctx)
        q_pos = row_kv - 1
        eff_v = row_kv
    ctx_v = tl.maximum(row_kv, 1)
    tl.store(q_pos_ptr + rows, q_pos, mask=mask)
    tl.store(row_kv_len_ptr + rows, row_kv, mask=mask)
    tl.store(ctx_ptr + rows, ctx_v, mask=mask)
    tl.store(eff_vlens_ptr + rows, eff_v, mask=mask)


@triton.jit(do_not_specialize=["t_rows", "eff_max_kv", "num_reqs"])
def _ragged_score_prep_kernel(
    cu_k_ptr,
    cu_q_ptr,
    q_req_ptr,
    q_pos_in_ptr,
    pref_ptr,
    vlens_ptr,
    ks_out_ptr,
    ke_out_ptr,
    row_kv_len_ptr,
    q_pos_out_ptr,
    eff_vlens_out_ptr,
    t_rows,
    eff_max_kv,
    num_reqs,
    num_q_reqs,
    n_k_total,
    HAS_CU_K: tl.constexpr,
    HAS_CU_Q: tl.constexpr,
    HAS_Q_REQ: tl.constexpr,
    HAS_Q_POS: tl.constexpr,
    HAS_PREF: tl.constexpr,
    HAS_VLENS: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T)
    mask = rows < t_rows
    if HAS_Q_REQ:
        req = tl.load(q_req_ptr + rows, mask=mask, other=0).to(tl.int64)
        req = tl.minimum(tl.maximum(req, 0), num_reqs - 1)
    elif HAS_CU_Q:
        lo = tl.zeros((BLOCK_T,), dtype=tl.int32)
        hi = tl.where(mask, num_q_reqs, 0)
        while tl.max((mask & (lo < hi)).to(tl.int32), axis=0) > 0:
            active = mask & (lo < hi)
            mid = (lo + hi) >> 1
            bound = tl.load(cu_q_ptr + mid + 1, mask=active, other=0).to(tl.int64)
            go_right = bound <= rows
            lo = tl.where(active & go_right, mid + 1, lo)
            hi = tl.where(active & (~go_right), mid, hi)
        req = tl.minimum(lo.to(tl.int64), num_reqs - 1)
    else:
        req = tl.zeros((BLOCK_T,), dtype=tl.int64)

    if HAS_CU_K:
        k_s = tl.load(cu_k_ptr + req, mask=mask, other=0).to(tl.int64)
        k_e = tl.load(cu_k_ptr + req + 1, mask=mask, other=0).to(tl.int64)
    else:
        k_s = tl.zeros((BLOCK_T,), dtype=tl.int64)
        k_e = tl.full((BLOCK_T,), n_k_total, dtype=tl.int64)
    kv_len = k_e - k_s

    if HAS_Q_POS:
        q_pos = tl.load(q_pos_in_ptr + rows, mask=mask, other=0).to(tl.int64)
    else:
        if HAS_CU_Q:
            q_start = tl.load(cu_q_ptr + req, mask=mask, other=0).to(tl.int64)
        else:
            q_start = tl.where(req == 0, 0, t_rows).to(tl.int64)
        row_in_req = rows - q_start
        pref = (
            tl.load(pref_ptr + req, mask=mask, other=0).to(tl.int64)
            if HAS_PREF
            else tl.zeros((BLOCK_T,), dtype=tl.int64)
        )
        q_pos = pref + row_in_req

    cvalid = tl.minimum(tl.maximum(q_pos + 1, 0), kv_len)
    if HAS_VLENS:
        v_in = tl.load(vlens_ptr + rows, mask=mask, other=0).to(tl.int64)
        cvalid = tl.minimum(cvalid, v_in)
    eff_v = tl.minimum(tl.maximum(cvalid, 0), eff_max_kv).to(tl.int32)

    tl.store(ks_out_ptr + rows, k_s.to(tl.int32), mask=mask)
    tl.store(ke_out_ptr + rows, k_e.to(tl.int32), mask=mask)
    tl.store(row_kv_len_ptr + rows, kv_len, mask=mask)
    tl.store(q_pos_out_ptr + rows, q_pos, mask=mask)
    tl.store(eff_vlens_out_ptr + rows, eff_v, mask=mask)


@triton.jit(do_not_specialize=["t_rows"])
def _fill_causal_topk_kernel(
    vlens_ptr,
    out_ptr,
    t_rows,
    stride_ot,
    topk: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= t_rows:
        return
    vlen = tl.load(vlens_ptr + row).to(tl.int32)
    cols = tl.program_id(1) * BLOCK_K + tl.arange(0, BLOCK_K)
    mask = cols < topk
    val = tl.where(cols < vlen, cols, -1)
    tl.store(out_ptr + row * stride_ot + cols, val, mask=mask)


def fill_causal_topk_indices(valid_lengths: torch.Tensor, topk: int) -> torch.Tensor:
    """Fill ``[T, topk] int32`` causal top-k indices ``[0..valid_lengths[i]-1, -1...]``."""
    t_rows = int(valid_lengths.shape[0])
    out = torch.empty((t_rows, topk), device=valid_lengths.device, dtype=torch.int32)
    if t_rows == 0 or topk <= 0:
        return out
    vlens = (
        valid_lengths
        if valid_lengths.dtype == torch.int32 and valid_lengths.is_contiguous()
        else valid_lengths.to(torch.int32).contiguous()
    )
    block_k = min(1024, max(64, triton.next_power_of_2(topk)))
    grid = (t_rows, triton.cdiv(topk, block_k))
    _fill_causal_topk_kernel[grid](
        vlens,
        out,
        t_rows,
        out.stride(0),
        topk=topk,
        BLOCK_K=block_k,
        num_warps=4,
    )
    return out


def build_ragged_score_prep(
    t: int,
    n: int,
    dev: torch.device,
    k_cu_seqlens: Optional[torch.Tensor],
    q_cu_seqlens: Optional[torch.Tensor],
    prefix_lens: Optional[torch.Tensor],
    max_kv_len: Optional[int],
    q_req_ids: Optional[torch.Tensor],
    q_positions: Optional[torch.Tensor],
    valid_lengths: Optional[torch.Tensor],
    shared_cache: Optional[Dict[str, Any]] = None,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    int,
]:
    """Build (and optionally cache) ragged metadata on GPU in a single Triton kernel."""
    rprep_key = (
        "ragged_prep",
        t,
        n,
        id(k_cu_seqlens),
        id(q_cu_seqlens),
        id(prefix_lens),
        id(q_req_ids),
        id(q_positions),
        id(valid_lengths),
        max_kv_len,
    )
    if shared_cache is not None:
        cached = shared_cache[rprep_key] if rprep_key in shared_cache else None
        if cached is not None:
            return cached

    cu_k = k_cu_seqlens
    has_cu_k = cu_k is not None
    if has_cu_k:
        assert cu_k is not None
        if (
            cu_k.device != dev
            or cu_k.dtype not in (torch.int32, torch.int64)
            or not cu_k.is_contiguous()
        ):
            cu_k = cu_k.to(device=dev, dtype=torch.int32).contiguous()
        num_reqs = max(1, cu_k.numel() - 1)
    else:
        num_reqs = 1

    if max_kv_len is not None:
        eff_max_kv = int(max_kv_len)
    elif has_cu_k:
        assert cu_k is not None
        eff_max_kv = int((cu_k[1:] - cu_k[:-1]).max().item()) if cu_k.numel() > 1 else n
    else:
        eff_max_kv = n

    if eff_max_kv == 0 or n == 0:
        empty_i32 = torch.empty((0,), device=dev, dtype=torch.int32)
        empty_i64 = torch.empty((0,), device=dev, dtype=torch.int64)
        res = (empty_i32, empty_i32, empty_i64, empty_i64, empty_i32, 0)
        if shared_cache is not None:
            shared_cache[rprep_key] = res
        return res

    int_dtypes = (torch.int32, torch.int64)
    has_cu_q = q_cu_seqlens is not None and int(q_cu_seqlens.numel()) >= 2
    cu_q_arg = q_cu_seqlens
    if has_cu_q:
        assert cu_q_arg is not None
        if (
            cu_q_arg.device != dev
            or cu_q_arg.dtype not in int_dtypes
            or not cu_q_arg.is_contiguous()
        ):
            cu_q_arg = cu_q_arg.to(device=dev, dtype=torch.int32).contiguous()
        num_q_reqs = int(cu_q_arg.numel()) - 1
    else:
        num_q_reqs = 1

    has_q_req = q_req_ids is not None
    q_req_arg = q_req_ids
    if has_q_req:
        assert q_req_arg is not None
        if (
            q_req_arg.device != dev
            or q_req_arg.dtype not in int_dtypes
            or not q_req_arg.is_contiguous()
        ):
            q_req_arg = (
                q_req_arg.to(device=dev, dtype=torch.int32).reshape(-1).contiguous()
            )
        elif q_req_arg.dim() != 1:
            q_req_arg = q_req_arg.reshape(-1).contiguous()

    has_q_pos = q_positions is not None
    q_pos_in_arg = q_positions
    if has_q_pos:
        assert q_pos_in_arg is not None
        if (
            q_pos_in_arg.device != dev
            or q_pos_in_arg.dtype not in int_dtypes
            or not q_pos_in_arg.is_contiguous()
        ):
            q_pos_in_arg = (
                q_pos_in_arg.to(device=dev, dtype=torch.int64).reshape(-1).contiguous()
            )
        elif q_pos_in_arg.dim() != 1:
            q_pos_in_arg = q_pos_in_arg.reshape(-1).contiguous()

    has_pref = prefix_lens is not None
    pref_arg = prefix_lens
    if has_pref:
        assert pref_arg is not None
        if (
            pref_arg.device != dev
            or pref_arg.dtype not in int_dtypes
            or not pref_arg.is_contiguous()
        ):
            pref_arg = pref_arg.to(device=dev, dtype=torch.int32).contiguous()

    has_vlens = valid_lengths is not None and int(valid_lengths.numel()) == t
    vlens_arg = valid_lengths
    if has_vlens:
        assert vlens_arg is not None
        if (
            vlens_arg.device != dev
            or vlens_arg.dtype not in int_dtypes
            or not vlens_arg.is_contiguous()
        ):
            vlens_arg = (
                vlens_arg.to(device=dev, dtype=torch.int32).reshape(-1).contiguous()
            )
        elif vlens_arg.dim() != 1:
            vlens_arg = vlens_arg.reshape(-1).contiguous()

    ks = torch.empty((t,), device=dev, dtype=torch.int32)
    ke = torch.empty((t,), device=dev, dtype=torch.int32)
    row_kv_len = torch.empty((t,), device=dev, dtype=torch.int64)
    q_pos_out = torch.empty((t,), device=dev, dtype=torch.int64)
    eff_valid_lengths = torch.empty((t,), device=dev, dtype=torch.int32)

    dummy = ks
    _ragged_score_prep_kernel[(triton.cdiv(t, 128),)](
        cu_k if has_cu_k and cu_k is not None else dummy,
        cu_q_arg if has_cu_q and cu_q_arg is not None else dummy,
        q_req_arg if has_q_req and q_req_arg is not None else dummy,
        q_pos_in_arg if has_q_pos and q_pos_in_arg is not None else dummy,
        pref_arg if has_pref and pref_arg is not None else dummy,
        vlens_arg if has_vlens and vlens_arg is not None else dummy,
        ks,
        ke,
        row_kv_len,
        q_pos_out,
        eff_valid_lengths,
        t,
        eff_max_kv,
        num_reqs,
        num_q_reqs,
        n,
        HAS_CU_K=has_cu_k,
        HAS_CU_Q=has_cu_q,
        HAS_Q_REQ=has_q_req,
        HAS_Q_POS=has_q_pos,
        HAS_PREF=has_pref,
        HAS_VLENS=has_vlens,
        BLOCK_T=128,
        num_warps=4,
    )
    res = (ks, ke, row_kv_len, q_pos_out, eff_valid_lengths, eff_max_kv)
    if shared_cache is not None:
        shared_cache[rprep_key] = res
    return res


def _paged_schedule(context_lens: torch.Tensor, block_kv: int, device):
    num_sms = torch.cuda.get_device_properties(device).multi_processor_count
    # Pairing contract: the schedule feeds deep_gemm.fp8_paged_mqa_logits, whose
    # 256-token schedule on SM100/SM103 comes from get_legacy_paged_mqa_logits_metadata.
    # deep_gemm >= 2.8.2 makes the shared get_paged_mqa_logits_metadata return the
    # 384-token fp8_fp4 schedule and requires varlen `indices` there; older builds
    # only expose the shared entry (which the non-varlen call serves on arch 10).
    try:
        meta_fn = _deep_gemm.get_legacy_paged_mqa_logits_metadata
    except AttributeError:
        meta_fn = _deep_gemm.get_paged_mqa_logits_metadata
    return meta_fn(context_lens, block_kv, num_sms)


# ---------------------------------------------------------------------------
# Score+topk entry points
# ---------------------------------------------------------------------------


def _build_decode_causal_vlens(
    t: int,
    max_ctx: int,
    dev: torch.device,
    kv_lens: torch.Tensor,
    cu_seqlens_q: Optional[torch.Tensor],
    valid_lengths: Optional[torch.Tensor],
    shared_cache: Optional[Dict[str, Any]],
) -> torch.Tensor:
    ckey = (
        "causal_paged_vlens",
        max_ctx,
        t,
        id(kv_lens),
        id(cu_seqlens_q),
        id(valid_lengths),
    )
    if shared_cache is not None:
        cached = shared_cache[ckey] if ckey in shared_cache else None
        if cached is not None:
            return cached

    if cu_seqlens_q is None and int(kv_lens.shape[0]) == t:
        kv_i32 = (
            kv_lens
            if (
                kv_lens.device == dev
                and kv_lens.dtype == torch.int32
                and kv_lens.is_contiguous()
            )
            else kv_lens.to(device=dev, dtype=torch.int32).reshape(-1).contiguous()
        )
        has_vlens = (
            valid_lengths is not None
            and valid_lengths is not kv_lens
            and int(valid_lengths.numel()) == t
        )
        vlens_arg = kv_i32
        if has_vlens:
            assert valid_lengths is not None
            vlens_arg = (
                valid_lengths
                if (
                    valid_lengths.device == dev
                    and valid_lengths.dtype == torch.int32
                    and valid_lengths.is_contiguous()
                )
                else valid_lengths.to(device=dev, dtype=torch.int32)
                .reshape(-1)
                .contiguous()
            )
        q_pos = torch.empty((t,), device=dev, dtype=torch.int32)
        row_kv_len = torch.empty((t,), device=dev, dtype=torch.int32)
        ctx = torch.empty((t, 1), device=dev, dtype=torch.int32)
        eff_valid_lengths = torch.empty((t,), device=dev, dtype=torch.int32)
        _decode_paged_prep_kernel[(triton.cdiv(t, 128),)](
            kv_i32,
            vlens_arg,
            q_pos,
            row_kv_len,
            ctx,
            eff_valid_lengths,
            t,
            max_ctx,
            HAS_VLENS=has_vlens,
            BLOCK_T=128,
            num_warps=4,
        )
    else:
        _req, q_pos_raw, row_kv_raw, _row_in_req, is_pad = _row_window_metadata(
            kv_lens, cu_seqlens_q, t_rows=t
        )
        q_pos = q_pos_raw.masked_fill(is_pad, -1)
        row_kv_len = row_kv_raw.masked_fill(is_pad, 0)
        if valid_lengths is not None:
            vlens = valid_lengths.to(device=dev, dtype=torch.int32).reshape(-1)
            if int(vlens.numel()) == t:
                row_kv_len = vlens.clamp(min=0, max=max_ctx).masked_fill(is_pad, 0)
                q_pos = torch.minimum(q_pos, row_kv_len - 1)
        eff_valid_lengths = (
            torch.minimum(row_kv_len, (q_pos + 1).clamp(min=0))
            .clamp(min=0, max=max_ctx)
            .contiguous()
        )

    if shared_cache is not None:
        shared_cache[ckey] = eff_valid_lengths
    return eff_valid_lengths


def _build_paged_score_prep(
    bt2: torch.Tensor,
    block_kv: int,
    max_ctx: int,
    t: int,
    dev: torch.device,
    kv_lens: torch.Tensor,
    cu_seqlens_q: Optional[torch.Tensor],
    valid_lengths: Optional[torch.Tensor],
):
    if cu_seqlens_q is None and int(kv_lens.shape[0]) == t:
        # Fast decode path (1 query row per request, zero padding rows):
        # fuse clamp / q_pos / ctx / eff_valid_lengths into 1 Triton kernel.
        kv_i32 = (
            kv_lens
            if (
                kv_lens.device == dev
                and kv_lens.dtype == torch.int32
                and kv_lens.is_contiguous()
            )
            else kv_lens.to(device=dev, dtype=torch.int32).reshape(-1).contiguous()
        )
        has_vlens = (
            valid_lengths is not None
            and valid_lengths is not kv_lens
            and int(valid_lengths.numel()) == t
        )
        if has_vlens:
            assert valid_lengths is not None
            vlens_arg = (
                valid_lengths
                if (
                    valid_lengths.device == dev
                    and valid_lengths.dtype == torch.int32
                    and valid_lengths.is_contiguous()
                )
                else valid_lengths.to(device=dev, dtype=torch.int32)
                .reshape(-1)
                .contiguous()
            )
        else:
            vlens_arg = kv_i32
        q_pos = torch.empty((t,), device=dev, dtype=torch.int32)
        row_kv_len = torch.empty((t,), device=dev, dtype=torch.int32)
        ctx = torch.empty((t, 1), device=dev, dtype=torch.int32)
        eff_valid_lengths = torch.empty((t,), device=dev, dtype=torch.int32)
        _decode_paged_prep_kernel[(triton.cdiv(t, 128),)](
            kv_i32,
            vlens_arg,
            q_pos,
            row_kv_len,
            ctx,
            eff_valid_lengths,
            t,
            max_ctx,
            HAS_VLENS=has_vlens,
            BLOCK_T=128,
            num_warps=4,
        )
        bt_rows = bt2 if bt2.device == dev else bt2.to(dev)
        schedule = _paged_schedule(ctx, block_kv, dev)
        return bt_rows, q_pos, row_kv_len, ctx, schedule, eff_valid_lengths

    req, q_pos_raw, row_kv_raw, _row_in_req, is_pad = _row_window_metadata(
        kv_lens, cu_seqlens_q, t_rows=t
    )
    q_pos = q_pos_raw.masked_fill(is_pad, -1).contiguous()
    row_kv_len = row_kv_raw.masked_fill(is_pad, 0).contiguous()

    if valid_lengths is not None:
        vlens = valid_lengths.to(device=dev, dtype=torch.int32).reshape(-1)
        if int(vlens.numel()) == t:
            row_kv_len = (
                vlens.clamp(min=0, max=max_ctx).masked_fill(is_pad, 0).contiguous()
            )
            q_pos = torch.minimum(q_pos, row_kv_len - 1).contiguous()

    bt_rows = bt2.index_select(0, req.to(bt2.device))  # [T, num_sub] int32
    if bt_rows.device != dev:
        bt_rows = bt_rows.to(dev)
    ctx = row_kv_len.clamp(min=1).view(t, 1)
    schedule = _paged_schedule(ctx, block_kv, dev)
    eff_valid_lengths = (
        torch.minimum(row_kv_len, (q_pos + 1).clamp(min=0))
        .clamp(min=0, max=max_ctx)
        .contiguous()
    )
    return bt_rows, q_pos, row_kv_len, ctx, schedule, eff_valid_lengths


def fp8_indexer_paged_score_topk(
    q_fp8: torch.Tensor,  # [T, H, D] fp8 (Q scale folded into weights)
    w_fold: torch.Tensor,  # [T, H] fp32
    packed_cache: torch.Tensor,  # [num_sub, sub_bs, 132] uint8 (sub-grouped)
    kv_lens: torch.Tensor,  # [B] live K length per request
    block_table: torch.Tensor,  # [B, Nb] engine cache block ids
    index_topk: int,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    num_init_tokens: int = 16,
    num_local_tokens: int = 1024,
    is_cuda_graph: bool = False,
    engine_block_size: int = 128,
    valid_lengths: Optional[torch.Tensor] = None,
    remapped_block_table: Optional[torch.Tensor] = None,
    shared_cache: Optional[Dict[str, Any]] = None,
) -> torch.Tensor:
    """Paged FP8 indexer score + topk (decode / verify / graph-safe prefill).

    When ``shared_cache`` (scoped to a single forward pass) is supplied, the
    remapped block table, per-row window metadata, and DeepGEMM schedule are
    computed once on layer 0 and reused across all remaining layers (38x -> 1x).
    CUDA-graph safe because layer 0 runs inside the captured graph reading live
    static input buffers.

    Returns ``[T, index_topk] int32`` with ``-1`` padding.
    """
    del is_cuda_graph
    assert _HAS_DEEP_GEMM
    t, h, d = q_fp8.shape
    dev = q_fp8.device
    if t == 0 or index_topk <= 0:
        return torch.empty((t, index_topk), device=dev, dtype=torch.int32)

    sub_bs = int(packed_cache.shape[1])
    max_ctx_static = (
        int(remapped_block_table.shape[1]) * sub_bs
        if remapped_block_table is not None
        else int(block_table.shape[1]) * int(engine_block_size)
    )
    if max_ctx_static == 0:
        return torch.full((t, index_topk), -1, device=dev, dtype=torch.int32)

    if (
        index_topk == 2048
        and 0 < max_ctx_static <= 2048
        and _get_fast_topk_v2() is not None
    ):
        eff_vlens = _build_decode_causal_vlens(
            t,
            max_ctx_static,
            dev,
            kv_lens,
            cu_seqlens_q,
            valid_lengths,
            shared_cache,
        )
        return fill_causal_topk_indices(eff_vlens, 2048)

    if remapped_block_table is not None:
        bt2, block_kv = remapped_block_table, sub_bs
    else:
        bt_key = (
            "remapped_bt",
            id(block_table),
            tuple(block_table.shape),
            int(engine_block_size),
            sub_bs,
        )
        cached_bt = (
            shared_cache[bt_key]
            if (shared_cache is not None and bt_key in shared_cache)
            else None
        )
        if cached_bt is not None:
            bt2, block_kv = cached_bt
        else:
            bt2, block_kv = _remap_block_table(block_table, engine_block_size, sub_bs)
            if shared_cache is not None:
                shared_cache[bt_key] = (bt2, block_kv)

    num_sub = bt2.shape[1]
    max_ctx = num_sub * block_kv
    if max_ctx == 0:
        return torch.full((t, index_topk), -1, device=dev, dtype=torch.int32)
    prep_key = (
        "paged_prep",
        id(bt2),
        tuple(bt2.shape),
        block_kv,
        t,
        id(kv_lens),
        id(cu_seqlens_q),
        id(valid_lengths),
    )
    prep = (
        shared_cache[prep_key]
        if (shared_cache is not None and prep_key in shared_cache)
        else None
    )
    if prep is None:
        prep = _build_paged_score_prep(
            bt2, block_kv, max_ctx, t, dev, kv_lens, cu_seqlens_q, valid_lengths
        )
        if shared_cache is not None:
            shared_cache[prep_key] = prep
    bt_rows, q_pos, row_kv_len, ctx, schedule, eff_valid_lengths = prep

    kv4d = packed_cache.view(packed_cache.shape[0], sub_bs, 1, INDEXER_ENTRY_BYTES)
    logits = _deep_gemm.fp8_paged_mqa_logits(
        q_fp8.view(t, 1, h, d).contiguous(),
        kv4d,
        w_fold.contiguous(),
        ctx,
        bt_rows,
        schedule,
        max_ctx,
    )  # [T, max_ctx] fp32

    logits = apply_indexer_window_mask(
        logits,
        q_pos,
        row_kv_len,
        None,
        num_init_tokens,
        num_local_tokens,
    )
    return select_indexer_topk(
        logits,
        index_topk,
        valid_lengths=eff_valid_lengths,
        offset=0,
        valid_lengths_prevalidated=True,
    )


def fp8_indexer_ragged_score_topk(
    q_fp8: torch.Tensor,  # [T, H, D] fp8
    w_fold: torch.Tensor,  # [T, H] fp32
    k_fp8: torch.Tensor,  # [N, D] fp8 (quantized fresh K rows)
    k_scale: torch.Tensor,  # [N] fp32
    k_cu_seqlens: torch.Tensor,  # [B+1] K offsets per request
    q_cu_seqlens: Optional[
        torch.Tensor
    ],  # [B+1] or None (1 request or explicit q_req_ids)
    index_topk: int,
    num_init_tokens: int = 16,
    num_local_tokens: int = 1024,
    prefix_lens: Optional[torch.Tensor] = None,
    max_kv_len: Optional[int] = None,
    q_req_ids: Optional[torch.Tensor] = None,
    q_positions: Optional[torch.Tensor] = None,
    valid_lengths: Optional[torch.Tensor] = None,
    shared_cache: Optional[Dict[str, Any]] = None,
) -> torch.Tensor:
    """Ragged FP8 indexer score + topk (cacheless prefill & CP prefill).

    When ``shared_cache`` (scoped to a single forward pass) is supplied,
    per-row ragged offsets, positions, and valid lengths are built once on
    layer 0 and reused across all remaining layers.

    Returns ``[T, index_topk] int32`` with ``-1`` padding.
    """
    assert _HAS_DEEP_GEMM
    t = q_fp8.shape[0]
    n = k_fp8.shape[0]
    dev = q_fp8.device
    if t == 0 or index_topk <= 0:
        return torch.empty((t, index_topk), device=dev, dtype=torch.int32)

    ks, ke, row_kv_len, q_pos, eff_valid_lengths, eff_max_kv = build_ragged_score_prep(
        t,
        n,
        dev,
        k_cu_seqlens,
        q_cu_seqlens,
        prefix_lens,
        max_kv_len,
        q_req_ids,
        q_positions,
        valid_lengths,
        shared_cache=shared_cache,
    )

    if eff_max_kv == 0 or n == 0:
        return torch.full((t, index_topk), -1, device=dev, dtype=torch.int32)

    if (
        index_topk == 2048
        and 0 < eff_max_kv <= 2048
        and _get_fast_topk_v2() is not None
    ):
        return fill_causal_topk_indices(eff_valid_lengths, 2048)

    logits = _deep_gemm.fp8_mqa_logits(
        q_fp8.contiguous(),
        (k_fp8.contiguous(), k_scale.contiguous()),
        w_fold.contiguous(),
        ks,
        ke,
        False,  # clean_logits must be False in this wheel build
        eff_max_kv,
    )

    logits = apply_indexer_window_mask(
        logits,
        q_pos,
        row_kv_len,
        None,
        num_init_tokens,
        num_local_tokens,
    )
    return select_indexer_topk(
        logits,
        index_topk,
        valid_lengths=eff_valid_lengths,
        offset=0,
        valid_lengths_prevalidated=True,
    )
