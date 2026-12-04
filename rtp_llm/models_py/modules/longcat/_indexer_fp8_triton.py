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

from rtp_llm.models_py.modules.dsv4.fp8._indexer_q_quant_triton import indexer_q_fp8_quant_fold as _dsv4_q_fp8_quant_fold
from rtp_llm.models_py.modules.dsv4.fp8._indexer_quant_triton import quantize_indexer_k as _dsv4_quantize_indexer_k
from rtp_llm.models_py.modules.longcat._indexer_common_triton import _get_fast_topk_v2, select_indexer_topk

FP8_E4M3_MAX = 448.0
INDEXER_HEAD_DIM = 128
INDEXER_ENTRY_BYTES = 132
_FP8_INDEXER_HEAD_NUMS = (8, 16, 32, 64)
_DEEP_GEMM_BLOCK_CHOICES = (128, 64, 32)

try:
    import deep_gemm as _deep_gemm
    _ = (_deep_gemm.fp8_mqa_logits, _deep_gemm.fp8_paged_mqa_logits, _deep_gemm.get_paged_mqa_logits_metadata)
    _HAS_DEEP_GEMM = True
except (ImportError, AttributeError):  # pragma: no cover - deep_gemm wheel missing
    _deep_gemm, _HAS_DEEP_GEMM = None, False

_AVAIL_CACHE: Optional[bool] = None


def indexer_fp8_available(device: Optional[torch.device] = None) -> bool:
    """True when the FP8 indexer route can run (deep_gemm + sm90+)."""
    global _AVAIL_CACHE
    if _AVAIL_CACHE is not None:
        return _AVAIL_CACHE
    ok = False
    if _HAS_DEEP_GEMM:
        try:
            if torch.cuda.is_available():
                ok = torch.cuda.get_device_capability(device or torch.cuda.current_device())[0] >= 9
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
    for choice in _DEEP_GEMM_BLOCK_CHOICES:
        if engine_block_size % choice == 0:
            return choice
    raise ValueError(f"indexer cache block_size {engine_block_size} not divisible by any of {_DEEP_GEMM_BLOCK_CHOICES}")


def packed_kv_view(kv_cache) -> torch.Tensor:
    sub_bs = indexer_sub_block_size(int(kv_cache.seq_size_per_block))
    return kv_cache.kv_cache_base.view(torch.uint8).view(-1, sub_bs, INDEXER_ENTRY_BYTES)


def quantize_q_fold(q_bf16: torch.Tensor, weights: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-(token, head) FP8 quant of Q with the Q scale folded into weights."""
    assert q_bf16.dim() == 3 and q_bf16.shape[-1] == INDEXER_HEAD_DIM and q_bf16.is_cuda and q_bf16.dtype == torch.bfloat16
    q_fp8, w_fold = _dsv4_q_fp8_quant_fold(q_bf16.unsqueeze(0).contiguous(), weights.unsqueeze(0).contiguous())
    return q_fp8.squeeze(0), w_fold.squeeze(0)


def quantize_k_rows(k_bf16: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-token FP8 quant of standalone K rows via ``flashinfer.quantization.per_token_group_quant_8bit``."""
    assert k_bf16.dim() == 2 and k_bf16.shape[-1] == INDEXER_HEAD_DIM
    t_rows = int(k_bf16.shape[0])
    if t_rows == 0:
        return (torch.empty((0, INDEXER_HEAD_DIM), device=k_bf16.device, dtype=torch.float8_e4m3fn),
                torch.empty((0,), device=k_bf16.device, dtype=torch.float32))
    if not k_bf16.is_cuda or k_bf16.stride(-1) != 1 or k_bf16.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError("quantize_k_rows requires contiguous CUDA tensor")
    from flashinfer.quantization import per_token_group_quant_8bit
    q_fp8, scales = per_token_group_quant_8bit(k_bf16.contiguous(), group_size=INDEXER_HEAD_DIM, eps=1e-12, dst_dtype=torch.float8_e4m3fn)
    return q_fp8, scales.reshape(-1)


def quantize_k_into_cache(k_bf16: torch.Tensor, slot_mapping: torch.Tensor, packed_cache: torch.Tensor) -> None:
    _dsv4_quantize_indexer_k(k_bf16.contiguous(), slot_mapping, packed_cache)


@triton.jit(do_not_specialize=["t_q", "t_k", "max_pos", "num_sub_blocks", "stride_qt", "stride_kt", "stride_wt", "stride_qft", "stride_wft", "stride_kct"])
def _fused_indexer_qk_norm_rope_fp8_kernel(
    q_ptr, k_ptr, k_norm_w_ptr, cos_sin_ptr, q_pos_ptr, k_pos_ptr, w_ptr, slot_ptr,
    q_fp8_ptr, w_fold_ptr, cache_ptr, k_contig_fp8_ptr, k_contig_sc_ptr,
    t_q, t_k, max_pos, num_sub_blocks,
    stride_qt, stride_qh: tl.constexpr, stride_kt, stride_cs: tl.constexpr,
    stride_wt, stride_wh: tl.constexpr, stride_qft, stride_qfh: tl.constexpr,
    stride_wft, stride_wfh: tl.constexpr, stride_kct,
    sub_bs: tl.constexpr, cache_stride_b: tl.constexpr, eps, num_heads: tl.constexpr,
    HEADS_PER_CTA: tl.constexpr, FP8_MAX: tl.constexpr,
    HAS_Q: tl.constexpr, WRITE_CACHE: tl.constexpr, WRITE_CONTIG_K: tl.constexpr,
):
    tok_idx, blk_h = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    d_off, pair_offs = tl.arange(0, 128), tl.arange(0, 64)
    rope_mask = pair_offs < 32
    if HAS_Q and blk_h < (num_heads // HEADS_PER_CTA):
        if tok_idx >= t_q:
            return
        pos = tl.minimum(tl.maximum(tl.load(q_pos_ptr + tok_idx).to(tl.int64), 0), max_pos)
        cs_base = cos_sin_ptr + pos * stride_cs
        cos_v = tl.load(cs_base + pair_offs, mask=rope_mask, other=1.0).to(tl.float32)
        sin_v = tl.load(cs_base + 32 + pair_offs, mask=rope_mask, other=0.0).to(tl.float32)
        h_offs = blk_h * HEADS_PER_CTA + tl.arange(0, HEADS_PER_CTA)
        q_raw = tl.load(q_ptr + tok_idx * stride_qt + h_offs[:, None] * stride_qh + d_off[None, :])
        q_e_raw, q_o_raw = tl.split(tl.reshape(q_raw, (HEADS_PER_CTA, 64, 2)))
        q_e, q_o = q_e_raw.to(tl.float32), q_o_raw.to(tl.float32)
        rot_e = (q_e * cos_v[None, :] - q_o * sin_v[None, :]).to(tl.bfloat16)
        rot_o = (q_o * cos_v[None, :] + q_e * sin_v[None, :]).to(tl.bfloat16)
        q_128 = tl.interleave(rot_e, rot_o).to(tl.float32)
        q_scale = tl.maximum(tl.max(tl.abs(q_128), axis=1) / FP8_MAX, 1e-12)
        q_fp8 = (q_128 / q_scale[:, None]).to(tl.float8e4nv)
        tl.store(q_fp8_ptr + tok_idx * stride_qft + h_offs[:, None] * stride_qfh + d_off[None, :], q_fp8.to(tl.uint8, bitcast=True))
        w_vals = tl.load(w_ptr + tok_idx * stride_wt + h_offs * stride_wh).to(tl.float32)
        tl.store(w_fold_ptr + tok_idx * stride_wft + h_offs * stride_wfh, w_vals * q_scale)
    else:
        if tok_idx >= t_k:
            return
        pos = tl.minimum(tl.maximum(tl.load(k_pos_ptr + tok_idx).to(tl.int64), 0), max_pos)
        cs_base = cos_sin_ptr + pos * stride_cs
        cos_v = tl.load(cs_base + pair_offs, mask=rope_mask, other=1.0).to(tl.float32)
        sin_v = tl.load(cs_base + 32 + pair_offs, mask=rope_mask, other=0.0).to(tl.float32)
        k_f32 = tl.load(k_ptr + tok_idx * stride_kt + d_off).to(tl.float32)
        w_raw = tl.load(k_norm_w_ptr + d_off).to(tl.float32)
        kn_bf16 = (k_f32 * tl.rsqrt(tl.sum(k_f32 * k_f32, axis=0) / 128.0 + eps) * w_raw).to(tl.bfloat16)
        kn_e, kn_o = tl.split(tl.reshape(kn_bf16, (64, 2)))
        kn_ef, kn_of = kn_e.to(tl.float32), kn_o.to(tl.float32)
        k_128 = tl.interleave((kn_ef * cos_v - kn_of * sin_v).to(tl.bfloat16), (kn_of * cos_v + kn_ef * sin_v).to(tl.bfloat16)).to(tl.float32)
        k_scale = tl.maximum(tl.max(tl.abs(k_128), axis=0) / FP8_MAX, 1e-12)
        k_u8 = (k_128 / k_scale).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
        if WRITE_CACHE:
            slot = tl.load(slot_ptr + tok_idx).to(tl.int64)
            if slot >= 0:
                blk = slot // sub_bs
                if blk < num_sub_blocks:
                    block_base = cache_ptr + blk * cache_stride_b
                    blk_off = slot - blk * sub_bs
                    tl.store(block_base + blk_off * 128 + d_off, k_u8)
                    tl.store((block_base + sub_bs * 128 + blk_off * 4).to(tl.pointer_type(tl.float32)), k_scale)
        if WRITE_CONTIG_K:
            tl.store(k_contig_fp8_ptr + tok_idx * stride_kct + d_off, k_u8)
            tl.store(k_contig_sc_ptr + tok_idx, k_scale)


def fused_indexer_qk_norm_rope_fp8_quant_cache(
    q: Optional[torch.Tensor], k: torch.Tensor, k_norm_weight: torch.Tensor, cos_sin_cache: torch.Tensor,
    q_positions: Optional[torch.Tensor], weights: Optional[torch.Tensor], packed_cache: Optional[torch.Tensor],
    slot_mapping: Optional[torch.Tensor], *, eps: float = 1e-5, k_positions: Optional[torch.Tensor] = None,
    return_contig_k: bool = False,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Single-kernel Q/K RMSNorm + interleaved RoPE + FP8 quant + cache write + Q scale fold."""
    has_q = q is not None and int(q.shape[0]) > 0
    t_q, num_heads, t_k = (int(q.shape[0]) if q is not None else 0), (int(q.shape[1]) if q is not None else 0), int(k.shape[0])
    k_pos_use = k_positions if k_positions is not None else q_positions
    if t_q == 0 and t_k == 0:
        return (torch.empty((0, num_heads, INDEXER_HEAD_DIM), device=k.device, dtype=torch.float8_e4m3fn) if q is not None else None,
                torch.empty((0, num_heads), device=k.device, dtype=torch.float32) if q is not None else None,
                torch.empty((0, INDEXER_HEAD_DIM), device=k.device, dtype=torch.float8_e4m3fn) if return_contig_k else None,
                torch.empty((0,), device=k.device, dtype=torch.float32) if return_contig_k else None)
    write_cache = packed_cache is not None and slot_mapping is not None and t_k > 0
    can_triton = (
        k.is_cuda and k_norm_weight.is_cuda and cos_sin_cache.is_cuda and k.dtype == torch.bfloat16
        and k.dim() == 2 and k.shape[1] == INDEXER_HEAD_DIM and k.stride(-1) == 1
        and k_norm_weight.shape == (INDEXER_HEAD_DIM,) and cos_sin_cache.dim() == 2 and cos_sin_cache.shape[1] == 64
        and (t_k == 0 or (k_pos_use is not None and k_pos_use.is_cuda and k_pos_use.shape[0] == t_k))
        and (not has_q or (q is not None and weights is not None and q_positions is not None and q.is_cuda and weights.is_cuda and q_positions.is_cuda
             and q.dtype == torch.bfloat16 and q.dim() == 3 and q.shape[2] == INDEXER_HEAD_DIM and weights.shape == (t_q, num_heads) and q_positions.shape[0] == t_q and num_heads > 0))
        and (not write_cache or (packed_cache.is_cuda and slot_mapping.is_cuda and packed_cache.dtype == torch.uint8 and packed_cache.is_contiguous() and slot_mapping.shape[0] == t_k))
    )
    if not can_triton:
        raise ValueError("fused_indexer_qk_norm_rope_fp8_quant_cache requires contiguous CUDA BF16 tensors")
    dev, max_pos = k.device, int(cos_sin_cache.shape[0]) - 1
    if has_q:
        assert q is not None and weights is not None and q_positions is not None
        q_fp8_u8 = torch.empty((t_q, num_heads, INDEXER_HEAD_DIM), device=dev, dtype=torch.uint8)
        w_fold = torch.empty((t_q, num_heads), device=dev, dtype=torch.float32)
        heads_per_cta, num_warps = (8, 4) if (t_q > 64 and num_heads % 8 == 0) else ((4, 4) if num_heads % 4 == 0 else (1, 2))
        q_ptr_arg, q_pos_arg, w_ptr_arg = q, q_positions, weights
        stride_qt, stride_qh, stride_wt, stride_wh = q.stride(0), q.stride(1), weights.stride(0), weights.stride(1)
        stride_qft, stride_qfh, stride_wft, stride_wfh = q_fp8_u8.stride(0), q_fp8_u8.stride(1), w_fold.stride(0), w_fold.stride(1)
        grid_h = (num_heads // heads_per_cta) + (1 if t_k > 0 else 0)
    else:
        q_fp8_u8 = torch.empty((0, num_heads, INDEXER_HEAD_DIM), device=dev, dtype=torch.uint8) if q is not None else None
        w_fold = torch.empty((0, num_heads), device=dev, dtype=torch.float32) if q is not None else None
        heads_per_cta, num_warps, grid_h = 1, (4 if t_k > 0 else 2), 1
        q_ptr_arg, q_pos_arg, w_ptr_arg = k, (k_pos_use if k_pos_use is not None else k), k
        stride_qt = stride_wt = stride_qft = stride_wft = 0
        stride_qh = stride_wh = stride_qfh = stride_wfh = 1
    k_contig_u8 = torch.empty((t_k, INDEXER_HEAD_DIM), device=dev, dtype=torch.uint8) if return_contig_k else None
    k_contig_sc = torch.empty((t_k,), device=dev, dtype=torch.float32) if return_contig_k else None
    sub_bs = int(packed_cache.shape[1]) if write_cache else 1
    qf_arg = q_fp8_u8 if q_fp8_u8 is not None else k
    wf_arg = w_fold if w_fold is not None else k
    _fused_indexer_qk_norm_rope_fp8_kernel[(max(t_q, t_k), grid_h)](
        q_ptr_arg, k, k_norm_weight, cos_sin_cache, q_pos_arg, k_pos_use if k_pos_use is not None else q_pos_arg,
        w_ptr_arg, slot_mapping if write_cache else q_pos_arg, qf_arg, wf_arg,
        packed_cache if write_cache else k, k_contig_u8 if k_contig_u8 is not None else qf_arg, k_contig_sc if k_contig_sc is not None else wf_arg,
        t_q, t_k, max_pos, int(packed_cache.shape[0]) if write_cache else 0,
        stride_qt, stride_qh, k.stride(0), cos_sin_cache.stride(0), stride_wt, stride_wh, stride_qft, stride_qfh, stride_wft, stride_wfh,
        k_contig_u8.stride(0) if k_contig_u8 is not None else 0, sub_bs=sub_bs, cache_stride_b=sub_bs * INDEXER_ENTRY_BYTES,
        eps=float(eps), num_heads=max(num_heads, 1), HEADS_PER_CTA=heads_per_cta, FP8_MAX=FP8_E4M3_MAX,
        HAS_Q=has_q, WRITE_CACHE=write_cache, WRITE_CONTIG_K=return_contig_k and t_k > 0, num_warps=num_warps,
    )
    return (q_fp8_u8.view(torch.float8_e4m3fn) if q_fp8_u8 is not None else None, w_fold,
            k_contig_u8.view(torch.float8_e4m3fn) if k_contig_u8 is not None else None, k_contig_sc)


# ---------------------------------------------------------------------------
# Window mask (causal + init/local forced semantics, matching the bf16 path)
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["T", "max_cols"])
def _indexer_window_mask_kernel(
    logits_ptr, q_pos_ptr, kv_len_ptr, k_off_ptr, T, max_cols, stride_lt,
    num_init_tokens, num_local_tokens, BLOCK_C: tl.constexpr, HAS_K_OFF: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= T:
        return
    q_pos, kv_len = tl.load(q_pos_ptr + row).to(tl.int64), tl.load(kv_len_ptr + row).to(tl.int64)
    k_off = tl.load(k_off_ptr + row).to(tl.int64) if HAS_K_OFF else tl.full((), 0, tl.int64)
    cols = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = cols < max_cols
    val = tl.load(logits_ptr + row * stride_lt + cols, mask=mask, other=0.0)
    k_pos = k_off + cols.to(tl.int64)
    valid = (cols.to(tl.int64) < kv_len) & (k_pos <= q_pos)
    forced = valid & ((k_pos < num_init_tokens) | (k_pos > q_pos - num_local_tokens))
    out = tl.where(forced, float("inf"), tl.where(valid, val, -1048576.0 - cols.to(tl.float32)))
    tl.store(logits_ptr + row * stride_lt + cols, out, mask=mask)


def apply_indexer_window_mask(
    logits: torch.Tensor, q_pos: torch.Tensor, kv_len: torch.Tensor,
    k_off: Optional[torch.Tensor], num_init_tokens: int, num_local_tokens: int,
) -> torch.Tensor:
    """Apply LongCat indexer window semantics to raw DeepGEMM logits (in-place)."""
    t, max_cols = logits.shape
    if t == 0 or max_cols == 0:
        return logits
    dev = logits.device
    q_pos_t = _as_int_t(q_pos, dev)
    kv_len_t = _as_int_t(kv_len, dev)
    k_off_t = _as_int_t(k_off, dev) if k_off is not None else q_pos_t
    block_c = min(1024, max(256, triton.next_power_of_2(max_cols)))
    _indexer_window_mask_kernel[(t, triton.cdiv(max_cols, block_c))](
        logits, q_pos_t, kv_len_t, k_off_t, t, max_cols, logits.stride(0),
        num_init_tokens, num_local_tokens, BLOCK_C=block_c, HAS_K_OFF=(k_off is not None),
        num_warps=8 if block_c >= 1024 else 4,
    )
    return logits


def _row_window_metadata(kv_lens: torch.Tensor, cu_seqlens_q: Optional[torch.Tensor], t_rows: Optional[int] = None):
    dev = kv_lens.device
    kv = kv_lens.to(device=dev, dtype=torch.int32)
    if cu_seqlens_q is None:
        req = torch.arange(kv.shape[0], device=dev, dtype=torch.int32)
        return req, kv - 1, kv, torch.zeros_like(req), torch.zeros(kv.shape[0], device=dev, dtype=torch.bool)
    cu = cu_seqlens_q.to(device=dev, dtype=torch.int32)
    t = int(t_rows) if t_rows is not None else int(cu[-1].item())
    rows = torch.arange(t, device=dev, dtype=torch.int32)
    req = torch.searchsorted(cu[1:].contiguous(), rows, right=True)
    is_pad = req >= kv.shape[0]
    req = req.clamp_(max=kv.shape[0] - 1)
    row_in_req = rows - cu[req]
    q_pos = kv[req] - (cu[1:] - cu[:-1])[req] + row_in_req
    return req, q_pos, kv[req], row_in_req, is_pad


@triton.jit(do_not_specialize=["b_rows", "nb_sub"])
def _remap_block_table_kernel(src_ptr, dst_ptr, b_rows, nb_sub, stride_sb, stride_db, reps: tl.constexpr, BLOCK_N: tl.constexpr):
    b = tl.program_id(0).to(tl.int64)
    if b >= b_rows:
        return
    cols = tl.program_id(1).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = cols < nb_sub
    orig_col = cols // reps
    orig_id = tl.load(src_ptr + b * stride_sb + orig_col, mask=mask, other=0).to(tl.int64)
    tl.store(dst_ptr + b * stride_db + cols, (orig_id * reps + (cols - orig_col * reps)).to(tl.int32), mask=mask)


def _remap_block_table(block_table: torch.Tensor, cache_block_size: int, sub_bs: int) -> Tuple[torch.Tensor, int]:
    assert cache_block_size % sub_bs == 0
    if sub_bs == cache_block_size:
        return (block_table if (block_table.dtype == torch.int32 and block_table.is_contiguous()) else block_table.to(torch.int32).contiguous()), sub_bs
    reps, b_rows, nb_orig = cache_block_size // sub_bs, int(block_table.shape[0]), int(block_table.shape[1])
    nb_sub = nb_orig * reps
    if block_table.is_cuda and block_table.dim() == 2 and block_table.dtype in (torch.int32, torch.int64) and b_rows > 0 and nb_sub > 0:
        bt_out = torch.empty((b_rows, nb_sub), device=block_table.device, dtype=torch.int32)
        block_n = min(512, max(64, triton.next_power_of_2(nb_sub)))
        _remap_block_table_kernel[(b_rows, triton.cdiv(nb_sub, block_n))](
            block_table, bt_out, b_rows, nb_sub, block_table.stride(0), bt_out.stride(0), reps=reps, BLOCK_N=block_n, num_warps=4,
        )
        return bt_out, sub_bs
    bt = block_table.repeat_interleave(reps, dim=1)
    pattern = torch.arange(reps, device=bt.device, dtype=torch.int64).repeat(nb_orig).view(1, -1)
    return (bt * reps + pattern).to(torch.int32).contiguous(), sub_bs


@triton.jit(do_not_specialize=["t_rows", "max_ctx"])
def _decode_paged_prep_kernel(kv_lens_ptr, vlens_ptr, q_pos_ptr, row_kv_len_ptr, ctx_ptr, eff_vlens_ptr, t_rows, max_ctx, HAS_VLENS: tl.constexpr, BLOCK_T: tl.constexpr):
    rows = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    mask = rows < t_rows
    kv_v = tl.load(kv_lens_ptr + rows, mask=mask, other=0).to(tl.int32)
    if HAS_VLENS:
        row_kv = tl.minimum(tl.maximum(tl.load(vlens_ptr + rows, mask=mask, other=0).to(tl.int32), 0), max_ctx)
        q_pos = tl.minimum(kv_v - 1, row_kv - 1)
        eff_v = tl.minimum(tl.maximum(tl.minimum(row_kv, tl.maximum(q_pos + 1, 0)), 0), max_ctx)
    else:
        row_kv = tl.minimum(tl.maximum(kv_v, 0), max_ctx)
        q_pos, eff_v = row_kv - 1, row_kv
    tl.store(q_pos_ptr + rows, q_pos, mask=mask)
    tl.store(row_kv_len_ptr + rows, row_kv, mask=mask)
    tl.store(ctx_ptr + rows, tl.maximum(row_kv, 1), mask=mask)
    tl.store(eff_vlens_ptr + rows, eff_v, mask=mask)


@triton.jit(do_not_specialize=["t_rows", "eff_max_kv", "num_reqs"])
def _ragged_score_prep_kernel(
    cu_k_ptr, cu_q_ptr, q_req_ptr, q_pos_in_ptr, pref_ptr, vlens_ptr,
    ks_out_ptr, ke_out_ptr, row_kv_len_ptr, q_pos_out_ptr, eff_vlens_out_ptr,
    t_rows, eff_max_kv, num_reqs, num_q_reqs, n_k_total,
    HAS_CU_K: tl.constexpr, HAS_CU_Q: tl.constexpr, HAS_Q_REQ: tl.constexpr,
    HAS_Q_POS: tl.constexpr, HAS_PREF: tl.constexpr, HAS_VLENS: tl.constexpr, BLOCK_T: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T)
    mask = rows < t_rows
    if HAS_Q_REQ:
        req = tl.minimum(tl.maximum(tl.load(q_req_ptr + rows, mask=mask, other=0).to(tl.int64), 0), num_reqs - 1)
    elif HAS_CU_Q:
        lo, hi = tl.zeros((BLOCK_T,), dtype=tl.int32), tl.where(mask, num_q_reqs, 0)
        while tl.max((mask & (lo < hi)).to(tl.int32), axis=0) > 0:
            active = mask & (lo < hi)
            mid = (lo + hi) >> 1
            go_right = tl.load(cu_q_ptr + mid + 1, mask=active, other=0).to(tl.int64) <= rows
            lo = tl.where(active & go_right, mid + 1, lo)
            hi = tl.where(active & (~go_right), mid, hi)
        req = tl.minimum(lo.to(tl.int64), num_reqs - 1)
    else:
        req = tl.zeros((BLOCK_T,), dtype=tl.int64)
    k_s = tl.load(cu_k_ptr + req, mask=mask, other=0).to(tl.int64) if HAS_CU_K else tl.zeros((BLOCK_T,), dtype=tl.int64)
    k_e = tl.load(cu_k_ptr + req + 1, mask=mask, other=0).to(tl.int64) if HAS_CU_K else tl.full((BLOCK_T,), n_k_total, dtype=tl.int64)
    kv_len = k_e - k_s
    if HAS_Q_POS:
        q_pos = tl.load(q_pos_in_ptr + rows, mask=mask, other=0).to(tl.int64)
    else:
        q_start = tl.load(cu_q_ptr + req, mask=mask, other=0).to(tl.int64) if HAS_CU_Q else tl.where(req == 0, 0, t_rows).to(tl.int64)
        pref = tl.load(pref_ptr + req, mask=mask, other=0).to(tl.int64) if HAS_PREF else tl.zeros((BLOCK_T,), dtype=tl.int64)
        q_pos = pref + (rows - q_start)
    cvalid = tl.minimum(tl.maximum(q_pos + 1, 0), kv_len)
    if HAS_VLENS:
        cvalid = tl.minimum(cvalid, tl.load(vlens_ptr + rows, mask=mask, other=0).to(tl.int64))
    tl.store(ks_out_ptr + rows, k_s.to(tl.int32), mask=mask)
    tl.store(ke_out_ptr + rows, k_e.to(tl.int32), mask=mask)
    tl.store(row_kv_len_ptr + rows, kv_len, mask=mask)
    tl.store(q_pos_out_ptr + rows, q_pos, mask=mask)
    tl.store(eff_vlens_out_ptr + rows, tl.minimum(tl.maximum(cvalid, 0), eff_max_kv).to(tl.int32), mask=mask)


@triton.jit(do_not_specialize=["t_rows"])
def _fill_causal_topk_kernel(vlens_ptr, out_ptr, t_rows, stride_ot, topk: tl.constexpr, BLOCK_K: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    if row >= t_rows:
        return
    vlen = tl.load(vlens_ptr + row).to(tl.int32)
    cols = tl.program_id(1) * BLOCK_K + tl.arange(0, BLOCK_K)
    tl.store(out_ptr + row * stride_ot + cols, tl.where(cols < vlen, cols, -1), mask=cols < topk)


def fill_causal_topk_indices(valid_lengths: torch.Tensor, topk: int) -> torch.Tensor:
    t_rows = int(valid_lengths.shape[0])
    out = torch.empty((t_rows, topk), device=valid_lengths.device, dtype=torch.int32)
    if t_rows == 0 or topk <= 0:
        return out
    vlens = valid_lengths if (valid_lengths.dtype == torch.int32 and valid_lengths.is_contiguous()) else valid_lengths.to(torch.int32).contiguous()
    block_k = min(1024, max(64, triton.next_power_of_2(topk)))
    _fill_causal_topk_kernel[(t_rows, triton.cdiv(topk, block_k))](vlens, out, t_rows, out.stride(0), topk=topk, BLOCK_K=block_k, num_warps=4)
    return out


def _as_int_t(t: Optional[torch.Tensor], dev: torch.device, dtype: torch.dtype = torch.int32, flatten: bool = False, allow_int64: bool = True) -> Optional[torch.Tensor]:
    if t is None:
        return None
    ok_dtypes = (torch.int32, torch.int64) if allow_int64 else (dtype,)
    if t.device != dev or t.dtype not in ok_dtypes or not t.is_contiguous():
        out = t.to(device=dev, dtype=dtype)
        return out.reshape(-1).contiguous() if flatten else out.contiguous()
    return t.reshape(-1).contiguous() if (flatten and t.dim() != 1) else t


def build_ragged_score_prep(
    t: int, n: int, dev: torch.device, k_cu_seqlens: Optional[torch.Tensor], q_cu_seqlens: Optional[torch.Tensor],
    prefix_lens: Optional[torch.Tensor], max_kv_len: Optional[int], q_req_ids: Optional[torch.Tensor],
    q_positions: Optional[torch.Tensor], valid_lengths: Optional[torch.Tensor], shared_cache: Optional[Dict[str, Any]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    rprep_key = ("ragged_prep", t, n, id(k_cu_seqlens), id(q_cu_seqlens), id(prefix_lens), id(q_req_ids), id(q_positions), id(valid_lengths), max_kv_len)
    if shared_cache is not None and rprep_key in shared_cache:
        return shared_cache[rprep_key]
    cu_k = _as_int_t(k_cu_seqlens, dev)
    num_reqs = max(1, cu_k.numel() - 1) if cu_k is not None else 1
    eff_max_kv = int(max_kv_len) if max_kv_len is not None else ((int((cu_k[1:] - cu_k[:-1]).max().item()) if cu_k.numel() > 1 else n) if cu_k is not None else n)
    if eff_max_kv == 0 or n == 0:
        empty_i32, empty_i64 = torch.empty((0,), device=dev, dtype=torch.int32), torch.empty((0,), device=dev, dtype=torch.int64)
        res = (empty_i32, empty_i32, empty_i64, empty_i64, empty_i32, 0)
        if shared_cache is not None:
            shared_cache[rprep_key] = res
        return res
    has_cu_q = q_cu_seqlens is not None and int(q_cu_seqlens.numel()) >= 2
    cu_q_arg = _as_int_t(q_cu_seqlens, dev) if has_cu_q else None
    q_req_arg = _as_int_t(q_req_ids, dev, flatten=True)
    q_pos_in_arg = _as_int_t(q_positions, dev, dtype=torch.int64, flatten=True)
    pref_arg = _as_int_t(prefix_lens, dev)
    has_vlens = valid_lengths is not None and int(valid_lengths.numel()) == t
    vlens_arg = _as_int_t(valid_lengths, dev, flatten=True) if has_vlens else None
    ks = torch.empty((t,), device=dev, dtype=torch.int32)
    ke = torch.empty((t,), device=dev, dtype=torch.int32)
    row_kv_len = torch.empty((t,), device=dev, dtype=torch.int64)
    q_pos_out = torch.empty((t,), device=dev, dtype=torch.int64)
    eff_valid_lengths = torch.empty((t,), device=dev, dtype=torch.int32)
    _ragged_score_prep_kernel[(triton.cdiv(t, 128),)](
        cu_k if cu_k is not None else ks, cu_q_arg if cu_q_arg is not None else ks, q_req_arg if q_req_arg is not None else ks,
        q_pos_in_arg if q_pos_in_arg is not None else ks, pref_arg if pref_arg is not None else ks, vlens_arg if vlens_arg is not None else ks,
        ks, ke, row_kv_len, q_pos_out, eff_valid_lengths, t, eff_max_kv, num_reqs,
        (int(cu_q_arg.numel()) - 1) if cu_q_arg is not None else 1, n,
        HAS_CU_K=(cu_k is not None), HAS_CU_Q=has_cu_q, HAS_Q_REQ=(q_req_arg is not None),
        HAS_Q_POS=(q_pos_in_arg is not None), HAS_PREF=(pref_arg is not None), HAS_VLENS=has_vlens, BLOCK_T=128, num_warps=4,
    )
    res = (ks, ke, row_kv_len, q_pos_out, eff_valid_lengths, eff_max_kv)
    if shared_cache is not None:
        shared_cache[rprep_key] = res
    return res


def _paged_schedule(context_lens: torch.Tensor, block_kv: int, device):
    num_sms = torch.cuda.get_device_properties(device).multi_processor_count
    try:
        meta_fn = _deep_gemm.get_legacy_paged_mqa_logits_metadata
    except AttributeError:
        meta_fn = _deep_gemm.get_paged_mqa_logits_metadata
    return meta_fn(context_lens, block_kv, num_sms)


def _run_decode_paged_prep(
    t: int, max_ctx: int, dev: torch.device, kv_lens: torch.Tensor, valid_lengths: Optional[torch.Tensor]
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    kv_i32 = _as_int_t(kv_lens, dev, dtype=torch.int32, flatten=True, allow_int64=False)
    assert kv_i32 is not None
    has_vlens = valid_lengths is not None and valid_lengths is not kv_lens and int(valid_lengths.numel()) == t
    vlens_arg = _as_int_t(valid_lengths, dev, dtype=torch.int32, flatten=True, allow_int64=False) if has_vlens else kv_i32
    q_pos, row_kv_len = torch.empty((t,), device=dev, dtype=torch.int32), torch.empty((t,), device=dev, dtype=torch.int32)
    ctx, eff_valid_lengths = torch.empty((t, 1), device=dev, dtype=torch.int32), torch.empty((t,), device=dev, dtype=torch.int32)
    _decode_paged_prep_kernel[(triton.cdiv(t, 128),)](
        kv_i32, vlens_arg, q_pos, row_kv_len, ctx, eff_valid_lengths, t, max_ctx, HAS_VLENS=has_vlens, BLOCK_T=128, num_warps=4,
    )
    return q_pos, row_kv_len, ctx, eff_valid_lengths


def _build_decode_causal_vlens(
    t: int, max_ctx: int, dev: torch.device, kv_lens: torch.Tensor,
    cu_seqlens_q: Optional[torch.Tensor], valid_lengths: Optional[torch.Tensor], shared_cache: Optional[Dict[str, Any]],
) -> torch.Tensor:
    ckey = ("causal_paged_vlens", max_ctx, t, id(kv_lens), id(cu_seqlens_q), id(valid_lengths))
    if shared_cache is not None and ckey in shared_cache:
        return shared_cache[ckey]
    if cu_seqlens_q is None and int(kv_lens.shape[0]) == t:
        _, _, _, eff_valid_lengths = _run_decode_paged_prep(t, max_ctx, dev, kv_lens, valid_lengths)
    else:
        _, q_pos_raw, row_kv_raw, _, is_pad = _row_window_metadata(kv_lens, cu_seqlens_q, t_rows=t)
        q_pos, row_kv_len = q_pos_raw.masked_fill(is_pad, -1), row_kv_raw.masked_fill(is_pad, 0)
        if valid_lengths is not None:
            vlens = valid_lengths.to(device=dev, dtype=torch.int32).reshape(-1)
            if int(vlens.numel()) == t:
                row_kv_len = vlens.clamp(min=0, max=max_ctx).masked_fill(is_pad, 0)
                q_pos = torch.minimum(q_pos, row_kv_len - 1)
        eff_valid_lengths = torch.minimum(row_kv_len, (q_pos + 1).clamp(min=0)).clamp(min=0, max=max_ctx).contiguous()
    if shared_cache is not None:
        shared_cache[ckey] = eff_valid_lengths
    return eff_valid_lengths


def _build_paged_score_prep(
    bt2: torch.Tensor, block_kv: int, max_ctx: int, t: int, dev: torch.device,
    kv_lens: torch.Tensor, cu_seqlens_q: Optional[torch.Tensor], valid_lengths: Optional[torch.Tensor],
):
    if cu_seqlens_q is None and int(kv_lens.shape[0]) == t:
        q_pos, row_kv_len, ctx, eff_valid_lengths = _run_decode_paged_prep(t, max_ctx, dev, kv_lens, valid_lengths)
        return (bt2 if bt2.device == dev else bt2.to(dev)), q_pos, row_kv_len, ctx, _paged_schedule(ctx, block_kv, dev), eff_valid_lengths
    req, q_pos_raw, row_kv_raw, _, is_pad = _row_window_metadata(kv_lens, cu_seqlens_q, t_rows=t)
    q_pos, row_kv_len = q_pos_raw.masked_fill(is_pad, -1).contiguous(), row_kv_raw.masked_fill(is_pad, 0).contiguous()
    if valid_lengths is not None:
        vlens = valid_lengths.to(device=dev, dtype=torch.int32).reshape(-1)
        if int(vlens.numel()) == t:
            row_kv_len = vlens.clamp(min=0, max=max_ctx).masked_fill(is_pad, 0).contiguous()
            q_pos = torch.minimum(q_pos, row_kv_len - 1).contiguous()
    bt_rows = bt2.index_select(0, req.to(bt2.device))
    if bt_rows.device != dev:
        bt_rows = bt_rows.to(dev)
    ctx = row_kv_len.clamp(min=1).view(t, 1)
    eff_valid_lengths = torch.minimum(row_kv_len, (q_pos + 1).clamp(min=0)).clamp(min=0, max=max_ctx).contiguous()
    return bt_rows, q_pos, row_kv_len, ctx, _paged_schedule(ctx, block_kv, dev), eff_valid_lengths


def fp8_indexer_paged_score_topk(
    q_fp8: torch.Tensor, w_fold: torch.Tensor, packed_cache: torch.Tensor, kv_lens: torch.Tensor,
    block_table: torch.Tensor, index_topk: int, cu_seqlens_q: Optional[torch.Tensor] = None,
    num_init_tokens: int = 16, num_local_tokens: int = 1024, is_cuda_graph: bool = False,
    engine_block_size: int = 128, valid_lengths: Optional[torch.Tensor] = None,
    remapped_block_table: Optional[torch.Tensor] = None, shared_cache: Optional[Dict[str, Any]] = None,
) -> torch.Tensor:
    """Paged FP8 indexer score + topk (decode / verify / graph-safe prefill)."""
    del is_cuda_graph
    assert _HAS_DEEP_GEMM
    t, h, d = q_fp8.shape
    dev = q_fp8.device
    if t == 0 or index_topk <= 0:
        return torch.empty((t, index_topk), device=dev, dtype=torch.int32)
    sub_bs = int(packed_cache.shape[1])
    max_ctx_static = int(remapped_block_table.shape[1]) * sub_bs if remapped_block_table is not None else int(block_table.shape[1]) * int(engine_block_size)
    if max_ctx_static == 0:
        return torch.full((t, index_topk), -1, device=dev, dtype=torch.int32)
    if index_topk == 2048 and 0 < max_ctx_static <= 2048 and _get_fast_topk_v2() is not None:
        return fill_causal_topk_indices(_build_decode_causal_vlens(t, max_ctx_static, dev, kv_lens, cu_seqlens_q, valid_lengths, shared_cache), 2048)
    if remapped_block_table is not None:
        bt2, block_kv = remapped_block_table, sub_bs
    else:
        bt_key = ("remapped_bt", id(block_table), tuple(block_table.shape), int(engine_block_size), sub_bs)
        cached_bt = shared_cache[bt_key] if (shared_cache is not None and bt_key in shared_cache) else None
        if cached_bt is not None:
            bt2, block_kv = cached_bt
        else:
            bt2, block_kv = _remap_block_table(block_table, engine_block_size, sub_bs)
            if shared_cache is not None:
                shared_cache[bt_key] = (bt2, block_kv)
    max_ctx = bt2.shape[1] * block_kv
    if max_ctx == 0:
        return torch.full((t, index_topk), -1, device=dev, dtype=torch.int32)
    prep_key = ("paged_prep", id(bt2), tuple(bt2.shape), block_kv, t, id(kv_lens), id(cu_seqlens_q), id(valid_lengths))
    prep = shared_cache[prep_key] if (shared_cache is not None and prep_key in shared_cache) else None
    if prep is None:
        prep = _build_paged_score_prep(bt2, block_kv, max_ctx, t, dev, kv_lens, cu_seqlens_q, valid_lengths)
        if shared_cache is not None:
            shared_cache[prep_key] = prep
    bt_rows, q_pos, row_kv_len, ctx, schedule, eff_valid_lengths = prep
    logits = _deep_gemm.fp8_paged_mqa_logits(
        q_fp8.view(t, 1, h, d).contiguous(), packed_cache.view(packed_cache.shape[0], sub_bs, 1, INDEXER_ENTRY_BYTES),
        w_fold.contiguous(), ctx, bt_rows, schedule, max_ctx,
    )
    apply_indexer_window_mask(logits, q_pos, row_kv_len, None, num_init_tokens, num_local_tokens)
    return select_indexer_topk(logits, index_topk, valid_lengths=eff_valid_lengths, offset=0, valid_lengths_prevalidated=True)


def fp8_indexer_ragged_score_topk(
    q_fp8: torch.Tensor, w_fold: torch.Tensor, k_fp8: torch.Tensor, k_scale: torch.Tensor,
    k_cu_seqlens: torch.Tensor, q_cu_seqlens: Optional[torch.Tensor], index_topk: int,
    num_init_tokens: int = 16, num_local_tokens: int = 1024, prefix_lens: Optional[torch.Tensor] = None,
    max_kv_len: Optional[int] = None, q_req_ids: Optional[torch.Tensor] = None,
    q_positions: Optional[torch.Tensor] = None, valid_lengths: Optional[torch.Tensor] = None,
    shared_cache: Optional[Dict[str, Any]] = None,
) -> torch.Tensor:
    """Ragged FP8 indexer score + topk (cacheless prefill)."""
    assert _HAS_DEEP_GEMM
    t, n, dev = q_fp8.shape[0], k_fp8.shape[0], q_fp8.device
    if t == 0 or index_topk <= 0:
        return torch.empty((t, index_topk), device=dev, dtype=torch.int32)
    ks, ke, row_kv_len, q_pos, eff_valid_lengths, eff_max_kv = build_ragged_score_prep(
        t, n, dev, k_cu_seqlens, q_cu_seqlens, prefix_lens, max_kv_len, q_req_ids, q_positions, valid_lengths, shared_cache=shared_cache,
    )
    if eff_max_kv == 0 or n == 0:
        return torch.full((t, index_topk), -1, device=dev, dtype=torch.int32)
    if index_topk == 2048 and 0 < eff_max_kv <= 2048 and _get_fast_topk_v2() is not None:
        return fill_causal_topk_indices(eff_valid_lengths, 2048)
    logits = _deep_gemm.fp8_mqa_logits(q_fp8.contiguous(), (k_fp8.contiguous(), k_scale.contiguous()), w_fold.contiguous(), ks, ke, False, eff_max_kv)
    apply_indexer_window_mask(logits, q_pos, row_kv_len, None, num_init_tokens, num_local_tokens)
    return select_indexer_topk(logits, index_topk, valid_lengths=eff_valid_lengths, offset=0, valid_lengths_prevalidated=True)
