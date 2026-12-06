"""ERNIE-5.5 D-layer FP8 DSA prefill scoring, top-k selection, and FlashIndexer head selection."""

from __future__ import annotations

from typing import Optional, Tuple, Union

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from rtp_llm.models_py.kernels.cuda.fast_topk import fast_topk_transform_ragged_fused
from rtp_llm.models_py.modules.ernie55.sparse_attn.sparse_mla_dispatch import (
    _RTP_DSV4_PERSISTENT_TOPK,
    _RTP_FAST_TOPK_V2_VARIABLE,
    FP8_E4M3_MAX,
    _align_sparse_k,
    _align_up,
    _can_use_sm10x_topk_v3,
    _get_dg_sm100_mqa_funcs,
    _get_sm10x_topk_v3_workspace,
    _get_sm120_topk_workspace,
    deep_gemm,
    get_sm,
    is_sm12x,
    rtp_llm_ops,
)
from rtp_llm.models_py.triton_kernels.legacy_fp8_indexer_score import (
    legacy_fp8_mqa_logits,
)


@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "x_stride_t",
        "x_stride_h",
        "out_stride_t",
        "out_stride_h",
        "freqs_stride_t",
    ]
)
def _indexer_half_split_rope_128_bf16_kernel(
    x_ptr,
    freqs_ri_ptr,
    out_ptr,
    num_tokens,
    x_stride_t,
    x_stride_h,
    out_stride_t,
    out_stride_h,
    freqs_stride_t,
    freqs_stride_k,
    NUM_HEADS: tl.constexpr,
):
    pid_t = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    if pid_t >= num_tokens or pid_h >= NUM_HEADS:
        return

    half_offs = tl.arange(0, 32)
    tail_offs = 64 + tl.arange(0, 64)

    in_base = x_ptr + pid_t * x_stride_t + pid_h * x_stride_h
    first = tl.load(in_base + half_offs).to(tl.float32)
    second = tl.load(in_base + 32 + half_offs).to(tl.float32)
    rest = tl.load(in_base + tail_offs)

    f_base = freqs_ri_ptr + pid_t * freqs_stride_t + half_offs * freqs_stride_k
    cos_v = tl.load(f_base)
    sin_v = tl.load(f_base + 1)

    out_first = (first * cos_v - second * sin_v).to(tl.bfloat16)
    out_second = (second * cos_v + first * sin_v).to(tl.bfloat16)

    out_base = out_ptr + pid_t * out_stride_t + pid_h * out_stride_h
    tl.store(out_base + half_offs, out_first)
    tl.store(out_base + 32 + half_offs, out_second)
    tl.store(out_base + tail_offs, rest)


def apply_indexer_half_split_rope_bf16(
    x_bf16: torch.Tensor,
    freqs_cis: torch.Tensor,
) -> torch.Tensor:
    """Half-split RoPE on the first 64 of 128 channels (``x_bf16`` is ``[T, H, 128]`` or ``[S, 128]``)."""
    is_2d = x_bf16.ndim == 2
    if is_2d:
        x_3d = x_bf16.unsqueeze(1)
    elif x_bf16.ndim == 3:
        x_3d = x_bf16
    else:
        raise ValueError(f"Expected 2D or 3D indexer tensor, got {tuple(x_bf16.shape)}")

    num_tokens, num_heads, head_dim = x_3d.shape
    if head_dim != 128:
        raise ValueError(f"Expected indexer head_dim=128, got {head_dim}")
    if freqs_cis.dtype != torch.complex64 or freqs_cis.shape != (num_tokens, 32):
        raise ValueError(
            f"freqs_cis must be complex64 [{num_tokens}, 32], got dtype={freqs_cis.dtype}, shape={tuple(freqs_cis.shape)}"
        )

    x_in = x_3d if x_3d.dtype == torch.bfloat16 else x_3d.to(torch.bfloat16)
    if x_in.stride(-1) != 1:
        x_in = x_in.contiguous()

    out = torch.empty_like(x_in)
    if num_tokens > 0:
        freqs_ri = torch.view_as_real(freqs_cis)
        _indexer_half_split_rope_128_bf16_kernel[(num_tokens, num_heads)](
            x_in,
            freqs_ri,
            out,
            num_tokens,
            x_in.stride(0),
            x_in.stride(1),
            out.stride(0),
            out.stride(1),
            freqs_ri.stride(0),
            freqs_ri.stride(1),
            NUM_HEADS=num_heads,
            num_warps=2,
        )
    return out.squeeze(1) if is_2d else out


def _hadamard_rotate_bf16(x_bf16: torch.Tensor) -> torch.Tensor:
    from fast_hadamard_transform import hadamard_transform

    if x_bf16.dtype != torch.bfloat16:
        x_bf16 = x_bf16.to(torch.bfloat16)
    if not x_bf16.is_contiguous():
        x_bf16 = x_bf16.contiguous()
    dim = int(x_bf16.shape[-1])
    return hadamard_transform(x_bf16, scale=dim**-0.5)


def build_hadamard_128_bf16(device: torch.device) -> torch.Tensor:
    """Build exact +-1.0 Sylvester-Hadamard matrix [128, 128] in bfloat16 (cold init)."""
    y = torch.eye(128, device=device, dtype=torch.float32).reshape(128, *([2] * 7))
    for bit in range(7):
        axis = bit + 1
        a = y.select(axis, 0)
        b = y.select(axis, 1)
        y = torch.stack((a + b, a - b), dim=axis)
    return y.reshape(128, 128).to(torch.bfloat16).contiguous()


@triton.jit(do_not_specialize=["num_rows", "score_scale"])
def _quant_indexer_q_fold_kernel(
    q_ptr,
    w_ptr,
    q_fp8_ptr,
    w_fold_ptr,
    num_rows,
    score_scale,
    FP8_MAX: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    if pid >= num_rows:
        return

    d_offs = tl.arange(0, 128)
    q_f32 = tl.load(q_ptr + pid * 128 + d_offs).to(tl.float32)
    absmax = tl.max(tl.abs(q_f32), axis=0)
    scale = tl.maximum(absmax * (1.0 / FP8_MAX), 1e-12)
    q_q = tl.clamp(q_f32 / scale, -FP8_MAX, FP8_MAX).to(tl.float8e4nv)
    tl.store(q_fp8_ptr + pid * 128 + d_offs, q_q)

    w_f32 = tl.load(w_ptr + pid).to(tl.float32)
    tl.store(w_fold_ptr + pid, w_f32 * scale * score_scale)


@triton.jit(do_not_specialize=["num_rows"])
def _quant_indexer_k_kernel(
    k_ptr,
    k_fp8_ptr,
    k_scale_ptr,
    num_rows,
    FP8_MAX: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    if pid >= num_rows:
        return

    d_offs = tl.arange(0, 128)
    k_f32 = tl.load(k_ptr + pid * 128 + d_offs).to(tl.float32)
    absmax = tl.max(tl.abs(k_f32), axis=0)
    scale = tl.maximum(absmax * (1.0 / FP8_MAX), 1e-12)
    k_q = tl.clamp(k_f32 / scale, -FP8_MAX, FP8_MAX).to(tl.float8e4nv)
    tl.store(k_fp8_ptr + pid * 128 + d_offs, k_q)
    tl.store(k_scale_ptr + pid, scale)


@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "num_docs",
        "window_size",
    ]
)
def _build_d_indexer_bounds_kernel(
    pos_ptr,
    cu_q_ptr,
    cu_kv_ptr,
    ks_ptr,
    ke_ptr,
    remote_lens_ptr,
    win_kv_start_ptr,
    win_lens_ptr,
    num_tokens,
    num_docs,
    window_size,
):
    pid_t = tl.program_id(0).to(tl.int64)
    if pid_t >= num_tokens:
        return

    lo = tl.zeros((), dtype=tl.int32)
    hi = num_docs.to(tl.int32)
    while lo + 1 < hi:
        mid = (lo + hi) >> 1
        mid_q = tl.load(cu_q_ptr + mid).to(tl.int64)
        if pid_t < mid_q:
            hi = mid
        else:
            lo = mid
    doc_id = lo

    p = tl.load(pos_ptr + pid_t).to(tl.int32)
    doc_kv_start = tl.load(cu_kv_ptr + doc_id).to(tl.int32)
    doc_kv_end = tl.load(cu_kv_ptr + doc_id + 1).to(tl.int32)
    doc_kv_len = doc_kv_end - doc_kv_start

    rem_len = tl.minimum(tl.maximum(0, p - window_size + 1), doc_kv_len)
    ks = doc_kv_start
    ke = doc_kv_start + rem_len

    win_rel_lo = tl.maximum(0, p - window_size + 1)
    win_rel_hi = tl.minimum(p, doc_kv_len - 1)
    win_len = tl.maximum(0, win_rel_hi - win_rel_lo + 1)
    win_kv_start = doc_kv_start + win_rel_lo

    tl.store(ks_ptr + pid_t, ks)
    tl.store(ke_ptr + pid_t, ke)
    tl.store(remote_lens_ptr + pid_t, rem_len)
    tl.store(win_kv_start_ptr + pid_t, win_kv_start)
    tl.store(win_lens_ptr + pid_t, win_len)


@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "top_remote_stride_t",
        "out_stride_t",
    ]
)
def _pack_d_indexer_remote_window_indices_kernel(
    top_remote_ptr,
    ks_ptr,
    remote_lens_ptr,
    win_kv_start_ptr,
    win_lens_ptr,
    out_indices_ptr,
    topk_len_ptr,
    num_tokens,
    top_remote_stride_t,
    out_stride_t,
    TOPK: tl.constexpr,
    K_PAD64: tl.constexpr,
    BLOCK_K: tl.constexpr,
    DIRECT_ALL_REMOTE: tl.constexpr,
):
    pid_t = tl.program_id(0).to(tl.int64)
    if pid_t >= num_tokens:
        return

    rem_len = tl.load(remote_lens_ptr + pid_t).to(tl.int32)
    n_rem = tl.minimum(rem_len, TOPK)
    win_start = tl.load(win_kv_start_ptr + pid_t).to(tl.int32)
    win_len = tl.load(win_lens_ptr + pid_t).to(tl.int32)
    total_valid = n_rem + win_len
    tl.store(topk_len_ptr + pid_t, total_valid)

    ks = tl.load(ks_ptr + pid_t).to(tl.int32) if DIRECT_ALL_REMOTE else 0
    out_row = out_indices_ptr + pid_t * out_stride_t
    rem_row = top_remote_ptr + pid_t * top_remote_stride_t
    k_offs = tl.arange(0, BLOCK_K)

    for k_base in range(0, K_PAD64, BLOCK_K):
        idx = k_base + k_offs
        mask = idx < K_PAD64
        if DIRECT_ALL_REMOTE:
            rem_val = ks + idx
        else:
            rem_val = tl.load(
                rem_row + idx,
                mask=(idx < n_rem) & mask,
                other=-1,
            ).to(tl.int32)
        win_val = win_start + (idx - n_rem)
        val = tl.where(
            idx < n_rem,
            rem_val,
            tl.where(idx < total_valid, win_val, -1),
        )
        tl.store(out_row + idx, val.to(tl.int32), mask=mask)


_MAX_PREFILL_LOGITS_ELEMS = 1 << 27  # 128M float32 = 512 MiB cap per Q chunk

_MAX_PREFILL_LOGITS_ELEMS_SM10X = (
    1 << 31
)  # 2G float32 = 8 GiB cap on SM10x (eliminates 64K reuse chunk splits)


def _prefill_score_chunk_q(
    num_q: int,
    num_k: int,
    *,
    max_elems: int = _MAX_PREFILL_LOGITS_ELEMS,
    max_q_rows: Optional[int] = None,
) -> int:
    if num_q <= 0:
        return 1
    cap = num_q
    if num_k > 0 and num_q * num_k > max_elems:
        raw = max(256, max_elems // num_k)
        cap = min(cap, max(256, (raw // 256) * 256))
    if max_q_rows is not None and int(max_q_rows) > 0 and cap > int(max_q_rows):
        raw_rows = max(256, int(max_q_rows))
        cap = min(cap, max(256, (raw_rows // 256) * 256))
    return cap


def _score_mqa_logits_raw(
    q_fp8: torch.Tensor,
    k_fp8: torch.Tensor,
    k_scale: torch.Tensor,
    w_fold: torch.Tensor,
    ks: torch.Tensor,
    ke: torch.Tensor,
    *,
    clean_logits: bool = False,
    pack_to_row_start: bool = False,
    out: Optional[torch.Tensor] = None,
    out_cols: Optional[int] = None,
    max_seqlen_k: int = 0,
) -> torch.Tensor:
    num_q = int(q_fp8.shape[0])
    num_heads = int(q_fp8.shape[1])
    num_k = int(k_fp8.shape[0])
    sm_major = get_sm(q_fp8.device)[0]
    if (
        out is None
        and out_cols is None
        and sm_major == 10
        and num_heads in (8, 32, 64)
        and deep_gemm is not None
    ):
        compressed_k = (
            int(max_seqlen_k)
            if (pack_to_row_start and (not clean_logits) and int(max_seqlen_k) > 0)
            else 0
        )
        if (not pack_to_row_start) or compressed_k > 0:
            fp8_fp4_mqa, get_mqa_meta, _, fp8_mqa = _get_dg_sm100_mqa_funcs()
            block_q = 128 // num_heads
            num_q_blocks = (num_q + block_q - 1) // block_q if num_q > 0 else 0
            if (
                fp8_mqa is not None
                and num_q > 0
                and num_k > 0
                and num_q_blocks <= 16384
            ):
                ks_c = ks if ks.is_contiguous() else ks.contiguous()
                ke_c = ke if ke.is_contiguous() else ke.contiguous()
                q_c = q_fp8 if q_fp8.is_contiguous() else q_fp8.contiguous()
                k_c = k_fp8 if k_fp8.is_contiguous() else k_fp8.contiguous()
                ks_f = k_scale if k_scale.is_contiguous() else k_scale.contiguous()
                w_c = w_fold if w_fold.stride(-1) == 1 else w_fold.contiguous()
                return fp8_mqa(
                    q_c,
                    (k_c, ks_f),
                    w_c,
                    ks_c,
                    ke_c,
                    bool(clean_logits),
                    compressed_k,
                )
            if (
                fp8_fp4_mqa is not None
                and get_mqa_meta is not None
                and num_q > 0
                and num_k > 0
                and num_q_blocks <= 16384
            ):
                ks_c = ks if ks.is_contiguous() else ks.contiguous()
                ke_c = ke if ke.is_contiguous() else ke.contiguous()
                q_c = q_fp8 if q_fp8.is_contiguous() else q_fp8.contiguous()
                k_c = k_fp8 if k_fp8.is_contiguous() else k_fp8.contiguous()
                ks_f = k_scale if k_scale.is_contiguous() else k_scale.contiguous()
                sched = get_mqa_meta(ks_c, ke_c, num_k, num_heads)
                return fp8_fp4_mqa(
                    (q_c, None),
                    (k_c, ks_f),
                    w_fold,
                    ks_c,
                    ke_c,
                    bool(clean_logits),
                    compressed_k,
                    torch.float32,
                    sched,
                )
    if (
        not pack_to_row_start
        and out is None
        and out_cols is None
        and sm_major == 9
        and num_heads in (32, 64)
        and deep_gemm is not None
    ):
        _, _, _, fp8_mqa = _get_dg_sm100_mqa_funcs()
        if fp8_mqa is not None:
            return fp8_mqa(
                q_fp8,
                (k_fp8, k_scale),
                w_fold,
                ks,
                ke,
                bool(clean_logits),
                0,
            )
    logits = legacy_fp8_mqa_logits(
        q_fp8,
        (k_fp8, k_scale),
        w_fold,
        ks,
        ke,
        clean_logits=bool(clean_logits),
        max_seqlen_k=0,
    )
    if pack_to_row_start:
        target_cols = (
            int(out_cols)
            if out_cols is not None
            else (
                int(max_seqlen_k)
                if int(max_seqlen_k) > 0
                else (int(out.shape[1]) if out is not None else num_k)
            )
        )
        packed = (
            out
            if out is not None
            else torch.empty(
                (num_q, target_cols), dtype=torch.float32, device=q_fp8.device
            )
        )
        if num_q > 0 and target_cols > 0:
            _indexer_pack_ragged_logits_kernel[(num_q, triton.cdiv(target_cols, 256))](
                logits,
                ks,
                ke,
                packed,
                num_q,
                num_k,
                logits.stride(0),
                packed.stride(0),
                target_cols,
                USE_KE_DIFF=True,
                BLOCK_N=256,
                num_warps=4,
            )
        return packed
    if out is not None:
        out[:, : logits.shape[1]].copy_(logits)
        return out
    return logits


@triton.jit(do_not_specialize=["num_rows", "idx_stride_m"])
def _indexer_add_ks_offset_inplace_kernel(
    idx_ptr,
    ks_ptr,
    num_rows,
    idx_stride_m,
    TOPK: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    if pid >= num_rows:
        return
    ks_v = tl.load(ks_ptr + pid).to(tl.int32)
    if ks_v == 0:
        return
    row_ptr = idx_ptr + pid * idx_stride_m
    offs = tl.arange(0, BLOCK_K)
    for k0 in range(0, TOPK, BLOCK_K):
        cols = k0 + offs
        m = cols < TOPK
        v = tl.load(row_ptr + cols, mask=m, other=-1).to(tl.int32)
        v_out = tl.where(v >= 0, v + ks_v, -1)
        tl.store(row_ptr + cols, v_out, mask=m)


@triton.jit(
    do_not_specialize=[
        "num_rows",
        "num_k",
        "in_stride_m",
        "out_stride_m",
        "max_cols",
    ]
)
def _indexer_pack_ragged_logits_kernel(
    in_ptr,
    ks_ptr,
    rem_len_ptr,
    out_ptr,
    num_rows,
    num_k,
    in_stride_m,
    out_stride_m,
    max_cols,
    USE_KE_DIFF: tl.constexpr = False,
    BLOCK_N: tl.constexpr = 256,
):
    pid_m = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1).to(tl.int64)
    if pid_m >= num_rows:
        return
    ks_v = tl.load(ks_ptr + pid_m).to(tl.int64)
    if USE_KE_DIFF:
        ke_v = tl.load(rem_len_ptr + pid_m).to(tl.int64)
        diff = ke_v - ks_v
        diff = tl.where(diff > 0, diff, 0)
        mc = max_cols.to(tl.int64)
        rem_len = tl.where(diff < mc, diff, mc)
    else:
        rem_len = tl.load(rem_len_ptr + pid_m).to(tl.int64)
    c0 = pid_n * BLOCK_N
    if c0 >= rem_len:
        return
    cols = c0 + tl.arange(0, BLOCK_N).to(tl.int64)
    src_cols = ks_v + cols
    valid = (cols < rem_len) & (src_cols >= 0) & (src_cols < num_k)
    vals = tl.load(
        in_ptr + pid_m * in_stride_m + src_cols,
        mask=valid,
        other=-float("inf"),
    ).to(tl.float32)
    tl.store(out_ptr + pid_m * out_stride_m + cols, vals, mask=cols < rem_len)


@triton.jit(
    do_not_specialize=[
        "num_rows",
        "num_k",
        "in_stride_m",
        "out_stride_m",
    ]
)
def _indexer_mask_ragged_logits_kernel(
    in_ptr,
    ks_ptr,
    ke_ptr,
    rem_len_ptr,
    out_ptr,
    num_rows,
    num_k,
    in_stride_m,
    out_stride_m,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1).to(tl.int64)
    if pid_m >= num_rows:
        return
    c0 = pid_n * BLOCK_N
    if c0 >= num_k:
        return
    ks_v = tl.load(ks_ptr + pid_m).to(tl.int64)
    ke_v = tl.load(ke_ptr + pid_m).to(tl.int64)
    rem_len = tl.load(rem_len_ptr + pid_m).to(tl.int64)
    hi_v = tl.minimum(ke_v, ks_v + rem_len)
    cols = c0 + tl.arange(0, BLOCK_N).to(tl.int64)
    in_bounds = cols < num_k
    valid = in_bounds & (cols >= ks_v) & (cols < hi_v)
    vals = tl.load(
        in_ptr + pid_m * in_stride_m + cols,
        mask=valid,
        other=-float("inf"),
    ).to(tl.float32)
    tl.store(
        out_ptr + pid_m * out_stride_m + cols,
        tl.where(valid, vals, -float("inf")),
        mask=in_bounds,
    )


@triton.jit(
    do_not_specialize=[
        "num_rows",
        "k_eff",
        "vals_stride_m",
        "idx_stride_m",
        "out_stride_m",
    ]
)
def _indexer_finalize_small_topk_kernel(
    top_vals_ptr,
    top_idx_ptr,
    rem_len_ptr,
    out_ptr,
    num_rows,
    k_eff,
    vals_stride_m,
    idx_stride_m,
    out_stride_m,
    TOPK: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    if pid_m >= num_rows:
        return
    rem_len = tl.load(rem_len_ptr + pid_m).to(tl.int32)
    out_row = out_ptr + pid_m * out_stride_m
    vals_row = top_vals_ptr + pid_m * vals_stride_m
    idx_row = top_idx_ptr + pid_m * idx_stride_m
    offs = tl.arange(0, BLOCK_K)
    for k0 in range(0, TOPK, BLOCK_K):
        cols = k0 + offs
        m = cols < TOPK
        in_k = (cols < k_eff) & (cols < rem_len)
        tv = tl.load(vals_row + cols, mask=in_k, other=-float("inf")).to(tl.float32)
        ti = tl.load(idx_row + cols, mask=in_k, other=-1).to(tl.int32)
        valid = in_k & (tv > -float("inf")) & (tv == tv)
        tl.store(out_row + cols, tl.where(valid, ti, -1), mask=m)


def _run_sm10x_zero_offset_topk(
    logits: torch.Tensor,
    remote_lens: torch.Tensor,
    out_buf: torch.Tensor,
    topk_i: int,
    num_k: int,
    topk_workspace: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Dispatch zero-offset SM10x top-k directly to ``rtp_llm_ops.topk_v3``."""
    rl_c = remote_lens if remote_lens.is_contiguous() else remote_lens.contiguous()
    ws = _get_sm10x_topk_v3_workspace(logits.device, topk_workspace)
    rtp_llm_ops.topk_v3(logits, rl_c, out_buf, ws, topk_i, int(num_k))
    return out_buf


def _select_remote_topk(
    logits: torch.Tensor,
    ks: torch.Tensor,
    ke: torch.Tensor,
    remote_lens: torch.Tensor,
    topk: int,
    *,
    out: Optional[torch.Tensor] = None,
    topk_workspace: Optional[torch.Tensor] = None,
    ks_is_zero: bool = False,
) -> torch.Tensor:
    num_q, num_k = int(logits.shape[0]), int(logits.shape[1])
    topk_i = int(topk)
    if num_q == 0:
        return (
            out
            if out is not None
            else torch.empty((0, topk_i), dtype=torch.int32, device=logits.device)
        )

    if is_sm12x(logits.device):
        if topk_i in (512, 1024, 2048) and _RTP_DSV4_PERSISTENT_TOPK is not None:
            packed_cols = max(16, _align_up(num_k, 16))
            packed = torch.empty(
                (num_q, packed_cols), dtype=torch.float32, device=logits.device
            )
            if num_k > 0:
                _indexer_pack_ragged_logits_kernel[(num_q, triton.cdiv(num_k, 256))](
                    logits,
                    ks,
                    remote_lens,
                    packed,
                    num_q,
                    num_k,
                    logits.stride(0),
                    packed.stride(0),
                    0,
                    USE_KE_DIFF=False,
                    BLOCK_N=256,
                    num_warps=4,
                )
            out_buf = (
                out
                if out is not None
                else torch.empty(
                    (num_q, topk_i), dtype=torch.int32, device=logits.device
                )
            )
            rl_c = (
                remote_lens if remote_lens.is_contiguous() else remote_lens.contiguous()
            )
            ws = (
                topk_workspace
                if topk_workspace is not None
                else _get_sm120_topk_workspace(logits.device, num_rows=num_q)
            )
            rtp_llm_ops.dsv4_persistent_topk(
                packed, rl_c, out_buf, ws, topk_i, packed_cols
            )
            _indexer_add_ks_offset_inplace_kernel[(num_q,)](
                out_buf,
                ks,
                num_q,
                out_buf.stride(0),
                TOPK=topk_i,
                BLOCK_K=256,
                num_warps=4,
            )
            return out_buf
    else:
        if (
            ks_is_zero
            and topk_i in (512, 1024, 2048)
            and num_k > 0
            and _can_use_sm10x_topk_v3(logits.device)
        ):
            out_buf = (
                out
                if out is not None
                else torch.empty(
                    (num_q, topk_i), dtype=torch.int32, device=logits.device
                )
            )
            return _run_sm10x_zero_offset_topk(
                logits,
                remote_lens,
                out_buf,
                topk_i,
                num_k,
                topk_workspace=topk_workspace,
            )
        if topk_i == 2048:
            if out is not None:
                rtp_llm_ops.fast_topk_transform_ragged_fused(
                    logits, remote_lens, out, ks, ks
                )
                return out
            return fast_topk_transform_ragged_fused(
                score=logits,
                lengths=remote_lens,
                topk_indices_offset=ks,
                topk=2048,
                row_starts=ks,
            )
        if topk_i in (512, 1024) and _RTP_FAST_TOPK_V2_VARIABLE is not None:
            out_buf = (
                out
                if out is not None
                else logits.new_empty((num_q, topk_i), dtype=torch.int32)
            )
            rtp_llm_ops.fast_topk_v2_variable(logits, out_buf, remote_lens, ks, topk_i)
            _indexer_add_ks_offset_inplace_kernel[(num_q,)](
                out_buf,
                ks,
                num_q,
                out_buf.stride(0),
                TOPK=topk_i,
                BLOCK_K=256,
                num_warps=4,
            )
            return out_buf

    out_buf = (
        out
        if out is not None
        else torch.empty((num_q, topk_i), dtype=torch.int32, device=logits.device)
    )
    k_eff = min(topk_i, num_k)
    if k_eff <= 0:
        _indexer_finalize_small_topk_kernel[(num_q,)](
            logits,
            ks,
            remote_lens,
            out_buf,
            num_q,
            0,
            0,
            0,
            out_buf.stride(0),
            TOPK=topk_i,
            BLOCK_K=min(256, max(64, _align_up(topk_i, 64))),
            num_warps=2,
        )
        return out_buf

    masked = torch.empty((num_q, num_k), dtype=torch.float32, device=logits.device)
    _indexer_mask_ragged_logits_kernel[(num_q, triton.cdiv(num_k, 256))](
        logits,
        ks,
        ke,
        remote_lens,
        masked,
        num_q,
        num_k,
        logits.stride(0),
        masked.stride(0),
        BLOCK_N=256,
        num_warps=4,
    )
    top_vals, top_idx = torch.topk(masked, k=k_eff, dim=-1)
    _indexer_finalize_small_topk_kernel[(num_q,)](
        top_vals,
        top_idx,
        remote_lens,
        out_buf,
        num_q,
        k_eff,
        top_vals.stride(0),
        top_idx.stride(0),
        out_buf.stride(0),
        TOPK=topk_i,
        BLOCK_K=min(256, max(64, _align_up(topk_i, 64))),
        num_warps=2,
    )
    return out_buf


def _score_and_select_remote_topk_impl(
    q_fp8: torch.Tensor,
    k_fp8: torch.Tensor,
    k_scale: torch.Tensor,
    w_fold: torch.Tensor,
    ks: torch.Tensor,
    ke: torch.Tensor,
    remote_lens: torch.Tensor,
    topk: int,
    *,
    score_chunk_q: Optional[int] = None,
    ks_is_zero: bool = False,
    max_doc_kv: int = 0,
    allow_doc_relative: bool = False,
) -> Tuple[torch.Tensor, bool]:
    num_q = int(q_fp8.shape[0])
    num_k = int(k_fp8.shape[0])
    num_heads = int(q_fp8.shape[1])
    topk_i = int(topk)
    is_sm10x_dev = (get_sm(q_fp8.device)[0] == 10) and (not is_sm12x(q_fp8.device))

    # Multi-doc SM10x compressed logits fast path: writes [m_c, max_doc_kv] packed
    # to column 0 via DeepGEMM schedule_meta and selects directly via topk_v3,
    # avoiding full [m_c, total_kv] logits allocation and fast_topk_transform fallback.
    use_sm10x_multidoc_compressed = (
        (not ks_is_zero)
        and is_sm10x_dev
        and int(max_doc_kv) > 0
        and int(max_doc_kv) < num_k
        and topk_i in (512, 1024, 2048)
        and num_heads in (8, 32, 64)
        and deep_gemm is not None
        and _can_use_sm10x_topk_v3(q_fp8.device)
    )
    if use_sm10x_multidoc_compressed:
        comp_k = int(max_doc_kv)
        chunk_q_md = (
            int(score_chunk_q)
            if (score_chunk_q is not None and int(score_chunk_q) > 0)
            else _prefill_score_chunk_q(
                num_q,
                comp_k,
                max_elems=_MAX_PREFILL_LOGITS_ELEMS_SM10X,
                max_q_rows=16384 * (128 // num_heads),
            )
        )
        ws_v3 = _get_sm10x_topk_v3_workspace(q_fp8.device)
        top_remote = torch.empty(
            (num_q, topk_i), dtype=torch.int32, device=q_fp8.device
        )
        for q0 in range(0, num_q, chunk_q_md):
            q1 = min(num_q, q0 + chunk_q_md)
            ks_c = ks[q0:q1]
            ke_c = ke[q0:q1]
            rl_c = remote_lens[q0:q1]
            logits_c = _score_mqa_logits_raw(
                q_fp8[q0:q1],
                k_fp8,
                k_scale,
                w_fold[q0:q1],
                ks_c,
                ke_c,
                clean_logits=False,
                pack_to_row_start=True,
                max_seqlen_k=comp_k,
            )
            rl_contig = rl_c if rl_c.is_contiguous() else rl_c.contiguous()
            out_c = top_remote[q0:q1]
            rtp_llm_ops.topk_v3(
                logits_c,
                rl_contig,
                out_c,
                ws_v3,
                topk_i,
                int(logits_c.size(1)),
            )
            if not allow_doc_relative:
                _indexer_add_ks_offset_inplace_kernel[(q1 - q0,)](
                    out_c,
                    ks_c,
                    q1 - q0,
                    out_c.stride(0),
                    TOPK=topk_i,
                    BLOCK_K=256,
                    num_warps=4,
                )
            del logits_c
        return top_remote, bool(allow_doc_relative)

    max_chunk_elems = (
        _MAX_PREFILL_LOGITS_ELEMS_SM10X if is_sm10x_dev else _MAX_PREFILL_LOGITS_ELEMS
    )
    chunk_q = (
        int(score_chunk_q)
        if (score_chunk_q is not None and int(score_chunk_q) > 0)
        else _prefill_score_chunk_q(
            num_q,
            num_k,
            max_elems=max_chunk_elems,
            max_q_rows=(16384 * (128 // num_heads)) if is_sm10x_dev else None,
        )
    )

    if (
        is_sm12x(q_fp8.device)
        and topk_i in (512, 1024, 2048)
        and _RTP_DSV4_PERSISTENT_TOPK is not None
    ):
        max_rows = min(num_q, chunk_q)
        logits_cols = max(16, _align_up(num_k, 16))
        logits_buf = torch.empty(
            (max_rows, logits_cols), dtype=torch.float32, device=q_fp8.device
        )
        ws = _get_sm120_topk_workspace(q_fp8.device, num_rows=max_rows)
        top_remote = torch.empty(
            (num_q, topk_i), dtype=torch.int32, device=q_fp8.device
        )
        for q0 in range(0, num_q, chunk_q):
            q1 = min(num_q, q0 + chunk_q)
            m_c = q1 - q0
            ks_c = ks[q0:q1]
            ke_c = ke[q0:q1]
            rl_c = remote_lens[q0:q1]
            if not rl_c.is_contiguous():
                rl_c = rl_c.contiguous()
            logits_c = logits_buf[:m_c]
            _score_mqa_logits_raw(
                q_fp8[q0:q1],
                k_fp8,
                k_scale,
                w_fold[q0:q1],
                ks_c,
                ke_c,
                clean_logits=False,
                pack_to_row_start=True,
                out=logits_c,
                out_cols=logits_cols,
            )
            out_c = top_remote[q0:q1]
            rtp_llm_ops.dsv4_persistent_topk(
                logits_c, rl_c, out_c, ws, topk_i, logits_cols
            )
            if not allow_doc_relative:
                _indexer_add_ks_offset_inplace_kernel[(m_c,)](
                    out_c,
                    ks_c,
                    m_c,
                    out_c.stride(0),
                    TOPK=topk_i,
                    BLOCK_K=256,
                    num_warps=4,
                )
        return top_remote, bool(allow_doc_relative)

    if chunk_q >= num_q:
        logits = _score_mqa_logits_raw(
            q_fp8, k_fp8, k_scale, w_fold, ks, ke, clean_logits=False
        )
        return (
            _select_remote_topk(
                logits, ks, ke, remote_lens, topk_i, ks_is_zero=ks_is_zero
            ),
            bool(ks_is_zero),
        )

    use_sm10x_v3 = (
        ks_is_zero
        and topk_i in (512, 1024, 2048)
        and num_k > 0
        and _can_use_sm10x_topk_v3(q_fp8.device)
    )
    ws_v3 = _get_sm10x_topk_v3_workspace(q_fp8.device) if use_sm10x_v3 else None
    top_remote = torch.empty((num_q, topk_i), dtype=torch.int32, device=q_fp8.device)
    for q0 in range(0, num_q, chunk_q):
        q1 = min(num_q, q0 + chunk_q)
        ks_c = ks[q0:q1]
        ke_c = ke[q0:q1]
        rl_c = remote_lens[q0:q1]
        logits_c = _score_mqa_logits_raw(
            q_fp8[q0:q1],
            k_fp8,
            k_scale,
            w_fold[q0:q1],
            ks_c,
            ke_c,
            clean_logits=False,
        )
        if use_sm10x_v3 and ws_v3 is not None and int(logits_c.size(1)) > 0:
            rl_contig = rl_c if rl_c.is_contiguous() else rl_c.contiguous()
            rtp_llm_ops.topk_v3(
                logits_c,
                rl_contig,
                top_remote[q0:q1],
                ws_v3,
                topk_i,
                int(logits_c.size(1)),
            )
        elif not is_sm12x(q_fp8.device) and topk_i == 2048:
            rtp_llm_ops.fast_topk_transform_ragged_fused(
                logits_c,
                rl_c,
                top_remote[q0:q1],
                ks_c,
                ks_c,
            )
        else:
            _select_remote_topk(
                logits_c,
                ks_c,
                ke_c,
                rl_c,
                topk_i,
                out=top_remote[q0:q1],
                ks_is_zero=ks_is_zero,
            )
        del logits_c
    return top_remote, bool(ks_is_zero)


def _score_and_select_remote_topk(
    q_fp8: torch.Tensor,
    k_fp8: torch.Tensor,
    k_scale: torch.Tensor,
    w_fold: torch.Tensor,
    ks: torch.Tensor,
    ke: torch.Tensor,
    remote_lens: torch.Tensor,
    topk: int,
    *,
    score_chunk_q: Optional[int] = None,
    ks_is_zero: bool = False,
    max_doc_kv: int = 0,
) -> torch.Tensor:
    top_remote, _ = _score_and_select_remote_topk_impl(
        q_fp8,
        k_fp8,
        k_scale,
        w_fold,
        ks,
        ke,
        remote_lens,
        topk,
        score_chunk_q=score_chunk_q,
        ks_is_zero=ks_is_zero,
        max_doc_kv=max_doc_kv,
        allow_doc_relative=False,
    )
    return top_remote


@triton.jit(do_not_specialize=["num_tokens", "hidden_stride_t", "w_stride_t"])
def _flashindexer_fused_gemm_kernel(
    hidden_ptr,
    weight_ptr,
    bias_ptr,
    w_gate_ptr,
    q_i32_ptr,
    q_sel_i32_ptr,
    w_sel_ptr,
    num_tokens,
    hidden_stride_t,
    w_stride_t,
    HIDDEN: tl.constexpr,
    NH: tl.constexpr,
    NH_PAD: tl.constexpr,
    TOPK: tl.constexpr,
    HDI32: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
    m_mask = offs_m < num_tokens
    offs_n = tl.arange(0, NH_PAD).to(tl.int64)
    n_mask = offs_n < NH

    acc = tl.zeros((BLOCK_M, NH_PAD), dtype=tl.float32)
    for k0 in range(0, HIDDEN, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K).to(tl.int64)
        k_mask = offs_k < HIDDEN
        h_tile = tl.load(
            hidden_ptr + offs_m[:, None] * hidden_stride_t + offs_k[None, :],
            mask=m_mask[:, None] & k_mask[None, :],
            other=0.0,
        ).to(tl.bfloat16)
        w_tile = tl.load(
            weight_ptr + offs_n[None, :] * HIDDEN + offs_k[:, None],
            mask=k_mask[:, None] & n_mask[None, :],
            other=0.0,
        ).to(tl.bfloat16)
        acc = tl.dot(h_tile, w_tile, acc)

    bias = tl.load(bias_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)[None, :]
    scores = tl.where(n_mask[None, :], acc + bias, -float("inf"))
    w_vec = tl.load(
        w_gate_ptr + offs_m[:, None] * w_stride_t + offs_n[None, :],
        mask=m_mask[:, None] & n_mask[None, :],
        other=0.0,
    ).to(tl.float32)

    d = tl.arange(0, HDI32).to(tl.int64)
    cur = scores
    for i in range(TOPK):
        idx = tl.argmax(cur, axis=1).to(tl.int32)
        sel_mask = offs_n[None, :] == idx[:, None]
        cur = tl.where(sel_mask, -float("inf"), cur)
        gate_at = tl.sum(tl.where(sel_mask, acc, 0.0), axis=1)
        w_at = tl.sum(tl.where(sel_mask, w_vec, 0.0), axis=1)
        tl.store(w_sel_ptr + offs_m * TOPK + i, w_at * gate_at, mask=m_mask)
        q_off = (
            offs_m[:, None] * NH * HDI32
            + idx[:, None].to(tl.int64) * HDI32
            + d[None, :]
        )
        q_vec = tl.load(q_i32_ptr + q_off, mask=m_mask[:, None], other=0)
        out_off = offs_m[:, None] * TOPK * HDI32 + i * HDI32 + d[None, :]
        tl.store(q_sel_i32_ptr + out_off, q_vec, mask=m_mask[:, None])


@triton.jit(do_not_specialize=["num_tokens", "gates_stride_t"])
def _flashindexer_bias_topk_indices_kernel(
    gates_ptr,
    bias_ptr,
    top_idx_ptr,
    top_gates_ptr,
    num_tokens,
    gates_stride_t,
    NH: tl.constexpr,
    NH_PAD: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
    m_mask = offs_m < num_tokens
    offs_n = tl.arange(0, NH_PAD).to(tl.int64)
    n_mask = offs_n < NH

    gates = tl.load(
        gates_ptr + offs_m[:, None] * gates_stride_t + offs_n[None, :],
        mask=m_mask[:, None] & n_mask[None, :],
        other=0.0,
    ).to(tl.float32)
    bias = tl.load(bias_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)[None, :]
    cur = tl.where(n_mask[None, :], gates + bias, -float("inf"))

    for i in range(TOPK):
        idx = tl.argmax(cur, axis=1).to(tl.int32)
        sel_mask = offs_n[None, :] == idx[:, None]
        cur = tl.where(sel_mask, -float("inf"), cur)
        gate_at = tl.sum(tl.where(sel_mask, gates, 0.0), axis=1)
        tl.store(top_idx_ptr + offs_m * TOPK + i, idx, mask=m_mask)
        tl.store(top_gates_ptr + offs_m * TOPK + i, gate_at, mask=m_mask)


@triton.jit(do_not_specialize=["num_tokens", "gates_stride_t", "w_stride_t"])
def _flashindexer_bias_topk_gather_kernel(
    gates_ptr,
    bias_ptr,
    w_gate_ptr,
    q_i32_ptr,
    q_sel_i32_ptr,
    w_sel_ptr,
    num_tokens,
    gates_stride_t,
    w_stride_t,
    NH: tl.constexpr,
    NH_PAD: tl.constexpr,
    TOPK: tl.constexpr,
    HDI32: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
    m_mask = offs_m < num_tokens
    offs_n = tl.arange(0, NH_PAD).to(tl.int64)
    n_mask = offs_n < NH

    gates = tl.load(
        gates_ptr + offs_m[:, None] * gates_stride_t + offs_n[None, :],
        mask=m_mask[:, None] & n_mask[None, :],
        other=0.0,
    ).to(tl.float32)
    bias = tl.load(bias_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)[None, :]
    cur = tl.where(n_mask[None, :], gates + bias, -float("inf"))
    w_vec = tl.load(
        w_gate_ptr + offs_m[:, None] * w_stride_t + offs_n[None, :],
        mask=m_mask[:, None] & n_mask[None, :],
        other=0.0,
    ).to(tl.float32)

    d = tl.arange(0, HDI32).to(tl.int64)
    for i in range(TOPK):
        idx = tl.argmax(cur, axis=1).to(tl.int32)
        sel_mask = offs_n[None, :] == idx[:, None]
        cur = tl.where(sel_mask, -float("inf"), cur)
        gate_at = tl.sum(tl.where(sel_mask, gates, 0.0), axis=1)
        w_at = tl.sum(tl.where(sel_mask, w_vec, 0.0), axis=1)
        tl.store(w_sel_ptr + offs_m * TOPK + i, w_at * gate_at, mask=m_mask)
        q_off = (
            offs_m[:, None] * NH * HDI32
            + idx[:, None].to(tl.int64) * HDI32
            + d[None, :]
        )
        q_vec = tl.load(q_i32_ptr + q_off, mask=m_mask[:, None], other=0)
        out_off = offs_m[:, None] * TOPK * HDI32 + i * HDI32 + d[None, :]
        tl.store(q_sel_i32_ptr + out_off, q_vec, mask=m_mask[:, None])


def _compute_flashindexer_gates_f32(
    hidden_bf16: torch.Tensor,
    gate_bf16: torch.Tensor,
) -> torch.Tensor:
    """Compute ``hidden_bf16 @ gate_bf16.T`` in FP32 using cuBLASLt when available."""
    num_tokens = int(hidden_bf16.shape[0])
    num_heads = int(gate_bf16.shape[0])
    hidden_dim = int(hidden_bf16.shape[-1])
    _, _, cublaslt_nt, _ = _get_dg_sm100_mqa_funcs()
    if (
        cublaslt_nt is not None
        and hidden_bf16.is_cuda
        and hidden_bf16.is_contiguous()
        and gate_bf16.is_contiguous()
        and (num_heads % 8 == 0)
        and (hidden_dim % 8 == 0)
    ):
        gates_f32 = torch.empty(
            (num_tokens, num_heads), dtype=torch.float32, device=hidden_bf16.device
        )
        cublaslt_nt(hidden_bf16, gate_bf16, gates_f32)
        return gates_f32
    return F.linear(hidden_bf16, gate_bf16).to(torch.float32)


def flashindexer_select_indices(
    gate_weight: torch.Tensor,
    bias: torch.Tensor,
    hidden: torch.Tensor,
    topk_heads: int = 8,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute FlashIndexer top-k head indices ``[T, K]`` int32 and gate weights ``[T, K]`` fp32."""
    num_tokens = int(hidden.shape[0])
    num_heads = int(gate_weight.shape[0])
    topk_i = int(topk_heads)
    if topk_i <= 0 or topk_i > num_heads:
        raise ValueError(
            f"flashindexer topk_heads={topk_i} out of range [1, {num_heads}]"
        )
    if num_tokens == 0:
        return (
            torch.empty((0, topk_i), dtype=torch.int32, device=hidden.device),
            torch.empty((0, topk_i), dtype=torch.float32, device=hidden.device),
        )
    hidden_bf16 = (
        hidden if hidden.dtype == torch.bfloat16 else hidden.to(torch.bfloat16)
    )
    if hidden_bf16.stride(-1) != 1:
        hidden_bf16 = hidden_bf16.contiguous()
    gate_bf16 = (
        gate_weight
        if (gate_weight.dtype == torch.bfloat16 and gate_weight.is_contiguous())
        else gate_weight.to(torch.bfloat16).contiguous()
    )
    bias_f32 = (
        bias
        if (bias.dtype == torch.float32 and bias.is_contiguous())
        else bias.to(torch.float32).contiguous()
    )
    gates_f32 = _compute_flashindexer_gates_f32(hidden_bf16, gate_bf16)
    top_idx = torch.empty((num_tokens, topk_i), dtype=torch.int32, device=hidden.device)
    top_gates = torch.empty(
        (num_tokens, topk_i), dtype=torch.float32, device=hidden.device
    )
    block_m = 64
    nh_pad = max(16, triton.next_power_of_2(num_heads))
    _flashindexer_bias_topk_indices_kernel[(triton.cdiv(num_tokens, block_m),)](
        gates_f32,
        bias_f32,
        top_idx,
        top_gates,
        num_tokens,
        int(gates_f32.stride(0)),
        NH=num_heads,
        NH_PAD=nh_pad,
        TOPK=topk_i,
        BLOCK_M=block_m,
        num_warps=4,
    )
    return top_idx, top_gates


def flashindexer_select_heads_ref(
    q: torch.Tensor,
    weights: torch.Tensor,
    gate_weight: torch.Tensor,
    bias: torch.Tensor,
    hidden: torch.Tensor,
    topk_heads: int = 8,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Reference PyTorch FlashIndexer dynamic top-k head selection for prefill."""
    num_tokens = int(q.shape[0])
    if num_tokens == 0:
        return (
            torch.empty(
                (0, int(topk_heads), int(q.shape[2])), dtype=q.dtype, device=q.device
            ),
            torch.empty((0, int(topk_heads)), dtype=torch.float32, device=q.device),
        )
    gates = F.linear(hidden.to(torch.float32), gate_weight.to(torch.float32))
    scores = gates + bias.to(torch.float32).unsqueeze(0)
    top_idx = torch.topk(scores, k=int(topk_heads), dim=-1).indices
    row_idx = torch.arange(num_tokens, device=q.device).unsqueeze(1)
    q_sel = q[row_idx, top_idx]
    w_sel = weights.to(torch.float32)[row_idx, top_idx] * gates[row_idx, top_idx]
    return q_sel.contiguous(), w_sel.contiguous()


def flashindexer_select_heads_fused(
    q: torch.Tensor,
    weights: torch.Tensor,
    gate_weight: torch.Tensor,
    bias: torch.Tensor,
    hidden: torch.Tensor,
    topk_heads: int = 8,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused FlashIndexer gate GEMM + bias + top-k + Q/w gather."""
    num_tokens, num_heads, head_dim = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    topk_i = int(topk_heads)
    if topk_i <= 0 or topk_i > num_heads:
        raise ValueError(
            f"flashindexer topk_heads={topk_i} out of range [1, {num_heads}]"
        )
    head_dim_bytes = head_dim * q.element_size()
    if head_dim_bytes % 4 != 0:
        raise ValueError(f"head_dim_bytes={head_dim_bytes} must divide by 4")
    head_dim_i32 = head_dim_bytes // 4
    if num_tokens == 0:
        return (
            torch.empty((0, topk_i, head_dim), dtype=q.dtype, device=q.device),
            torch.empty((0, topk_i), dtype=torch.float32, device=q.device),
        )
    q_contig = q if q.is_contiguous() else q.contiguous()
    q_i32 = q_contig.view(torch.int32)
    q_sel_i32 = torch.empty(
        (num_tokens, topk_i, head_dim_i32), dtype=torch.int32, device=q.device
    )
    w_sel = torch.empty((num_tokens, topk_i), dtype=torch.float32, device=q.device)

    hidden_bf16 = (
        hidden if hidden.dtype == torch.bfloat16 else hidden.to(torch.bfloat16)
    )
    if hidden_bf16.stride(-1) != 1:
        hidden_bf16 = hidden_bf16.contiguous()
    gate_bf16 = (
        gate_weight
        if (gate_weight.dtype == torch.bfloat16 and gate_weight.is_contiguous())
        else gate_weight.to(torch.bfloat16).contiguous()
    )
    bias_f32 = (
        bias
        if (bias.dtype == torch.float32 and bias.is_contiguous())
        else bias.to(torch.float32).contiguous()
    )
    w_f32 = weights if weights.dtype == torch.float32 else weights.to(torch.float32)
    if w_f32.stride(-1) != 1:
        w_f32 = w_f32.contiguous()

    nh_pad = max(16, triton.next_power_of_2(num_heads))
    if num_tokens >= 64 and q.is_cuda:
        gates_f32 = _compute_flashindexer_gates_f32(hidden_bf16, gate_bf16)
        block_m = 32
        _flashindexer_bias_topk_gather_kernel[(triton.cdiv(num_tokens, block_m),)](
            gates_f32,
            bias_f32,
            w_f32,
            q_i32,
            q_sel_i32,
            w_sel,
            num_tokens,
            int(gates_f32.stride(0)),
            int(w_f32.stride(0)),
            NH=num_heads,
            NH_PAD=nh_pad,
            TOPK=topk_i,
            HDI32=head_dim_i32,
            BLOCK_M=block_m,
            num_warps=4,
        )
        return q_sel_i32.view(q.dtype), w_sel

    block_m = 32
    block_k = 64
    _flashindexer_fused_gemm_kernel[(triton.cdiv(num_tokens, block_m),)](
        hidden_bf16,
        gate_bf16,
        bias_f32,
        w_f32,
        q_i32,
        q_sel_i32,
        w_sel,
        num_tokens,
        int(hidden_bf16.stride(0)),
        int(w_f32.stride(0)),
        HIDDEN=int(hidden_bf16.shape[-1]),
        NH=num_heads,
        NH_PAD=nh_pad,
        TOPK=topk_i,
        HDI32=head_dim_i32,
        BLOCK_M=block_m,
        BLOCK_K=block_k,
        num_warps=4,
    )
    return q_sel_i32.view(q.dtype), w_sel


def ernie_d_fp8_indexer(
    q_idx_bf16: torch.Tensor,
    k_idx_bf16: torch.Tensor,
    head_weights: torch.Tensor,
    positions: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    q_freqs_cis: Optional[torch.Tensor] = None,
    k_freqs_cis: Optional[torch.Tensor] = None,
    *,
    cu_seqlens_kv: Optional[torch.Tensor] = None,
    window_size: int = 128,
    topk: int = 2048,
    score_scale: float = 128.0**-0.5,
    force_score: bool = False,
    return_scores: bool = False,
    score_chunk_q: Optional[int] = None,
    flashindexer_gate_w: Optional[torch.Tensor] = None,
    flashindexer_bias: Optional[torch.Tensor] = None,
    hidden_2d: Optional[torch.Tensor] = None,
    flashindexer_topk_heads: int = 8,
) -> Union[
    Tuple[torch.Tensor, torch.Tensor],
    Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
]:
    """D-layer FP8 DSA indexer (half-split RoPE + Hadamard + ``fp8_mqa_logits`` + top-k).

    Args:
        q_idx_bf16: ``[T, H_idx, 128]`` BF16 indexer queries (``H_idx in {8, 32, 64}``,
            pre-RoPE if ``q_freqs_cis`` is given, else post-RoPE pre-Hadamard).
        k_idx_bf16: ``[S, 128]`` BF16 post-LayerNorm indexer keys (pre-RoPE if ``k_freqs_cis``
            is given, else post-RoPE pre-Hadamard).
        head_weights: ``[T, H_idx]`` FP32/BF16 head weights (``(W_w x) * HI^-0.5 * DI^-0.5``).
        positions: ``[T]`` document-relative query positions.
        cu_seqlens_q: ``[B + 1]`` cumulative query counts.
        q_freqs_cis / k_freqs_cis: Optional ``[T, 32]`` / ``[S, 32]`` ``complex64`` half-split
            RoPE tables.
        cu_seqlens_kv: Optional ``[B + 1]`` cumulative key counts (defaults to ``cu_seqlens_q``).
        window_size: Local causal window width (default ``128``).
        topk: Remote top-k width (default ``2048`` -> padded output width ``2176``).
        score_scale: Positive global factor ``DI^-0.5`` (default ``128**-0.5``).
        force_score: Force running ``fp8_mqa_logits`` + top-k even when ``S <= topk + window_size``.
        return_scores: Also return ``logits [T, S]`` FP32.

    Returns:
        ``(indices_i32 [T, 1, K_pad], topk_length_i32 [T])`` (plus ``logits`` if ``return_scores``).
    """
    if (
        q_idx_bf16.ndim != 3
        or q_idx_bf16.shape[1] not in (8, 32, 64)
        or q_idx_bf16.shape[2] != 128
    ):
        raise ValueError(
            f"q_idx_bf16 must be [T, 8|32|64, 128], got {tuple(q_idx_bf16.shape)}"
        )
    num_idx_heads = int(q_idx_bf16.shape[1])
    if k_idx_bf16.ndim != 2 or k_idx_bf16.shape[1] != 128:
        raise ValueError(f"k_idx_bf16 must be [S, 128], got {tuple(k_idx_bf16.shape)}")
    if head_weights.shape != (q_idx_bf16.shape[0], num_idx_heads):
        raise ValueError(
            f"head_weights must be [{q_idx_bf16.shape[0]}, {num_idx_heads}], got {tuple(head_weights.shape)}"
        )
    if not q_idx_bf16.is_cuda or not k_idx_bf16.is_cuda:
        raise ValueError("q_idx_bf16 and k_idx_bf16 must be CUDA tensors")

    num_q = int(q_idx_bf16.shape[0])
    num_k = int(k_idx_bf16.shape[0])
    num_docs = int(cu_seqlens_q.numel()) - 1
    k_pad64 = _align_sparse_k(int(topk) + int(window_size), q_idx_bf16.device)

    out_indices = torch.empty(
        (num_q, 1, k_pad64), dtype=torch.int32, device=q_idx_bf16.device
    )
    topk_length = torch.empty((num_q,), dtype=torch.int32, device=q_idx_bf16.device)
    if num_q == 0 or num_docs == 0 or num_k == 0:
        out_indices.fill_(-1)
        topk_length.zero_()
        if return_scores:
            empty_scores = torch.empty(
                (num_q, num_k), dtype=torch.float32, device=q_idx_bf16.device
            )
            return out_indices, topk_length, empty_scores
        return out_indices, topk_length

    pos_i32 = positions.to(torch.int32).contiguous()
    cu_q_i32 = cu_seqlens_q.to(torch.int32).contiguous()
    cu_kv_i32 = (
        cu_seqlens_kv.to(torch.int32).contiguous()
        if cu_seqlens_kv is not None
        else cu_q_i32
    )

    ks = torch.empty((num_q,), dtype=torch.int32, device=q_idx_bf16.device)
    ke = torch.empty((num_q,), dtype=torch.int32, device=q_idx_bf16.device)
    remote_lens = torch.empty((num_q,), dtype=torch.int32, device=q_idx_bf16.device)
    win_kv_start = torch.empty((num_q,), dtype=torch.int32, device=q_idx_bf16.device)
    win_lens = torch.empty((num_q,), dtype=torch.int32, device=q_idx_bf16.device)

    _build_d_indexer_bounds_kernel[(num_q,)](
        pos_i32,
        cu_q_i32,
        cu_kv_i32,
        ks,
        ke,
        remote_lens,
        win_kv_start,
        win_lens,
        num_q,
        num_docs,
        int(window_size),
        num_warps=2,
    )

    block_k = 128 if k_pad64 >= 128 else 64
    if num_k <= int(topk) + int(window_size) and not force_score and not return_scores:
        _pack_d_indexer_remote_window_indices_kernel[(num_q,)](
            ks,
            ks,
            remote_lens,
            win_kv_start,
            win_lens,
            out_indices,
            topk_length,
            num_q,
            0,
            out_indices.stride(0),
            TOPK=int(topk),
            K_PAD64=k_pad64,
            BLOCK_K=block_k,
            DIRECT_ALL_REMOTE=True,
            num_warps=4,
        )
        return out_indices, topk_length

    # Select FlashIndexer top-k heads BEFORE Q RoPE + Hadamard + FP8 quantization
    # (only reached when num_k > topk + window_size or force_score/return_scores).
    # RoPE, Hadamard, and per-head FP8 quantization are strictly head-wise
    # independent, so pre-selection eliminates 8x Q compute/traffic with exact parity.
    q_in_bf16 = q_idx_bf16
    w_in = head_weights
    if (
        flashindexer_gate_w is not None
        and flashindexer_bias is not None
        and hidden_2d is not None
        and int(flashindexer_topk_heads) < num_idx_heads
    ):
        q_in_bf16, w_in = flashindexer_select_heads_fused(
            q_in_bf16,
            w_in,
            flashindexer_gate_w,
            flashindexer_bias,
            hidden_2d,
            topk_heads=int(flashindexer_topk_heads),
        )
        num_idx_heads = int(q_in_bf16.shape[1])

    q_rot = (
        apply_indexer_half_split_rope_bf16(q_in_bf16, q_freqs_cis)
        if q_freqs_cis is not None
        else q_in_bf16.to(torch.bfloat16)
    )
    k_rot = (
        apply_indexer_half_split_rope_bf16(k_idx_bf16, k_freqs_cis)
        if k_freqs_cis is not None
        else k_idx_bf16.to(torch.bfloat16)
    )

    q_had = _hadamard_rotate_bf16(q_rot)
    k_had = _hadamard_rotate_bf16(k_rot)

    w_contig = w_in.contiguous()
    q_fp8 = torch.empty(
        (num_q, num_idx_heads, 128),
        dtype=torch.float8_e4m3fn,
        device=q_idx_bf16.device,
    )
    w_fold = torch.empty(
        (num_q, num_idx_heads), dtype=torch.float32, device=q_idx_bf16.device
    )
    _quant_indexer_q_fold_kernel[(num_q * num_idx_heads,)](
        q_had,
        w_contig,
        q_fp8,
        w_fold,
        num_q * num_idx_heads,
        float(score_scale),
        FP8_MAX=FP8_E4M3_MAX,
        num_warps=4,
    )

    k_fp8 = torch.empty(
        (num_k, 128), dtype=torch.float8_e4m3fn, device=k_idx_bf16.device
    )
    k_scale_aligned = torch.zeros(
        _align_up(num_k, 4), dtype=torch.float32, device=k_idx_bf16.device
    )
    k_scale = k_scale_aligned[:num_k]
    _quant_indexer_k_kernel[(num_k,)](
        k_had,
        k_fp8,
        k_scale,
        num_k,
        FP8_MAX=FP8_E4M3_MAX,
        num_warps=4,
    )

    if return_scores:
        logits = _score_mqa_logits_raw(
            q_fp8, k_fp8, k_scale, w_fold, ks, ke, clean_logits=True
        )
        top_remote = _select_remote_topk(
            logits, ks, ke, remote_lens, int(topk), ks_is_zero=(num_docs == 1)
        )
    else:
        logits = None
        top_remote = _score_and_select_remote_topk(
            q_fp8,
            k_fp8,
            k_scale,
            w_fold,
            ks,
            ke,
            remote_lens,
            int(topk),
            score_chunk_q=score_chunk_q,
            ks_is_zero=(num_docs == 1),
        )
    _pack_d_indexer_remote_window_indices_kernel[(num_q,)](
        top_remote,
        ks,
        remote_lens,
        win_kv_start,
        win_lens,
        out_indices,
        topk_length,
        num_q,
        top_remote.stride(0),
        out_indices.stride(0),
        TOPK=int(topk),
        K_PAD64=k_pad64,
        BLOCK_K=block_k,
        DIRECT_ALL_REMOTE=False,
        num_warps=4,
    )

    if return_scores:
        assert logits is not None
        return out_indices, topk_length, logits
    return out_indices, topk_length
