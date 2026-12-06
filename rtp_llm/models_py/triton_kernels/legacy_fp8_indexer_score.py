"""Group-128 FP8 indexer scores for the pre-MX DeepSeek cache contract.

DeepGEMM's MX-only MQA API does not accept this cache or FP32 routing weights.
On CUDA SM89+ devices (when not running on PPU/HIP), the kernels keep FP8
operands in ``float8e4nv`` for native FP8 Tensor Core ``tl.dot`` with FP32
accumulation in a ``K @ Q^T`` orientation that avoids cross-warp head
reductions; PPU/HIP/pre-SM89 retain the ``tl.bfloat16`` operand cast. Scales
and routing weights remain FP32 throughout.
"""

import functools
from typing import Tuple

import torch
import triton
import triton.language as tl

_PREFILL_BN = 64
_PREFILL_MAX_SPLIT_KV = 2048
_PAGED_BN = 64


def is_supported(q, weights):
    return (
        q.is_cuda
        and q.dtype == torch.float8_e4m3fn
        and q.shape[-1] == 128
        and weights.dtype == torch.float32
    )


@functools.lru_cache(maxsize=None)
def _use_native_fp8_dot(device: torch.device) -> bool:
    """Return True when CUDA SM89+ supports native float8e4nv tl.dot -> fp32."""
    if (
        device.type != "cuda"
        or torch.version.hip is not None
        or "ppu" in torch.__version__.lower()
    ):
        return False
    idx = device.index if device.index is not None else torch.cuda.current_device()
    try:
        from rtp_llm.device.device_type import is_cuda, is_ppu

        if is_ppu() or not is_cuda():
            return False
    except ImportError:
        pass
    return torch.cuda.get_device_capability(idx) >= (8, 9)


@functools.lru_cache(maxsize=None)
def _get_num_sms(device: torch.device) -> int:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    try:
        return torch.cuda.get_device_properties(idx).multi_processor_count
    except Exception:
        return 108


def _choose_split_kv(
    m_blocks: int, n: int, bn: int, target_ctas: int, max_split_kv: int
) -> Tuple[int, int]:
    """Pick a BN-aligned K-split chunk size and CTA grid width along N."""
    min_splits = triton.cdiv(target_ctas, max(m_blocks, 1))
    raw_split = triton.cdiv(n, max(min_splits, 1))
    split_kv = min(max_split_kv, max(bn, triton.cdiv(raw_split, bn) * bn))
    return split_kv, max(1, triton.cdiv(n, split_kv))


@triton.jit
def _fill_const_1d(out_ptr, start_n, end_n, n_total, val, BN: tl.constexpr):
    pad_vec = tl.full((BN,), val, dtype=tl.float32)
    n_base = tl.arange(0, BN)
    for cur_n in range(start_n, end_n, BN):
        n_off = cur_n + n_base
        tl.store(out_ptr + n_off, pad_vec, mask=n_off < n_total)


@triton.jit
def _fill_rows(
    out0, out1, m0_ok, m1_ok, lo, hi, N, val, BN: tl.constexpr, BQ: tl.constexpr
):
    if BQ == 1:
        _fill_const_1d(out0, lo, hi, N, val, BN)
    else:
        if m0_ok:
            _fill_const_1d(out0, lo, hi, N, val, BN)
        if m1_ok:
            _fill_const_1d(out1, lo, hi, N, val, BN)


@triton.jit
def _load_q_w_bq1(
    Q,
    WEIGHTS,
    r0,
    Q_ROW,
    Q_HEAD,
    W_ROW,
    W_HEAD,
    H: tl.constexpr,
    BH: tl.constexpr,
    MASK_H: tl.constexpr,
    USE_FP8_DOT: tl.constexpr,
):
    """Load transposed Q tile and FP32 routing weights for BQ == 1."""
    d = tl.arange(0, 128)
    h = tl.arange(0, BH)
    r0_i64 = r0.to(tl.int64)
    q_ptrs = Q + r0_i64 * Q_ROW + h.to(tl.int64)[:, None] * Q_HEAD + d[None, :]
    w_ptrs = WEIGHTS + r0_i64 * W_ROW + h.to(tl.int64) * W_HEAD
    if MASK_H:
        h_ok = h < H
        q_tile = tl.load(q_ptrs, mask=h_ok[:, None], other=0.0)
        w = tl.load(w_ptrs, mask=h_ok, other=0.0).to(tl.float32)
    else:
        q_tile = tl.load(q_ptrs)
        w = tl.load(w_ptrs).to(tl.float32)
    if not USE_FP8_DOT:
        q_tile = q_tile.to(tl.bfloat16)
    return tl.trans(q_tile), w


@triton.jit
def _load_q_w_bq2(
    Q,
    WEIGHTS,
    r0,
    r1,
    m0_ok,
    m1_ok,
    Q_ROW,
    Q_HEAD,
    W_ROW,
    W_HEAD,
    H: tl.constexpr,
    BH: tl.constexpr,
    MASK_H: tl.constexpr,
    USE_FP8_DOT: tl.constexpr,
):
    """Load transposed 2-row Q tile and FP32 routing weights for BQ == 2."""
    d = tl.arange(0, 128)
    hh = tl.arange(0, 2 * BH)
    row_sel, h = hh // BH, hh % BH
    row_id = tl.where(row_sel == 0, r0, r1).to(tl.int64)
    row_ok = tl.where(row_sel == 0, m0_ok, m1_ok)
    q_ptrs = Q + row_id[:, None] * Q_ROW + h.to(tl.int64)[:, None] * Q_HEAD + d[None, :]
    w_ptrs = WEIGHTS + row_id * W_ROW + h.to(tl.int64) * W_HEAD
    q_mask = (row_ok & (h < H)) if MASK_H else row_ok
    q01 = tl.load(q_ptrs, mask=q_mask[:, None], other=0.0)
    w01 = tl.load(w_ptrs, mask=q_mask, other=0.0).to(tl.float32)
    if not USE_FP8_DOT:
        q01 = q01.to(tl.bfloat16)
    return tl.trans(q01), tl.reshape(w01, (2, BH))


@triton.jit
def _dot_score_bq1(k_tile, q_t, w, scale):
    """Score K @ Q^T for BQ == 1."""
    dots = tl.dot(k_tile, q_t, out_dtype=tl.float32)
    return tl.sum(tl.maximum(dots, 0.0) * w[None, :], axis=1) * scale


@triton.jit
def _dot_score_bq2(k_tile, q_t, w, scale, BH: tl.constexpr, BN: tl.constexpr):
    """Score K @ Q^T for BQ == 2 in one batched tl.dot (avoids SM100 mbarrier hazard)."""
    dots = tl.dot(k_tile, q_t, out_dtype=tl.float32)
    d_3d = tl.reshape(tl.maximum(dots, 0.0), (BN, 2, BH))
    return tl.split(tl.sum(d_3d * w[None, :, :], axis=2) * scale[:, None])


@triton.jit
def _score_prefill_kernel(
    Q,
    K,
    SCALE,
    WEIGHTS,
    START,
    END,
    OUT,
    M,
    N,
    SPLIT_KV,
    Q_ROW,
    Q_HEAD,
    W_ROW,
    W_HEAD,
    H: tl.constexpr,
    BH: tl.constexpr,
    BN: tl.constexpr,
    BQ: tl.constexpr,
    MASK_H: tl.constexpr,
    CLEAN: tl.constexpr,
    USE_FP8_DOT: tl.constexpr,
):
    """Unified 1-row / 2-row batched K @ Q^T prefill kernel."""
    pid_m, pid_n = tl.program_id(0), tl.program_id(1)
    split_lo = pid_n * SPLIT_KV
    split_hi = tl.minimum(split_lo + SPLIT_KV, N)
    pad_val = -float("inf") if CLEAN else 0.0
    n_base, d = tl.arange(0, BN), tl.arange(0, 128)

    if BQ == 1:
        r0 = pid_m
        r1 = pid_m
        m0_ok, m1_ok = r0 < M, False
        if not m0_ok:
            return
        s0 = tl.load(START + r0)
        s1 = s0
        e0 = tl.load(END + r0)
        e1 = e0
        min_s, max_e = tl.maximum(s0, 0), tl.minimum(e0, N)
        has_any = min_s < max_e
    else:
        r0 = pid_m * 2
        r1 = r0 + 1
        m0_ok, m1_ok = r0 < M, r1 < M
        s0 = tl.load(START + r0, mask=m0_ok, other=N)
        e0 = tl.load(END + r0, mask=m0_ok, other=0)
        s1 = tl.load(START + r1, mask=m1_ok, other=N)
        e1 = tl.load(END + r1, mask=m1_ok, other=0)
        es0, ee0 = tl.maximum(s0, 0), tl.minimum(e0, N)
        es1, ee1 = tl.maximum(s1, 0), tl.minimum(e1, N)
        a0, a1 = m0_ok & (es0 < ee0), m1_ok & (es1 < ee1)
        has_any = a0 | a1
        min_s = tl.minimum(tl.where(a0, es0, N), tl.where(a1, es1, N))
        max_e = tl.maximum(tl.where(a0, ee0, 0), tl.where(a1, ee1, 0))

    k_lo = tl.maximum(split_lo, (min_s // BN) * BN) if has_any else split_hi
    k_hi = tl.minimum(split_hi, max_e) if has_any else split_hi
    out0, out1 = OUT + r0.to(tl.int64) * N, OUT + r1.to(tl.int64) * N

    if (not has_any) or (k_lo >= k_hi):
        _fill_rows(out0, out1, m0_ok, m1_ok, split_lo, split_hi, N, pad_val, BN, BQ)
        return
    if split_lo < k_lo:
        _fill_rows(out0, out1, m0_ok, m1_ok, split_lo, k_lo, N, pad_val, BN, BQ)

    if BQ == 1:
        q_t1, w1 = _load_q_w_bq1(
            Q,
            WEIGHTS,
            r0,
            Q_ROW,
            Q_HEAD,
            W_ROW,
            W_HEAD,
            H,
            BH,
            MASK_H,
            USE_FP8_DOT,
        )
        for cur_n in range(k_lo, k_hi, BN):
            n_off = cur_n + n_base
            n_ok = n_off < N
            col_act = n_ok & (n_off >= min_s) & (n_off < max_e)
            k_tile = tl.load(
                K + n_off.to(tl.int64)[:, None] * 128 + d[None, :],
                mask=col_act[:, None],
                other=0.0,
            )
            if not USE_FP8_DOT:
                k_tile = k_tile.to(tl.bfloat16)
            scale = tl.load(SCALE + n_off, mask=col_act, other=0.0).to(tl.float32)
            sc0 = _dot_score_bq1(k_tile, q_t1, w1, scale)
            tl.store(out0 + n_off, tl.where(col_act, sc0, pad_val), mask=n_ok)
    else:
        q_t2, w2 = _load_q_w_bq2(
            Q,
            WEIGHTS,
            r0,
            r1,
            m0_ok,
            m1_ok,
            Q_ROW,
            Q_HEAD,
            W_ROW,
            W_HEAD,
            H,
            BH,
            MASK_H,
            USE_FP8_DOT,
        )
        for cur_n in range(k_lo, k_hi, BN):
            n_off = cur_n + n_base
            n_ok = n_off < N
            col_act = n_ok & (n_off >= min_s) & (n_off < max_e)
            k_tile = tl.load(
                K + n_off.to(tl.int64)[:, None] * 128 + d[None, :],
                mask=col_act[:, None],
                other=0.0,
            )
            if not USE_FP8_DOT:
                k_tile = k_tile.to(tl.bfloat16)
            scale = tl.load(SCALE + n_off, mask=col_act, other=0.0).to(tl.float32)
            sc0, sc1 = _dot_score_bq2(k_tile, q_t2, w2, scale, BH, BN)
            if m0_ok:
                v0 = n_ok & (n_off >= s0) & (n_off < e0)
                tl.store(out0 + n_off, tl.where(v0, sc0, pad_val), mask=n_ok)
            if m1_ok:
                v1 = n_ok & (n_off >= s1) & (n_off < e1)
                tl.store(out1 + n_off, tl.where(v1, sc1, pad_val), mask=n_ok)

    k_done = k_lo + tl.cdiv(k_hi - k_lo, BN) * BN
    if k_done < split_hi:
        _fill_rows(out0, out1, m0_ok, m1_ok, k_done, split_hi, N, pad_val, BN, BQ)


@triton.jit
def _load_paged_k_and_scale(
    K,
    TABLE,
    b,
    cur_n,
    n_off,
    max_len,
    TABLE_WIDTH,
    N_PAGES,
    PAGE: tl.constexpr,
    BN: tl.constexpr,
    SINGLE_PAGE: tl.constexpr,
    USE_FP8_DOT: tl.constexpr,
):
    """Load [BN, 128] FP8/BF16 keys and [BN] FP32 scales from the 132B paged pool."""
    d, n_base = tl.arange(0, 128), tl.arange(0, BN)
    if SINGLE_PAGE:
        logical_page = cur_n // PAGE
        page_in_bounds = logical_page < TABLE_WIDTH
        page_off = (cur_n % PAGE) + n_base
    else:
        logical_page = n_off // PAGE
        page_in_bounds = (n_off < max_len) & (logical_page < TABLE_WIDTH)
        page_off = n_off % PAGE

    physical_page = tl.load(
        TABLE + b.to(tl.int64) * TABLE_WIDTH + logical_page,
        mask=page_in_bounds,
        other=-1,
    )
    page_valid = page_in_bounds & (physical_page >= 0) & (physical_page < N_PAGES)
    block = tl.where(page_valid, physical_page, 0).to(tl.int64) * (PAGE * 132)
    token_valid = (page_valid & (n_off < max_len)) if SINGLE_PAGE else page_valid
    k_block = block if SINGLE_PAGE else block[:, None]
    raw = tl.load(
        K + k_block + page_off.to(tl.int64)[:, None] * 128 + d[None, :],
        mask=token_valid[:, None],
        other=0,
    )
    scale = tl.load(
        (K + block + PAGE * 128 + page_off.to(tl.int64) * 4).to(
            tl.pointer_type(tl.float32)
        ),
        mask=token_valid,
        other=0.0,
    )
    k_tile = raw.to(tl.float8e4nv, bitcast=True)
    return (k_tile if USE_FP8_DOT else k_tile.to(tl.bfloat16)), scale, token_valid


@triton.jit
def _score_paged_kernel(
    Q,
    K,
    WEIGHTS,
    END,
    TABLE,
    OUT,
    N,
    SPLIT_KV,
    Q_ROW,
    Q_HEAD,
    W_ROW,
    W_HEAD,
    TABLE_WIDTH,
    N_PAGES,
    NEXT_N,
    H: tl.constexpr,
    BH: tl.constexpr,
    PAGE: tl.constexpr,
    BN: tl.constexpr,
    BQ: tl.constexpr,
    MASK_H: tl.constexpr,
    SINGLE_PAGE: tl.constexpr,
    USE_FP8_DOT: tl.constexpr,
):
    """Unified 1-token / 2-token batched K @ Q^T paged decode kernel."""
    pid_m, pid_n = tl.program_id(0), tl.program_id(1)
    split_lo = pid_n * SPLIT_KV
    split_hi = tl.minimum(split_lo + SPLIT_KV, N)
    n_base = tl.arange(0, BN)

    if BQ == 1:
        r0 = pid_m
        r1 = pid_m
        m0_ok, m1_ok, b = True, False, r0 // NEXT_N
        el0 = tl.maximum(tl.minimum(tl.load(END + r0), N), 0)
        el1 = el0
        max_len = el0
    else:
        pairs_per_req = tl.cdiv(NEXT_N, 2)
        b = pid_m // pairs_per_req
        lm0 = (pid_m % pairs_per_req) * 2
        lm1 = lm0 + 1
        m0_ok, m1_ok = lm0 < NEXT_N, lm1 < NEXT_N
        r0, r1 = b * NEXT_N + lm0, b * NEXT_N + lm1
        l0 = tl.load(END + r0, mask=m0_ok, other=0)
        l1 = tl.load(END + r1, mask=m1_ok, other=0)
        el0 = tl.where(m0_ok, tl.maximum(tl.minimum(l0, N), 0), 0)
        el1 = tl.where(m1_ok, tl.maximum(tl.minimum(l1, N), 0), 0)
        max_len = tl.maximum(el0, el1)

    out0, out1 = OUT + r0.to(tl.int64) * N, OUT + r1.to(tl.int64) * N
    if split_lo >= max_len:
        _fill_rows(out0, out1, m0_ok, m1_ok, split_lo, split_hi, N, 0.0, BN, BQ)
        return

    k_hi = tl.minimum(split_hi, max_len)
    if BQ == 1:
        q_t1, w1 = _load_q_w_bq1(
            Q,
            WEIGHTS,
            r0,
            Q_ROW,
            Q_HEAD,
            W_ROW,
            W_HEAD,
            H,
            BH,
            MASK_H,
            USE_FP8_DOT,
        )
        for cur_n in range(split_lo, k_hi, BN):
            n_off = cur_n + n_base
            n_ok = n_off < N
            k_tile, scale, token_valid = _load_paged_k_and_scale(
                K,
                TABLE,
                b,
                cur_n,
                n_off,
                max_len,
                TABLE_WIDTH,
                N_PAGES,
                PAGE,
                BN,
                SINGLE_PAGE,
                USE_FP8_DOT,
            )
            sc0 = _dot_score_bq1(k_tile, q_t1, w1, scale)
            tl.store(out0 + n_off, tl.where(token_valid, sc0, 0.0), mask=n_ok)
    else:
        q_t2, w2 = _load_q_w_bq2(
            Q,
            WEIGHTS,
            r0,
            r1,
            m0_ok,
            m1_ok,
            Q_ROW,
            Q_HEAD,
            W_ROW,
            W_HEAD,
            H,
            BH,
            MASK_H,
            USE_FP8_DOT,
        )
        for cur_n in range(split_lo, k_hi, BN):
            n_off = cur_n + n_base
            n_ok = n_off < N
            k_tile, scale, token_valid = _load_paged_k_and_scale(
                K,
                TABLE,
                b,
                cur_n,
                n_off,
                max_len,
                TABLE_WIDTH,
                N_PAGES,
                PAGE,
                BN,
                SINGLE_PAGE,
                USE_FP8_DOT,
            )
            sc0, sc1 = _dot_score_bq2(k_tile, q_t2, w2, scale, BH, BN)
            if m0_ok:
                tl.store(
                    out0 + n_off,
                    tl.where(token_valid & (n_off < el0), sc0, 0.0),
                    mask=n_ok,
                )
            if m1_ok:
                tl.store(
                    out1 + n_off,
                    tl.where(token_valid & (n_off < el1), sc1, 0.0),
                    mask=n_ok,
                )

    k_done = split_lo + tl.cdiv(k_hi - split_lo, BN) * BN
    if k_done < split_hi:
        _fill_rows(out0, out1, m0_ok, m1_ok, k_done, split_hi, N, 0.0, BN, BQ)


def legacy_fp8_mqa_logits(
    q, kv, weights, cu_seqlen_ks, cu_seqlen_ke, clean_logits=False, max_seqlen_k=0
):
    """Score the original FP8 K + one FP32 scale per 128-wide key format."""
    del max_seqlen_k
    k, scales = kv
    if q.dim() != 3 or k.dim() != 2 or q.shape[-1] != k.shape[-1]:
        raise ValueError("legacy MQA expects Q[M,H,D] and K[N,D]")
    if weights.shape != q.shape[:2] or scales.numel() != k.shape[0]:
        raise ValueError("legacy MQA weight or per-key scale shape mismatch")
    if q.shape[-1] != 128:
        raise ValueError(
            "group-128 legacy MQA requires a single 128-wide quantization group"
        )
    scales = scales.reshape(-1).contiguous()
    m, h, _ = q.shape
    n = k.shape[0]
    output = torch.empty((m, n), dtype=torch.float32, device=q.device)
    if m == 0 or n == 0:
        return output
    if not is_supported(q, weights):
        pad = -float("inf") if clean_logits else 0.0
        columns = torch.arange(n, device=q.device)
        for begin in range(0, m, 16):
            end = min(m, begin + 16)
            dot = torch.einsum("mhd,nd->mhn", q[begin:end].float(), k.float())
            values = (dot.relu() * weights[begin:end].float().unsqueeze(-1)).sum(
                1
            ) * scales.float()
            valid = (columns >= cu_seqlen_ks[begin:end, None]) & (
                columns < cu_seqlen_ke[begin:end, None]
            )
            output[begin:end] = values.masked_fill(~valid, pad)
        return output

    if q.stride(-1) != 1:
        q = q.contiguous()
    k, ks, ke = k.contiguous(), cu_seqlen_ks.contiguous(), cu_seqlen_ke.contiguous()

    bn = _PREFILL_BN
    bh = max(16, triton.next_power_of_2(h))
    num_sms = _get_num_sms(q.device)
    bq = 2 if (m >= 2 and (m // 2) * triton.cdiv(n, bn) >= 6 * num_sms) else 1
    m_blocks = triton.cdiv(m, bq)
    split_kv, num_splits = _choose_split_kv(
        m_blocks, n, bn, target_ctas=10 * num_sms, max_split_kv=_PREFILL_MAX_SPLIT_KV
    )
    _score_prefill_kernel[(m_blocks, num_splits)](
        q,
        k,
        scales,
        weights,
        ks,
        ke,
        output,
        m,
        n,
        split_kv,
        q.stride(0),
        q.stride(1),
        weights.stride(0),
        weights.stride(1),
        H=h,
        BH=bh,
        BN=bn,
        BQ=bq,
        MASK_H=h != bh,
        CLEAN=clean_logits,
        USE_FP8_DOT=_use_native_fp8_dot(q.device),
        num_warps=4,
        num_stages=2,
    )
    return output


def legacy_fp8_paged_mqa_logits(
    q, kv_cache, weights, context_lens, block_table, max_context_len
):
    """Paged score preserving 132-byte slots and full FP32 per-head weights."""
    if q.dim() != 4 or q.shape[-1] != 128:
        raise ValueError("legacy paged MQA expects Q[B,next_n,H,128]")
    batch, next_n, heads, _ = q.shape
    if (
        kv_cache.dtype != torch.uint8
        or kv_cache.dim() != 4
        or kv_cache.shape[2:] != (1, 132)
    ):
        raise ValueError("legacy paged MQA expects uint8 cache[pages,page_size,1,132]")
    if (
        weights.shape != (batch * next_n, heads)
        or context_lens.numel() != batch * next_n
    ):
        raise ValueError("legacy paged MQA weights or context lengths mismatch")
    q, kv_cache, block_table = (
        q.contiguous(),
        kv_cache.contiguous(),
        block_table.contiguous(),
    )
    context_lens = context_lens.reshape(-1).contiguous()
    m = batch * next_n
    output = torch.empty((m, max_context_len), dtype=torch.float32, device=q.device)
    if not m or not max_context_len:
        return output
    if not is_supported(q, weights):
        page_size = kv_cache.shape[1]
        pool_2d = kv_cache.view(kv_cache.shape[0], page_size * 132)
        d_cols, s_cols = (
            torch.arange(128, device=q.device),
            torch.arange(4, device=q.device),
        )
        for row in range(m):
            length = max(0, min(int(context_lens[row]), max_context_len))
            ids = torch.arange(length, device=q.device)
            page_idx = ids // page_size
            in_tbl = page_idx < block_table.shape[1]
            pages = block_table[row // next_n, page_idx[in_tbl]].long()
            pages_ok = (pages >= 0) & (pages < kv_cache.shape[0])
            ids, pages = ids[in_tbl][pages_ok], pages[pages_ok]
            output[row].fill_(0.0)
            if not ids.numel():
                continue
            offs = ids % page_size
            k = (
                pool_2d[pages[:, None], offs[:, None] * 128 + d_cols]
                .contiguous()
                .view(torch.float8_e4m3fn)
            )
            scale = (
                pool_2d[pages[:, None], page_size * 128 + offs[:, None] * 4 + s_cols]
                .contiguous()
                .view(torch.float32)
                .reshape(-1)
            )
            output[row, ids] = legacy_fp8_mqa_logits(
                q.view(m, heads, 128)[row : row + 1],
                (k, scale),
                weights[row : row + 1],
                torch.zeros(1, dtype=torch.int32, device=q.device),
                torch.full((1,), int(ids.numel()), dtype=torch.int32, device=q.device),
            )[0]
        return output

    if kv_cache.shape[0] == 0 or block_table.shape[1] == 0:
        output.zero_()
        return output

    page_size = kv_cache.shape[1]
    bn = _PAGED_BN
    bh = max(16, triton.next_power_of_2(heads))
    num_sms = _get_num_sms(q.device)
    bq = (
        2
        if (
            next_n >= 2
            and batch * triton.cdiv(next_n, 2) * triton.cdiv(max_context_len, bn) >= 16
        )
        else 1
    )
    m_blocks = batch * triton.cdiv(next_n, 2) if bq == 2 else m
    split_kv, num_splits = _choose_split_kv(
        m_blocks,
        max_context_len,
        bn,
        target_ctas=(5 * num_sms) // 2,
        max_split_kv=512 if max_context_len <= 16384 else 1024,
    )
    _score_paged_kernel[(m_blocks, num_splits)](
        q,
        kv_cache,
        weights,
        context_lens,
        block_table,
        output,
        max_context_len,
        split_kv,
        q.stride(1),
        q.stride(2),
        weights.stride(0),
        weights.stride(1),
        block_table.shape[1],
        kv_cache.shape[0],
        next_n,
        H=heads,
        BH=bh,
        PAGE=page_size,
        BN=bn,
        BQ=bq,
        MASK_H=heads != bh,
        SINGLE_PAGE=(page_size >= bn) and (page_size % bn == 0),
        USE_FP8_DOT=_use_native_fp8_dot(q.device),
        num_warps=4,
        num_stages=2,
    )
    return output
