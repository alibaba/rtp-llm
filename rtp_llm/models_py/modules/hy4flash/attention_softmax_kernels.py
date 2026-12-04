"""Fused attention softmax epilogue (P5 of the glue-elimination plan).

The eager tail between the scores GEMM and the probs GEMM — scale
multiply, the causal/sliding/pad/recall mask chains (compare + ones +
where + masked_fill), the sink append/drop softmax (cat + rowmax +
softmax + slice) — is ~10 torch launches per layer-forward (109/step at
the hack8 baseline). This module fuses ALL of it into ONE Triton launch
producing the bf16 probs directly.

Mask algebra is EXACT (integer predicates, in-kernel):
  * causal:      masked iff k > q_pos OR k >= kv_len
  * sliding:     visible iff (k <= q_pos) AND (k > q_pos - window);
                 masked = ~visible OR k >= kv_len
  * recall:      masked |= ~indexer_mask[b, k]   (incoming rows only)
  with q_pos = kv_len - S + s (the read-frame contract).

Virtual sink (flash_mla_decode.py's pinned identity — algebraically the
reference's append-sink-column softmax with the row max INCLUDING the
sink, sink column dropped):

  m = max(row scores, sink);  p_j = exp(x_j - m) / (Σ exp(x_j - m) + exp(sink - m))

All-masked rows give p = 0 / exp(0) = 0 — the eager's all -inf row
behavior, exact.

Tolerance contract (the plan's documented non-bit-exact bound): the
denominator lane-sum vs torch softmax's reduction tree differs — probs
worst 1 bf16 ulp on <0.1% of elements (>=99.9% bit-identical); the
mask/max algebra is exact. Downstream module tests + smokes re-verified
under this bound.
"""

from typing import Optional

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU-only pools
    _HAS_TRITON = False


if _HAS_TRITON:

    @triton.jit
    def _hy4_attn_softmax_kernel(
        scores_ptr,  # fp32 [B, H, S, K] contiguous (RAW, pre-scale)
        kv_lens_ptr,  # i64 [B] device
        sink_ptr,  # fp32 [H]
        imask_ptr,  # bool [B, K] (uint8 load) — HAS_IMASK gates
        probs_ptr,  # bf16 out [B, H, S, K]
        HS,
        S,
        K,
        H: tl.constexpr,
        scale,
        WINDOW: tl.constexpr,
        HAS_IMASK: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        # rows [B, H, S] over K: b = pid // (H*S); rem = pid % (H*S);
        # h = rem // S; s = rem % S
        rem = pid % HS
        b = pid // HS
        h = rem // S
        s = rem % S

        kv_len = tl.load(kv_lens_ptr + b)
        q_pos = kv_len - S + s

        offs_k = tl.arange(0, BLOCK_K)
        kmask = offs_k < K
        x = (
            tl.load(scores_ptr + pid * K + offs_k, mask=kmask, other=float("-inf"))
            * scale
        )

        # in-kernel mask predicates (exact integer algebra)
        causal = offs_k > q_pos
        if WINDOW > 0:
            visible = (offs_k <= q_pos) & (offs_k > q_pos - WINDOW)
            neg = ~visible | (offs_k >= kv_len)
        else:
            neg = causal | (offs_k >= kv_len)
        if HAS_IMASK:
            recalled = tl.load(imask_ptr + b * K + offs_k, mask=kmask, other=0)
            neg = neg | (recalled == 0)
        keep = kmask & (~neg)

        x = tl.where(keep, x, float("-inf"))

        sink = tl.load(sink_ptr + h)
        m = tl.maximum(tl.max(x, axis=0), sink)
        e = tl.exp(x - m)
        denom = tl.sum(e, axis=0) + tl.exp(sink - m)
        p = e / denom
        tl.store(
            probs_ptr + pid * K + offs_k,
            p.to(probs_ptr.dtype.element_ty),
            mask=kmask,
        )


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p *= 2
    return p


def _can_use_attn_softmax(
    scores: torch.Tensor,
    kv_lens,
    sink: torch.Tensor,
    indexer_mask: Optional[torch.Tensor],
) -> bool:
    if not _HAS_TRITON or torch.is_grad_enabled():
        return False
    if not scores.is_cuda or not scores.is_contiguous():
        return False
    if scores.dim() != 4 or scores.dtype != torch.float32:
        return False
    B, H, S, K = scores.shape
    if K > 8192 or S < 1:
        return False
    if not torch.is_tensor(kv_lens) or kv_lens.is_cuda is False:
        return False
    kv = kv_lens.reshape(-1)
    if kv.numel() != B or kv.dtype != torch.long:
        return False
    if sink.dtype != torch.float32 or sink.numel() != H or not sink.is_cuda:
        return False
    if indexer_mask is not None:
        if (
            not indexer_mask.is_cuda
            or indexer_mask.dtype != torch.bool
            or tuple(indexer_mask.shape) != (B, K)
        ):
            return False
    return True


def attn_softmax_fused(
    scores: torch.Tensor,
    kv_lens: torch.Tensor,
    sink: torch.Tensor,
    scale: float,
    window: int,
    indexer_mask: Optional[torch.Tensor],
    layer_is_sliding: bool,
) -> torch.Tensor:
    """-> bf16 probs [B, H, S, K] — scale + masks + virtual-sink softmax
    in ONE launch. Callers gate via ``_can_use_attn_softmax``."""
    B, H, S, K = scores.shape
    probs = torch.empty_like(scores, dtype=torch.bfloat16)
    BLOCK_K = _next_pow2(max(K, 32))
    _hy4_attn_softmax_kernel[(B * H * S,)](
        scores,
        kv_lens.reshape(-1).to(scores.device),
        sink,
        indexer_mask if indexer_mask is not None else kv_lens,
        probs,
        H * S,
        S,
        K,
        H=H,
        scale=scale,
        WINDOW=int(window) if layer_is_sliding else 0,
        HAS_IMASK=indexer_mask is not None,
        BLOCK_K=BLOCK_K,
        num_warps=8 if BLOCK_K >= 2048 else 4,
    )
    return probs


if _HAS_TRITON:

    @triton.jit
    def _hy4_attn_softmax_split_kernel(
        scores_ptr,  # fp32 [B, H, S, K] contiguous (RAW, pre-scale)
        kv_lens_ptr,  # i64 [B] device
        imask_ptr,  # bool [B, K] (uint8 load) — HAS_IMASK gates
        ws_ptr,  # fp32 out [rows, K]: unnormalized e = exp(x - m_split)
        part_ptr,  # fp32 out [rows, SPLITS, 2]: (m_split, s_split)
        HS,
        S,
        K,
        H: tl.constexpr,
        scale,
        WINDOW: tl.constexpr,
        HAS_IMASK: tl.constexpr,
        BLOCK_K: tl.constexpr,
        SPLIT_K: tl.constexpr,
        SPLITS: tl.constexpr,
    ):
        """Flash-decoding style K-split: each program owns one
        (row, split) pair; computes the split's masked max, the exp-sum
        normalized to that max, and writes the unnormalized workspace."""
        pid = tl.program_id(0).to(tl.int64)
        split = tl.program_id(1)
        rem = pid % HS
        b = pid // HS
        s = rem % S
        kv_len = tl.load(kv_lens_ptr + b)
        q_pos = kv_len - S + s
        row = scores_ptr + pid * K

        k_lo = split * SPLIT_K
        k_hi = tl.minimum(k_lo + SPLIT_K, K)
        m = float("-inf")
        for k0 in range(k_lo, k_hi, BLOCK_K):
            offs = k0 + tl.arange(0, BLOCK_K)
            kmask = offs < k_hi
            x = tl.load(row + offs, mask=kmask, other=float("-inf")) * scale
            if WINDOW > 0:
                visible = (offs <= q_pos) & (offs > q_pos - WINDOW)
                neg = ~visible | (offs >= kv_len)
            else:
                neg = (offs > q_pos) | (offs >= kv_len)
            if HAS_IMASK:
                recalled = tl.load(imask_ptr + b * K + offs, mask=kmask, other=0)
                neg = neg | (recalled == 0)
            x = tl.where(kmask & (~neg), x, float("-inf"))
            m = tl.maximum(m, tl.max(x, axis=0))

        ssum = 0.0
        for k0 in range(k_lo, k_hi, BLOCK_K):
            offs = k0 + tl.arange(0, BLOCK_K)
            kmask = offs < k_hi
            x = tl.load(row + offs, mask=kmask, other=float("-inf")) * scale
            if WINDOW > 0:
                visible = (offs <= q_pos) & (offs > q_pos - WINDOW)
                neg = ~visible | (offs >= kv_len)
            else:
                neg = (offs > q_pos) | (offs >= kv_len)
            if HAS_IMASK:
                recalled = tl.load(imask_ptr + b * K + offs, mask=kmask, other=0)
                neg = neg | (recalled == 0)
            keep = kmask & (~neg)
            e = tl.where(keep, tl.exp(x - m), 0.0)
            ssum += tl.sum(e, axis=0)
            tl.store(ws_ptr + pid * K + offs, e, mask=kmask)
        tl.store(part_ptr + (pid * SPLITS + split) * 2 + 0, m)
        tl.store(part_ptr + (pid * SPLITS + split) * 2 + 1, ssum)

    @triton.jit
    def _hy4_attn_softmax_combine_kernel(
        ws_ptr,  # fp32 [rows, K] unnormalized e = exp(x - m_split)
        part_ptr,  # fp32 [rows, SPLITS, 2]
        sink_ptr,  # fp32 [H]
        probs_ptr,  # bf16 out [rows, K]
        HS,
        S,
        K,
        H: tl.constexpr,
        SPLIT_K: tl.constexpr,
        SPLITS: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Combine: global max (incl. the sink) -> denominator ->
        per-element rescale exp(m_split - m)/denom and the bf16 store.
        The per-element split id is k // SPLIT_K (the workspace layout)."""
        pid = tl.program_id(0).to(tl.int64)
        rem = pid % HS
        h = rem // S
        sink = tl.load(sink_ptr + h)
        m = sink
        for i in tl.static_range(SPLITS):
            mi = tl.load(part_ptr + (pid * SPLITS + i) * 2 + 0)
            m = tl.maximum(m, mi)
        denom = tl.exp(sink - m)
        for i in tl.static_range(SPLITS):
            mi = tl.load(part_ptr + (pid * SPLITS + i) * 2 + 0)
            si = tl.load(part_ptr + (pid * SPLITS + i) * 2 + 1)
            denom += si * tl.exp(mi - m)
        inv = 1.0 / denom
        for k0 in range(0, K, BLOCK_K):
            offs = k0 + tl.arange(0, BLOCK_K)
            kmask = offs < K
            e = tl.load(ws_ptr + pid * K + offs, mask=kmask, other=0.0)
            split_of = offs // SPLIT_K
            mi_vec = tl.load(
                part_ptr + (pid * SPLITS + split_of) * 2 + 0,
                mask=kmask,
                other=float("-inf"),
            )
            p = e * tl.exp(mi_vec - m) * inv
            tl.store(
                probs_ptr + pid * K + offs,
                p.to(probs_ptr.dtype.element_ty),
                mask=kmask,
            )


def _can_use_attn_softmax_splitk(
    scores: torch.Tensor,
    kv_lens,
    sink: torch.Tensor,
    indexer_mask: Optional[torch.Tensor],
) -> bool:
    """Same contract as the single-tile gate minus the K cap (the split
    lane exists precisely for K > 8192)."""
    if not _HAS_TRITON or torch.is_grad_enabled():
        return False
    if not scores.is_cuda or not scores.is_contiguous():
        return False
    if scores.dim() != 4 or scores.dtype != torch.float32:
        return False
    B, H, S, K = scores.shape
    if K < 8192 or S < 1:
        return False
    kv = kv_lens.reshape(-1)
    if kv.numel() != B or kv.dtype != torch.long:
        return False
    if sink.dtype != torch.float32 or sink.numel() != H:
        return False
    if indexer_mask is not None:
        if (
            not indexer_mask.is_cuda
            or indexer_mask.dtype != torch.bool
            or tuple(indexer_mask.shape) != (B, K)
        ):
            return False
    return True


def attn_softmax_fused_splitk(
    scores: torch.Tensor,
    kv_lens: torch.Tensor,
    sink: torch.Tensor,
    scale: float,
    window: int,
    indexer_mask: Optional[torch.Tensor],
    layer_is_sliding: bool,
) -> torch.Tensor:
    """The K>8192 lane: flash-decoding split-K softmax (split + combine
    kernels, an fp32 workspace). Tolerance: the split's exp rescaling
    adds a multiply rounding on top of the base 1-ulp class; masks and
    the virtual-sink algebra stay exact."""
    B, H, S, K = scores.shape
    rows = B * H * S
    probs = torch.empty_like(scores, dtype=torch.bfloat16)
    ws = torch.empty_like(scores)
    SPLIT_K = 4096
    splits = triton.cdiv(K, SPLIT_K)
    part = torch.empty((rows, splits, 2), dtype=torch.float32, device=scores.device)
    BLOCK_K = 1024
    _hy4_attn_softmax_split_kernel[(rows, splits)](
        scores,
        kv_lens.reshape(-1).to(scores.device),
        indexer_mask if indexer_mask is not None else kv_lens,
        ws,
        part,
        H * S,
        S,
        K,
        H=H,
        scale=scale,
        WINDOW=int(window) if layer_is_sliding else 0,
        HAS_IMASK=indexer_mask is not None,
        BLOCK_K=BLOCK_K,
        SPLIT_K=SPLIT_K,
        SPLITS=splits,
        num_warps=4,
    )
    _hy4_attn_softmax_combine_kernel[(rows,)](
        ws,
        part,
        sink,
        probs,
        H * S,
        S,
        K,
        H=H,
        SPLIT_K=SPLIT_K,
        SPLITS=splits,
        BLOCK_K=BLOCK_K,
        num_warps=4,
    )
    return probs
