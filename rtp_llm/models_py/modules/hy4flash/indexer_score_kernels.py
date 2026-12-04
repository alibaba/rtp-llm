"""SM103 batched & direct-paged BF16 MQA indexer scoring kernels.

Replaces the O(B^2 * K) flat [B*S, B*K] FP8-requant + legacy_fp8_mqa_logits path
with O(B * S * K) BF16 Tensor Core scoring (tl.dot BF16 -> FP32 accumulation):

  * ``paged_bf16_mqa_logits``: reads ``indexer_kv`` DIRECTLY from the paged
    pool (zero full-history ``paged_read`` copy, zero BF16->FP8 key quant,
    100% coalesced single-page block loads when ``seq % BN == 0``).
  * ``batched_bf16_mqa_logits``: scores contiguous ``[B, K, 128]`` BF16 keys
    (used by ``Hy4CompressedIndexer`` pooled group keys and non-paged
    ``Hy4TokenIndexer``), eliminating both per-step key FP8 quantization and
    the O(B^2 * K) foreign-batch ``-inf`` fill + diagonal slice copy.
  * ``fast_topk_prune_one_triton``: 1-launch graph-safe swap-last pruning of
    one min-valued entry (``k = topk + 1 -> topk``) without self-aliasing.

CUDA-graph safety: zero host syncs, zero dynamic host allocations; grid
dimensions depend only on host-constant shapes (B, S, K_max).
"""

from __future__ import annotations

from typing import Optional

import torch

from rtp_llm.models_py.modules.hy4flash._utils import (
    _get_score_cuda_ops,
    _supports_hy4_score_cuda,
)

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU-only pools
    _HAS_TRITON = False

try:
    from triton.tools.tensor_descriptor import TensorDescriptor

    _HAS_TMA_DESC = True
except ImportError:  # pragma: no cover - older Triton without host TMA descriptors
    _HAS_TMA_DESC = False


_DG_MXFP8_AVAIL: Optional[bool] = None
_DG_MOD = None


def _get_deep_gemm_mqa():
    global _DG_MXFP8_AVAIL, _DG_MOD
    if _DG_MXFP8_AVAIL is None:
        try:
            import deep_gemm

            _ = (
                deep_gemm.fp8_fp4_paged_mqa_logits,
                deep_gemm.get_paged_mqa_logits_metadata,
                deep_gemm.get_num_sms,
            )
            _DG_MOD = deep_gemm
            _DG_MXFP8_AVAIL = True
        except Exception:
            _DG_MXFP8_AVAIL = False
    return _DG_MOD if _DG_MXFP8_AVAIL else None


def _supports_mxfp8_paged_mqa(device: torch.device) -> bool:
    if device.type != "cuda" or torch.version.hip is not None:
        return False
    is_sm90_plus, _ = _mqa_device_facts(device)
    if not is_sm90_plus:
        return False
    cap = torch.cuda.get_device_capability(device)
    if cap[0] < 10:
        return False
    return _get_deep_gemm_mqa() is not None


# Per-device (compute capability >= 9, SM count) resolved once; SM count
# sizes the persistent split-K grid at ~1 CTA per SM.
_MQA_DEVICE_FACTS: dict = {}


def _mqa_device_facts(device: torch.device):
    if device not in _MQA_DEVICE_FACTS:
        cap = torch.cuda.get_device_capability(device)
        _MQA_DEVICE_FACTS[device] = (
            cap[0] >= 9,
            int(torch.cuda.get_device_properties(device).multi_processor_count),
        )
    return _MQA_DEVICE_FACTS[device]


if _HAS_TRITON:

    @triton.jit
    def _hy4_paged_bf16_mqa_decode_kernel(
        q_ptr,  # bf16 [M, H, 128] (row stride q_sM)
        pool_ptr,  # bf16 flat [n_blocks * ROW]
        table_ptr,  # int32 [B, WIDTH]
        weights_ptr,  # fp32 or bf16 [M, H] (row stride w_sM)
        row_lens_ptr,  # int32 [M] contiguous
        out_ptr,  # fp32 [M, K_MAX] contiguous
        S,
        K_MAX,
        WIDTH,
        N_BLOCKS,
        q_sM,
        w_sM,
        head_scale,
        H: tl.constexpr,
        BH: tl.constexpr,
        SEQ: tl.constexpr,
        ROW: tl.constexpr,
        BN: tl.constexpr,
        K_STEPS: tl.constexpr,
        CONTIG_PAGE: tl.constexpr,
    ):
        """Decode / small-S direct-paged BF16 MQA scoring.

        Each CTA owns one query row ``row = b * S + s`` and ``K_STEPS * BN``
        keys, amortizing the ``Q [BH, 128]`` load across ``K_STEPS`` key tiles.
        When ``CONTIG_PAGE`` is True (``SEQ % BN == 0``, production ``SEQ=64``),
        every ``BN``-key tile lies inside a single physical page, issuing a
        single coalesced block load.
        """
        row = tl.program_id(0).to(tl.int64)
        tile_group = tl.program_id(1).to(tl.int64)
        b = row // S

        rlen = tl.load(row_lens_ptr + row).to(tl.int64)
        group_n0 = tile_group * (K_STEPS * BN)
        offs_bn = tl.arange(0, BN)

        # Fast-path skip: if the entire tile group starts at/beyond rlen, fill
        # -inf without loading Q or touching the KV pool.
        if group_n0 >= rlen:
            for step in tl.static_range(K_STEPS):
                n = group_n0 + step * BN + offs_bn
                tl.store(
                    out_ptr + row * K_MAX + n,
                    tl.full((BN,), float("-inf"), dtype=tl.float32),
                    mask=n < K_MAX,
                )
            return

        offs_h = tl.arange(0, BH)
        hmask = offs_h < H
        offs_d = tl.arange(0, 128)
        q = tl.load(
            q_ptr + row * q_sM + offs_h[:, None] * 128 + offs_d[None, :],
            mask=hmask[:, None],
            other=0.0,
        )
        w = (
            tl.load(weights_ptr + row * w_sM + offs_h, mask=hmask, other=0.0).to(
                tl.float32
            )
            * head_scale
        )

        for step in tl.static_range(K_STEPS):
            n0 = group_n0 + step * BN
            n = n0 + offs_bn
            n_in_bounds = n < K_MAX
            if n0 >= rlen:
                tl.store(
                    out_ptr + row * K_MAX + n,
                    tl.full((BN,), float("-inf"), dtype=tl.float32),
                    mask=n_in_bounds,
                )
            else:
                if CONTIG_PAGE:
                    page = (n0 // SEQ).to(tl.int32)
                    in_page = n0 - (n0 // SEQ) * SEQ
                    page_ok = (page >= 0) & (page < WIDTH)
                    bid = tl.load(
                        table_ptr + b * WIDTH + tl.minimum(page, WIDTH - 1),
                        mask=page_ok,
                        other=-1,
                    )
                    bid_ok = page_ok & (bid >= 0) & (bid < N_BLOCKS)
                    valid = n_in_bounds & (n < rlen) & bid_ok
                    base = bid.to(tl.int64) * ROW + (in_page + offs_bn) * 128
                    k_t = tl.load(
                        pool_ptr + base[None, :] + offs_d[:, None],
                        mask=valid[None, :],
                        other=0.0,
                    )
                else:
                    page = (n // SEQ).to(tl.int32)
                    off = n - (n // SEQ) * SEQ
                    page_ok = n_in_bounds & (n < rlen) & (page < WIDTH)
                    bid = tl.load(
                        table_ptr + b * WIDTH + tl.minimum(page, WIDTH - 1),
                        mask=page_ok,
                        other=-1,
                    )
                    valid = page_ok & (bid >= 0) & (bid < N_BLOCKS)
                    base = bid.to(tl.int64) * ROW + off * 128
                    k_t = tl.load(
                        pool_ptr + base[None, :] + offs_d[:, None],
                        mask=valid[None, :],
                        other=0.0,
                    )
                dots = tl.dot(q, k_t, out_dtype=tl.float32)
                scores = tl.sum(tl.maximum(dots, 0.0) * w[:, None], axis=0)
                tl.store(
                    out_ptr + row * K_MAX + n,
                    tl.where(valid, scores, float("-inf")),
                    mask=n_in_bounds,
                )

    @triton.jit
    def _hy4_paged_bf16_mqa_prefill_kernel(
        q_ptr,  # bf16 [B * S, H, 128] (row stride q_sM)
        pool_ptr,  # bf16 flat [n_blocks * ROW]
        table_ptr,  # int32 [B, WIDTH]
        weights_ptr,  # fp32 or bf16 [B * S, H] (row stride w_sM)
        row_lens_ptr,  # int32 [B * S]
        out_ptr,  # fp32 [B * S, K_MAX]
        S,
        K_MAX,
        WIDTH,
        N_BLOCKS,
        q_sM,
        w_sM,
        head_scale,
        H: tl.constexpr,
        BH: tl.constexpr,
        SEQ: tl.constexpr,
        ROW: tl.constexpr,
        BS: tl.constexpr,
        BN: tl.constexpr,
        CONTIG_PAGE: tl.constexpr,
    ):
        """Prefill direct-paged BF16 MQA scoring: loads K [128, BN] ONCE and
        scores BS consecutive queries against it (BS-fold KV reuse)."""
        pid_b = tl.program_id(0).to(tl.int64)
        pid_s = tl.program_id(1).to(tl.int64)
        pid_n = tl.program_id(2).to(tl.int64)

        s0 = pid_s * BS
        n0 = pid_n * BN
        offs_bn = tl.arange(0, BN)
        n = n0 + offs_bn
        n_in_bounds = n < K_MAX

        # Exact max causal length across this BS query block (handles both
        # monotonic decode/prefill and arbitrary non-monotonic q_positions).
        offs_s = s0 + tl.arange(0, BS)
        s_in = offs_s < S
        max_rlen = tl.max(
            tl.load(row_lens_ptr + pid_b * S + offs_s, mask=s_in, other=0),
            axis=0,
        ).to(tl.int64)

        if n0 >= max_rlen:
            neg_inf = tl.full((BN,), float("-inf"), dtype=tl.float32)
            for si in tl.static_range(BS):
                s = s0 + si
                if s < S:
                    row = pid_b * S + s
                    tl.store(out_ptr + row * K_MAX + n, neg_inf, mask=n_in_bounds)
            return

        offs_h = tl.arange(0, BH)
        hmask = offs_h < H
        offs_d = tl.arange(0, 128)

        if CONTIG_PAGE:
            page = (n0 // SEQ).to(tl.int32)
            in_page = n0 - (n0 // SEQ) * SEQ
            page_ok = (page >= 0) & (page < WIDTH)
            bid = tl.load(
                table_ptr + pid_b * WIDTH + tl.minimum(page, WIDTH - 1),
                mask=page_ok,
                other=-1,
            )
            bid_ok = page_ok & (bid >= 0) & (bid < N_BLOCKS)
            k_valid = n_in_bounds & (n < max_rlen) & bid_ok
            base = bid.to(tl.int64) * ROW + (in_page + offs_bn) * 128
            k_t = tl.load(
                pool_ptr + base[None, :] + offs_d[:, None],
                mask=k_valid[None, :],
                other=0.0,
            )
        else:
            page = (n // SEQ).to(tl.int32)
            off = n - (n // SEQ) * SEQ
            page_ok = n_in_bounds & (n < max_rlen) & (page < WIDTH)
            bid = tl.load(
                table_ptr + pid_b * WIDTH + tl.minimum(page, WIDTH - 1),
                mask=page_ok,
                other=-1,
            )
            k_valid = page_ok & (bid >= 0) & (bid < N_BLOCKS)
            base = bid.to(tl.int64) * ROW + off * 128
            k_t = tl.load(
                pool_ptr + base[None, :] + offs_d[:, None],
                mask=k_valid[None, :],
                other=0.0,
            )

        for si in tl.static_range(BS):
            s = s0 + si
            if s < S:
                row = pid_b * S + s
                rlen = tl.load(row_lens_ptr + row).to(tl.int64)
                if n0 >= rlen:
                    tl.store(
                        out_ptr + row * K_MAX + n,
                        tl.full((BN,), float("-inf"), dtype=tl.float32),
                        mask=n_in_bounds,
                    )
                else:
                    q = tl.load(
                        q_ptr + row * q_sM + offs_h[:, None] * 128 + offs_d[None, :],
                        mask=hmask[:, None],
                        other=0.0,
                    )
                    w = (
                        tl.load(
                            weights_ptr + row * w_sM + offs_h, mask=hmask, other=0.0
                        ).to(tl.float32)
                        * head_scale
                    )
                    dots = tl.dot(q, k_t, out_dtype=tl.float32)
                    scores = tl.sum(tl.maximum(dots, 0.0) * w[:, None], axis=0)
                    valid = k_valid & (n < rlen)
                    tl.store(
                        out_ptr + row * K_MAX + n,
                        tl.where(valid, scores, float("-inf")),
                        mask=n_in_bounds,
                    )

    @triton.jit
    def _hy4_batched_bf16_mqa_decode_kernel(
        q_ptr,  # bf16 [B * S, H, 128] (row stride q_sM)
        k_ptr,  # bf16 [B, K, 128] contiguous
        weights_ptr,  # fp32 or bf16 [B * S, H] (row stride w_sM)
        row_lens_ptr,  # int32 [B * S]
        qcos_ptr,  # fp32 [1|B, S, 64] (unused if not ROTATE_Q)
        qsin_ptr,  # fp32 [1|B, S, 64] (unused if not ROTATE_Q)
        out_ptr,  # fp32 [B * S, K]
        S,
        K,
        q_sM,
        w_sM,
        qc_s0,
        qc_s1,
        head_scale,
        H: tl.constexpr,
        BH: tl.constexpr,
        BN: tl.constexpr,
        K_STEPS: tl.constexpr,
        ROTATE_Q: tl.constexpr,
    ):
        """Batched contiguous BF16 MQA scoring (O(B * S * K) — zero O(B^2 * K)
        foreign-batch waste and zero FP8 key quantization), with optional
        fused trailing-64 query M-RoPE."""
        row = tl.program_id(0).to(tl.int64)
        tile_group = tl.program_id(1).to(tl.int64)
        b = row // S
        s = row % S

        rlen = tl.load(row_lens_ptr + row).to(tl.int64)
        group_n0 = tile_group * (K_STEPS * BN)
        offs_bn = tl.arange(0, BN)

        if group_n0 >= rlen:
            for step in tl.static_range(K_STEPS):
                n = group_n0 + step * BN + offs_bn
                tl.store(
                    out_ptr + row * K + n,
                    tl.full((BN,), float("-inf"), dtype=tl.float32),
                    mask=n < K,
                )
            return

        offs_h = tl.arange(0, BH)
        hmask = offs_h < H
        w = (
            tl.load(weights_ptr + row * w_sM + offs_h, mask=hmask, other=0.0).to(
                tl.float32
            )
            * head_scale
        )
        k_req = k_ptr + b * K * 128

        if ROTATE_Q:
            offs_64 = tl.arange(0, 64)
            offs_32 = tl.arange(0, 32)
            q0 = tl.load(
                q_ptr + row * q_sM + offs_h[:, None] * 128 + offs_64[None, :],
                mask=hmask[:, None],
                other=0.0,
                eviction_policy="evict_last",
            )
            q1 = tl.load(
                q_ptr + row * q_sM + offs_h[:, None] * 128 + (64 + offs_64)[None, :],
                mask=hmask[:, None],
                other=0.0,
                eviction_policy="evict_last",
            )
            qe, qo = tl.split(tl.reshape(q1.to(tl.float32), (BH, 32, 2)))
            q_off = b * qc_s0 + s * qc_s1 + offs_32
            cq = (
                tl.load(qcos_ptr + q_off, eviction_policy="evict_last")
                .to(tl.bfloat16)
                .to(tl.float32)
            )
            sq = (
                tl.load(qsin_ptr + q_off, eviction_policy="evict_last")
                .to(tl.bfloat16)
                .to(tl.float32)
            )
            q1_r = tl.reshape(
                tl.join(
                    qe * cq[None, :] - qo * sq[None, :],
                    qo * cq[None, :] + qe * sq[None, :],
                ),
                (BH, 64),
            ).to(tl.bfloat16)
            for step in tl.static_range(K_STEPS):
                n0 = group_n0 + step * BN
                n = n0 + offs_bn
                n_in_bounds = n < K
                if n0 >= rlen:
                    tl.store(
                        out_ptr + row * K + n,
                        tl.full((BN,), float("-inf"), dtype=tl.float32),
                        mask=n_in_bounds,
                    )
                else:
                    valid = n_in_bounds & (n < rlen)
                    k0_t = tl.load(
                        k_req + n[None, :] * 128 + offs_64[:, None],
                        mask=valid[None, :],
                        other=0.0,
                        eviction_policy="evict_first",
                    )
                    k1_t = tl.load(
                        k_req + n[None, :] * 128 + (64 + offs_64)[:, None],
                        mask=valid[None, :],
                        other=0.0,
                        eviction_policy="evict_first",
                    )
                    dots = tl.dot(q0, k0_t, out_dtype=tl.float32)
                    dots = tl.dot(q1_r, k1_t, acc=dots, out_dtype=tl.float32)
                    scores = tl.sum(tl.maximum(dots, 0.0) * w[:, None], axis=0)
                    tl.store(
                        out_ptr + row * K + n,
                        tl.where(valid, scores, float("-inf")),
                        mask=n_in_bounds,
                    )
        else:
            offs_d = tl.arange(0, 128)
            q = tl.load(
                q_ptr + row * q_sM + offs_h[:, None] * 128 + offs_d[None, :],
                mask=hmask[:, None],
                other=0.0,
                eviction_policy="evict_last",
            )
            for step in tl.static_range(K_STEPS):
                n0 = group_n0 + step * BN
                n = n0 + offs_bn
                n_in_bounds = n < K
                if n0 >= rlen:
                    tl.store(
                        out_ptr + row * K + n,
                        tl.full((BN,), float("-inf"), dtype=tl.float32),
                        mask=n_in_bounds,
                    )
                else:
                    valid = n_in_bounds & (n < rlen)
                    k_t = tl.load(
                        k_req + n[None, :] * 128 + offs_d[:, None],
                        mask=valid[None, :],
                        other=0.0,
                        eviction_policy="evict_first",
                    )
                    dots = tl.dot(q, k_t, out_dtype=tl.float32)
                    scores = tl.sum(tl.maximum(dots, 0.0) * w[:, None], axis=0)
                    tl.store(
                        out_ptr + row * K + n,
                        tl.where(valid, scores, float("-inf")),
                        mask=n_in_bounds,
                    )

    @triton.jit
    def _hy4_batched_bf16_mqa_prefill_kernel(
        q_ptr,  # bf16 [B * S, H, 128] (row stride q_sM)
        k_ptr,  # bf16 [B, K, 128]
        weights_ptr,  # fp32 or bf16 [B * S, H] (row stride w_sM)
        row_lens_ptr,  # int32 [B * S]
        qcos_ptr,  # fp32 [1|B, S, 64] (unused if not ROTATE_Q)
        qsin_ptr,  # fp32 [1|B, S, 64] (unused if not ROTATE_Q)
        out_ptr,  # fp32 [B * S, K]
        S,
        K,
        q_sM,
        w_sM,
        qc_s0,
        qc_s1,
        head_scale,
        H: tl.constexpr,
        BH: tl.constexpr,
        BS: tl.constexpr,
        BN: tl.constexpr,
        ROTATE_Q: tl.constexpr,
    ):
        """Prefill / sp_verify contiguous BF16 MQA scoring: BS-fold K reuse
        per CTA with optional fused trailing-64 query M-RoPE."""
        pid_b = tl.program_id(0).to(tl.int64)
        pid_s = tl.program_id(1).to(tl.int64)
        pid_n = tl.program_id(2).to(tl.int64)

        s0 = pid_s * BS
        n0 = pid_n * BN
        offs_bn = tl.arange(0, BN)
        n = n0 + offs_bn
        n_in_bounds = n < K

        offs_s = s0 + tl.arange(0, BS)
        s_in = offs_s < S
        max_rlen = tl.max(
            tl.load(row_lens_ptr + pid_b * S + offs_s, mask=s_in, other=0),
            axis=0,
        ).to(tl.int64)
        if n0 >= max_rlen:
            neg_inf = tl.full((BN,), float("-inf"), dtype=tl.float32)
            for si in range(BS):
                s = s0 + si
                if s < S:
                    row = pid_b * S + s
                    tl.store(out_ptr + row * K + n, neg_inf, mask=n_in_bounds)
            return

        offs_h = tl.arange(0, BH)
        hmask = offs_h < H
        k_valid = n_in_bounds & (n < max_rlen)
        k_req = k_ptr + pid_b * K * 128

        if ROTATE_Q:
            offs_64 = tl.arange(0, 64)
            offs_32 = tl.arange(0, 32)
            k0_t = tl.load(
                k_req + n[None, :] * 128 + offs_64[:, None],
                mask=k_valid[None, :],
                other=0.0,
                eviction_policy="evict_first",
            )
            k1_t = tl.load(
                k_req + n[None, :] * 128 + (64 + offs_64)[:, None],
                mask=k_valid[None, :],
                other=0.0,
                eviction_policy="evict_first",
            )
            for si in range(BS):
                s = s0 + si
                if s < S:
                    row = pid_b * S + s
                    rlen = tl.load(row_lens_ptr + row).to(tl.int64)
                    if n0 >= rlen:
                        tl.store(
                            out_ptr + row * K + n,
                            tl.full((BN,), float("-inf"), dtype=tl.float32),
                            mask=n_in_bounds,
                        )
                    else:
                        q0 = tl.load(
                            q_ptr
                            + row * q_sM
                            + offs_h[:, None] * 128
                            + offs_64[None, :],
                            mask=hmask[:, None],
                            other=0.0,
                            eviction_policy="evict_last",
                        )
                        q1 = tl.load(
                            q_ptr
                            + row * q_sM
                            + offs_h[:, None] * 128
                            + (64 + offs_64)[None, :],
                            mask=hmask[:, None],
                            other=0.0,
                            eviction_policy="evict_last",
                        )
                        qe, qo = tl.split(tl.reshape(q1.to(tl.float32), (BH, 32, 2)))
                        q_off = pid_b * qc_s0 + s * qc_s1 + offs_32
                        cq = (
                            tl.load(qcos_ptr + q_off, eviction_policy="evict_last")
                            .to(tl.bfloat16)
                            .to(tl.float32)
                        )
                        sq = (
                            tl.load(qsin_ptr + q_off, eviction_policy="evict_last")
                            .to(tl.bfloat16)
                            .to(tl.float32)
                        )
                        q1_r = tl.reshape(
                            tl.join(
                                qe * cq[None, :] - qo * sq[None, :],
                                qo * cq[None, :] + qe * sq[None, :],
                            ),
                            (BH, 64),
                        ).to(tl.bfloat16)
                        w = (
                            tl.load(
                                weights_ptr + row * w_sM + offs_h,
                                mask=hmask,
                                other=0.0,
                                eviction_policy="evict_last",
                            ).to(tl.float32)
                            * head_scale
                        )
                        dots = tl.dot(q0, k0_t, out_dtype=tl.float32)
                        dots = tl.dot(q1_r, k1_t, acc=dots, out_dtype=tl.float32)
                        scores = tl.sum(tl.maximum(dots, 0.0) * w[:, None], axis=0)
                        valid = n_in_bounds & (n < rlen)
                        tl.store(
                            out_ptr + row * K + n,
                            tl.where(valid, scores, float("-inf")),
                            mask=n_in_bounds,
                        )
        else:
            offs_d = tl.arange(0, 128)
            k_t = tl.load(
                k_req + n[None, :] * 128 + offs_d[:, None],
                mask=k_valid[None, :],
                other=0.0,
                eviction_policy="evict_first",
            )
            for si in range(BS):
                s = s0 + si
                if s < S:
                    row = pid_b * S + s
                    rlen = tl.load(row_lens_ptr + row).to(tl.int64)
                    if n0 >= rlen:
                        tl.store(
                            out_ptr + row * K + n,
                            tl.full((BN,), float("-inf"), dtype=tl.float32),
                            mask=n_in_bounds,
                        )
                    else:
                        q = tl.load(
                            q_ptr
                            + row * q_sM
                            + offs_h[:, None] * 128
                            + offs_d[None, :],
                            mask=hmask[:, None],
                            other=0.0,
                            eviction_policy="evict_last",
                        )
                        w = (
                            tl.load(
                                weights_ptr + row * w_sM + offs_h,
                                mask=hmask,
                                other=0.0,
                                eviction_policy="evict_last",
                            ).to(tl.float32)
                            * head_scale
                        )
                        dots = tl.dot(q, k_t, out_dtype=tl.float32)
                        scores = tl.sum(tl.maximum(dots, 0.0) * w[:, None], axis=0)
                        valid = n_in_bounds & (n < rlen)
                        tl.store(
                            out_ptr + row * K + n,
                            tl.where(valid, scores, float("-inf")),
                            mask=n_in_bounds,
                        )

    @triton.jit
    def _hy4_batched_bf16_mqa_m64_kernel(
        q_ptr,  # bf16 [B * S, 16, 128] (row stride q_sM)
        k_ptr,  # bf16 [B, K, 128]
        weights_ptr,  # fp32 or bf16 [B * S, 16] (row stride w_sM)
        row_lens_ptr,  # int32 [B * S]
        qcos_ptr,  # fp32 [1|B, S, 64] (unused if not ROTATE_Q)
        qsin_ptr,  # fp32 [1|B, S, 64] (unused if not ROTATE_Q)
        out_ptr,  # fp32 [B * S, K]
        S,
        K,
        q_sM,
        w_sM,
        qc_s0,
        qc_s1,
        head_scale,
        BS: tl.constexpr,  # 4 (-> M=64) or 8 (-> M=128)
        BN: tl.constexpr,  # 128
        K_STEPS: tl.constexpr,  # 1 or 2
        ROTATE_Q: tl.constexpr,
        SKIP_OOB_FILL: tl.constexpr = False,
    ):
        """Native SM103 M=64/128 single-dot batched BF16 MQA scorer for H=16.

        Packs BS query tokens x 16 heads into one [BS*16, 128] tile so Q load
        and optional trailing-64 M-RoPE are computed ONCE per CTA (amortized
        across K_STEPS K-blocks), replacing BS sequential M=16 dots with ONE
        M=64/128 Tensor Core MMA per K-block. grid = (cdiv(K, BN*K_STEPS),
        cdiv(S, BS), B) keeps 1M K on grid.x.
        """
        pid_n = tl.program_id(0).to(tl.int64)
        pid_s = tl.program_id(1).to(tl.int64)
        pid_b = tl.program_id(2).to(tl.int64)
        s0 = pid_s * BS
        n_start = pid_n * (BN * K_STEPS)
        offs_s = s0 + tl.arange(0, BS).to(tl.int64)
        s_in = offs_s < S
        rlen_s = tl.load(row_lens_ptr + pid_b * S + offs_s, mask=s_in, other=0).to(
            tl.int64
        )
        max_rlen = tl.max(rlen_s, axis=0)
        offs_bn = tl.arange(0, BN).to(tl.int64)
        if n_start >= max_rlen:
            if not SKIP_OOB_FILL:
                neg_inf = tl.full((BS, BN), float("-inf"), dtype=tl.float32)
                for ks in tl.static_range(K_STEPS):
                    n = n_start + ks * BN + offs_bn
                    tl.store(
                        out_ptr + (pid_b * S + offs_s[:, None]) * K + n[None, :],
                        neg_inf,
                        mask=s_in[:, None] & (n[None, :] < K),
                    )
            return

        M_Q: tl.constexpr = BS * 16
        offs_mq = tl.arange(0, M_Q).to(tl.int64)
        q_s_idx = s0 + (offs_mq // 16)
        q_h_idx = offs_mq % 16
        q_ok = q_s_idx < S
        q_row = pid_b * S + q_s_idx
        w = (
            tl.load(
                weights_ptr + q_row * w_sM + q_h_idx,
                mask=q_ok,
                other=0.0,
                eviction_policy="evict_last",
            ).to(tl.float32)
            * head_scale
        )
        k_req = k_ptr + pid_b * K * 128

        if ROTATE_Q:
            offs_64 = tl.arange(0, 64)
            offs_32 = tl.arange(0, 32)
            q0 = tl.load(
                q_ptr
                + q_row[:, None] * q_sM
                + q_h_idx[:, None] * 128
                + offs_64[None, :],
                mask=q_ok[:, None],
                other=0.0,
                eviction_policy="evict_last",
            )
            q1 = tl.load(
                q_ptr
                + q_row[:, None] * q_sM
                + q_h_idx[:, None] * 128
                + (64 + offs_64)[None, :],
                mask=q_ok[:, None],
                other=0.0,
                eviction_policy="evict_last",
            )
            qe, qo = tl.split(tl.reshape(q1.to(tl.float32), (M_Q, 32, 2)))
            qc_off = (
                pid_b * qc_s0
                + tl.minimum(q_s_idx, S - 1)[:, None] * qc_s1
                + offs_32[None, :]
            )
            cq = (
                tl.load(
                    qcos_ptr + qc_off,
                    mask=q_ok[:, None],
                    other=1.0,
                    eviction_policy="evict_last",
                )
                .to(tl.bfloat16)
                .to(tl.float32)
            )
            sq = (
                tl.load(
                    qsin_ptr + qc_off,
                    mask=q_ok[:, None],
                    other=0.0,
                    eviction_policy="evict_last",
                )
                .to(tl.bfloat16)
                .to(tl.float32)
            )
            q1_r = tl.reshape(
                tl.join(qe * cq - qo * sq, qo * cq + qe * sq), (M_Q, 64)
            ).to(tl.bfloat16)
            for ks in tl.static_range(K_STEPS):
                n0 = n_start + ks * BN
                n = n0 + offs_bn
                n_in = n < K
                if n0 >= max_rlen:
                    if not SKIP_OOB_FILL:
                        tl.store(
                            out_ptr + (pid_b * S + offs_s[:, None]) * K + n[None, :],
                            tl.full((BS, BN), float("-inf"), dtype=tl.float32),
                            mask=s_in[:, None] & n_in[None, :],
                        )
                else:
                    k_valid = n_in & (n < max_rlen)
                    k0_t = tl.load(
                        k_req + n[None, :] * 128 + offs_64[:, None],
                        mask=k_valid[None, :],
                        other=0.0,
                        eviction_policy="evict_first",
                    )
                    k1_t = tl.load(
                        k_req + n[None, :] * 128 + (64 + offs_64)[:, None],
                        mask=k_valid[None, :],
                        other=0.0,
                        eviction_policy="evict_first",
                    )
                    dots = tl.dot(q0, k0_t, out_dtype=tl.float32)
                    dots = tl.dot(q1_r, k1_t, acc=dots, out_dtype=tl.float32)
                    weighted = tl.maximum(dots, 0.0) * w[:, None]
                    scores = tl.sum(tl.reshape(weighted, (BS, 16, BN)), axis=1)
                    valid = (
                        s_in[:, None] & n_in[None, :] & (n[None, :] < rlen_s[:, None])
                    )
                    tl.store(
                        out_ptr + (pid_b * S + offs_s[:, None]) * K + n[None, :],
                        tl.where(valid, scores, float("-inf")),
                        mask=s_in[:, None] & n_in[None, :],
                    )
        else:
            offs_d = tl.arange(0, 128)
            q = tl.load(
                q_ptr
                + q_row[:, None] * q_sM
                + q_h_idx[:, None] * 128
                + offs_d[None, :],
                mask=q_ok[:, None],
                other=0.0,
                eviction_policy="evict_last",
            )
            for ks in tl.static_range(K_STEPS):
                n0 = n_start + ks * BN
                n = n0 + offs_bn
                n_in = n < K
                if n0 >= max_rlen:
                    if not SKIP_OOB_FILL:
                        tl.store(
                            out_ptr + (pid_b * S + offs_s[:, None]) * K + n[None, :],
                            tl.full((BS, BN), float("-inf"), dtype=tl.float32),
                            mask=s_in[:, None] & n_in[None, :],
                        )
                else:
                    k_valid = n_in & (n < max_rlen)
                    k_t = tl.load(
                        k_req + n[None, :] * 128 + offs_d[:, None],
                        mask=k_valid[None, :],
                        other=0.0,
                        eviction_policy="evict_first",
                    )
                    dots = tl.dot(q, k_t, out_dtype=tl.float32)
                    weighted = tl.maximum(dots, 0.0) * w[:, None]
                    scores = tl.sum(tl.reshape(weighted, (BS, 16, BN)), axis=1)
                    valid = (
                        s_in[:, None] & n_in[None, :] & (n[None, :] < rlen_s[:, None])
                    )
                    tl.store(
                        out_ptr + (pid_b * S + offs_s[:, None]) * K + n[None, :],
                        tl.where(valid, scores, float("-inf")),
                        mask=s_in[:, None] & n_in[None, :],
                    )

    @triton.jit
    def _hy4_batched_bf16_mqa_tma_kernel(
        q_ptr,  # bf16 [B * S, 16, 128] (row stride q_sM)
        k_desc,  # TMA descriptor over [B * K, 128] bf16, block [BN, 64]
        weights_ptr,  # fp32 or bf16 [B * S, 16] (row stride w_sM)
        row_lens_ptr,  # int32 [B * S]
        qcos_ptr,  # fp32 [1|B, S, 64] (unused when ROTATE_Q=False)
        qsin_ptr,  # fp32 [1|B, S, 64] (unused when ROTATE_Q=False)
        out_ptr,  # fp32 [B * S, K]
        S,
        K,
        q_sM,
        w_sM,
        qc_s0,
        qc_s1,
        head_scale,
        BS: tl.constexpr,
        BN: tl.constexpr,
        NS: tl.constexpr,
        ROTATE_Q: tl.constexpr,
        SKIP_OOB_FILL: tl.constexpr,
    ):
        """Persistent split-K SM103 TMA scorer for H == 16 batched MQA.

        ``dots^T = K_tile @ Q^T``: TMA-loaded K halves [BN, 64] are the
        natural row-major A operands and the loop-invariant ``Q^T`` halves
        [64, M_Q] the K-major B operands, so K streams through SMEM with zero
        address math. The trailing-64 Q M-RoPE runs ONCE per CTA on the
        transposed tile (the m64 lane redoes it per K-block CTA: a B*S*K/BN
        redundancy). Grid = (split_k, cdiv(S, BS), B) sized to ~1 CTA per SM;
        each CTA strides ``split_k`` K-blocks with an NS-stage software
        pipeline, and rows fully beyond ``max_rlen`` are skipped when
        ``SKIP_OOB_FILL`` (store semantics identical to the m64 lane)."""
        pid_n = tl.program_id(0).to(tl.int64)
        pid_s = tl.program_id(1).to(tl.int64)
        pid_b = tl.program_id(2).to(tl.int64)
        s0 = pid_s * BS
        offs_s = s0 + tl.arange(0, BS).to(tl.int64)
        s_in = offs_s < S
        rlen_s = tl.load(row_lens_ptr + pid_b * S + offs_s, mask=s_in, other=0).to(
            tl.int64
        )
        max_rlen = tl.max(rlen_s, axis=0)
        split_k = tl.num_programs(0)
        n_kb = tl.cdiv(K, BN)
        if SKIP_OOB_FILL:
            n_kb_eff = tl.minimum(n_kb, (max_rlen + BN - 1) // BN)
        else:
            n_kb_eff = n_kb
        M_Q: tl.constexpr = BS * 16
        offs_mq = tl.arange(0, M_Q).to(tl.int64)
        q_s_idx = s0 + (offs_mq // 16)
        q_h_idx = offs_mq - (offs_mq // 16) * 16
        q_ok = q_s_idx < S
        q_row = pid_b * S + q_s_idx
        w = (
            tl.load(
                weights_ptr + q_row * w_sM + q_h_idx,
                mask=q_ok,
                other=0.0,
                eviction_policy="evict_last",
            ).to(tl.float32)
            * head_scale
        )
        offs_64 = tl.arange(0, 64)
        offs_32 = tl.arange(0, 32)
        # Q halves in query-natural layout [M_Q, 64] (pair axis last for the
        # rotate split), transposed ONCE per CTA into the K-major [64, M_Q] B
        # operands that stay loop-invariant across the K-block pipeline.
        q0_n = tl.load(
            q_ptr + q_row[:, None] * q_sM + q_h_idx[:, None] * 128 + offs_64[None, :],
            mask=q_ok[:, None],
            other=0.0,
            eviction_policy="evict_last",
        )
        q1_n = tl.load(
            q_ptr
            + q_row[:, None] * q_sM
            + q_h_idx[:, None] * 128
            + (64 + offs_64)[None, :],
            mask=q_ok[:, None],
            other=0.0,
            eviction_policy="evict_last",
        )
        if ROTATE_Q:
            # Trailing-64 M-RoPE in the natural layout (the split-friendly
            # m64 form), numerically identical to the m64 lane's rotate.
            qe, qo = tl.split(tl.reshape(q1_n.to(tl.float32), (M_Q, 32, 2)))
            qc_off = pid_b * qc_s0 + q_s_idx[:, None] * qc_s1 + offs_32[None, :]
            cq = (
                tl.load(qcos_ptr + qc_off, mask=q_ok[:, None], other=1.0)
                .to(tl.bfloat16)
                .to(tl.float32)
            )
            sq = (
                tl.load(qsin_ptr + qc_off, mask=q_ok[:, None], other=0.0)
                .to(tl.bfloat16)
                .to(tl.float32)
            )
            q1_n = tl.reshape(
                tl.join(qe * cq - qo * sq, qo * cq + qe * sq), (M_Q, 64)
            ).to(tl.bfloat16)
        q0_t = tl.trans(q0_n)
        q1_r = tl.trans(q1_n)
        k_row0 = (pid_b * K).to(tl.int32)
        offs_bn = tl.arange(0, BN).to(tl.int64)
        for kb in tl.range(pid_n, n_kb_eff, split_k, num_stages=NS):
            n0 = (kb * BN).to(tl.int32)
            k0 = k_desc.load([k_row0 + n0, 0])  # [BN, 64] bf16 (zero-fill OOB)
            k1 = k_desc.load([k_row0 + n0, 64])  # [BN, 64] bf16 (zero-fill OOB)
            dots_t = tl.dot(k0, q0_t, out_dtype=tl.float32)  # [BN, M_Q]
            dots_t = tl.dot(k1, q1_r, acc=dots_t, out_dtype=tl.float32)
            weighted = tl.maximum(dots_t, 0.0) * w[None, :]
            scores = tl.sum(tl.reshape(weighted, (BN, BS, 16)), axis=2)  # [BN, BS]
            scores_t = tl.trans(scores)  # [BS, BN] for 128B coalesced stores along K
            n = n0 + offs_bn
            n_in = n < K
            valid = s_in[:, None] & (n[None, :] < rlen_s[:, None])
            tl.store(
                out_ptr + (pid_b * S + offs_s)[:, None] * K + n[None, :],
                tl.where(valid, scores_t, float("-inf")),
                mask=s_in[:, None] & n_in[None, :],
            )

    @triton.jit(do_not_specialize=["L", "logits_s0"])
    def _hy4_prune_one_min_kernel(
        logits_ptr,  # fp32 [ROWS, logits_s0] (stride(1) == 1)
        ids_ptr,  # int32 [ROWS, K_IN]
        append_ptr,  # int64/int32 [ROWS] (unused when HAS_APPEND=False)
        out_ptr,  # int64 [ROWS, TOPK or K_IN]
        L,
        logits_s0,
        K_IN: tl.constexpr,
        TOPK: tl.constexpr,
        HAS_APPEND: tl.constexpr,
    ):
        """Prune one min-valued entry via swap-last in ONE capture-safe launch,
        optionally appending an own-group column directly into slot TOPK."""
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, K_IN)
        idx = tl.load(ids_ptr + row * K_IN + offs)
        idx_ok = (idx >= 0) & (idx < L)
        idx_safe = tl.where(idx_ok, idx, 0).to(tl.int64)
        vals = tl.load(
            logits_ptr + row * logits_s0 + idx_safe,
            mask=idx_ok,
            other=float("-inf"),
        ).to(tl.float32)
        min_pos = tl.argmin(vals, axis=0)
        last_idx = tl.load(ids_ptr + row * K_IN + (K_IN - 1))
        pruned = tl.where(offs == min_pos, last_idx, idx).to(tl.int64)
        if HAS_APPEND:
            app = tl.load(append_ptr + row).to(tl.int64)
            res = tl.where(offs == TOPK, app, pruned)
            tl.store(out_ptr + row * K_IN + offs, res)
        else:
            tl.store(out_ptr + row * TOPK + offs, pruned, mask=offs < TOPK)

    @triton.jit(do_not_specialize=["S", "K", "G_SEL", "CAND"])
    def _hy4_expand_group_recall_kernel(
        recall_ptr,  # int64 [T, G_SEL] (complete_topk + own_group)
        kv_lens_ptr,  # int64 [B]
        q_pos_ptr,  # int64 [T] (used when HAS_Q_POS=True)
        out_idx_ptr,  # int32 [T, CAND]
        out_len_ptr,  # int32 [T]
        S,
        K,
        G_SEL,
        CAND,
        RATIO: tl.constexpr,
        BLOCK_J: tl.constexpr,
        HAS_Q_POS: tl.constexpr,
    ):
        """Expand [T, G_SEL] group recall ids -> left-aligned deduplicated int32
        token indices [T, CAND] + topk_len [T] in ONE launch (replaces ~28
        elementwise/where/pad/expand PyTorch ops per indexed layer)."""
        t = tl.program_id(0).to(tl.int64)
        pid_j = tl.program_id(1)
        if HAS_Q_POS:
            q_slot = tl.load(q_pos_ptr + t).to(tl.int64)
        else:
            b = t // S
            s = t % S
            kv_len = tl.load(kv_lens_ptr + b)
            q_slot = kv_len - S + s
        q_group = q_slot // RATIO
        short_q = q_slot < CAND

        if pid_j == 0:
            own_in_group = q_slot - q_group * RATIO + 1
            sparse_len = tl.minimum(
                tl.maximum((G_SEL - 1) * RATIO + own_in_group, 1), CAND
            )
            dense_len = tl.minimum(tl.maximum(q_slot + 1, 1), CAND)
            tl.store(
                out_len_ptr + t,
                tl.where(short_q, dense_len, sparse_len).to(tl.int32),
            )

        offs_j = (pid_j * BLOCK_J + tl.arange(0, BLOCK_J)).to(tl.int64)
        j_mask = offs_j < CAND
        if short_q:
            idx = tl.where(offs_j <= q_slot, offs_j, -1).to(tl.int32)
            tl.store(out_idx_ptr + t * CAND + offs_j, idx, mask=j_mask)
        else:
            g_col = offs_j // RATIO
            g_off = offs_j - g_col * RATIO
            in_recall = g_col < G_SEL
            gid = tl.load(
                recall_ptr + t * G_SEL + tl.minimum(g_col, G_SEL - 1),
                mask=in_recall,
                other=-1,
            )
            valid_g = in_recall & (
                ((gid >= 0) & (gid < q_group)) | (g_col == (G_SEL - 1))
            )
            tok = gid * RATIO + g_off
            valid = valid_g & (tok <= q_slot) & (tok < K)
            idx = tl.where(valid, tok, -1).to(tl.int32)
            tl.store(out_idx_ptr + t * CAND + offs_j, idx, mask=j_mask)

    @triton.jit(
        do_not_specialize=[
            "S",
            "L",
            "logits_s0",
            "K_LIMIT",
            "TABLE_WIDTH",
            "N_BLOCKS",
            "out_idx_s0",
        ]
    )
    def _hy4_prune_expand_to_phys_slots_kernel(
        logits_ptr,  # fp32 [T, logits_s0] (stride(1) == 1)
        ids_ptr,  # int32 [T, K_IN]
        kv_lens_ptr,  # int64 [B]
        q_pos_ptr,  # int64 [T] (unused when not HAS_Q_POS)
        table_ptr,  # int32 [B, TABLE_WIDTH] (unused when TRANSLATE_PHYS=False)
        out_idx_ptr,  # int32 [T, out_idx_s0] (>= CAND)
        out_len_ptr,  # int32 [T]
        S,
        L,
        logits_s0,
        K_LIMIT,
        TABLE_WIDTH,
        N_BLOCKS,
        out_idx_s0,
        K_IN: tl.constexpr,  # 512 (group_topk)
        RATIO: tl.constexpr,  # 4
        CAND: tl.constexpr,  # K_IN * RATIO (2048)
        OUT_WIDTH: tl.constexpr,
        PAD_TAIL: tl.constexpr,
        SEQ: tl.constexpr,
        STRIDE_SLOTS: tl.constexpr,
        TRANSLATE_PHYS: tl.constexpr,
        HAS_Q_POS: tl.constexpr,
    ):
        """Fused 3-in-1 compressed indexer tail:
          1. Swap-last 1-min prune of top-K_IN complete groups + append own q_group
          2. Expand K_IN groups x RATIO -> CAND token slots (or dense 0..q_slot
             when q_slot < CAND) + write topk_len[t], writing directly into
             caller-owned chunk slices ``out_idx``/``out_len``
          3. (When TRANSLATE_PHYS=True) translate directly to physical KV pool
             slots with ONE block-table lookup per group (RATIO-x fewer lookups
             when SEQ % RATIO == 0).

        Collapses _hy4_prune_one_min + _hy4_expand_group_recall +
        _hy4_topk_to_phys_slots into ONE capture-safe Triton launch for both
        decode and chunked/CP prefill.
        """
        t = tl.program_id(0).to(tl.int64)
        b = t // S
        s = t % S
        kv_len = tl.load(kv_lens_ptr + b)
        bound = tl.minimum(kv_len, K_LIMIT)
        if HAS_Q_POS:
            q_slot = tl.load(q_pos_ptr + t).to(tl.int64)
        else:
            q_slot = kv_len - S + s
        q_group = q_slot // RATIO
        short_q = q_slot < CAND

        own_in_group = q_slot - q_group * RATIO + 1
        sparse_len = tl.minimum(tl.maximum((K_IN - 1) * RATIO + own_in_group, 1), CAND)
        dense_len = tl.minimum(tl.maximum(q_slot + 1, 1), CAND)
        tl.store(
            out_len_ptr + t,
            tl.where(short_q, dense_len, sparse_len).to(tl.int32),
        )

        offs_g = tl.arange(0, K_IN)
        row_out = out_idx_ptr + t * out_idx_s0
        if short_q:
            for r in tl.static_range(RATIO):
                offs_j = (r * K_IN + offs_g).to(tl.int64)
                slot_ok = (offs_j <= q_slot) & (offs_j < bound)
                if TRANSLATE_PHYS:
                    safe_slot = tl.where(slot_ok, offs_j, 0)
                    page = (safe_slot // SEQ).to(tl.int32)
                    in_page = safe_slot - (safe_slot // SEQ) * SEQ
                    page_ok = slot_ok & (page < TABLE_WIDTH)
                    bid = tl.load(
                        table_ptr + b * TABLE_WIDTH + tl.minimum(page, TABLE_WIDTH - 1),
                        mask=page_ok,
                        other=-1,
                    )
                    ok = page_ok & (bid >= 0) & (bid < N_BLOCKS)
                    phys = (bid.to(tl.int64) * STRIDE_SLOTS + in_page).to(tl.int32)
                    tl.store(row_out + offs_j, tl.where(ok, phys, -1))
                else:
                    tl.store(
                        row_out + offs_j,
                        tl.where(slot_ok, offs_j.to(tl.int32), -1),
                    )
            if OUT_WIDTH > CAND:
                offs_pad = CAND + tl.arange(0, PAD_TAIL)
                tl.store(row_out + offs_pad, -1, mask=offs_pad < OUT_WIDTH)
            return

        # 1. Prune 1 min-valued entry via swap-last & place own q_group in slot K_IN-1
        idx = tl.load(ids_ptr + t * K_IN + offs_g)
        idx_ok = (idx >= 0) & (idx < L)
        idx_safe = tl.where(idx_ok, idx, 0).to(tl.int64)
        vals = tl.load(
            logits_ptr + t * logits_s0 + idx_safe,
            mask=idx_ok,
            other=float("-inf"),
        ).to(tl.float32)
        min_pos = tl.argmin(vals, axis=0)
        last_idx = tl.load(ids_ptr + t * K_IN + (K_IN - 1))
        pruned = tl.where(offs_g == min_pos, last_idx, idx).to(tl.int64)
        gid = tl.where(offs_g == (K_IN - 1), q_group, pruned)

        valid_g = ((gid >= 0) & (gid < q_group)) | (offs_g == (K_IN - 1))
        offs_r = tl.arange(0, RATIO).to(tl.int64)
        tok = gid[:, None] * RATIO + offs_r[None, :]
        if TRANSLATE_PHYS:
            # SEQ % RATIO == 0 guarantees all RATIO tokens in a group share one page.
            safe_tok0 = tl.where(valid_g, gid * RATIO, 0)
            page = (safe_tok0 // SEQ).to(tl.int32)
            in_page = safe_tok0 - (safe_tok0 // SEQ) * SEQ
            page_ok = valid_g & (page < TABLE_WIDTH)
            bid = tl.load(
                table_ptr + b * TABLE_WIDTH + tl.minimum(page, TABLE_WIDTH - 1),
                mask=page_ok,
                other=-1,
            )
            g_ok = page_ok & (bid >= 0) & (bid < N_BLOCKS)
            phys0 = bid.to(tl.int64) * STRIDE_SLOTS + in_page
            ok = g_ok[:, None] & (tok <= q_slot) & (tok < bound)
            out_2d = tl.where(ok, (phys0[:, None] + offs_r[None, :]).to(tl.int32), -1)
        else:
            ok = valid_g[:, None] & (tok <= q_slot) & (tok < bound)
            out_2d = tl.where(ok, tok.to(tl.int32), -1)

        tl.store(
            row_out + tl.arange(0, CAND),
            tl.reshape(out_2d, (CAND,)),
        )
        if OUT_WIDTH > CAND:
            offs_pad = CAND + tl.arange(0, PAD_TAIL)
            tl.store(row_out + offs_pad, -1, mask=offs_pad < OUT_WIDTH)

    @triton.jit(do_not_specialize=["N", "val"])
    def _hy4_fill_i32_kernel(out_ptr, val, N, BLOCK: tl.constexpr):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        tl.store(out_ptr + offs, val, mask=offs < N)

    @triton.jit
    def _hy4_compute_indexer_query_lens_kernel(
        kv_lens_ptr,  # i64 [B]
        out_ptr,  # i32 [B * S]
        B,
        S,
        K_MAX,
        RATIO: tl.constexpr,  # >0 for compressed own_group_index; 0 for token row_lens
        BLOCK: tl.constexpr,
    ):
        """1-CTA Triton kernel computing per-query int32 own_group_index
        ``(kv_len[b] - S + s) // RATIO`` (compressed) or ``clamp(kv_len[b] - S + s + 1, 0, K_MAX)``
        (token) hoisted once per step across all indexed layers."""
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        T = B * S
        tmask = offs < T
        b = offs // S
        s = offs % S
        kv_len = tl.load(kv_lens_ptr + b, mask=tmask, other=0)
        q_slot = kv_len - S + s
        if RATIO > 0:
            val = (q_slot // RATIO).to(tl.int32)
        else:
            val = tl.minimum(tl.maximum(q_slot + 1, 0), K_MAX).to(tl.int32)
        tl.store(out_ptr + offs, val, mask=tmask)


def _flatten_mqa_inputs(
    query: torch.Tensor, weights: torch.Tensor, B: int, S: int, H: int
):
    """Flatten ``[B, S, H, 128]`` queries and ``[B, S, H]`` weights zero-copy
    whenever rows have a uniform token stride."""
    M = B * S
    if query.stride(3) == 1 and query.stride(2) == 128:
        if S == 1:
            q_c = query.squeeze(1)
        elif B == 1:
            q_c = query.squeeze(0)
        elif query.stride(0) == S * query.stride(1):
            q_c = query.view(M, H, 128)
        else:
            q_c = query.reshape(M, H, 128).contiguous()
    else:
        q_c = query.reshape(M, H, 128).contiguous()
    q_sm = int(q_c.stride(0))
    if weights.dim() == 3 and weights.stride(2) == 1:
        if S == 1:
            w_c = weights.squeeze(1)
        elif B == 1:
            w_c = weights.squeeze(0)
        elif weights.stride(0) == S * weights.stride(1):
            w_c = weights.view(M, H)
        else:
            w_c = weights.reshape(M, H).contiguous()
    else:
        w_c = weights.reshape(M, H).contiguous()
    w_sm = int(w_c.stride(0))
    return q_c, q_sm, w_c, w_sm


def paged_bf16_mqa_logits(
    query: torch.Tensor,  # bf16 [B, S, H, 128]
    pool_flat: torch.Tensor,  # bf16 flat [n_blocks * row]
    table: torch.Tensor,  # int32 [B, width]
    weights: torch.Tensor,  # fp32 or bf16 [B, S, H]
    row_lens: torch.Tensor,  # int32/int64 [B, S]
    k_max: int,
    seq: int,
    row_stride: int,
    n_blocks: int,
    *,
    head_scale: float = 1.0,
) -> Optional[torch.Tensor]:
    """Direct-paged BF16 MQA indexer scoring -> ``[B * S, k_max]`` fp32."""
    if not _HAS_TRITON or torch.is_grad_enabled():
        return None
    if (
        not query.is_cuda
        or not pool_flat.is_cuda
        or query.dtype != torch.bfloat16
        or pool_flat.dtype != torch.bfloat16
        or query.dim() != 4
        or int(query.shape[-1]) != 128
        or weights.dtype not in (torch.float32, torch.bfloat16)
        or not weights.is_cuda
    ):
        return None
    B, S, H, _ = query.shape
    M = B * S
    if M == 0 or k_max <= 0:
        return torch.empty((M, max(k_max, 0)), dtype=torch.float32, device=query.device)
    q_c, q_sm, w_c, w_sm = _flatten_mqa_inputs(query, weights, B, S, H)
    rl_c = row_lens.reshape(M).to(device=query.device, dtype=torch.int32).contiguous()
    tbl_c = table.to(device=query.device, dtype=torch.int32).contiguous()
    width = int(tbl_c.shape[1])
    out = torch.empty((M, k_max), dtype=torch.float32, device=query.device)

    BH = max(16, triton.next_power_of_2(H))
    BN = 64
    contig_page = (seq % BN) == 0
    if S >= 2:
        BS = 2 if S == 2 else (4 if S <= 4 else 8)
        grid = (B, triton.cdiv(S, BS), triton.cdiv(k_max, BN))
        _hy4_paged_bf16_mqa_prefill_kernel[grid](
            q_c,
            pool_flat,
            tbl_c,
            w_c,
            rl_c,
            out,
            S,
            k_max,
            width,
            n_blocks,
            q_sm,
            w_sm,
            float(head_scale),
            H=H,
            BH=BH,
            SEQ=seq,
            ROW=row_stride,
            BS=BS,
            BN=BN,
            CONTIG_PAGE=contig_page,
            num_warps=4,
        )
    else:
        # Target >= 296 CTAs on 148-SM B300 while amortizing Q load across keys.
        total_tiles = M * triton.cdiv(k_max, BN)
        k_steps = 4 if total_tiles >= 2048 else (2 if total_tiles >= 512 else 1)
        grid = (M, triton.cdiv(k_max, BN * k_steps))
        _hy4_paged_bf16_mqa_decode_kernel[grid](
            q_c,
            pool_flat,
            tbl_c,
            w_c,
            rl_c,
            out,
            S,
            k_max,
            width,
            n_blocks,
            q_sm,
            w_sm,
            float(head_scale),
            H=H,
            BH=BH,
            SEQ=seq,
            ROW=row_stride,
            BN=BN,
            K_STEPS=k_steps,
            CONTIG_PAGE=contig_page,
            num_warps=4,
        )
    return out


def batched_bf16_mqa_logits(
    query: torch.Tensor,  # bf16 [B, S, H, 128]
    keys: torch.Tensor,  # bf16 [B, K, 128]
    weights: torch.Tensor,  # fp32 or bf16 [B, S, H]
    row_lens: torch.Tensor,  # int32/int64 [B, S]
    *,
    head_scale: float = 1.0,
    q_cos: Optional[torch.Tensor] = None,
    q_sin: Optional[torch.Tensor] = None,
    bn: Optional[int] = None,
    num_warps: int = 4,
    skip_oob_fill: bool = False,
    use_cuda: Optional[bool] = None,
    algo_mode: int = 0,
) -> Optional[torch.Tensor]:
    """Batched contiguous BF16 MQA indexer scoring -> ``[B * S, K]`` fp32,
    with optional fused trailing-64 query M-RoPE (``q_cos``, ``q_sin``)."""
    if not _HAS_TRITON or torch.is_grad_enabled():
        return None
    if (
        not query.is_cuda
        or not keys.is_cuda
        or not weights.is_cuda
        or query.dtype != torch.bfloat16
        or keys.dtype != torch.bfloat16
        or weights.dtype not in (torch.float32, torch.bfloat16)
        or query.dim() != 4
        or keys.dim() != 3
        or int(query.shape[-1]) != 128
        or int(keys.shape[-1]) != 128
    ):
        return None
    if (q_cos is None) != (q_sin is None):
        return None
    B, S, H, _ = query.shape
    K = int(keys.shape[1])
    M = B * S
    if M == 0 or K == 0:
        return torch.empty((M, K), dtype=torch.float32, device=query.device)
    rotate_q = q_cos is not None and q_sin is not None
    if rotate_q:
        if (
            not q_cos.is_cuda
            or not q_sin.is_cuda
            or q_cos.dtype != torch.float32
            or q_sin.dtype != torch.float32
            or q_cos.dim() != 3
            or q_cos.shape[0] not in (1, B)
            or tuple(q_cos.shape[1:]) != (S, 64)
            or tuple(q_sin.shape) != tuple(q_cos.shape)
            or q_cos.stride() != q_sin.stride()
            or q_cos.stride(2) != 1
        ):
            return None
        qc_s0 = int(q_cos.stride(0)) if q_cos.shape[0] > 1 else 0
        qc_s1 = int(q_cos.stride(1))
    else:
        qc_s0 = 0
        qc_s1 = 0
    if (
        _HAS_TMA_DESC
        and H == 16
        and S >= 2
        and query.is_contiguous()
        and weights.dim() == 3
        and weights.is_contiguous()
    ):
        q_c = query.view(M, 16, 128)
        q_sm = 16 * 128
        w_c = weights.view(M, 16)
        w_sm = 16
    else:
        q_c, q_sm, w_c, w_sm = _flatten_mqa_inputs(query, weights, B, S, H)
    k_c = keys.contiguous()
    if row_lens.dtype == torch.int32 and row_lens.is_contiguous():
        rl_c = row_lens.reshape(M)
    else:
        rl_c = (
            row_lens.reshape(M).to(device=query.device, dtype=torch.int32).contiguous()
        )
    out = torch.empty((M, K), dtype=torch.float32, device=query.device)

    use_cuda_eff = (S < 32) if use_cuda is None else bool(use_cuda)
    if (
        use_cuda_eff
        and H == 16
        and S >= 1
        and K >= 1
        and _supports_hy4_score_cuda(query.device)
    ):
        ops = _get_score_cuda_ops()
        q_in = query if query.is_contiguous() else query.contiguous()
        w_in = weights if weights.is_contiguous() else weights.contiguous()
        ops.hy4_tma_mqa_logits_cuda(
            q_in,
            k_c,
            None,
            w_in,
            rl_c,
            q_cos if rotate_q else None,
            q_sin if rotate_q else None,
            out,
            float(head_scale),
            int(B),
            int(S),
            int(K),
            0,
            bool(skip_oob_fill),
            int(algo_mode),
        )
        return out

    # Persistent split-K TMA lane (SM90+): K streams through SMEM via TMA with
    # an NS-stage pipeline, the trailing-64 Q M-RoPE runs once per CTA inside
    # the kernel (the m64 lane redoes it per K-block), and the grid is sized
    # to ~1 CTA per SM.
    if (
        _HAS_TMA_DESC
        and bn is None
        and H == 16
        and S >= 2
        and K >= 128
        and query.device.type == "cuda"
        and _mqa_device_facts(query.device)[0]
    ):
        n_sm = _mqa_device_facts(query.device)[1]
        bs_t = 4 if S <= 4 else 8
        s_blocks = -(-S // bs_t)
        n_kb = -(-K // 128)
        split_k = max(1, min(n_kb, n_sm // max(B * s_blocks, 1)))
        k_desc = TensorDescriptor.from_tensor(
            k_c.view(B * K, 128), block_shape=[128, 64]
        )
        _hy4_batched_bf16_mqa_tma_kernel[(split_k, s_blocks, B)](
            q_c,
            k_desc,
            w_c,
            rl_c,
            q_cos if rotate_q else out,
            q_sin if rotate_q else out,
            out,
            S,
            K,
            q_sm,
            w_sm,
            qc_s0,
            qc_s1,
            float(head_scale),
            bs_t,
            128,
            3,
            rotate_q,
            skip_oob_fill,
            num_warps=8,
        )
        return out

    BH = max(16, triton.next_power_of_2(H))
    BN = int(bn) if bn is not None else (128 if (S >= 2 and K >= 2048) else 64)
    if H == 16 and S >= 2 and K >= 128 and bn is None:
        if B == 1 and S <= 8:
            bs_m, bn_m, k_steps_m, nw_m = 4, 128, 1, 4
        else:
            bs_m, bn_m, k_steps_m, nw_m = 8, 128, 2, 8
        grid = (triton.cdiv(K, bn_m * k_steps_m), triton.cdiv(S, bs_m), B)
        _hy4_batched_bf16_mqa_m64_kernel[grid](
            q_c,
            k_c,
            w_c,
            rl_c,
            q_cos if rotate_q else out,
            q_sin if rotate_q else out,
            out,
            S,
            K,
            q_sm,
            w_sm,
            qc_s0,
            qc_s1,
            float(head_scale),
            BS=bs_m,
            BN=bn_m,
            K_STEPS=k_steps_m,
            ROTATE_Q=rotate_q,
            SKIP_OOB_FILL=skip_oob_fill,
            num_warps=nw_m,
        )
    elif S >= 2:
        BS = 2 if S == 2 else (4 if S <= 4 else 8)
        grid = (B, triton.cdiv(S, BS), triton.cdiv(K, BN))
        _hy4_batched_bf16_mqa_prefill_kernel[grid](
            q_c,
            k_c,
            w_c,
            rl_c,
            q_cos if rotate_q else out,
            q_sin if rotate_q else out,
            out,
            S,
            K,
            q_sm,
            w_sm,
            qc_s0,
            qc_s1,
            float(head_scale),
            H=H,
            BH=BH,
            BS=BS,
            BN=BN,
            ROTATE_Q=rotate_q,
            num_warps=int(num_warps),
        )
    else:
        total_tiles = M * triton.cdiv(K, BN)
        k_steps = 4 if total_tiles >= 2048 else (2 if total_tiles >= 512 else 1)
        grid = (M, triton.cdiv(K, BN * k_steps))
        _hy4_batched_bf16_mqa_decode_kernel[grid](
            q_c,
            k_c,
            w_c,
            rl_c,
            q_cos if rotate_q else out,
            q_sin if rotate_q else out,
            out,
            S,
            K,
            q_sm,
            w_sm,
            qc_s0,
            qc_s1,
            float(head_scale),
            H=H,
            BH=BH,
            BN=BN,
            K_STEPS=k_steps,
            ROTATE_Q=rotate_q,
            num_warps=int(num_warps),
        )
    return out


if _HAS_TRITON:

    @triton.jit
    def _quant_mxfp8_32_chunk(x32):
        """Quantize a [16, 32] float32 slice to (float8e4nv [16, 32], int32 UE8M0 exp [16])."""
        am = tl.maximum(tl.max(tl.abs(x32), axis=1), 1e-4)
        sf = am / 448.0
        bits = sf.to(tl.int32, bitcast=True)
        exp = ((bits >> 23) & 0xFF) + tl.where((bits & 0x7FFFFF) != 0, 1, 0)
        exp = tl.minimum(tl.maximum(exp, 1), 254)
        scale_f = (exp << 23).to(tl.float32, bitcast=True)
        q = tl.clamp(x32 / scale_f[:, None], -448.0, 448.0).to(tl.float8e4nv)
        return q, exp

    @triton.jit(
        do_not_specialize=[
            "S",
            "q_s0",
            "q_s1",
            "q_sH",
            "c_s0",
            "c_s1",
            "head_scale",
            "w_s0",
            "w_s1",
            "w_s2",
        ]
    )
    def _hy4_q_rope_mxfp8_quant_kernel(
        q_ptr,  # bf16 [B, S, 16, 128]
        cos_ptr,  # fp32 [C_B, S, 64]
        sin_ptr,  # fp32 [C_B, S, 64]
        w_ptr,  # bf16 or fp32 [B, S, 16] (unused if not SCALE_WEIGHTS)
        out_fp8_ptr,  # float8_e4m3fn [B * S, 16, 128]
        out_sf_ptr,  # int32 [B * S, 16]
        hw_out_ptr,  # bf16 [B * S, 16] (unused if not SCALE_WEIGHTS)
        S,
        q_s0,
        q_s1,
        q_sH,
        c_s0,
        c_s1,
        head_scale,
        w_s0,
        w_s1,
        w_s2,
        C_HAS_B: tl.constexpr,
        ROTATE_Q: tl.constexpr,
        SCALE_WEIGHTS: tl.constexpr = False,
    ):
        """Fused trailing-64 Q-RoPE + MXFP8 (gran_k=32 packed UE8M0) quant in ONE launch."""
        pid = tl.program_id(0).to(tl.int64)
        b = pid // S
        s = pid % S
        q_row = q_ptr + b * q_s0 + s * q_s1
        offs_h = tl.arange(0, 16)
        offs_32 = tl.arange(0, 32)
        offs_16 = tl.arange(0, 16)

        x0 = tl.load(q_row + offs_h[:, None] * q_sH + offs_32[None, :]).to(tl.float32)
        x1 = tl.load(q_row + offs_h[:, None] * q_sH + 32 + offs_32[None, :]).to(
            tl.float32
        )

        r2_base = q_row + offs_h[:, None] * q_sH + 64 + 2 * offs_16[None, :]
        re0 = tl.load(r2_base).to(tl.float32)
        ro0 = tl.load(r2_base + 1).to(tl.float32)
        r3_base = q_row + offs_h[:, None] * q_sH + 96 + 2 * offs_16[None, :]
        re1 = tl.load(r3_base).to(tl.float32)
        ro1 = tl.load(r3_base + 1).to(tl.float32)

        if ROTATE_Q:
            c_off = (b if C_HAS_B else 0) * c_s0 + s * c_s1
            c0 = tl.load(cos_ptr + c_off + offs_16).to(tl.bfloat16).to(tl.float32)
            s0 = tl.load(sin_ptr + c_off + offs_16).to(tl.bfloat16).to(tl.float32)
            c1 = tl.load(cos_ptr + c_off + 16 + offs_16).to(tl.bfloat16).to(tl.float32)
            s1 = tl.load(sin_ptr + c_off + 16 + offs_16).to(tl.bfloat16).to(tl.float32)
            oe0 = re0 * c0[None, :] - ro0 * s0[None, :]
            oo0 = ro0 * c0[None, :] + re0 * s0[None, :]
            oe1 = re1 * c1[None, :] - ro1 * s1[None, :]
            oo1 = ro1 * c1[None, :] + re1 * s1[None, :]
        else:
            oe0, oo0, oe1, oo1 = re0, ro0, re1, ro1

        x2 = tl.reshape(tl.join(oe0, oo0), (16, 32))
        x3 = tl.reshape(tl.join(oe1, oo1), (16, 32))

        q0, e0 = _quant_mxfp8_32_chunk(x0)
        q1, e1 = _quant_mxfp8_32_chunk(x1)
        q2, e2 = _quant_mxfp8_32_chunk(x2)
        q3, e3 = _quant_mxfp8_32_chunk(x3)

        out_base = out_fp8_ptr + pid * 2048 + offs_h[:, None] * 128
        tl.store(out_base + offs_32[None, :], q0)
        tl.store(out_base + 32 + offs_32[None, :], q1)
        tl.store(out_base + 64 + offs_32[None, :], q2)
        tl.store(out_base + 96 + offs_32[None, :], q3)

        packed_sf = (
            (e0 & 0xFF) | ((e1 & 0xFF) << 8) | ((e2 & 0xFF) << 16) | ((e3 & 0xFF) << 24)
        )
        tl.store(out_sf_ptr + pid * 16 + offs_h, packed_sf)

        if SCALE_WEIGHTS:
            w_val = tl.load(w_ptr + b * w_s0 + s * w_s1 + offs_h * w_s2).to(tl.float32)
            tl.store(
                hw_out_ptr + pid * 16 + offs_h, (w_val * head_scale).to(tl.bfloat16)
            )

    @triton.jit(do_not_specialize=["M", "S", "width", "rl_s0", "rl_s1", "t_s0", "t_s1"])
    def _hy4_mxfp8_prep_kernel(
        row_lens_ptr,  # int32/int64 [B, S]
        table_ptr,  # int32/int64 [B, width]
        ctx_lens_ptr,  # int32 [M, 1]
        bt_ptr,  # int32 [M, width] (unused if not WRITE_BT)
        indices_ptr,  # int32 [M] (unused if not WRITE_SIMPLE_INDICES)
        M,
        S,
        width,
        rl_s0,
        rl_s1,
        t_s0,
        t_s1,
        WRITE_BT: tl.constexpr,
        WRITE_SIMPLE_INDICES: tl.constexpr,
        BLOCK_W: tl.constexpr,
    ):
        """Build clamped int32 ctx_lens, optionally repeat_interleave block table
        and trivial arange(B) indices (S == 1) in a single Triton launch."""
        m = tl.program_id(0).to(tl.int64)
        pid_w = tl.program_id(1).to(tl.int64)
        if m >= M:
            return
        b = m // S
        s = m - b * S
        if pid_w == 0:
            val = tl.load(row_lens_ptr + b * rl_s0 + s * rl_s1).to(tl.int64)
            clamped = tl.maximum(val, 0).to(tl.int32)
            tl.store(ctx_lens_ptr + m, clamped)
            if WRITE_SIMPLE_INDICES:
                tl.store(indices_ptr + m, m.to(tl.int32))
        if WRITE_BT:
            offs = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
            ok = offs < width
            tval = tl.load(table_ptr + b * t_s0 + offs * t_s1, mask=ok, other=0).to(
                tl.int32
            )
            tl.store(bt_ptr + m * width + offs, tval, mask=ok)

    @triton.jit(do_not_specialize=["B", "S"])
    def _hy4_mxfp8_indices_1cta_kernel(
        ctx_lens_ptr,  # int32 [B, S] contiguous
        indices_ptr,  # int32 [B * S] contiguous
        B,
        S,
        BLOCK_S: tl.constexpr,
    ):
        """Compute monotonically split DeepGEMM paged-MQA request indices for S > 1."""
        running_acc = tl.zeros((), dtype=tl.int32)
        for b in range(0, B):
            base_b = b * S
            for s0 in range(0, S, BLOCK_S):
                offs_s = s0 + tl.arange(0, BLOCK_S)
                ok = offs_s < S
                safe_cur = tl.where(ok, offs_s, 0)
                prev_offs = tl.maximum(offs_s - 1, 0)
                safe_prev = tl.where(ok, prev_offs, 0)
                cur = tl.load(ctx_lens_ptr + base_b + safe_cur, mask=ok, other=0)
                prev = tl.load(ctx_lens_ptr + base_b + safe_prev, mask=ok, other=0)
                dec = (ok & (cur < prev)).to(tl.int32)
                local_shift = tl.cumsum(dec, axis=0)
                out_idx = (b + running_acc + local_shift).to(tl.int32)
                tl.store(indices_ptr + base_b + offs_s, out_idx, mask=ok)
                running_acc += tl.sum(dec, axis=0)


def q_rope_mxfp8_quant(
    query: torch.Tensor,  # bf16 [B, S, 16, 128] (strided OK)
    q_cos: Optional[torch.Tensor] = None,
    q_sin: Optional[torch.Tensor] = None,
    weights: Optional[torch.Tensor] = None,  # fp32 or bf16 [B, S, 16]
    head_scale: float = 1.0,
) -> Optional[tuple]:
    """Fused Q-RoPE + MXFP8 (gran_k=32 packed UE8M0) quant (+ optional head
    weight scale) returning ``(q_fp8 [M, 1, 16, 128], q_sf [M, 1, 16] int32)``
    or ``(q_fp8, q_sf, hw_bf16 [M, 16])`` when ``weights`` is provided."""
    if (
        not _HAS_TRITON
        or not query.is_cuda
        or query.dtype != torch.bfloat16
        or query.dim() != 4
    ):
        return None
    B, S, H, D = query.shape
    if H != 16 or D != 128 or query.stride(3) != 1:
        return None
    scale_weights = weights is not None
    if scale_weights and (
        not weights.is_cuda
        or weights.dim() != 3
        or tuple(weights.shape) != (B, S, 16)
        or weights.dtype not in (torch.bfloat16, torch.float32)
    ):
        return None
    M = B * S
    q_fp8 = torch.empty((M, 1, 16, 128), dtype=torch.float8_e4m3fn, device=query.device)
    q_sf = torch.empty((M, 1, 16), dtype=torch.int32, device=query.device)
    hw_bf16 = (
        torch.empty((M, 16), dtype=torch.bfloat16, device=query.device)
        if scale_weights
        else None
    )
    if M == 0:
        return (q_fp8, q_sf, hw_bf16) if scale_weights else (q_fp8, q_sf)
    rotate_q = q_cos is not None and q_sin is not None
    if rotate_q and (
        q_cos.dtype != torch.float32
        or q_sin.dtype != torch.float32
        or q_cos.dim() != 3
        or q_cos.shape[0] not in (1, B)
        or tuple(q_cos.shape[1:]) != (S, 64)
        or tuple(q_sin.shape) != tuple(q_cos.shape)
        or q_cos.stride() != q_sin.stride()
        or q_cos.stride(2) != 1
        or q_cos.stride(1) != 64
    ):
        return None
    _hy4_q_rope_mxfp8_quant_kernel[(M,)](
        query,
        q_cos if rotate_q else q_sf.view(torch.float32),
        q_sin if rotate_q else q_sf.view(torch.float32),
        weights if scale_weights else q_fp8,
        q_fp8,
        q_sf,
        hw_bf16 if scale_weights else q_sf,
        S,
        int(query.stride(0)),
        int(query.stride(1)),
        int(query.stride(2)),
        int(q_cos.stride(0)) if (rotate_q and q_cos.shape[0] > 1) else 0,
        int(q_cos.stride(1)) if rotate_q else 0,
        float(head_scale),
        int(weights.stride(0)) if scale_weights else 0,
        int(weights.stride(1)) if scale_weights else 0,
        int(weights.stride(2)) if scale_weights else 0,
        C_HAS_B=bool(rotate_q and q_cos.shape[0] > 1),
        ROTATE_Q=rotate_q,
        SCALE_WEIGHTS=scale_weights,
        num_warps=4,
    )
    return (q_fp8, q_sf, hw_bf16) if scale_weights else (q_fp8, q_sf)


def paged_mxfp8_mqa_logits(
    query: torch.Tensor,  # bf16 [B, S, 16, 128]
    gk_buf: torch.Tensor,  # uint8 [n_blocks, 32 * 132]
    table: torch.Tensor,  # int32 [B, width]
    weights: torch.Tensor,  # fp32 or bf16 [B, S, 16]
    row_lens: torch.Tensor,  # int32 [B, S]
    *,
    seq: int,
    n_groups: int,
    head_scale: float = 1.0,
    q_cos: Optional[torch.Tensor] = None,
    q_sin: Optional[torch.Tensor] = None,
    skip_oob_fill: bool = False,
    allow_bf16_out: bool = False,
    step_index_cache: Optional[dict] = None,
) -> Optional[torch.Tensor]:
    """MXFP8 DeepGEMM paged MQA over persistent ``gk_buf`` ([n_blocks, 32, 1, 132])."""
    if torch.is_grad_enabled() or seq != 128 or gk_buf.dtype != torch.uint8:
        return None
    dg = _get_deep_gemm_mqa()
    if dg is None or not _supports_mxfp8_paged_mqa(query.device):
        return None
    if (q_cos is None) != (q_sin is None):
        return None
    B, S, H, D = query.shape
    if H != 16 or D != 128:
        return None
    M = B * S
    if M == 0 or n_groups <= 0:
        return torch.empty(
            (M, max(n_groups, 0)), dtype=torch.float32, device=query.device
        )
    device = query.device
    can_fuse_weights = (
        _HAS_TRITON
        and weights.is_cuda
        and weights.dim() == 3
        and tuple(weights.shape) == (B, S, 16)
        and weights.dtype in (torch.bfloat16, torch.float32)
    )
    q_res = q_rope_mxfp8_quant(
        query,
        q_cos=q_cos,
        q_sin=q_sin,
        weights=weights if can_fuse_weights else None,
        head_scale=head_scale,
    )
    if q_res is None:
        return None
    if can_fuse_weights:
        q_fp8, q_sf, hw_bf16 = q_res
        q_pair = (q_fp8, q_sf)
    else:
        q_pair = q_res
        hw_bf16 = (weights.reshape(M, 16).float() * float(head_scale)).to(
            torch.bfloat16
        )
        if not hw_bf16.is_contiguous():
            hw_bf16 = hw_bf16.contiguous()

    num_sms = int(dg.get_num_sms())
    step_ckey = None
    step_hit = None
    if step_index_cache is not None:
        step_ckey = (
            "mxfp8_step",
            int(row_lens.data_ptr()),
            tuple(row_lens.shape),
            tuple(row_lens.stride()),
            str(row_lens.dtype),
            int(table.data_ptr()),
            tuple(table.shape),
            tuple(table.stride()),
            str(table.dtype),
            int(B),
            int(S),
            num_sms,
            id(dg),
        )
        step_hit = (
            step_index_cache[step_ckey] if step_ckey in step_index_cache else None
        )
    if step_hit is not None:
        ctx_lens, bt_exp, indices, sched = step_hit
    else:
        width = int(table.shape[1]) if table.dim() == 2 else 0
        use_triton_prep = (
            _HAS_TRITON
            and row_lens.is_cuda
            and table.is_cuda
            and row_lens.dim() == 2
            and tuple(row_lens.shape) == (B, S)
            and table.dim() == 2
            and int(table.shape[0]) == B
            and row_lens.dtype in (torch.int32, torch.int64)
            and table.dtype in (torch.int32, torch.int64)
            and (S == 1 or B <= 128)
        )
        if use_triton_prep:
            ctx_lens = torch.empty((M, 1), dtype=torch.int32, device=device)
            tbl_is_i32_contig = table.dtype == torch.int32 and table.is_contiguous()
            if S == 1 and tbl_is_i32_contig:
                bt_exp = table
                write_bt = False
            elif width == 0:
                bt_exp = torch.empty((M, 0), dtype=torch.int32, device=device)
                write_bt = False
            else:
                bt_exp = torch.empty((M, width), dtype=torch.int32, device=device)
                write_bt = True
            indices = torch.empty((M,), dtype=torch.int32, device=device)
            BLOCK_W = 256
            grid_w = max(triton.cdiv(width, BLOCK_W), 1) if write_bt else 1
            _hy4_mxfp8_prep_kernel[(M, grid_w)](
                row_lens,
                table,
                ctx_lens,
                bt_exp,
                indices,
                M,
                S,
                width,
                int(row_lens.stride(0)),
                int(row_lens.stride(1)),
                int(table.stride(0)),
                int(table.stride(1)),
                WRITE_BT=write_bt,
                WRITE_SIMPLE_INDICES=(S == 1),
                BLOCK_W=BLOCK_W,
                num_warps=4,
            )
            if S > 1:
                _hy4_mxfp8_indices_1cta_kernel[(1,)](
                    ctx_lens,
                    indices,
                    B,
                    S,
                    BLOCK_S=256,
                    num_warps=4,
                )
        else:
            ctx_lens = row_lens.reshape(M, 1).to(dtype=torch.int32).clamp(min=0)
            if not ctx_lens.is_contiguous():
                ctx_lens = ctx_lens.contiguous()
            tbl_c = (
                table
                if (table.dtype == torch.int32 and table.is_contiguous())
                else table.to(dtype=torch.int32).contiguous()
            )
            bt_exp = tbl_c.repeat_interleave(S, dim=0) if S > 1 else tbl_c
            if S > 1:
                ctx_2d = ctx_lens.view(B, S)
                req_ids = (
                    torch.arange(B, dtype=torch.int32, device=device)
                    .unsqueeze(1)
                    .expand(B, S)
                )
                dec = ctx_2d[:, 1:] < ctx_2d[:, :-1]
                b_shifts = dec.sum(dim=1, dtype=torch.int32)
                b_base = torch.cumsum(b_shifts, dim=0, dtype=torch.int32) - b_shifts
                in_req_shifts = torch.nn.functional.pad(
                    torch.cumsum(dec, dim=1, dtype=torch.int32), (1, 0)
                )
                indices = (
                    (req_ids + b_base.unsqueeze(1) + in_req_shifts)
                    .to(torch.int32)
                    .reshape(-1)
                )
            else:
                indices = torch.arange(B, dtype=torch.int32, device=device)
        sched = dg.get_paged_mqa_logits_metadata(ctx_lens, 32, num_sms, indices=indices)
        if step_index_cache is not None and step_ckey is not None:
            step_index_cache.setdefault("_keepalive", []).extend([row_lens, table])
            step_index_cache[step_ckey] = (ctx_lens, bt_exp, indices, sched)

    kv_view = gk_buf.view(-1, 32, 1, 132)
    logits_out = dg.fp8_fp4_paged_mqa_logits(
        q_pair,
        kv_view,
        hw_bf16,
        ctx_lens,
        bt_exp,
        sched,
        int(n_groups),
        indices=indices,
    )
    if logits_out.dtype == torch.float32 or (
        allow_bf16_out and logits_out.dtype == torch.bfloat16
    ):
        logits = logits_out
    else:
        logits = logits_out.float()
    if logits.stride(-1) != 1:
        logits = logits.contiguous()
    if not skip_oob_fill:
        cols = torch.arange(int(n_groups), device=device, dtype=torch.int32).unsqueeze(
            0
        )
        logits = logits.masked_fill(cols >= ctx_lens, float("-inf"))
    return logits


def paged_group_bf16_mqa_logits(
    query: torch.Tensor,  # bf16 [B, S, 16, 128]
    gk_buf: torch.Tensor,  # bf16 [n_blocks * g_per_blk, 128]
    table: torch.Tensor,  # int32 [B, width]
    weights: torch.Tensor,  # fp32 or bf16 [B, S, 16]
    row_lens: torch.Tensor,  # int32 [B, S]
    *,
    seq: int,
    n_groups: int,
    head_scale: float = 1.0,
    q_cos: Optional[torch.Tensor] = None,
    q_sin: Optional[torch.Tensor] = None,
    skip_oob_fill: bool = False,
    algo_mode: int = 0,
) -> Optional[torch.Tensor]:
    """Direct-paged SM100+ TMA MQA over persistent ``gk_buf`` (zero [B, G, 128] copy)."""
    if torch.is_grad_enabled() or not _supports_hy4_score_cuda(query.device):
        return None
    if (q_cos is None) != (q_sin is None):
        return None
    B, S, H, D = query.shape
    if H != 16 or D != 128 or seq < 4 or (seq % 4) != 0:
        return None
    M = B * S
    if M == 0 or n_groups <= 0:
        return torch.empty(
            (M, max(n_groups, 0)), dtype=torch.float32, device=query.device
        )
    rotate_q = q_cos is not None and q_sin is not None
    if rotate_q and (
        q_cos.dtype != torch.float32
        or q_sin.dtype != torch.float32
        or q_cos.dim() != 3
        or q_cos.shape[0] not in (1, B)
        or tuple(q_cos.shape[1:]) != (S, 64)
        or tuple(q_sin.shape) != tuple(q_cos.shape)
        or q_cos.stride() != q_sin.stride()
        or q_cos.stride(2) != 1
        or q_cos.stride(1) != 64
    ):
        return None
    q_c = query if query.is_contiguous() else query.contiguous()
    w_c = weights if weights.is_contiguous() else weights.contiguous()
    tbl_c = (
        table
        if (table.dtype == torch.int32 and table.is_contiguous())
        else table.to(dtype=torch.int32).contiguous()
    )
    rl_c = (
        row_lens.reshape(M)
        if (row_lens.dtype == torch.int32 and row_lens.is_contiguous())
        else row_lens.reshape(M).to(dtype=torch.int32).contiguous()
    )
    out = torch.empty((M, n_groups), dtype=torch.float32, device=query.device)
    ops = _get_score_cuda_ops()
    ops.hy4_tma_mqa_logits_cuda(
        q_c,
        gk_buf,
        tbl_c,
        w_c,
        rl_c,
        q_cos if rotate_q else None,
        q_sin if rotate_q else None,
        out,
        float(head_scale),
        int(B),
        int(S),
        int(n_groups),
        int(seq),
        bool(skip_oob_fill),
        int(algo_mode),
    )
    return out


def fast_topk_prune_one_triton(
    logits: torch.Tensor,  # fp32 [ROWS, L] contiguous
    ids: torch.Tensor,  # int32 [ROWS, k] contiguous (k power of 2 in {512, 1024, 2048})
    append_val: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """1-launch graph-safe swap-last 1-min prune -> ``[ROWS, k - 1]`` (or
    ``[ROWS, k]`` with ``append_val`` fused in-place) int64."""
    if not _HAS_TRITON or torch.is_grad_enabled():
        return None
    if (
        not logits.is_cuda
        or not ids.is_cuda
        or logits.dtype not in (torch.float32, torch.bfloat16)
        or ids.dtype != torch.int32
        or logits.dim() != 2
        or ids.dim() != 2
    ):
        return None
    rows, k = int(ids.shape[0]), int(ids.shape[1])
    if k not in (512, 1024, 2048):
        return None
    has_append = append_val is not None
    if has_append:
        if (
            not append_val.is_cuda
            or append_val.dtype not in (torch.int32, torch.int64)
            or append_val.numel() != rows
        ):
            return None
        app_c = append_val.reshape(rows).contiguous()
        out = torch.empty((rows, k), dtype=torch.int64, device=ids.device)
    else:
        app_c = ids
        out = torch.empty((rows, k - 1), dtype=torch.int64, device=ids.device)
    topk = k - 1
    if rows == 0:
        return out
    logits_in = logits if logits.stride(1) == 1 else logits.contiguous()
    _hy4_prune_one_min_kernel[(rows,)](
        logits_in,
        ids.contiguous(),
        app_c,
        out,
        int(logits_in.shape[1]),
        int(logits_in.stride(0)),
        K_IN=k,
        TOPK=topk,
        HAS_APPEND=has_append,
        num_warps=4 if k <= 512 else 8,
    )
    return out


def expand_group_recall_to_token_topk(
    recall: torch.Tensor,  # int64 [B, S, G_SEL]
    kv_lens: torch.Tensor,  # int64 [B]
    K: int,
    ratio: int,
    cand: int,
    q_positions: Optional[torch.Tensor] = None,
):
    """1-launch Triton expansion of ``recall [B, S, G_SEL]`` group ids ->
    ``(indices [B, S, cand] int32, topk_len [B, S] int32)``."""
    if not _HAS_TRITON or torch.is_grad_enabled():
        return None
    if (
        not recall.is_cuda
        or not kv_lens.is_cuda
        or recall.dim() != 3
        or ratio < 1
        or cand < 1
    ):
        return None
    B, S, g_sel = (int(x) for x in recall.shape)
    if g_sel < 1:
        return None
    T = B * S
    device = recall.device
    out_idx = torch.empty((T, cand), dtype=torch.int32, device=device)
    out_len = torch.empty((T,), dtype=torch.int32, device=device)
    if T == 0:
        return out_idx.view(B, S, cand), out_len.view(B, S)
    rec_c = recall.reshape(T, g_sel).to(dtype=torch.int64).contiguous()
    lens_c = kv_lens.reshape(B).to(device=device, dtype=torch.int64).contiguous()
    has_q_pos = q_positions is not None
    if has_q_pos:
        if not q_positions.is_cuda or q_positions.numel() != T:
            return None
        q_pos_c = (
            q_positions.reshape(T).to(device=device, dtype=torch.int64).contiguous()
        )
    else:
        q_pos_c = lens_c
    BLOCK_J = 256
    _hy4_expand_group_recall_kernel[(T, triton.cdiv(cand, BLOCK_J))](
        rec_c,
        lens_c,
        q_pos_c,
        out_idx,
        out_len,
        S,
        int(K),
        g_sel,
        int(cand),
        RATIO=int(ratio),
        BLOCK_J=BLOCK_J,
        HAS_Q_POS=has_q_pos,
        num_warps=4,
    )
    return out_idx.view(B, S, cand), out_len.view(B, S)


def fill_i32_triton(n: int, val: int, device: torch.device) -> torch.Tensor:
    """Zero-at::native constant int32 1-D fill via Triton."""
    dev = torch.device(device)
    if _HAS_TRITON and not torch.is_grad_enabled() and dev.type == "cuda":
        out = torch.empty((n,), dtype=torch.int32, device=dev)
        if n > 0:
            block = 1024
            _hy4_fill_i32_kernel[(triton.cdiv(n, block),)](
                out, int(val), int(n), BLOCK=block, num_warps=4
            )
        return out
    return torch.full((n,), int(val), dtype=torch.int32, device=dev)


def prune_expand_group_recall_to_topk(
    logits: torch.Tensor,  # fp32 [T, L] contiguous
    ids: torch.Tensor,  # int32 [T, k] contiguous (k in {512, 1024, 2048})
    kv_lens: torch.Tensor,  # int64 [B]
    B: int,
    S: int,
    K: int,
    ratio: int,
    cand: int,
    *,
    table: Optional[torch.Tensor] = None,  # int32 [B, width] for physical slots
    seq: int = 0,
    stride_slots: int = 0,
    n_blocks: int = 0,
    q_positions: Optional[torch.Tensor] = None,  # int64 [B, S] or [T]
    out_idx: Optional[torch.Tensor] = None,  # int32 [T, width] (stride(1)==1)
    out_len: Optional[torch.Tensor] = None,  # int32 [T] contiguous
    out_width: int = 0,
):
    """Fused 1-launch swap-last 1-min prune + own-group append + group->token
    expansion (+ optional direct physical KV pool slot translation with
    ``ratio``-fold fewer block-table lookups when ``seq % ratio == 0``),
    supporting explicit ``q_positions`` (CP ZigZag) and caller-owned output
    slices ``out_idx``/``out_len`` (zero ``torch.cat`` on chunked prefill).

    When ``table is not None``: returns ``(phys_idx [B*S, 1, cand] int32,
    topk_len [B*S] int32)``.
    When ``table is None``: returns ``(logical_idx [B, S, cand] int32,
    topk_len [B, S] int32)``.
    Returns ``None`` on gate miss.
    """
    if not _HAS_TRITON or torch.is_grad_enabled():
        return None
    if (
        not logits.is_cuda
        or not ids.is_cuda
        or not kv_lens.is_cuda
        or logits.dtype not in (torch.float32, torch.bfloat16)
        or ids.dtype != torch.int32
        or logits.dim() != 2
        or ids.dim() != 2
    ):
        return None
    T = B * S
    k = int(ids.shape[1])
    if (
        int(ids.shape[0]) != T
        or int(logits.shape[0]) != T
        or k not in (512, 1024, 2048)
        or ratio != 4
        or cand != k * ratio
        or (cand % 64) != 0
        or cand < 128
    ):
        return None
    translate_phys = table is not None
    if translate_phys:
        if (
            not table.is_cuda
            or seq < ratio
            or (seq % ratio) != 0
            or stride_slots < seq
            or n_blocks < 1
        ):
            return None
        tbl_c = table.to(device=ids.device, dtype=torch.int32).contiguous()
        table_width = int(tbl_c.shape[1])
    else:
        tbl_c = ids
        table_width = 1
    device = ids.device
    has_q_pos = q_positions is not None
    if has_q_pos:
        if not q_positions.is_cuda or int(q_positions.numel()) != T:
            return None
        q_pos_c = (
            q_positions.reshape(T).to(device=device, dtype=torch.int64).contiguous()
        )
    else:
        q_pos_c = kv_lens
    width = int(cand) if out_width <= 0 else int(out_width)
    if width < int(cand):
        return None
    if out_idx is None:
        out_idx = torch.empty((T, width), dtype=torch.int32, device=device)
    elif (
        not out_idx.is_cuda
        or out_idx.dtype != torch.int32
        or out_idx.dim() != 2
        or tuple(out_idx.shape) != (T, width)
        or out_idx.stride(1) != 1
    ):
        return None
    if out_len is None:
        out_len = torch.empty((T,), dtype=torch.int32, device=device)
    elif (
        not out_len.is_cuda
        or out_len.dtype != torch.int32
        or not out_len.is_contiguous()
        or int(out_len.numel()) != T
    ):
        return None
    out_len_1d = out_len.reshape(T)
    if T == 0:
        if translate_phys:
            return out_idx.view(T, 1, width), out_len_1d
        return out_idx.view(B, S, width), out_len_1d.view(B, S)
    lens_c = kv_lens.reshape(B).to(device=device, dtype=torch.int64).contiguous()
    pad_tail = triton.next_power_of_2(max(1, width - int(cand)))
    logits_in = logits if logits.stride(1) == 1 else logits.contiguous()
    _hy4_prune_expand_to_phys_slots_kernel[(T,)](
        logits_in,
        ids.contiguous(),
        lens_c,
        q_pos_c,
        tbl_c,
        out_idx,
        out_len_1d,
        int(S),
        int(logits_in.shape[1]),
        int(logits_in.stride(0)),
        int(K),
        table_width,
        int(n_blocks),
        int(out_idx.stride(0)),
        K_IN=k,
        RATIO=ratio,
        CAND=cand,
        OUT_WIDTH=width,
        PAD_TAIL=pad_tail,
        SEQ=max(int(seq), 1),
        STRIDE_SLOTS=max(int(stride_slots), 1),
        TRANSLATE_PHYS=translate_phys,
        HAS_Q_POS=has_q_pos,
        num_warps=4 if k <= 512 else 8,
    )
    if translate_phys:
        return out_idx.view(T, 1, width), out_len_1d
    return out_idx.view(B, S, width), out_len_1d.view(B, S)


def compute_indexer_query_lens_i32(
    kv_lens: torch.Tensor,  # i64 [B]
    S: int,
    *,
    ratio: int = 0,
    k_max: int = 0,
    step_index_cache: Optional[dict] = None,
) -> Optional[torch.Tensor]:
    """Compute per-query ``[B, S]`` int32 own-group bounds (``ratio > 0``) or
    causal token lengths (``ratio == 0``) in ONE 1-CTA Triton launch, hoisted
    across all indexed layers via ``step_index_cache``.

    Eliminates 48-72 per-step ``at::native`` arange/sub/add/floordiv/cast
    launches across the 12 indexed layers.
    """
    if not _HAS_TRITON or torch.is_grad_enabled() or not kv_lens.is_cuda:
        return None
    if kv_lens.dtype != torch.int64 or S < 1:
        return None
    B = int(kv_lens.numel())
    if B < 1:
        return None
    if step_index_cache is not None:
        ckey = (
            "idx_qlens_i32",
            kv_lens.data_ptr(),
            B,
            int(S),
            int(ratio),
            int(k_max),
        )
        hit = step_index_cache[ckey] if ckey in step_index_cache else None
        if hit is not None:
            return hit
    lens_c = kv_lens.reshape(B).contiguous()
    T = B * int(S)
    out = torch.empty((T,), dtype=torch.int32, device=kv_lens.device)
    BLOCK = 64
    _hy4_compute_indexer_query_lens_kernel[(triton.cdiv(T, BLOCK),)](
        lens_c,
        out,
        B,
        int(S),
        int(k_max),
        RATIO=int(ratio),
        BLOCK=BLOCK,
        num_warps=2,
    )
    res = out.view(B, int(S))
    if step_index_cache is not None:
        step_index_cache.setdefault("_keepalive", []).append(kv_lens)
        step_index_cache[ckey] = res
    return res
