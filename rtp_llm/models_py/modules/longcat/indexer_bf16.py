"""Compact eager BF16 DSA Indexer fallback for SM<90 or non-FP8 indexer shapes."""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch
import triton
import triton.language as tl
from torch import nn

from rtp_llm.models_py.distributed.collective_torch import Group, all_gather
from rtp_llm.models_py.modules.factory import LinearFactory
from rtp_llm.models_py.modules.longcat._indexer_common_triton import (
    fused_indexer_q_k_norm_rope,
    fused_indexer_weights_proj,
    resolve_cp_max_kv_len,
    resolve_prefill_length_meta,
    select_indexer_topk,
)
from rtp_llm.ops import AttentionConfigs, HWKernelConfig, ParallelismConfig
from rtp_llm.ops.compute_ops import LayerKVCache
from rtp_llm.utils.model_weight import W


@triton.jit(do_not_specialize=["t_rows", "num_blocks"])
def _scatter_bf16_kv_slots_kernel(
    kv_ptr,
    keys_ptr,
    slot_ptr,
    t_rows,
    num_blocks,
    stride_kb,
    stride_ks,
    stride_kt,
    block_size: tl.constexpr,
    head_dim: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= t_rows:
        return
    slot = tl.load(slot_ptr + row).to(tl.int64)
    if slot < 0:
        return
    blk = slot // block_size
    off = slot - blk * block_size
    if blk >= num_blocks:
        return
    d_offs = tl.arange(0, BLOCK_D)
    d_mask = d_offs < head_dim
    val = tl.load(keys_ptr + row * stride_kt + d_offs, mask=d_mask, other=0.0)
    tl.store(
        kv_ptr + blk * stride_kb + off * stride_ks + d_offs,
        val,
        mask=d_mask,
    )


def _score_and_mask(
    q_s: torch.Tensor,
    k_s: torch.Tensor,
    w_s: torch.Tensor,
    qp: torch.Tensor,
    num_init_tokens: int,
    num_local_tokens: int,
) -> torch.Tensor:
    dots = torch.einsum("qhd,kd->qhk", q_s.float(), k_s.float()).relu_()
    scores = torch.einsum("qhk,qh->qk", dots, w_s.float())
    k_pos = torch.arange(k_s.shape[0], device=scores.device, dtype=torch.int64)[None, :]
    qp_col = qp.to(device=scores.device, dtype=torch.int64)[:, None]
    valid = k_pos <= qp_col
    forced = valid & ((k_pos < num_init_tokens) | (k_pos > qp_col - num_local_tokens))
    return scores.masked_fill(~valid, float("-inf")).masked_fill(forced, float("inf"))


def _finalize_topk(
    scores: torch.Tensor,
    causal_lens: torch.Tensor,
    index_topk: int,
    valid_lengths: Optional[torch.Tensor],
) -> torch.Tensor:
    eff_valid = (
        causal_lens
        if valid_lengths is None
        else torch.minimum(
            valid_lengths.to(device=scores.device, dtype=torch.int64).reshape(-1),
            causal_lens,
        )
    )
    return select_indexer_topk(scores, index_topk, valid_lengths=eff_valid, offset=0)


def _eager_bf16_ragged_score_topk(
    q: torch.Tensor,
    k: torch.Tensor,
    weights: torch.Tensor,
    index_topk: int,
    q_cu_seqlens: Optional[torch.Tensor] = None,
    k_cu_seqlens: Optional[torch.Tensor] = None,
    max_kv_len: Optional[int] = None,
    num_init_tokens: int = 16,
    num_local_tokens: int = 1024,
    q_req_ids: Optional[torch.Tensor] = None,
    q_positions: Optional[torch.Tensor] = None,
    valid_lengths: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    t_q = q.shape[0]
    if t_q == 0 or index_topk <= 0:
        return torch.empty((t_q, index_topk), device=q.device, dtype=torch.int32)
    if max_kv_len is None:
        max_kv_len = (
            int((k_cu_seqlens[1:] - k_cu_seqlens[:-1]).max().item())
            if (k_cu_seqlens is not None and k_cu_seqlens.numel() >= 2)
            else k.shape[0]
        )
    if max_kv_len == 0:
        return torch.full((t_q, index_topk), -1, device=q.device, dtype=torch.int32)

    scores = torch.full(
        (t_q, max_kv_len), float("-inf"), device=q.device, dtype=torch.float32
    )
    causal_lens = torch.zeros((t_q,), device=q.device, dtype=torch.int64)
    k_cus = (
        k_cu_seqlens.detach().cpu().tolist()
        if k_cu_seqlens is not None
        else [0, k.shape[0]]
    )

    if q_req_ids is not None and q_positions is not None and k_cu_seqlens is not None:
        req_cpu = q_req_ids.detach().cpu().tolist()
        pos_cpu = q_positions.detach().cpu().tolist()
        for b in range(len(k_cus) - 1):
            ks, ke = int(k_cus[b]), int(k_cus[b + 1])
            q_rows = [i for i, r in enumerate(req_cpu) if int(r) == b]
            if ke <= ks or not q_rows:
                continue
            idx_t = torch.tensor(q_rows, device=q.device, dtype=torch.int64)
            qp = torch.tensor(
                [pos_cpu[i] for i in q_rows], device=q.device, dtype=torch.int64
            )
            scores[idx_t, : ke - ks] = _score_and_mask(
                q[idx_t],
                k[ks:ke],
                weights[idx_t],
                qp,
                num_init_tokens,
                num_local_tokens,
            )
            causal_lens[idx_t] = (qp + 1).clamp(min=0, max=ke - ks)
    else:
        q_cus = (
            q_cu_seqlens.detach().cpu().tolist()
            if q_cu_seqlens is not None
            else [0, t_q]
        )
        for b in range(len(q_cus) - 1):
            qs, qe = int(q_cus[b]), int(q_cus[b + 1])
            ks, ke = int(k_cus[b]), int(k_cus[b + 1])
            if qe <= qs or ke <= ks:
                continue
            qp = torch.arange(qe - qs, device=q.device, dtype=torch.int64)
            scores[qs:qe, : ke - ks] = _score_and_mask(
                q[qs:qe],
                k[ks:ke],
                weights[qs:qe],
                qp,
                num_init_tokens,
                num_local_tokens,
            )
            causal_lens[qs:qe] = (qp + 1).clamp(min=0, max=ke - ks)

    return _finalize_topk(scores, causal_lens, index_topk, valid_lengths)


def _eager_bf16_paged_score_topk(
    q: torch.Tensor,
    indexer_kv_view: torch.Tensor,
    weights: torch.Tensor,
    index_topk: int,
    kv_lens: torch.Tensor,
    block_table: torch.Tensor,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    max_kv_len: Optional[int] = None,
    num_init_tokens: int = 16,
    num_local_tokens: int = 1024,
    valid_lengths: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    t_q = q.shape[0]
    if t_q == 0 or index_topk <= 0:
        return torch.empty((t_q, index_topk), device=q.device, dtype=torch.int32)
    kv_cpu = kv_lens.detach().cpu().tolist()
    if max_kv_len is None:
        max_kv_len = max((int(v) for v in kv_cpu), default=0)
    if max_kv_len == 0:
        return torch.full((t_q, index_topk), -1, device=q.device, dtype=torch.int32)

    bs = indexer_kv_view.shape[1]
    cu_q_cpu = (
        list(range(len(kv_cpu) + 1))
        if cu_seqlens_q is None
        else cu_seqlens_q.detach().cpu().tolist()
    )
    scores = torch.full(
        (t_q, max_kv_len), float("-inf"), device=q.device, dtype=torch.float32
    )
    causal_lens = torch.zeros((t_q,), device=q.device, dtype=torch.int64)
    for b in range(len(cu_q_cpu) - 1):
        qs, qe, klen = int(cu_q_cpu[b]), int(cu_q_cpu[b + 1]), int(kv_cpu[b])
        if qe <= qs or klen <= 0:
            continue
        k_pos = torch.arange(klen, device=q.device, dtype=torch.int64)
        k_seq = indexer_kv_view[block_table[b, k_pos // bs].to(torch.int64), k_pos % bs]
        qp = (klen - (qe - qs)) + torch.arange(
            qe - qs, device=q.device, dtype=torch.int64
        )
        scores[qs:qe, :klen] = _score_and_mask(
            q[qs:qe], k_seq, weights[qs:qe], qp, num_init_tokens, num_local_tokens
        )
        causal_lens[qs:qe] = (qp + 1).clamp(min=0, max=klen)

    return _finalize_topk(scores, causal_lens, index_topk, valid_lengths)


@triton.jit(
    do_not_specialize=[
        "max_pages",
        "max_kv_slots",
        "num_blocks",
        "num_init_tokens",
        "num_local_tokens",
    ]
)
def _bf16_paged_decode_score_kernel(
    q_ptr,
    kv_ptr,
    w_ptr,
    kv_lens_ptr,
    bt_ptr,
    q_cu_ptr,
    scores_ptr,
    causal_lens_ptr,
    stride_qt,
    stride_qh,
    stride_qd,
    stride_kb,
    stride_ks,
    stride_kd,
    stride_wt,
    stride_wh,
    stride_kl,
    stride_btb,
    stride_bts,
    stride_qcu,
    stride_sm,
    stride_sn,
    max_pages,
    max_kv_slots,
    num_blocks,
    num_init_tokens,
    num_local_tokens,
    Q_PER_REQ: tl.constexpr,
    BATCH: tl.constexpr,
    HAS_Q_CU: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_K: tl.constexpr,
    USE_IEEE_FP32: tl.constexpr,
    IS_FP16: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    pid_k = tl.program_id(1).to(tl.int64)
    if HAS_Q_CU:
        total_active_q = tl.load(q_cu_ptr + BATCH * stride_qcu).to(tl.int64)
        if tok >= total_active_q:
            if pid_k == 0:
                tl.store(causal_lens_ptr + tok, 0)
            k_start_pad = pid_k * BLOCK_K
            offs_k_pad = k_start_pad + tl.arange(0, BLOCK_K)
            tl.store(
                scores_ptr + tok * stride_sm + offs_k_pad * stride_sn,
                tl.full((BLOCK_K,), float("-inf"), dtype=tl.float32),
                mask=offs_k_pad < max_kv_slots,
            )
            return
        lo = 0
        hi = BATCH - 1
        while lo < hi:
            mid = (lo + hi) >> 1
            end_val = tl.load(q_cu_ptr + (mid + 1) * stride_qcu).to(tl.int64)
            if end_val <= tok:
                lo = mid + 1
            else:
                hi = mid
        b = lo
        qs = tl.load(q_cu_ptr + b * stride_qcu).to(tl.int64)
        qe = tl.load(q_cu_ptr + (b + 1) * stride_qcu).to(tl.int64)
        q_len_req = qe - qs
        q_local = tok - qs
    else:
        b = tok // Q_PER_REQ
        q_len_req = Q_PER_REQ
        q_local = tok - b * Q_PER_REQ
    klen = tl.load(kv_lens_ptr + b * stride_kl).to(tl.int64)
    qp = klen - q_len_req + q_local
    if pid_k == 0:
        c_len = tl.where(klen > 0, tl.minimum(tl.maximum(qp + 1, 0), klen), 0)
        tl.store(causal_lens_ptr + tok, c_len)

    k_start = pid_k * BLOCK_K
    offs_k = k_start + tl.arange(0, BLOCK_K)
    k_in_grid = offs_k < max_kv_slots
    if klen <= 0 or k_start >= klen or k_start > qp:
        tl.store(
            scores_ptr + tok * stride_sm + offs_k * stride_sn,
            tl.full((BLOCK_K,), float("-inf"), dtype=tl.float32),
            mask=k_in_grid,
        )
        return

    h_offs = tl.arange(0, BLOCK_H)
    d_offs = tl.arange(0, BLOCK_D)
    h_mask = h_offs < NUM_HEADS
    d_mask = d_offs < HEAD_DIM

    q_val = tl.load(
        q_ptr
        + tok * stride_qt
        + h_offs[:, None] * stride_qh
        + d_offs[None, :] * stride_qd,
        mask=h_mask[:, None] & d_mask[None, :],
        other=0.0,
    )
    w_val = tl.load(
        w_ptr + tok * stride_wt + h_offs * stride_wh,
        mask=h_mask,
        other=0.0,
    ).to(tl.float32)

    is_valid = (offs_k < klen) & (offs_k <= qp)
    safe_k = tl.where(is_valid, offs_k, 0)
    page_idx = safe_k // BLOCK_SIZE
    in_blk = safe_k - page_idx * BLOCK_SIZE
    page_ok = is_valid & (page_idx < max_pages)
    safe_page = tl.where(page_ok, page_idx, 0)
    blk_id = tl.load(
        bt_ptr + b * stride_btb + safe_page * stride_bts,
        mask=page_ok,
        other=-1,
    ).to(tl.int64)
    blk_ok = page_ok & (blk_id >= 0) & (blk_id < num_blocks)
    safe_blk = tl.where(blk_ok, blk_id, 0)
    safe_off = tl.where(blk_ok, in_blk, 0)
    k_val = tl.load(
        kv_ptr
        + safe_blk[:, None] * stride_kb
        + safe_off[:, None] * stride_ks
        + d_offs[None, :] * stride_kd,
        mask=blk_ok[:, None] & d_mask[None, :],
        other=0.0,
    )

    if USE_IEEE_FP32:
        dots = tl.dot(
            q_val.to(tl.float32),
            tl.trans(k_val.to(tl.float32)),
            input_precision="ieee",
        )
    elif IS_FP16:
        dots = tl.dot(q_val.to(tl.float16), tl.trans(k_val.to(tl.float16)))
    else:
        dots = tl.dot(q_val.to(tl.bfloat16), tl.trans(k_val.to(tl.bfloat16)))

    dots_relu = tl.maximum(dots, 0.0)
    tile_scores = tl.sum(dots_relu * w_val[:, None], axis=0)
    is_forced = is_valid & (
        (offs_k < num_init_tokens) | (offs_k > qp - num_local_tokens)
    )
    out_s = tl.where(
        is_valid, tl.where(is_forced, float("inf"), tile_scores), float("-inf")
    )
    tl.store(
        scores_ptr + tok * stride_sm + offs_k * stride_sn,
        out_s,
        mask=k_in_grid,
    )


def _device_bf16_paged_score_topk(
    q: torch.Tensor,
    indexer_kv_view: torch.Tensor,
    weights: torch.Tensor,
    index_topk: int,
    kv_lens: torch.Tensor,
    block_table: torch.Tensor,
    num_init_tokens: int = 16,
    num_local_tokens: int = 1024,
    valid_lengths: Optional[torch.Tensor] = None,
    q_cu_seqlens: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    t_q = int(q.shape[0])
    if t_q == 0 or index_topk <= 0:
        return torch.empty((t_q, index_topk), device=q.device, dtype=torch.int32)
    batch = int(kv_lens.reshape(-1).shape[0])
    max_pages = int(block_table.shape[1]) if block_table.dim() == 2 else 0
    bs = int(indexer_kv_view.shape[1])
    if batch <= 0 or max_pages <= 0 or bs <= 0:
        return torch.full((t_q, index_topk), -1, device=q.device, dtype=torch.int32)
    if (
        not q.is_cuda
        or not indexer_kv_view.is_cuda
        or not weights.is_cuda
        or not kv_lens.is_cuda
        or not block_table.is_cuda
    ):
        raise RuntimeError("LongCatBf16Indexer device paged path requires CUDA tensors")
    has_q_cu = q_cu_seqlens is not None
    if has_q_cu:
        assert q_cu_seqlens is not None
        if not q_cu_seqlens.is_cuda or int(q_cu_seqlens.numel()) < batch + 1:
            raise RuntimeError(
                "LongCatBf16Indexer device paged path requires CUDA q_cu_seqlens "
                f"with at least {batch + 1} entries"
            )
        q_per_req = 1
        q_cu_arg = q_cu_seqlens.reshape(-1)
        stride_qcu = int(q_cu_arg.stride(0))
    else:
        if t_q % batch != 0:
            raise RuntimeError(
                "LongCatBf16Indexer device paged path requires uniform q_per_req or q_cu_seqlens "
                f"(t_q={t_q}, batch={batch})"
            )
        q_per_req = t_q // batch
        q_cu_arg = kv_lens.reshape(-1)
        stride_qcu = 0

    num_blocks = int(indexer_kv_view.shape[0])
    num_heads = int(q.shape[1])
    head_dim = int(q.shape[2])
    max_kv_slots = max_pages * bs
    block_h = max(16, triton.next_power_of_2(num_heads))
    block_d = max(16, triton.next_power_of_2(head_dim))
    use_ieee_fp32 = q.dtype == torch.float32 or indexer_kv_view.dtype == torch.float32
    is_fp16 = (
        not use_ieee_fp32
        and q.dtype == torch.float16
        and indexer_kv_view.dtype == torch.float16
    )
    block_k = 32 if (use_ieee_fp32 or block_d > 128 or block_h > 64) else 64

    kv_lens_1d = kv_lens.reshape(-1)
    scores = torch.empty((t_q, max_kv_slots), device=q.device, dtype=torch.float32)
    causal_lens = torch.empty((t_q,), device=q.device, dtype=torch.int64)
    grid = (t_q, triton.cdiv(max_kv_slots, block_k))
    _bf16_paged_decode_score_kernel[grid](
        q,
        indexer_kv_view,
        weights,
        kv_lens_1d,
        block_table,
        q_cu_arg,
        scores,
        causal_lens,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        indexer_kv_view.stride(0),
        indexer_kv_view.stride(1),
        indexer_kv_view.stride(2),
        weights.stride(0),
        weights.stride(1),
        kv_lens_1d.stride(0),
        block_table.stride(0),
        block_table.stride(1),
        stride_qcu,
        scores.stride(0),
        scores.stride(1),
        max_pages,
        max_kv_slots,
        num_blocks,
        int(num_init_tokens),
        int(num_local_tokens),
        Q_PER_REQ=q_per_req,
        BATCH=batch,
        HAS_Q_CU=has_q_cu,
        NUM_HEADS=num_heads,
        HEAD_DIM=head_dim,
        BLOCK_SIZE=bs,
        BLOCK_H=block_h,
        BLOCK_D=block_d,
        BLOCK_K=block_k,
        USE_IEEE_FP32=use_ieee_fp32,
        IS_FP16=is_fp16,
        num_warps=4,
    )
    return _finalize_topk(scores, causal_lens, index_topk, valid_lengths)


class LongCatBf16Indexer(nn.Module):
    """Compact eager BF16 DSA Indexer fallback for SM<90 or non-FP8 shapes."""

    def __init__(
        self,
        attn_config: AttentionConfigs,
        weights: Dict[str, torch.Tensor],
        global_weights: Dict[str, torch.Tensor],
        layer_idx: int,
        layernorm_eps: float,
        quant_config: object,
        hw_kernel_config: Optional[HWKernelConfig] = None,
        parallelism_config: Optional[ParallelismConfig] = None,
        index_init_tokens: int = 16,
        index_local_tokens: int = 1024,
    ):
        super().__init__()
        self.layer_idx = layer_idx
        self.index_n_heads = int(attn_config.indexer_head_num)
        self.index_head_dim = int(attn_config.indexer_head_dim)
        self.index_topk = int(attn_config.indexer_topk)
        self.is_neox_style = bool(attn_config.rope_config.indexer_is_neox_style)
        self.eps = float(layernorm_eps)
        self.parallelism_config = parallelism_config
        self.num_init_tokens = int(index_init_tokens)
        self.num_local_tokens = int(index_local_tokens)
        self.head_gate_scale = (self.index_n_heads**-0.5) * (self.index_head_dim**-0.5)

        self.wq_b = LinearFactory.create_linear_from_weights(
            weights,
            W.mla_indexer_qb_w,
            W.mla_indexer_qb_s,
            None,
            quant_config=quant_config,
            hw_kernel_config=hw_kernel_config,
        )
        self.wk = LinearFactory.create_linear_from_weights(
            weights,
            W.mla_indexer_k_w,
            W.mla_indexer_k_s,
            None,
            quant_config=quant_config,
            hw_kernel_config=hw_kernel_config,
        )
        self.k_norm_weight = weights[W.mla_indexer_k_norm_w]
        self.weights_proj_w = (
            weights[W.mla_indexer_weights_proj_w].T.float() * self.head_gate_scale
        ).contiguous()
        self.cos_sin_cache = global_weights[W.rope_cos_sin_cache]

    def _prefill_cp_enabled(self) -> bool:
        return bool(
            self.parallelism_config is not None
            and self.parallelism_config.prefill_cp_config.is_enabled()
        )

    def _indexer_kv_view(self, kv_cache: LayerKVCache) -> torch.Tensor:
        return kv_cache.kv_cache_base.view(torch.bfloat16).view(
            -1, kv_cache.seq_size_per_block, self.index_head_dim
        )

    @staticmethod
    def _scatter_kv_slots(
        kv_view: torch.Tensor, keys: torch.Tensor, slot_mapping: torch.Tensor
    ) -> None:
        t_rows = int(keys.shape[0])
        if t_rows == 0:
            return
        if (
            keys.is_cuda
            and kv_view.is_cuda
            and slot_mapping.is_cuda
            and kv_view.dim() == 3
            and kv_view.stride(-1) == 1
            and keys.dim() == 2
            and keys.stride(-1) == 1
            and keys.shape[1] == kv_view.shape[2]
            and slot_mapping.dim() == 1
            and slot_mapping.shape[0] == t_rows
            and slot_mapping.stride(0) == 1
        ):
            head_dim = int(keys.shape[1])
            block_size = int(kv_view.shape[1])
            block_d = triton.next_power_of_2(head_dim)
            _scatter_bf16_kv_slots_kernel[(t_rows,)](
                kv_view,
                keys,
                slot_mapping,
                t_rows,
                int(kv_view.shape[0]),
                kv_view.stride(0),
                kv_view.stride(1),
                keys.stride(0),
                block_size=block_size,
                head_dim=head_dim,
                BLOCK_D=block_d,
                num_warps=4,
            )
            return
        valid = slot_mapping >= 0
        if bool(valid.any()):
            bs = kv_view.shape[1]
            slots = slot_mapping[valid].to(torch.int64)
            kv_view[slots // bs, slots % bs] = keys[valid]

    def _apply_q_k_norm_rope(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        q_positions: torch.Tensor,
        k_positions: Optional[torch.Tensor] = None,
        kv_view: Optional[torch.Tensor] = None,
        slot_mapping: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        max_pos = self.cos_sin_cache.shape[0] - 1
        q_pos = q_positions.clamp(min=0, max=max_pos)
        k_pos = (
            k_positions.clamp(min=0, max=max_pos) if k_positions is not None else q_pos
        )
        if not self.is_neox_style:
            return fused_indexer_q_k_norm_rope(
                q,
                k,
                self.k_norm_weight,
                self.cos_sin_cache,
                q_pos,
                eps=self.eps,
                indexer_kv_cache=kv_view,
                slot_mapping=slot_mapping,
                k_positions=k_pos if k_positions is not None else None,
            )
        rope_dim = self.cos_sin_cache.shape[-1]
        half = rope_dim // 2
        kf = k.float()
        k_norm = (
            kf
            * torch.rsqrt(kf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            * self.k_norm_weight.float()
        ).to(k.dtype)

        def _neox(x_r: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
            if x_r.shape[0] == 0:
                return x_r
            cs = self.cos_sin_cache[pos.long()].float()
            c, s = cs[:, :half], cs[:, half:]
            if x_r.dim() == 3:
                c, s = c.unsqueeze(1), s.unsqueeze(1)
            x1, x2 = x_r[..., :half].float(), x_r[..., half:rope_dim].float()
            rot = torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1).to(x_r.dtype)
            return torch.cat([rot, x_r[..., rope_dim:]], dim=-1)

        q_out, k_out = _neox(q, q_pos), _neox(k_norm, k_pos)
        if kv_view is not None and slot_mapping is not None:
            self._scatter_kv_slots(kv_view, k_out, slot_mapping)
        return q_out, k_out

    def forward(
        self,
        hidden_states: torch.Tensor,
        q_lora: torch.Tensor,
        kv_cache: Optional[LayerKVCache],
        fmha_params: Any,
        attention_inputs: Any,
        use_fast_path: bool = False,
        cp_params: Any = None,
        is_cuda_graph: bool = False,
        indexer_shared_cache: Optional[Dict[str, Any]] = None,
    ) -> Optional[torch.Tensor]:
        if kv_cache is None:
            return None
        kv_view = self._indexer_kv_view(kv_cache)
        capturing = bool(
            is_cuda_graph
            or (torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())
        )

        if use_fast_path:
            k = self.wk(hidden_states)
            q_empty = q_lora.new_empty(
                (0, self.index_n_heads, self.index_head_dim), dtype=k.dtype
            )
            self._apply_q_k_norm_rope(
                q_empty,
                k,
                fmha_params.positions_d.new_empty((0,)),
                k_positions=fmha_params.positions_d,
                kv_view=kv_view,
                slot_mapping=fmha_params.slot_mapping,
            )
            return None

        q = self.wq_b(q_lora).view(-1, self.index_n_heads, self.index_head_dim)
        k = self.wk(hidden_states)

        if bool(attention_inputs.is_prefill) and self._prefill_cp_enabled():
            assert cp_params is not None, "cp_params is required for CP prefill indexer"
            local_ids = cp_params.total_local_ids
            pos = (
                cp_params.full_rope_pos_ids
                if (
                    cp_params.full_rope_pos_ids is not None
                    and cp_params.full_rope_pos_ids.shape[0] == q.shape[0]
                )
                else q.new_zeros((q.shape[0],), dtype=torch.int32)
            )
            q_out, k_out = self._apply_q_k_norm_rope(q, k, q_positions=pos)
            restored_k = all_gather(k_out.contiguous(), group=Group.TP).reshape(
                -1, self.index_head_dim
            )[cp_params.kv_restore_unpad_indices]
            self._scatter_kv_slots(kv_view, restored_k, fmha_params.slot_mapping)
            if local_ids.numel() == 0:
                return None
            weights = fused_indexer_weights_proj(hidden_states, self.weights_proj_w)
            if restored_k.shape[0] == cp_params.total_kv_len:
                full_k = restored_k.contiguous()
            else:
                tok = torch.arange(
                    cp_params.total_kv_len, device=kv_view.device, dtype=torch.int64
                )
                cu_g = cp_params.cu_kv_seqlens_global
                rids = torch.searchsorted(cu_g[1:].contiguous(), tok, right=True)
                lpos = tok - cu_g[rids].to(torch.int64)
                bs = kv_view.shape[1]
                pblk = attention_inputs.kv_cache_kernel_block_id_device[
                    rids, lpos // bs
                ]
                full_k = kv_view[pblk.to(torch.int64), lpos % bs]
            cp_max_kv = resolve_cp_max_kv_len(
                attention_inputs, cp_params, indexer_shared_cache
            )
            return _eager_bf16_ragged_score_topk(
                q_out[local_ids].contiguous(),
                full_k,
                weights[local_ids].contiguous(),
                self.index_topk,
                k_cu_seqlens=cp_params.cu_kv_seqlens_global,
                max_kv_len=cp_max_kv,
                num_init_tokens=self.num_init_tokens,
                num_local_tokens=self.num_local_tokens,
                q_req_ids=cp_params.precomputed_req_ids.contiguous(),
                q_positions=pos[local_ids].contiguous(),
                valid_lengths=cp_params.precomputed_lengths,
            )

        q_out, k_out = self._apply_q_k_norm_rope(
            q,
            k,
            fmha_params.positions_d,
            kv_view=kv_view,
            slot_mapping=fmha_params.slot_mapping,
        )
        weights = fused_indexer_weights_proj(hidden_states, self.weights_proj_w)

        if bool(attention_inputs.is_prefill):
            try:
                is_draft_extend = bool(attention_inputs.is_draft_extend)
            except AttributeError:
                is_draft_extend = False
            try:
                has_cg_copy = (
                    attention_inputs.prefill_cuda_graph_copy_params is not None
                )
            except AttributeError:
                has_cg_copy = False
            if bool(attention_inputs.is_target_verify):
                kv_lens = (
                    attention_inputs.cu_kv_seqlens_device[1:]
                    - attention_inputs.cu_kv_seqlens_device[:-1]
                )
                if capturing:
                    q_cu_arg = (
                        attention_inputs.cu_seqlens_device
                        if (
                            attention_inputs.cu_seqlens_device is not None
                            and int(attention_inputs.cu_seqlens_device.numel())
                            >= int(kv_lens.numel()) + 1
                        )
                        else None
                    )
                    return _device_bf16_paged_score_topk(
                        q_out,
                        kv_view,
                        weights,
                        self.index_topk,
                        kv_lens,
                        attention_inputs.kv_cache_kernel_block_id_device,
                        num_init_tokens=self.num_init_tokens,
                        num_local_tokens=self.num_local_tokens,
                        valid_lengths=fmha_params.expanded_seq_lens,
                        q_cu_seqlens=q_cu_arg,
                    )
                return _eager_bf16_paged_score_topk(
                    q_out,
                    kv_view,
                    weights,
                    self.index_topk,
                    kv_lens,
                    attention_inputs.kv_cache_kernel_block_id_device,
                    cu_seqlens_q=attention_inputs.cu_seqlens_device,
                    num_init_tokens=self.num_init_tokens,
                    num_local_tokens=self.num_local_tokens,
                    valid_lengths=fmha_params.expanded_seq_lens,
                )
            if capturing:
                block_table = attention_inputs.kv_cache_kernel_block_id_device
                if (
                    not (is_draft_extend or has_cg_copy)
                    or block_table is None
                    or block_table.numel() == 0
                    or attention_inputs.cu_seqlens_device is None
                    or attention_inputs.cu_kv_seqlens_device is None
                ):
                    raise RuntimeError(
                        "LongCatBf16Indexer does not support non-target-verify prefill during CUDA graph capture"
                    )
                kv_lens = (
                    attention_inputs.cu_kv_seqlens_device[1:]
                    - attention_inputs.cu_kv_seqlens_device[:-1]
                )
                return _device_bf16_paged_score_topk(
                    q_out,
                    kv_view,
                    weights,
                    self.index_topk,
                    kv_lens,
                    block_table,
                    num_init_tokens=self.num_init_tokens,
                    num_local_tokens=self.num_local_tokens,
                    valid_lengths=fmha_params.expanded_seq_lens,
                    q_cu_seqlens=attention_inputs.cu_seqlens_device,
                )
            has_prefix, max_kv = resolve_prefill_length_meta(
                attention_inputs,
                fallback_max_input=int(k_out.shape[0]),
                shared_cache=indexer_shared_cache,
            )
            if not has_prefix:
                return _eager_bf16_ragged_score_topk(
                    q_out,
                    k_out,
                    weights,
                    self.index_topk,
                    q_cu_seqlens=attention_inputs.cu_seqlens_device,
                    k_cu_seqlens=attention_inputs.cu_kv_seqlens_device,
                    max_kv_len=max_kv,
                    num_init_tokens=self.num_init_tokens,
                    num_local_tokens=self.num_local_tokens,
                    valid_lengths=fmha_params.expanded_seq_lens,
                )
            kv_lens = (
                attention_inputs.cu_kv_seqlens_device[1:]
                - attention_inputs.cu_kv_seqlens_device[:-1]
            )
            return _eager_bf16_paged_score_topk(
                q_out,
                kv_view,
                weights,
                self.index_topk,
                kv_lens,
                attention_inputs.kv_cache_kernel_block_id_device,
                cu_seqlens_q=attention_inputs.cu_seqlens_device,
                num_init_tokens=self.num_init_tokens,
                num_local_tokens=self.num_local_tokens,
                valid_lengths=fmha_params.expanded_seq_lens,
            )

        kv_lens = attention_inputs.sequence_lengths_plus_1_device
        if capturing:
            return _device_bf16_paged_score_topk(
                q_out,
                kv_view,
                weights,
                self.index_topk,
                kv_lens,
                attention_inputs.kv_cache_kernel_block_id_device,
                num_init_tokens=self.num_init_tokens,
                num_local_tokens=self.num_local_tokens,
                valid_lengths=kv_lens,
            )
        return _eager_bf16_paged_score_topk(
            q_out,
            kv_view,
            weights,
            self.index_topk,
            kv_lens,
            attention_inputs.kv_cache_kernel_block_id_device,
            num_init_tokens=self.num_init_tokens,
            num_local_tokens=self.num_local_tokens,
            valid_lengths=kv_lens,
        )
