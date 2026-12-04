"""ERNIE-5.5 H-layer KV norm/RoPE, ring persist, compression, and DSpARK Triton kernels."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

from rtp_llm.models_py.modules.ernie55.sparse_attn.d_indexer_attn import _align_sparse_k
from rtp_llm.models_py.modules.ernie55.sparse_attn.nvfp4_kv_kernels import (
    _h_kv_load_row,
    _h_kv_store_64,
    _h_kv_store_row,
)

try:
    from librtp_compute_ops.rtp_llm_ops import ernie55_h_kv_gather as _CPP_H_KV_GATHER
    from librtp_compute_ops.rtp_llm_ops import (
        ernie55_h_kv_state_write as _CPP_H_KV_STATE_WRITE,
    )
    from librtp_compute_ops.rtp_llm_ops import (
        ernie55_h_q_norm_rope as _CPP_H_Q_NORM_ROPE,
    )

    from rtp_llm.ops.compute_ops import rtp_llm_ops as _rtp_llm_ops  # noqa: F401
except Exception:
    _CPP_H_KV_GATHER = None
    _CPP_H_KV_STATE_WRITE = None
    _CPP_H_Q_NORM_ROPE = None


@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "q_raw_stride_t",
        "rope_max_len",
    ]
)
def _ernie_h_attn_q_norm_rope_kernel(
    q_raw_ptr,
    pos_ptr,
    freqs_ri_ptr,
    q_rot_out_ptr,
    num_tokens,
    q_raw_stride_t,
    rope_max_len,
    norm_eps,
    HEADS_PER_CTA: tl.constexpr = 4,
):
    pid_t = tl.program_id(0).to(tl.int64)
    pid_hb = tl.program_id(1).to(tl.int64)
    if pid_t >= num_tokens:
        return

    p = tl.load(pos_ptr + pid_t).to(tl.int64)
    safe_p = tl.maximum(0, tl.minimum(p, rope_max_len - 1))
    pair_offs = tl.arange(0, 32)
    f_base = freqs_ri_ptr + safe_p * 64 + pair_offs * 2
    cos_v = tl.load(f_base)
    sin_v = tl.load(f_base + 1)

    h_offs = pid_hb * HEADS_PER_CTA + tl.arange(0, HEADS_PER_CTA).to(tl.int64)
    in_base = q_raw_ptr + pid_t * q_raw_stride_t + h_offs[:, None] * 512
    out_base = q_rot_out_ptr + (pid_t * 64 + h_offs[:, None]) * 512

    d256 = tl.arange(0, 256)
    d128 = 256 + tl.arange(0, 128)
    d64_a = 384 + tl.arange(0, 64)
    d64_b = 448 + tl.arange(0, 64)

    q0 = tl.load(in_base + d256[None, :]).to(tl.float32)
    q1 = tl.load(in_base + d128[None, :]).to(tl.float32)
    q2 = tl.load(in_base + d64_a[None, :]).to(tl.float32)
    q3 = tl.load(in_base + d64_b[None, :]).to(tl.float32)

    ss = (
        tl.sum(q0 * q0, axis=1)
        + tl.sum(q1 * q1, axis=1)
        + tl.sum(q2 * q2, axis=1)
        + tl.sum(q3 * q3, axis=1)
    )
    rstd = tl.rsqrt(ss * (1.0 / 512.0) + norm_eps)[:, None]

    tl.store(out_base + d256[None, :], (q0 * rstd).to(tl.bfloat16))
    tl.store(out_base + d128[None, :], (q1 * rstd).to(tl.bfloat16))
    tl.store(out_base + d64_a[None, :], (q2 * rstd).to(tl.bfloat16))

    q3_bf = (q3 * rstd).to(tl.bfloat16).to(tl.float32)
    even, odd = tl.split(tl.reshape(q3_bf, (HEADS_PER_CTA, 32, 2)))
    rot_e = (even * cos_v[None, :] - odd * sin_v[None, :]).to(tl.bfloat16)
    rot_o = (odd * cos_v[None, :] + even * sin_v[None, :]).to(tl.bfloat16)
    tl.store(out_base + d64_b[None, :], tl.interleave(rot_e, rot_o))


def ernie_h_q_norm_rope_triton(
    q_raw: torch.Tensor,
    pos_i32: torch.Tensor,
    freqs_ri: torch.Tensor,
    norm_eps: float = 1e-6,
) -> torch.Tensor:
    """Triton implementation of ERNIE-5.5 H-layer Q RMSNorm + tail-64 forward RoPE."""
    num_tokens = int(q_raw.shape[0])
    q_rot = torch.empty(
        (num_tokens, 64, 512), dtype=torch.bfloat16, device=q_raw.device
    )
    if num_tokens == 0:
        return q_rot
    q_stride_t = int(q_raw.stride(0))
    rope_len = int(freqs_ri.shape[0])
    q_heads_per_cta = 4 if num_tokens <= 128 else 8
    _ernie_h_attn_q_norm_rope_kernel[(num_tokens, 64 // q_heads_per_cta)](
        q_raw,
        pos_i32,
        freqs_ri,
        q_rot,
        num_tokens,
        q_stride_t,
        rope_len,
        norm_eps,
        HEADS_PER_CTA=q_heads_per_cta,
        num_warps=4,
    )
    return q_rot


def ernie_h_q_norm_rope(
    q_raw: torch.Tensor,
    pos_i32: torch.Tensor,
    freqs_ri: torch.Tensor,
    norm_eps: float = 1e-6,
) -> torch.Tensor:
    """Fused ERNIE-5.5 H-layer Q RMSNorm (D=512, weightless) + tail-64 forward RoPE."""
    if _CPP_H_Q_NORM_ROPE is not None:
        cpp_res = _CPP_H_Q_NORM_ROPE(q_raw, pos_i32, freqs_ri, float(norm_eps))
        if cpp_res is not None:
            return cpp_res
    return ernie_h_q_norm_rope_triton(q_raw, pos_i32, freqs_ri, norm_eps)


@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "kv_raw_stride_t",
        "comp_raw_stride_t",
        "kv_rot_out_stride_t",
        "state_out_stride_t",
        "rope_max_len",
        "swa_bt_stride_b",
        "swa_mb",
        "swa_tpb",
        "swa_eb",
        "swa_blk_stride_bf16",
        "state_bt_stride_b",
        "state_mb",
        "state_tpb",
        "state_eb",
        "state_blk_stride_f32",
    ]
)
def _ernie_h_attn_kv_state_write_kernel(
    kv_raw_ptr,
    kv_norm_w_ptr,
    comp_raw_ptr,
    comp_ape_ptr,
    pos_ptr,
    doc_ids_ptr,
    req_seq_end_ptr,
    freqs_ri_ptr,
    kv_rot_out_ptr,
    state_out_ptr,
    swa_pool_bf16_ptr,
    swa_bt_ptr,
    state_pool_f32_ptr,
    state_bt_ptr,
    num_tokens,
    kv_raw_stride_t,
    comp_raw_stride_t,
    kv_rot_out_stride_t,
    state_out_stride_t,
    rope_max_len,
    swa_bt_stride_b,
    swa_mb,
    swa_tpb,
    swa_eb,
    swa_blk_stride_bf16,
    state_bt_stride_b,
    state_mb,
    state_tpb,
    state_eb,
    state_blk_stride_f32,
    norm_eps,
    WRITE_POOLS_DIRECT: tl.constexpr,
    EMIT_STATE_OUT: tl.constexpr,
    HAS_COMP: tl.constexpr = True,
    KV_IS_NVFP4: tl.constexpr = False,
):
    pid_t = tl.program_id(0).to(tl.int64)
    if pid_t >= num_tokens:
        return

    d_offs = tl.arange(0, 512)
    kv_f32 = tl.load(kv_raw_ptr + pid_t * kv_raw_stride_t + d_offs).to(tl.float32)
    kv_w_f32 = tl.load(kv_norm_w_ptr + d_offs).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(kv_f32 * kv_f32, axis=0) * (1.0 / 512.0) + norm_eps)
    kv_normed_bf16 = (kv_f32 * rstd * kv_w_f32).to(tl.bfloat16)

    p = tl.load(pos_ptr + pid_t).to(tl.int64)
    safe_p = tl.maximum(0, tl.minimum(p, rope_max_len - 1))
    even, odd = tl.split(tl.reshape(kv_normed_bf16.to(tl.float32), (256, 2)))
    p256 = tl.arange(0, 256)
    is_rope = p256 >= 224
    rp = tl.maximum(p256 - 224, 0)
    cos_v = tl.load(freqs_ri_ptr + safe_p * 64 + rp * 2, mask=is_rope, other=1.0)
    sin_v = tl.load(freqs_ri_ptr + safe_p * 64 + rp * 2 + 1, mask=is_rope, other=0.0)
    rot_e = tl.where(
        is_rope, (even * cos_v - odd * sin_v).to(tl.bfloat16), even.to(tl.bfloat16)
    )
    rot_o = tl.where(
        is_rope, (odd * cos_v + even * sin_v).to(tl.bfloat16), odd.to(tl.bfloat16)
    )
    kv_rot = tl.interleave(rot_e, rot_o)
    tl.store(kv_rot_out_ptr + pid_t * kv_rot_out_stride_t + d_offs, kv_rot)

    if HAS_COMP:
        comp_base = comp_raw_ptr + pid_t * comp_raw_stride_t
        c_val = tl.load(comp_base + d_offs).to(tl.float32)
        c_gate = tl.load(comp_base + 512 + d_offs).to(tl.float32)
        ape_idx = tl.maximum(p, 0) % 128
        ape = tl.load(comp_ape_ptr + ape_idx * 512 + d_offs).to(tl.float32)
        c_score = c_gate + ape

        if EMIT_STATE_OUT:
            st_out = state_out_ptr + pid_t * state_out_stride_t
            tl.store(st_out + d_offs, c_val)
            tl.store(st_out + 512 + d_offs, c_score)

    if WRITE_POOLS_DIRECT:
        if p < 0:
            return
        doc_id = tl.load(doc_ids_ptr + pid_t).to(tl.int64)
        seq_end = tl.load(req_seq_end_ptr + doc_id).to(tl.int64)
        if seq_end <= 0 or p >= seq_end:
            return

        swa_col = p // swa_tpb
        if swa_col < swa_mb:
            swa_blk = tl.load(swa_bt_ptr + doc_id * swa_bt_stride_b + swa_col).to(
                tl.int64
            )
            if swa_blk > 0:
                _h_kv_store_row(
                    kv_rot,
                    swa_pool_bf16_ptr,
                    swa_blk,
                    swa_blk_stride_bf16,
                    p % swa_eb,
                    KV_IS_NVFP4,
                )

        if HAS_COMP and state_mb > 0:
            st_col = (p // state_tpb) % state_mb
            st_blk = tl.load(state_bt_ptr + doc_id * state_bt_stride_b + st_col).to(
                tl.int64
            )
            if st_blk > 0:
                st_ent = p % state_eb
                st_dst = (
                    state_pool_f32_ptr + st_blk * state_blk_stride_f32 + st_ent * 1024
                )
                tl.store(st_dst + d_offs, c_val)
                tl.store(st_dst + 512 + d_offs, c_score)


@triton.jit
def _pool_slice_d64_k128(st_blk_base, blk_start, state_eb, col_base: tl.constexpr):
    d64 = col_base + tl.arange(0, 64)
    k128 = tl.arange(0, 128).to(tl.int64)
    ent_k = (blk_start + k128) % state_eb
    row_ptrs = st_blk_base + ent_k[:, None] * 1024
    vals = tl.load(row_ptrs + d64[None, :])
    scores = tl.load(row_ptrs + 512 + d64[None, :])
    m = tl.max(scores, axis=0)
    probs = tl.exp(scores - m[None, :])
    return (tl.sum(vals * probs, axis=0) / tl.sum(probs, axis=0)).to(tl.bfloat16)


@triton.jit(
    do_not_specialize=[
        "batch_size",
        "rope_max_len",
        "state_bt_stride_b",
        "state_mb",
        "state_tpb",
        "state_eb",
        "state_blk_stride_f32",
        "hca_bt_stride_b",
        "hca_mb",
        "hca_tpb",
        "hca_eb",
        "hca_blk_stride_bf16",
    ]
)
def _ernie_h_attn_comp_pool_write_kernel(
    req_prefix_ptr,
    req_seq_end_ptr,
    comp_norm_w_ptr,
    freqs_ri_ptr,
    state_pool_f32_ptr,
    state_bt_ptr,
    hca_pool_bf16_ptr,
    hca_bt_ptr,
    batch_size,
    rope_max_len,
    state_bt_stride_b,
    state_mb,
    state_tpb,
    state_eb,
    state_blk_stride_f32,
    hca_bt_stride_b,
    hca_mb,
    hca_tpb,
    hca_eb,
    hca_blk_stride_bf16,
    norm_eps,
    KV_IS_NVFP4: tl.constexpr = False,
):
    b = tl.program_id(0).to(tl.int64)
    if b >= batch_size:
        return

    seq_end = tl.load(req_seq_end_ptr + b).to(tl.int64)
    if seq_end <= 0:
        return
    p_start = tl.load(req_prefix_ptr + b).to(tl.int64)
    j0 = p_start // 128
    j1 = seq_end // 128
    if j1 <= j0:
        return

    blk_start = j0 * 128
    hca_col = blk_start // hca_tpb
    if hca_col < 0 or hca_col >= hca_mb or state_mb <= 0:
        return
    hca_blk = tl.load(hca_bt_ptr + b * hca_bt_stride_b + hca_col).to(tl.int64)
    if hca_blk <= 0:
        return

    st_col = (blk_start // state_tpb) % state_mb
    st_blk = tl.load(state_bt_ptr + b * state_bt_stride_b + st_col).to(tl.int64)
    if st_blk <= 0:
        return

    st_blk_base = state_pool_f32_ptr + st_blk * state_blk_stride_f32
    p0 = _pool_slice_d64_k128(st_blk_base, blk_start, state_eb, 0).to(tl.float32)
    p1 = _pool_slice_d64_k128(st_blk_base, blk_start, state_eb, 64).to(tl.float32)
    p2 = _pool_slice_d64_k128(st_blk_base, blk_start, state_eb, 128).to(tl.float32)
    p3 = _pool_slice_d64_k128(st_blk_base, blk_start, state_eb, 192).to(tl.float32)
    p4 = _pool_slice_d64_k128(st_blk_base, blk_start, state_eb, 256).to(tl.float32)
    p5 = _pool_slice_d64_k128(st_blk_base, blk_start, state_eb, 320).to(tl.float32)
    p6 = _pool_slice_d64_k128(st_blk_base, blk_start, state_eb, 384).to(tl.float32)
    p7 = _pool_slice_d64_k128(st_blk_base, blk_start, state_eb, 448).to(tl.float32)

    sum_sq = (
        tl.sum(p0 * p0, axis=0)
        + tl.sum(p1 * p1, axis=0)
        + tl.sum(p2 * p2, axis=0)
        + tl.sum(p3 * p3, axis=0)
        + tl.sum(p4 * p4, axis=0)
        + tl.sum(p5 * p5, axis=0)
        + tl.sum(p6 * p6, axis=0)
        + tl.sum(p7 * p7, axis=0)
    )
    rstd = tl.rsqrt(sum_sq * (1.0 / 512.0) + norm_eps)

    d64 = tl.arange(0, 64)
    hca_ratio = hca_tpb // hca_eb
    hca_ent = (blk_start % hca_tpb) // hca_ratio

    _h_kv_store_64(
        (p0 * rstd * tl.load(comp_norm_w_ptr + d64).to(tl.float32)).to(tl.bfloat16),
        hca_pool_bf16_ptr,
        hca_blk,
        hca_blk_stride_bf16,
        hca_ent,
        0,
        KV_IS_NVFP4,
    )
    _h_kv_store_64(
        (p1 * rstd * tl.load(comp_norm_w_ptr + 64 + d64).to(tl.float32)).to(
            tl.bfloat16
        ),
        hca_pool_bf16_ptr,
        hca_blk,
        hca_blk_stride_bf16,
        hca_ent,
        1,
        KV_IS_NVFP4,
    )
    _h_kv_store_64(
        (p2 * rstd * tl.load(comp_norm_w_ptr + 128 + d64).to(tl.float32)).to(
            tl.bfloat16
        ),
        hca_pool_bf16_ptr,
        hca_blk,
        hca_blk_stride_bf16,
        hca_ent,
        2,
        KV_IS_NVFP4,
    )
    _h_kv_store_64(
        (p3 * rstd * tl.load(comp_norm_w_ptr + 192 + d64).to(tl.float32)).to(
            tl.bfloat16
        ),
        hca_pool_bf16_ptr,
        hca_blk,
        hca_blk_stride_bf16,
        hca_ent,
        3,
        KV_IS_NVFP4,
    )
    _h_kv_store_64(
        (p4 * rstd * tl.load(comp_norm_w_ptr + 256 + d64).to(tl.float32)).to(
            tl.bfloat16
        ),
        hca_pool_bf16_ptr,
        hca_blk,
        hca_blk_stride_bf16,
        hca_ent,
        4,
        KV_IS_NVFP4,
    )
    _h_kv_store_64(
        (p5 * rstd * tl.load(comp_norm_w_ptr + 320 + d64).to(tl.float32)).to(
            tl.bfloat16
        ),
        hca_pool_bf16_ptr,
        hca_blk,
        hca_blk_stride_bf16,
        hca_ent,
        5,
        KV_IS_NVFP4,
    )
    _h_kv_store_64(
        (p6 * rstd * tl.load(comp_norm_w_ptr + 384 + d64).to(tl.float32)).to(
            tl.bfloat16
        ),
        hca_pool_bf16_ptr,
        hca_blk,
        hca_blk_stride_bf16,
        hca_ent,
        6,
        KV_IS_NVFP4,
    )

    n7 = (p7 * rstd * tl.load(comp_norm_w_ptr + 448 + d64).to(tl.float32)).to(
        tl.bfloat16
    )
    safe_start = tl.maximum(0, tl.minimum(blk_start, rope_max_len - 1))
    even, odd = tl.split(tl.reshape(n7.to(tl.float32), (32, 2)))
    rp = tl.arange(0, 32)
    cos_v = tl.load(freqs_ri_ptr + safe_start * 64 + rp * 2)
    sin_v = tl.load(freqs_ri_ptr + safe_start * 64 + rp * 2 + 1)
    n7_rot = tl.interleave(
        (even * cos_v - odd * sin_v).to(tl.bfloat16),
        (odd * cos_v + even * sin_v).to(tl.bfloat16),
    )
    _h_kv_store_64(
        n7_rot, hca_pool_bf16_ptr, hca_blk, hca_blk_stride_bf16, hca_ent, 7, KV_IS_NVFP4
    )


@triton.jit(
    do_not_specialize=[
        "batch_size",
        "max_new_blocks",
        "state_new_stride_t",
        "rope_max_len",
        "state_bt_stride_b",
        "state_mb",
        "state_tpb",
        "state_eb",
        "state_blk_stride_f32",
        "hca_bt_stride_b",
        "hca_mb",
        "hca_tpb",
        "hca_eb",
        "hca_blk_stride_bf16",
    ]
)
def _ernie_h_attn_comp_pool_chunk_kernel(
    req_start_q_ptr,
    req_prefix_ptr,
    req_seq_end_ptr,
    state_new_ptr,
    comp_norm_w_ptr,
    freqs_ri_ptr,
    state_pool_f32_ptr,
    state_bt_ptr,
    hca_pool_bf16_ptr,
    hca_bt_ptr,
    batch_size,
    max_new_blocks,
    state_new_stride_t,
    rope_max_len,
    state_bt_stride_b,
    state_mb,
    state_tpb,
    state_eb,
    state_blk_stride_f32,
    hca_bt_stride_b,
    hca_mb,
    hca_tpb,
    hca_eb,
    hca_blk_stride_bf16,
    norm_eps,
    KV_IS_NVFP4: tl.constexpr = False,
):
    jb = tl.program_id(0).to(tl.int64)
    b = tl.program_id(1).to(tl.int64)
    if b >= batch_size or jb >= max_new_blocks:
        return

    seq_end = tl.load(req_seq_end_ptr + b).to(tl.int64)
    if seq_end <= 0:
        return
    p_start = tl.load(req_prefix_ptr + b).to(tl.int64)
    j = (p_start // 128) + jb
    if j >= (seq_end // 128):
        return

    blk_start = j * 128
    hca_col = blk_start // hca_tpb
    if hca_col < 0 or hca_col >= hca_mb:
        return
    hca_blk = tl.load(hca_bt_ptr + b * hca_bt_stride_b + hca_col).to(tl.int64)
    if hca_blk <= 0:
        return

    start_q = tl.load(req_start_q_ptr + b).to(tl.int64)
    has_prev = blk_start < p_start
    if has_prev and state_mb > 0:
        st_col = (blk_start // state_tpb) % state_mb
        st_blk = tl.load(state_bt_ptr + b * state_bt_stride_b + st_col).to(tl.int64)
    else:
        st_blk = tl.zeros((), dtype=tl.int64)

    d_offs = tl.arange(0, 512)
    m_i = tl.full((512,), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((512,), dtype=tl.float32)
    acc = tl.zeros((512,), dtype=tl.float32)

    k16 = tl.arange(0, 16).to(tl.int64)
    for k_base in tl.static_range(0, 128, 16):
        pos_k = blk_start + k_base + k16
        from_new = pos_k >= p_start
        new_rows = start_q + tl.maximum(pos_k - p_start, 0)
        new_ptrs = state_new_ptr + new_rows[:, None] * state_new_stride_t

        vals_new = tl.load(
            new_ptrs + d_offs[None, :], mask=from_new[:, None], other=0.0
        )
        scores_new = tl.load(
            new_ptrs + 512 + d_offs[None, :], mask=from_new[:, None], other=0.0
        )

        if has_prev and st_blk > 0:
            ent_k = pos_k % state_eb
            prev_ptrs = (
                state_pool_f32_ptr
                + st_blk * state_blk_stride_f32
                + ent_k[:, None] * 1024
            )
            prev_mask = ~from_new[:, None]
            vals_prev = tl.load(prev_ptrs + d_offs[None, :], mask=prev_mask, other=0.0)
            scores_prev = tl.load(
                prev_ptrs + 512 + d_offs[None, :], mask=prev_mask, other=0.0
            )
            vals = tl.where(from_new[:, None], vals_new, vals_prev)
            scores = tl.where(from_new[:, None], scores_new, scores_prev)
        else:
            vals = vals_new
            scores = scores_new

        m_blk = tl.max(scores, axis=0)
        m_new = tl.maximum(m_i, m_blk)
        alpha = tl.exp(m_i - m_new)
        probs = tl.exp(scores - m_new[None, :])
        l_i = l_i * alpha + tl.sum(probs, axis=0)
        acc = acc * alpha + tl.sum(vals * probs, axis=0)
        m_i = m_new

    pooled_bf16 = (acc / l_i).to(tl.bfloat16)
    pf = pooled_bf16.to(tl.float32)
    w_f32 = tl.load(comp_norm_w_ptr + d_offs).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(pf * pf, axis=0) * (1.0 / 512.0) + norm_eps)
    normed_bf16 = (pf * rstd * w_f32).to(tl.bfloat16)

    safe_start = tl.maximum(0, tl.minimum(blk_start, rope_max_len - 1))
    even, odd = tl.split(tl.reshape(normed_bf16.to(tl.float32), (256, 2)))
    p256 = tl.arange(0, 256)
    is_rope = p256 >= 224
    rp = tl.maximum(p256 - 224, 0)
    cos_v = tl.load(freqs_ri_ptr + safe_start * 64 + rp * 2, mask=is_rope, other=1.0)
    sin_v = tl.load(
        freqs_ri_ptr + safe_start * 64 + rp * 2 + 1, mask=is_rope, other=0.0
    )
    rot_e = tl.where(
        is_rope, (even * cos_v - odd * sin_v).to(tl.bfloat16), even.to(tl.bfloat16)
    )
    rot_o = tl.where(
        is_rope, (odd * cos_v + even * sin_v).to(tl.bfloat16), odd.to(tl.bfloat16)
    )
    out_row = tl.interleave(rot_e, rot_o)

    hca_ratio = hca_tpb // hca_eb
    _h_kv_store_row(
        out_row,
        hca_pool_bf16_ptr,
        hca_blk,
        hca_blk_stride_bf16,
        (blk_start % hca_tpb) // hca_ratio,
        KV_IS_NVFP4,
    )


@triton.jit(
    do_not_specialize=[
        "batch_size",
        "max_rows",
        "h_win_cap",
        "h_req_kv_stride",
        "kv_rot_stride_t",
        "swa_bt_stride_b",
        "swa_mb",
        "swa_tpb",
        "swa_eb",
        "swa_blk_stride_bf16",
        "hca_bt_stride_b",
        "hca_mb",
        "hca_tpb",
        "hca_eb",
        "hca_blk_stride_bf16",
    ]
)
def _ernie_h_attn_kv_gather_kernel(
    req_start_q_ptr,
    req_len_q_ptr,
    req_prefix_ptr,
    req_seq_end_ptr,
    req_h_tok_base_ptr,
    req_h_blk_base_ptr,
    kv_rot_ptr,
    swa_pool_bf16_ptr,
    swa_bt_ptr,
    hca_pool_bf16_ptr,
    hca_bt_ptr,
    kv_table_out_ptr,
    batch_size,
    max_rows,
    h_win_cap,
    h_req_kv_stride,
    kv_rot_stride_t,
    swa_bt_stride_b,
    swa_mb,
    swa_tpb,
    swa_eb,
    swa_blk_stride_bf16,
    hca_bt_stride_b,
    hca_mb,
    hca_tpb,
    hca_eb,
    hca_blk_stride_bf16,
    IS_FIXED_STRIDE: tl.constexpr,
    ROWS_PER_CTA: tl.constexpr = 1,
    HAS_COMP: tl.constexpr = True,
    KV_IS_NVFP4: tl.constexpr = False,
):
    rb = tl.program_id(0).to(tl.int64)
    b = tl.program_id(1).to(tl.int64)
    r0 = rb * ROWS_PER_CTA
    if b >= batch_size or r0 >= max_rows:
        return

    seq_end = tl.load(req_seq_end_ptr + b).to(tl.int64)
    if seq_end <= 0:
        return

    len_q = tl.load(req_len_q_ptr + b).to(tl.int64)
    p_start = tl.load(req_prefix_ptr + b).to(tl.int64)
    n_tail = tl.minimum(p_start, 127)
    n_tok = n_tail + len_q
    if HAS_COMP:
        n_blk = seq_end // 128
        if IS_FIXED_STRIDE:
            max_blk_avail = h_req_kv_stride - h_win_cap
            n_blk = tl.minimum(n_blk, max_blk_avail)
    else:
        n_blk = tl.zeros((), dtype=tl.int64)

    total_r = n_tok + n_blk
    if r0 >= total_r:
        return

    if IS_FIXED_STRIDE:
        tok_base = b * h_req_kv_stride
        blk_base = tok_base + h_win_cap
    else:
        tok_base = tl.load(req_h_tok_base_ptr + b).to(tl.int64)
        blk_base = tl.load(req_h_blk_base_ptr + b).to(tl.int64)
    start_q = tl.load(req_start_q_ptr + b).to(tl.int64)
    hca_ratio = (hca_tpb // hca_eb) if HAS_COMP else 1

    d_offs = tl.arange(0, 512)
    for dr in tl.static_range(ROWS_PER_CTA):
        r = r0 + dr
        if r < total_r and r < max_rows:
            if r < n_tail:
                pos_s = (p_start - n_tail) + r
                col = pos_s // swa_tpb
                swa_blk = (
                    tl.load(swa_bt_ptr + b * swa_bt_stride_b + col).to(tl.int64)
                    if (col >= 0 and col < swa_mb)
                    else tl.zeros((), dtype=tl.int64)
                )
                if swa_blk > 0:
                    row_val = _h_kv_load_row(
                        swa_pool_bf16_ptr,
                        swa_blk,
                        swa_blk_stride_bf16,
                        pos_s % swa_eb,
                        KV_IS_NVFP4,
                    )
                else:
                    row_val = tl.zeros((512,), dtype=tl.bfloat16)
                tl.store(kv_table_out_ptr + (tok_base + r) * 512 + d_offs, row_val)
            elif r < n_tok:
                row_val = tl.load(
                    kv_rot_ptr + (start_q + (r - n_tail)) * kv_rot_stride_t + d_offs
                )
                tl.store(kv_table_out_ptr + (tok_base + r) * 512 + d_offs, row_val)
            elif HAS_COMP:
                j = r - n_tok
                blk_pos = j * 128
                col = blk_pos // hca_tpb
                hca_blk = (
                    tl.load(hca_bt_ptr + b * hca_bt_stride_b + col).to(tl.int64)
                    if (col >= 0 and col < hca_mb)
                    else tl.zeros((), dtype=tl.int64)
                )
                if hca_blk > 0:
                    row_val = _h_kv_load_row(
                        hca_pool_bf16_ptr,
                        hca_blk,
                        hca_blk_stride_bf16,
                        (blk_pos % hca_tpb) // hca_ratio,
                        KV_IS_NVFP4,
                    )
                else:
                    row_val = tl.zeros((512,), dtype=tl.bfloat16)
                tl.store(kv_table_out_ptr + (blk_base + j) * 512 + d_offs, row_val)


def _ernie_h_kv_state_write(
    kv_raw: torch.Tensor,
    kv_norm_w: torch.Tensor,
    comp_raw: torch.Tensor,
    comp_ape_f32: torch.Tensor,
    pos_ids: torch.Tensor,
    doc_ids: torch.Tensor,
    req_seq_end: torch.Tensor,
    freqs_ri: torch.Tensor,
    kv_rot_out: torch.Tensor,
    state_out: torch.Tensor,
    swa_pool_bf16: torch.Tensor,
    swa_bt: torch.Tensor,
    state_pool_f32: torch.Tensor,
    state_bt: torch.Tensor,
    num_tokens: int,
    rope_max_len: int,
    swa_mb: int,
    swa_tpb: int,
    swa_eb: int,
    swa_blk_stride_bf16: int,
    state_mb: int,
    state_tpb: int,
    state_eb: int,
    state_blk_stride_f32: int,
    norm_eps: float,
    *,
    write_pools_direct: bool,
    emit_state_out: bool,
    has_comp: bool,
) -> None:
    if num_tokens <= 0:
        return
    # Prefill writes directly to workspace tensors (write_pools_direct=False) via C++ AOT;
    # decode writes to paged KV pools (write_pools_direct=True) via Triton for bit-exact parity
    # and better decode throughput at small token counts.
    kv_is_nvfp4 = swa_pool_bf16.dtype == torch.uint8
    if (
        not write_pools_direct
        and not kv_is_nvfp4
        and _CPP_H_KV_STATE_WRITE is not None
        and _CPP_H_KV_STATE_WRITE(
            kv_raw,
            kv_norm_w,
            comp_raw,
            comp_ape_f32,
            pos_ids,
            doc_ids,
            req_seq_end,
            freqs_ri,
            kv_rot_out,
            state_out,
            swa_pool_bf16,
            swa_bt,
            state_pool_f32,
            state_bt,
            int(rope_max_len),
            int(swa_tpb),
            int(swa_eb),
            int(swa_blk_stride_bf16),
            int(state_tpb),
            int(state_eb),
            int(state_blk_stride_f32),
            float(norm_eps),
            bool(has_comp),
            bool(emit_state_out),
            bool(write_pools_direct),
        )
    ):
        return
    _ernie_h_attn_kv_state_write_kernel[(num_tokens,)](
        kv_raw,
        kv_norm_w,
        comp_raw,
        comp_ape_f32,
        pos_ids,
        doc_ids,
        req_seq_end,
        freqs_ri,
        kv_rot_out,
        state_out,
        swa_pool_bf16,
        swa_bt,
        state_pool_f32,
        state_bt,
        num_tokens,
        kv_raw.stride(0),
        comp_raw.stride(0) if has_comp else 0,
        kv_rot_out.stride(0),
        state_out.stride(0) if emit_state_out else 1024,
        int(rope_max_len),
        int(swa_bt.stride(0)) if write_pools_direct else 0,
        int(swa_mb),
        int(swa_tpb),
        int(swa_eb),
        int(swa_blk_stride_bf16),
        int(state_bt.stride(0)) if (write_pools_direct and has_comp) else 0,
        int(state_mb),
        int(state_tpb),
        int(state_eb),
        int(state_blk_stride_f32),
        norm_eps,
        WRITE_POOLS_DIRECT=write_pools_direct,
        EMIT_STATE_OUT=emit_state_out,
        HAS_COMP=has_comp,
        KV_IS_NVFP4=kv_is_nvfp4,
        num_warps=4,
    )


def _ernie_h_kv_gather(
    req_start_q: torch.Tensor,
    req_len_q: torch.Tensor,
    req_prefix: torch.Tensor,
    req_seq_end: torch.Tensor,
    req_h_tok_base: torch.Tensor,
    req_h_blk_base: torch.Tensor,
    kv_write_src: torch.Tensor,
    swa_pool_bf16: torch.Tensor,
    swa_bt: torch.Tensor,
    hca_pool_bf16: torch.Tensor,
    hca_bt: torch.Tensor,
    kv_table: torch.Tensor,
    batch_size: int,
    max_rows: int,
    h_win_cap: int,
    h_req_kv_stride: int,
    swa_tpb: int,
    swa_eb: int,
    swa_blk_stride_bf16: int,
    hca_tpb: int,
    hca_eb: int,
    hca_blk_stride_bf16: int,
    *,
    is_fixed_stride: bool,
    has_comp: bool,
) -> None:
    if batch_size <= 0 or max_rows <= 0:
        return
    kv_is_nvfp4 = swa_pool_bf16.dtype == torch.uint8
    if (
        (not kv_is_nvfp4)
        and _CPP_H_KV_GATHER is not None
        and _CPP_H_KV_GATHER(
            swa_pool_bf16,
            swa_bt,
            hca_pool_bf16,
            hca_bt,
            kv_write_src,
            req_start_q,
            req_len_q,
            req_prefix,
            req_seq_end,
            req_h_tok_base,
            req_h_blk_base,
            kv_table,
            int(batch_size),
            int(max_rows),
            int(swa_tpb),
            int(swa_eb),
            int(swa_blk_stride_bf16),
            int(hca_tpb),
            int(hca_eb),
            int(hca_blk_stride_bf16),
            int(h_win_cap),
            int(h_req_kv_stride),
            bool(has_comp),
            bool(is_fixed_stride),
        )
    ):
        return
    rows_per_cta = 4 if (batch_size * max_rows) > 8192 else 1
    _ernie_h_attn_kv_gather_kernel[(triton.cdiv(max_rows, rows_per_cta), batch_size)](
        req_start_q,
        req_len_q,
        req_prefix,
        req_seq_end,
        req_h_tok_base,
        req_h_blk_base,
        kv_write_src,
        swa_pool_bf16,
        swa_bt,
        hca_pool_bf16,
        hca_bt,
        kv_table,
        batch_size,
        max_rows,
        h_win_cap,
        h_req_kv_stride,
        kv_write_src.stride(0),
        swa_bt.stride(0),
        int(swa_bt.shape[1]),
        swa_tpb,
        swa_eb,
        swa_blk_stride_bf16,
        hca_bt.stride(0) if has_comp else 0,
        int(hca_bt.shape[1]) if has_comp else 0,
        hca_tpb,
        hca_eb,
        hca_blk_stride_bf16,
        IS_FIXED_STRIDE=is_fixed_stride,
        ROWS_PER_CTA=rows_per_cta,
        HAS_COMP=has_comp,
        KV_IS_NVFP4=kv_is_nvfp4,
        num_warps=2,
    )


@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "kv_rot_stride_t",
        "state_new_stride_t",
        "swa_bt_stride_b",
        "swa_mb",
        "swa_tpb",
        "swa_eb",
        "swa_blk_stride_bf16",
        "state_bt_stride_b",
        "state_mb",
        "state_tpb",
        "state_eb",
        "state_blk_stride_f32",
    ]
)
def _ernie_h_attn_ring_persist_kernel(
    pos_ptr,
    doc_ids_ptr,
    req_seq_end_ptr,
    kv_rot_ptr,
    state_new_ptr,
    swa_pool_bf16_ptr,
    swa_bt_ptr,
    state_pool_f32_ptr,
    state_bt_ptr,
    num_tokens,
    kv_rot_stride_t,
    state_new_stride_t,
    swa_bt_stride_b,
    swa_mb,
    swa_tpb,
    swa_eb,
    swa_blk_stride_bf16,
    state_bt_stride_b,
    state_mb,
    state_tpb,
    state_eb,
    state_blk_stride_f32,
    PERSIST_STATE_RING_SURVIVORS: tl.constexpr,
    HAS_COMP: tl.constexpr = True,
    KV_IS_NVFP4: tl.constexpr = False,
):
    pid_t = tl.program_id(0).to(tl.int64)
    if pid_t >= num_tokens:
        return

    p = tl.load(pos_ptr + pid_t).to(tl.int64)
    if p < 0:
        return
    doc_id = tl.load(doc_ids_ptr + pid_t).to(tl.int64)
    seq_end = tl.load(req_seq_end_ptr + doc_id).to(tl.int64)
    if seq_end <= 0 or p >= seq_end:
        return

    d_offs = tl.arange(0, 512)

    # SWA ring write: retained tail (pos >= seq_end - 127) OR per-block ring survivors where allocated
    swa_eff_end = tl.minimum(((p // swa_tpb) + 1) * swa_tpb, seq_end)
    swa_keep = (p >= (seq_end - 127)) | ((p + swa_eb) >= swa_eff_end)
    if swa_keep:
        swa_col = p // swa_tpb
        if swa_col < swa_mb:
            swa_blk = tl.load(swa_bt_ptr + doc_id * swa_bt_stride_b + swa_col).to(
                tl.int64
            )
            if swa_blk > 0:
                kv_val = tl.load(kv_rot_ptr + pid_t * kv_rot_stride_t + d_offs)
                _h_kv_store_row(
                    kv_val,
                    swa_pool_bf16_ptr,
                    swa_blk,
                    swa_blk_stride_bf16,
                    p % swa_eb,
                    KV_IS_NVFP4,
                )

    if HAS_COMP:
        # HCA state ring write: trailing partial interval (plus ring survivors on speculative target verify)
        st_need = p >= ((seq_end // 128) * 128)
        if PERSIST_STATE_RING_SURVIVORS:
            st_eff_end = tl.minimum(((p // state_tpb) + 1) * state_tpb, seq_end)
            st_keep = st_need | ((p + state_eb) >= st_eff_end)
        else:
            st_keep = st_need

        if st_keep and state_mb > 0:
            st_col = (p // state_tpb) % state_mb
            st_blk = tl.load(state_bt_ptr + doc_id * state_bt_stride_b + st_col).to(
                tl.int64
            )
            if st_blk > 0:
                st_ent = p % state_eb
                st_src = state_new_ptr + pid_t * state_new_stride_t
                st_dst = (
                    state_pool_f32_ptr + st_blk * state_blk_stride_f32 + st_ent * 1024
                )
                tl.store(st_dst + d_offs, tl.load(st_src + d_offs))
                tl.store(st_dst + 512 + d_offs, tl.load(st_src + 512 + d_offs))


@triton.jit(
    do_not_specialize=[
        "kv_rot_stride_t",
        "state_new_stride_t",
        "swa_blk_stride_bf16",
        "state_blk_stride_f32",
    ]
)
def _ernie_h_attn_ring_persist_compact_kernel(
    counts_ptr,
    swa_items_ptr,
    st_items_ptr,
    kv_rot_ptr,
    state_new_ptr,
    swa_pool_bf16_ptr,
    state_pool_f32_ptr,
    kv_rot_stride_t,
    state_new_stride_t,
    swa_blk_stride_bf16,
    state_blk_stride_f32,
    HAS_COMP: tl.constexpr = True,
    KV_IS_NVFP4: tl.constexpr = False,
):
    pid = tl.program_id(0).to(tl.int64)
    grid_n = tl.num_programs(0).to(tl.int64)
    d_offs = tl.arange(0, 512)

    n_swa = tl.load(counts_ptr).to(tl.int64)
    idx = pid
    while idx < n_swa:
        base = swa_items_ptr + idx * 3
        tok = tl.load(base).to(tl.int64)
        swa_blk = tl.load(base + 1).to(tl.int64)
        swa_ent = tl.load(base + 2).to(tl.int64)
        kv_val = tl.load(kv_rot_ptr + tok * kv_rot_stride_t + d_offs)
        _h_kv_store_row(
            kv_val,
            swa_pool_bf16_ptr,
            swa_blk,
            swa_blk_stride_bf16,
            swa_ent,
            KV_IS_NVFP4,
        )
        idx += grid_n

    if HAS_COMP:
        n_st = tl.load(counts_ptr + 1).to(tl.int64)
        idx = pid
        while idx < n_st:
            base = st_items_ptr + idx * 3
            tok = tl.load(base).to(tl.int64)
            st_blk = tl.load(base + 1).to(tl.int64)
            st_ent = tl.load(base + 2).to(tl.int64)
            st_src = state_new_ptr + tok * state_new_stride_t
            st_dst = state_pool_f32_ptr + st_blk * state_blk_stride_f32 + st_ent * 1024
            tl.store(st_dst + d_offs, tl.load(st_src + d_offs))
            tl.store(st_dst + 512 + d_offs, tl.load(st_src + 512 + d_offs))
            idx += grid_n


@triton.jit
def _pack_bsearch_row_col(
    slot_vec,
    seg_cum_ptr,
    seg_start_ptr,
    num_segs,
    payload_slots,
    N_SLOTS: tl.constexpr,
    BSEARCH_STEPS: tl.constexpr,
):
    lo = tl.zeros((N_SLOTS,), dtype=tl.int32)
    hi = tl.full((N_SLOTS,), num_segs, dtype=tl.int32)
    for _ in tl.static_range(BSEARCH_STEPS):
        mid = (lo + hi + 1) >> 1
        mid_safe = tl.minimum(mid, num_segs)
        c_mid = tl.load(seg_cum_ptr + mid_safe).to(tl.int64)
        go_right = c_mid <= slot_vec
        lo = tl.where(go_right, mid_safe, lo)
        hi = tl.where(go_right, hi, mid_safe - 1)
    within = slot_vec - tl.load(seg_cum_ptr + lo).to(tl.int64)
    row = tl.load(seg_start_ptr + lo).to(tl.int64) + (within // payload_slots)
    col_slot = within % payload_slots
    return row, col_slot


@triton.jit
def _store_packed_512(
    val_512,
    slot_off,
    packed_ptr,
    packed_stride,
    seg_cum_ptr,
    seg_start_ptr,
    num_segs,
    payload_slots,
    N_SLOTS: tl.constexpr,
    COL_OFFSET: tl.constexpr,
    VEC_W: tl.constexpr,
    BSEARCH_STEPS: tl.constexpr,
):
    s = slot_off + tl.arange(0, N_SLOTS).to(tl.int64)
    row, col_slot = _pack_bsearch_row_col(
        s, seg_cum_ptr, seg_start_ptr, num_segs, payload_slots, N_SLOTS, BSEARCH_STEPS
    )
    lane = tl.arange(0, VEC_W).to(tl.int64)
    ptrs = (
        packed_ptr
        + row[:, None] * packed_stride
        + COL_OFFSET
        + col_slot[:, None] * VEC_W
        + lane[None, :]
    )
    tl.store(ptrs, tl.reshape(val_512, (N_SLOTS, VEC_W)))


@triton.jit
def _load_packed_512(
    slot_off,
    packed_ptr,
    packed_stride,
    seg_cum_ptr,
    seg_start_ptr,
    num_segs,
    payload_slots,
    N_SLOTS: tl.constexpr,
    COL_OFFSET: tl.constexpr,
    VEC_W: tl.constexpr,
    BSEARCH_STEPS: tl.constexpr,
):
    s = slot_off + tl.arange(0, N_SLOTS).to(tl.int64)
    row, col_slot = _pack_bsearch_row_col(
        s, seg_cum_ptr, seg_start_ptr, num_segs, payload_slots, N_SLOTS, BSEARCH_STEPS
    )
    lane = tl.arange(0, VEC_W).to(tl.int64)
    ptrs = (
        packed_ptr
        + row[:, None] * packed_stride
        + COL_OFFSET
        + col_slot[:, None] * VEC_W
        + lane[None, :]
    )
    return tl.reshape(tl.load(ptrs), (512,))


@triton.jit(
    do_not_specialize=[
        "comp_raw_stride_t",
        "packed_stride_bf16",
        "packed_stride_f32",
        "rope_max_len",
        "num_segs",
        "payload_slots",
    ]
)
def _ernie_h_cp_pre_compress_kernel(
    local_pool_items_ptr,
    comp_raw_ptr,
    comp_ape_ptr,
    comp_norm_w_ptr,
    freqs_ri_ptr,
    pos_ptr,
    packed_bf16_ptr,
    packed_f32_ptr,
    seg_cum_ptr,
    seg_start_ptr,
    comp_raw_stride_t,
    packed_stride_bf16,
    packed_stride_f32,
    rope_max_len,
    num_segs,
    payload_slots,
    norm_eps,
    BSEARCH_STEPS: tl.constexpr,
    USE_2STAGE: tl.constexpr = False,
):
    pid = tl.program_id(0).to(tl.int64)
    item_base = local_pool_items_ptr + pid * 7
    is_comp = tl.load(item_base).to(tl.int32)
    abs_blk_start = tl.load(item_base + 1).to(tl.int64)
    f_loc_start = tl.load(item_base + 2).to(tl.int64)
    f_len = tl.load(item_base + 3).to(tl.int64)
    b_loc_start = tl.load(item_base + 4).to(tl.int64)
    b_len = tl.load(item_base + 5).to(tl.int64)
    slot_off = tl.load(item_base + 6).to(tl.int64)

    cnt = f_len + b_len
    if cnt <= 0:
        return

    d_offs = tl.arange(0, 512)
    m_i = tl.full((512,), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((512,), dtype=tl.float32)
    acc = tl.zeros((512,), dtype=tl.float32)

    k16 = tl.arange(0, 16).to(tl.int64)
    if USE_2STAGE and (is_comp != 0):
        sp_offs = tl.arange(0, 8)
        m8 = tl.full((8, 512), -float("inf"), dtype=tl.float32)
        l8 = tl.zeros((8, 512), dtype=tl.float32)
        a8 = tl.zeros((8, 512), dtype=tl.float32)
        for sp in tl.static_range(8):
            t_idx = sp * 16 + k16
            in_front = t_idx < f_len
            tok_row = tl.where(
                in_front, f_loc_start + t_idx, b_loc_start + (t_idx - f_len)
            )
            c_ptrs = comp_raw_ptr + tok_row[:, None] * comp_raw_stride_t
            vals = tl.load(c_ptrs + d_offs[None, :]).to(tl.float32)
            gates = tl.load(c_ptrs + 512 + d_offs[None, :]).to(tl.float32)
            pos_k = tl.load(pos_ptr + tok_row).to(tl.int64)
            ape_idx = tl.maximum(pos_k, 0) % 128
            ape = tl.load(comp_ape_ptr + ape_idx[:, None] * 512 + d_offs[None, :]).to(
                tl.float32
            )
            scores = gates + ape
            m_sp = tl.max(scores, axis=0)
            probs = tl.exp2((scores - m_sp[None, :]) * 1.4426950408889634)
            l_sp = tl.sum(probs, axis=0)
            a_sp = tl.sum(vals * probs, axis=0)
            sp_mask = sp_offs[:, None] == sp
            m8 = tl.where(sp_mask, m_sp[None, :], m8)
            l8 = tl.where(sp_mask, l_sp[None, :], l8)
            a8 = tl.where(sp_mask, a_sp[None, :], a8)
        m_max = tl.max(m8, axis=0)
        we8 = tl.exp2((m8 - m_max[None, :]) * 1.4426950408889634)
        l_i = tl.sum(l8 * we8, axis=0)
        acc = tl.sum(a8 * we8, axis=0)
    else:
        t_base = 0
        while t_base < cnt:
            t_idx = t_base + k16
            valid = t_idx < cnt
            in_front = t_idx < f_len
            tok_row = tl.where(
                in_front, f_loc_start + t_idx, b_loc_start + (t_idx - f_len)
            )
            c_ptrs = comp_raw_ptr + tok_row[:, None] * comp_raw_stride_t
            vals = tl.load(c_ptrs + d_offs[None, :], mask=valid[:, None], other=0.0).to(
                tl.float32
            )
            gates = tl.load(
                c_ptrs + 512 + d_offs[None, :], mask=valid[:, None], other=0.0
            ).to(tl.float32)
            pos_k = tl.load(pos_ptr + tok_row, mask=valid, other=0).to(tl.int64)
            ape_idx = tl.maximum(pos_k, 0) % 128
            ape = tl.load(
                comp_ape_ptr + ape_idx[:, None] * 512 + d_offs[None, :],
                mask=valid[:, None],
                other=0.0,
            ).to(tl.float32)
            scores = tl.where(valid[:, None], gates + ape, -float("inf"))

            m_blk = tl.max(scores, axis=0)
            m_new = tl.maximum(m_i, m_blk)
            alpha = tl.where(
                m_i == -float("inf"),
                0.0,
                tl.exp(m_i - m_new),
            )
            probs = tl.where(
                valid[:, None],
                tl.exp(scores - m_new[None, :]),
                0.0,
            )
            l_i = l_i * alpha + tl.sum(probs, axis=0)
            acc = acc * alpha + tl.sum(vals * probs, axis=0)
            m_i = m_new
            t_base += 16

    if is_comp != 0:
        pooled_bf16 = (acc / l_i).to(tl.bfloat16)
        pf = pooled_bf16.to(tl.float32)
        w_f32 = tl.load(comp_norm_w_ptr + d_offs).to(tl.float32)
        rstd = tl.rsqrt(tl.sum(pf * pf, axis=0) * (1.0 / 512.0) + norm_eps)
        normed_bf16 = (pf * rstd * w_f32).to(tl.bfloat16)

        safe_start = tl.maximum(0, tl.minimum(abs_blk_start, rope_max_len - 1))
        even, odd = tl.split(tl.reshape(normed_bf16.to(tl.float32), (256, 2)))
        p256 = tl.arange(0, 256)
        is_rope = p256 >= 224
        rp = tl.maximum(p256 - 224, 0)
        cos_v = tl.load(
            freqs_ri_ptr + safe_start * 64 + rp * 2, mask=is_rope, other=1.0
        )
        sin_v = tl.load(
            freqs_ri_ptr + safe_start * 64 + rp * 2 + 1, mask=is_rope, other=0.0
        )
        rot_e = tl.where(
            is_rope, (even * cos_v - odd * sin_v).to(tl.bfloat16), even.to(tl.bfloat16)
        )
        rot_o = tl.where(
            is_rope, (odd * cos_v + even * sin_v).to(tl.bfloat16), odd.to(tl.bfloat16)
        )
        out_row = tl.interleave(rot_e, rot_o)
        _store_packed_512(
            out_row,
            slot_off,
            packed_bf16_ptr,
            packed_stride_bf16,
            seg_cum_ptr,
            seg_start_ptr,
            num_segs,
            payload_slots,
            64,
            512,
            8,
            BSEARCH_STEPS,
        )
    else:
        _store_packed_512(
            m_i,
            slot_off,
            packed_f32_ptr,
            packed_stride_f32,
            seg_cum_ptr,
            seg_start_ptr,
            num_segs,
            payload_slots,
            128,
            256,
            4,
            BSEARCH_STEPS,
        )
        _store_packed_512(
            l_i,
            slot_off + 128,
            packed_f32_ptr,
            packed_stride_f32,
            seg_cum_ptr,
            seg_start_ptr,
            num_segs,
            payload_slots,
            128,
            256,
            4,
            BSEARCH_STEPS,
        )
        _store_packed_512(
            acc,
            slot_off + 256,
            packed_f32_ptr,
            packed_stride_f32,
            seg_cum_ptr,
            seg_start_ptr,
            num_segs,
            payload_slots,
            128,
            256,
            4,
            BSEARCH_STEPS,
        )


@triton.jit(
    do_not_specialize=[
        "comp_raw_stride_t",
        "packed_stride_bf16",
        "num_segs",
        "payload_slots",
    ]
)
def _ernie_h_cp_pre_trail_kernel(
    local_trail_items_ptr,
    comp_raw_ptr,
    packed_bf16_ptr,
    seg_cum_ptr,
    seg_start_ptr,
    comp_raw_stride_t,
    packed_stride_bf16,
    num_segs,
    payload_slots,
    BSEARCH_STEPS: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    base = local_trail_items_ptr + pid * 2
    tok_row = tl.load(base).to(tl.int64)
    slot_off = tl.load(base + 1).to(tl.int64)
    d_offs = tl.arange(0, 512)
    src = comp_raw_ptr + tok_row * comp_raw_stride_t
    c_val = tl.load(src + d_offs)
    c_gate = tl.load(src + 512 + d_offs)
    _store_packed_512(
        c_val,
        slot_off,
        packed_bf16_ptr,
        packed_stride_bf16,
        seg_cum_ptr,
        seg_start_ptr,
        num_segs,
        payload_slots,
        64,
        512,
        8,
        BSEARCH_STEPS,
    )
    _store_packed_512(
        c_gate,
        slot_off + 64,
        packed_bf16_ptr,
        packed_stride_bf16,
        seg_cum_ptr,
        seg_start_ptr,
        num_segs,
        payload_slots,
        64,
        512,
        8,
        BSEARCH_STEPS,
    )


@triton.jit(
    do_not_specialize=[
        "packed_stride_bf16",
        "packed_stride_f32",
        "rope_max_len",
        "num_segs",
        "payload_slots",
        "state_bt_stride_b",
        "state_mb",
        "state_tpb",
        "state_eb",
        "state_blk_stride_f32",
        "hca_bt_stride_b",
        "hca_mb",
        "hca_tpb",
        "hca_eb",
        "hca_blk_stride_bf16",
    ]
)
def _ernie_h_cp_post_unpack_pool_kernel(
    global_pool_items_ptr,
    partial_slots_ptr,
    req_prefix_ptr,
    packed_bf16_ptr,
    packed_f32_ptr,
    seg_cum_ptr,
    seg_start_ptr,
    comp_norm_w_ptr,
    freqs_ri_ptr,
    state_pool_f32_ptr,
    state_bt_ptr,
    hca_pool_bf16_ptr,
    hca_bt_ptr,
    packed_stride_bf16,
    packed_stride_f32,
    rope_max_len,
    num_segs,
    payload_slots,
    state_bt_stride_b,
    state_mb,
    state_tpb,
    state_eb,
    state_blk_stride_f32,
    hca_bt_stride_b,
    hca_mb,
    hca_tpb,
    hca_eb,
    hca_blk_stride_bf16,
    norm_eps,
    BSEARCH_STEPS: tl.constexpr,
    KV_IS_NVFP4: tl.constexpr = False,
):
    pid = tl.program_id(0).to(tl.int64)
    item_base = global_pool_items_ptr + pid * 4
    b = tl.load(item_base).to(tl.int64)
    abs_blk_start = tl.load(item_base + 1).to(tl.int64)
    n_parts = tl.load(item_base + 2).to(tl.int64)
    part_offset = tl.load(item_base + 3).to(tl.int64)

    hca_col = abs_blk_start // hca_tpb
    if hca_col < 0 or hca_col >= hca_mb:
        return
    hca_blk = tl.load(hca_bt_ptr + b * hca_bt_stride_b + hca_col).to(tl.int64)
    if hca_blk <= 0:
        return

    d_offs = tl.arange(0, 512)
    hca_ratio = hca_tpb // hca_eb
    hca_ent = (abs_blk_start % hca_tpb) // hca_ratio

    if n_parts == 0:
        out_row = _load_packed_512(
            part_offset,
            packed_bf16_ptr,
            packed_stride_bf16,
            seg_cum_ptr,
            seg_start_ptr,
            num_segs,
            payload_slots,
            64,
            512,
            8,
            BSEARCH_STEPS,
        )
        _h_kv_store_row(
            out_row,
            hca_pool_bf16_ptr,
            hca_blk,
            hca_blk_stride_bf16,
            hca_ent,
            KV_IS_NVFP4,
        )
        return

    p_start = tl.load(req_prefix_ptr + b).to(tl.int64)
    m_tot = tl.full((512,), -float("inf"), dtype=tl.float32)
    l_tot = tl.zeros((512,), dtype=tl.float32)
    acc_tot = tl.zeros((512,), dtype=tl.float32)

    if abs_blk_start < p_start and state_mb > 0:
        st_col = (abs_blk_start // state_tpb) % state_mb
        st_blk = tl.load(state_bt_ptr + b * state_bt_stride_b + st_col).to(tl.int64)
        if st_blk > 0:
            n_prev = tl.minimum(128, p_start - abs_blk_start)
            k16 = tl.arange(0, 16).to(tl.int64)
            k_base = 0
            while k_base < n_prev:
                rel_k = k_base + k16
                valid = rel_k < n_prev
                pos_k = abs_blk_start + rel_k
                ent_k = pos_k % state_eb
                prev_ptrs = (
                    state_pool_f32_ptr
                    + st_blk * state_blk_stride_f32
                    + ent_k[:, None] * 1024
                )
                vals_p = tl.load(
                    prev_ptrs + d_offs[None, :], mask=valid[:, None], other=0.0
                )
                scores_p = tl.where(
                    valid[:, None],
                    tl.load(
                        prev_ptrs + 512 + d_offs[None, :],
                        mask=valid[:, None],
                        other=0.0,
                    ),
                    -float("inf"),
                )
                m_blk = tl.max(scores_p, axis=0)
                m_new = tl.maximum(m_tot, m_blk)
                alpha = tl.where(
                    m_tot == -float("inf"),
                    0.0,
                    tl.exp2((m_tot - m_new) * 1.4426950408889634),
                )
                probs = tl.where(
                    valid[:, None],
                    tl.exp2((scores_p - m_new[None, :]) * 1.4426950408889634),
                    0.0,
                )
                l_tot = l_tot * alpha + tl.sum(probs, axis=0)
                acc_tot = acc_tot * alpha + tl.sum(vals_p * probs, axis=0)
                m_tot = m_new
                k_base += 16

    pi = 0
    while pi < n_parts:
        g_slot = tl.load(partial_slots_ptr + part_offset + pi).to(tl.int64)
        m_c = _load_packed_512(
            g_slot,
            packed_f32_ptr,
            packed_stride_f32,
            seg_cum_ptr,
            seg_start_ptr,
            num_segs,
            payload_slots,
            128,
            256,
            4,
            BSEARCH_STEPS,
        )
        l_c = _load_packed_512(
            g_slot + 128,
            packed_f32_ptr,
            packed_stride_f32,
            seg_cum_ptr,
            seg_start_ptr,
            num_segs,
            payload_slots,
            128,
            256,
            4,
            BSEARCH_STEPS,
        )
        acc_c = _load_packed_512(
            g_slot + 256,
            packed_f32_ptr,
            packed_stride_f32,
            seg_cum_ptr,
            seg_start_ptr,
            num_segs,
            payload_slots,
            128,
            256,
            4,
            BSEARCH_STEPS,
        )
        m_new = tl.maximum(m_tot, m_c)
        alpha_tot = tl.where(
            m_tot == -float("inf"),
            0.0,
            tl.exp2((m_tot - m_new) * 1.4426950408889634),
        )
        alpha_c = tl.exp2((m_c - m_new) * 1.4426950408889634)
        l_tot = l_tot * alpha_tot + l_c * alpha_c
        acc_tot = acc_tot * alpha_tot + acc_c * alpha_c
        m_tot = m_new
        pi += 1

    pooled_bf16 = tl.div_rn(acc_tot, l_tot).to(tl.bfloat16)
    pf = pooled_bf16.to(tl.float32)
    w_f32 = tl.load(comp_norm_w_ptr + d_offs).to(tl.float32)
    rstd = tl.div_rn(
        1.0, tl.sqrt_rn(tl.sum(pf * pf, axis=0) * (1.0 / 512.0) + norm_eps)
    )
    normed_bf16 = (pf * rstd * w_f32).to(tl.bfloat16)

    safe_start = tl.maximum(0, tl.minimum(abs_blk_start, rope_max_len - 1))
    even, odd = tl.split(tl.reshape(normed_bf16.to(tl.float32), (256, 2)))
    p256 = tl.arange(0, 256)
    is_rope = p256 >= 224
    rp = tl.maximum(p256 - 224, 0)
    cos_v = tl.load(freqs_ri_ptr + safe_start * 64 + rp * 2, mask=is_rope, other=1.0)
    sin_v = tl.load(
        freqs_ri_ptr + safe_start * 64 + rp * 2 + 1, mask=is_rope, other=0.0
    )
    rot_e = tl.where(
        is_rope, (even * cos_v - odd * sin_v).to(tl.bfloat16), even.to(tl.bfloat16)
    )
    rot_o = tl.where(
        is_rope, (odd * cos_v + even * sin_v).to(tl.bfloat16), odd.to(tl.bfloat16)
    )
    out_row = tl.interleave(rot_e, rot_o)
    _h_kv_store_row(
        out_row, hca_pool_bf16_ptr, hca_blk, hca_blk_stride_bf16, hca_ent, KV_IS_NVFP4
    )


@triton.jit(
    do_not_specialize=[
        "packed_stride_bf16",
        "num_segs",
        "payload_slots",
        "state_bt_stride_b",
        "state_mb",
        "state_tpb",
        "state_eb",
        "state_blk_stride_f32",
    ]
)
def _ernie_h_cp_post_trail_write_kernel(
    global_trail_items_ptr,
    packed_bf16_ptr,
    seg_cum_ptr,
    seg_start_ptr,
    comp_ape_ptr,
    state_pool_f32_ptr,
    state_bt_ptr,
    packed_stride_bf16,
    num_segs,
    payload_slots,
    state_bt_stride_b,
    state_mb,
    state_tpb,
    state_eb,
    state_blk_stride_f32,
    BSEARCH_STEPS: tl.constexpr,
):
    if state_mb <= 0:
        return
    pid = tl.program_id(0).to(tl.int64)
    base = global_trail_items_ptr + pid * 3
    b = tl.load(base).to(tl.int64)
    abs_pos = tl.load(base + 1).to(tl.int64)
    g_slot = tl.load(base + 2).to(tl.int64)

    st_col = (abs_pos // state_tpb) % state_mb
    st_blk = tl.load(state_bt_ptr + b * state_bt_stride_b + st_col).to(tl.int64)
    if st_blk <= 0:
        return
    st_ent = abs_pos % state_eb
    d_offs = tl.arange(0, 512)
    c_val = _load_packed_512(
        g_slot,
        packed_bf16_ptr,
        packed_stride_bf16,
        seg_cum_ptr,
        seg_start_ptr,
        num_segs,
        payload_slots,
        64,
        512,
        8,
        BSEARCH_STEPS,
    ).to(tl.float32)
    c_gate = _load_packed_512(
        g_slot + 64,
        packed_bf16_ptr,
        packed_stride_bf16,
        seg_cum_ptr,
        seg_start_ptr,
        num_segs,
        payload_slots,
        64,
        512,
        8,
        BSEARCH_STEPS,
    ).to(tl.float32)
    ape = tl.load(comp_ape_ptr + (abs_pos % 128) * 512 + d_offs).to(tl.float32)
    dst = state_pool_f32_ptr + st_blk * state_blk_stride_f32 + st_ent * 1024
    tl.store(dst + d_offs, c_val)
    tl.store(dst + 512 + d_offs, c_gate + ape)


def _quantize_weight_block_fp8_128x128(
    weight_bf16: torch.Tensor, *, ue8m0: bool
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 128-aligned ``[N, K]`` weight into 128x128 block FP8 + scale."""
    n, k = int(weight_bf16.shape[0]), int(weight_bf16.shape[1])
    nb, kb = n // 128, k // 128
    w_4d = weight_bf16.float().view(nb, 128, kb, 128)
    amax = w_4d.abs().amax(dim=(1, 3)).clamp(min=1e-10)
    scale = amax / 448.0
    if ue8m0:
        scale = torch.pow(2.0, torch.ceil(torch.log2(scale)))
    w_fp8 = (
        (w_4d / scale[:, None, :, None])
        .clamp(-448.0, 448.0)
        .to(torch.float8_e4m3fn)
        .view(n, k)
        .contiguous()
    )
    return w_fp8, scale.to(torch.float32).contiguous()


@triton.jit(
    do_not_specialize=[
        "num_docs",
        "max_blocks_per_doc",
        "rope_max_len",
    ]
)
def _ernie_h_attn_standalone_comp_pool_kernel(
    cu_q_ptr,
    cu_blk_ptr,
    state_ptr,
    comp_norm_w_ptr,
    freqs_ri_ptr,
    block_rows_out_ptr,
    num_docs,
    max_blocks_per_doc,
    rope_max_len,
    norm_eps,
):
    jb = tl.program_id(0).to(tl.int64)
    doc_id = tl.program_id(1).to(tl.int64)
    if doc_id >= num_docs or jb >= max_blocks_per_doc:
        return

    q_start = tl.load(cu_q_ptr + doc_id).to(tl.int64)
    q_end = tl.load(cu_q_ptr + doc_id + 1).to(tl.int64)
    n_blk_doc = (q_end - q_start) // 128
    if jb >= n_blk_doc:
        return

    blk_out_idx = tl.load(cu_blk_ptr + doc_id).to(tl.int64) + jb
    row_start = q_start + jb * 128
    blk_start_pos = jb * 128

    d_offs = tl.arange(0, 512)
    m_i = tl.full((512,), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((512,), dtype=tl.float32)
    acc = tl.zeros((512,), dtype=tl.float32)

    k16 = tl.arange(0, 16).to(tl.int64)
    for k_base in tl.static_range(0, 128, 16):
        r_ptrs = state_ptr + (row_start + k_base + k16)[:, None] * 1024
        vals = tl.load(r_ptrs + d_offs[None, :])
        scores = tl.load(r_ptrs + 512 + d_offs[None, :])
        m_blk = tl.max(scores, axis=0)
        m_new = tl.maximum(m_i, m_blk)
        alpha = tl.exp(m_i - m_new)
        probs = tl.exp(scores - m_new[None, :])
        l_i = l_i * alpha + tl.sum(probs, axis=0)
        acc = acc * alpha + tl.sum(vals * probs, axis=0)
        m_i = m_new

    pooled_bf16 = (acc / l_i).to(tl.bfloat16)
    pf = pooled_bf16.to(tl.float32)
    w_f32 = tl.load(comp_norm_w_ptr + d_offs).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(pf * pf, axis=0) * (1.0 / 512.0) + norm_eps)
    normed_bf16 = (pf * rstd * w_f32).to(tl.bfloat16)

    safe_start = tl.maximum(0, tl.minimum(blk_start_pos, rope_max_len - 1))
    even, odd = tl.split(tl.reshape(normed_bf16.to(tl.float32), (256, 2)))
    p256 = tl.arange(0, 256)
    is_rope = p256 >= 224
    rp = tl.maximum(p256 - 224, 0)
    cos_v = tl.load(freqs_ri_ptr + safe_start * 64 + rp * 2, mask=is_rope, other=1.0)
    sin_v = tl.load(
        freqs_ri_ptr + safe_start * 64 + rp * 2 + 1, mask=is_rope, other=0.0
    )
    rot_e = tl.where(
        is_rope, (even * cos_v - odd * sin_v).to(tl.bfloat16), even.to(tl.bfloat16)
    )
    rot_o = tl.where(
        is_rope, (odd * cos_v + even * sin_v).to(tl.bfloat16), odd.to(tl.bfloat16)
    )
    tl.store(
        block_rows_out_ptr + blk_out_idx * 512 + d_offs, tl.interleave(rot_e, rot_o)
    )


@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "kv_raw_stride_t",
        "rope_max_len",
        "swa_bt_stride_b",
        "swa_mb",
        "swa_tpb",
        "swa_eb",
        "swa_blk_stride_bf16",
        "committed_ends_bs",
        "swa_window",
    ]
)
def _ernie_h_dspark_kv_commit_write_kernel(
    kv_raw_ptr,
    kv_norm_w_ptr,
    pos_ptr,
    req_ids_ptr,
    freqs_ri_ptr,
    kv_rot_out_ptr,
    swa_pool_bf16_ptr,
    swa_bt_ptr,
    committed_ends_ptr,
    num_tokens,
    kv_raw_stride_t,
    rope_max_len,
    swa_bt_stride_b,
    swa_mb,
    swa_tpb,
    swa_eb,
    swa_blk_stride_bf16,
    committed_ends_bs,
    swa_window,
    norm_eps,
    EMIT_KV_ROT: tl.constexpr,
    WRITE_POOL: tl.constexpr,
    HAS_COMMITTED_ENDS: tl.constexpr,
    KV_IS_NVFP4: tl.constexpr = False,
):
    pid_t = tl.program_id(0).to(tl.int64)
    if pid_t >= num_tokens:
        return

    p = tl.load(pos_ptr + pid_t).to(tl.int64)
    req_id = tl.load(req_ids_ptr + pid_t).to(tl.int64)
    if WRITE_POOL and (not EMIT_KV_ROT) and (p < 0 or req_id < 0):
        return

    d_offs = tl.arange(0, 512)
    kv_f32 = tl.load(kv_raw_ptr + pid_t * kv_raw_stride_t + d_offs).to(tl.float32)
    kv_w_f32 = tl.load(kv_norm_w_ptr + d_offs).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(kv_f32 * kv_f32, axis=0) * (1.0 / 512.0) + norm_eps)
    kv_normed_bf16 = (kv_f32 * rstd * kv_w_f32).to(tl.bfloat16)

    safe_p = tl.maximum(0, tl.minimum(p, rope_max_len - 1))
    even, odd = tl.split(tl.reshape(kv_normed_bf16.to(tl.float32), (256, 2)))
    p256 = tl.arange(0, 256)
    is_rope = p256 >= 224
    rp = tl.maximum(p256 - 224, 0)
    cos_v = tl.load(freqs_ri_ptr + safe_p * 64 + rp * 2, mask=is_rope, other=1.0)
    sin_v = tl.load(freqs_ri_ptr + safe_p * 64 + rp * 2 + 1, mask=is_rope, other=0.0)
    rot_e = tl.where(
        is_rope, (even * cos_v - odd * sin_v).to(tl.bfloat16), even.to(tl.bfloat16)
    )
    rot_o = tl.where(
        is_rope, (odd * cos_v + even * sin_v).to(tl.bfloat16), odd.to(tl.bfloat16)
    )
    kv_rot = tl.interleave(rot_e, rot_o)

    if EMIT_KV_ROT:
        tl.store(kv_rot_out_ptr + pid_t * 512 + d_offs, kv_rot)

    if WRITE_POOL and p >= 0 and req_id >= 0:
        swa_keep = True
        if HAS_COMMITTED_ENDS:
            if req_id < committed_ends_bs:
                seq_end = tl.load(committed_ends_ptr + req_id).to(tl.int64)
                swa_keep = p >= (seq_end - swa_window)
            else:
                swa_keep = False
        if swa_keep:
            swa_col = p // swa_tpb
            if swa_col >= 0 and swa_col < swa_mb:
                swa_blk = tl.load(swa_bt_ptr + req_id * swa_bt_stride_b + swa_col).to(
                    tl.int64
                )
                if swa_blk > 0:
                    _h_kv_store_row(
                        kv_rot,
                        swa_pool_bf16_ptr,
                        swa_blk,
                        swa_blk_stride_bf16,
                        p % swa_eb,
                        KV_IS_NVFP4,
                    )


@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "kv_rot_stride_t",
        "swa_bt_stride_b",
        "swa_mb",
        "swa_tpb",
        "swa_eb",
        "swa_blk_stride_bf16",
        "committed_ends_bs",
        "swa_window",
    ]
)
def _ernie_h_dspark_scatter_kv_pool_kernel(
    kv_rot_ptr,
    pos_ptr,
    req_ids_ptr,
    swa_pool_bf16_ptr,
    swa_bt_ptr,
    committed_ends_ptr,
    num_tokens,
    kv_rot_stride_t,
    swa_bt_stride_b,
    swa_mb,
    swa_tpb,
    swa_eb,
    swa_blk_stride_bf16,
    committed_ends_bs,
    swa_window,
    HAS_COMMITTED_ENDS: tl.constexpr,
    KV_IS_NVFP4: tl.constexpr = False,
):
    pid_t = tl.program_id(0).to(tl.int64)
    if pid_t >= num_tokens:
        return
    p = tl.load(pos_ptr + pid_t).to(tl.int64)
    req_id = tl.load(req_ids_ptr + pid_t).to(tl.int64)
    if p < 0 or req_id < 0:
        return
    if HAS_COMMITTED_ENDS:
        if req_id >= committed_ends_bs:
            return
        seq_end = tl.load(committed_ends_ptr + req_id).to(tl.int64)
        if p < (seq_end - swa_window):
            return
    swa_col = p // swa_tpb
    if swa_col < 0 or swa_col >= swa_mb:
        return
    swa_blk = tl.load(swa_bt_ptr + req_id * swa_bt_stride_b + swa_col).to(tl.int64)
    if swa_blk <= 0:
        return
    d_offs = tl.arange(0, 512)
    kv_rot = tl.load(kv_rot_ptr + pid_t * kv_rot_stride_t + d_offs)
    _h_kv_store_row(
        kv_rot, swa_pool_bf16_ptr, swa_blk, swa_blk_stride_bf16, p % swa_eb, KV_IS_NVFP4
    )


@triton.jit(
    do_not_specialize=[
        "batch_size",
        "gamma",
        "window",
        "stride_kv",
        "indices_stride_t",
        "k_pad64",
    ]
)
def _ernie_h_dspark_build_propose_indices_kernel(
    prefix_lengths_ptr,
    indices_ptr,
    topk_len_ptr,
    batch_size,
    gamma,
    window,
    stride_kv,
    indices_stride_t,
    k_pad64,
    BLOCK_K: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    g = tl.program_id(1).to(tl.int64)
    if b >= batch_size or g >= gamma:
        return

    p_start = tl.load(prefix_lengths_ptr + b).to(tl.int32)
    t = b * gamma + g
    row_ptr = indices_ptr + t * indices_stride_t
    k_offs = tl.arange(0, BLOCK_K)
    if p_start <= 0:
        tl.store(topk_len_ptr + t, 0)
        for k_base in range(0, k_pad64, BLOCK_K):
            idx = k_base + k_offs
            tl.store(row_ptr + idx, -1, mask=idx < k_pad64)
        return

    n_ctx = tl.minimum(p_start, window)
    total_valid = n_ctx + gamma
    tl.store(topk_len_ptr + t, total_valid.to(tl.int32))
    req_base = (b * stride_kv).to(tl.int32)
    for k_base in range(0, k_pad64, BLOCK_K):
        idx = k_base + k_offs
        val = tl.where(idx < total_valid, req_base + idx, -1)
        tl.store(row_ptr + idx, val.to(tl.int32), mask=idx < k_pad64)


@triton.jit(
    do_not_specialize=[
        "batch_size",
        "gamma",
        "window",
        "stride_kv",
        "kv_raw_stride_t",
        "rope_max_len",
        "swa_bt_stride_b",
        "swa_mb",
        "swa_tpb",
        "swa_eb",
        "swa_blk_stride_bf16",
    ]
)
def _ernie_h_dspark_propose_kv_gather_kernel(
    kv_raw_ptr,
    kv_norm_w_ptr,
    freqs_ri_ptr,
    prefix_lengths_ptr,
    query_pos_ptr,
    swa_pool_bf16_ptr,
    swa_bt_ptr,
    kv_table_out_ptr,
    batch_size,
    gamma,
    window,
    stride_kv,
    kv_raw_stride_t,
    rope_max_len,
    swa_bt_stride_b,
    swa_mb,
    swa_tpb,
    swa_eb,
    swa_blk_stride_bf16,
    norm_eps,
    KV_IS_NVFP4: tl.constexpr = False,
):
    r = tl.program_id(0).to(tl.int64)
    b = tl.program_id(1).to(tl.int64)
    if b >= batch_size or r >= stride_kv:
        return

    p_start = tl.load(prefix_lengths_ptr + b).to(tl.int64)
    if p_start <= 0:
        return
    n_ctx = tl.minimum(p_start, window)
    total_r = n_ctx + gamma
    if r >= total_r:
        return

    out_row = b * stride_kv + r
    d_offs = tl.arange(0, 512)
    if r < n_ctx:
        pos_s = (p_start - n_ctx) + r
        col = pos_s // swa_tpb
        swa_blk = (
            tl.load(swa_bt_ptr + b * swa_bt_stride_b + col).to(tl.int64)
            if (col >= 0 and col < swa_mb)
            else tl.zeros((), dtype=tl.int64)
        )
        if swa_blk > 0:
            row_val = _h_kv_load_row(
                swa_pool_bf16_ptr,
                swa_blk,
                swa_blk_stride_bf16,
                pos_s % swa_eb,
                KV_IS_NVFP4,
            )
        else:
            row_val = tl.zeros((512,), dtype=tl.bfloat16)
        tl.store(kv_table_out_ptr + out_row * 512 + d_offs, row_val)
        return

    g = r - n_ctx
    t = b * gamma + g
    kv_f32 = tl.load(kv_raw_ptr + t * kv_raw_stride_t + d_offs).to(tl.float32)
    kv_w_f32 = tl.load(kv_norm_w_ptr + d_offs).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(kv_f32 * kv_f32, axis=0) * (1.0 / 512.0) + norm_eps)
    kv_normed_bf16 = (kv_f32 * rstd * kv_w_f32).to(tl.bfloat16)

    p = tl.load(query_pos_ptr + t).to(tl.int64)
    safe_p = tl.maximum(0, tl.minimum(p, rope_max_len - 1))
    even, odd = tl.split(tl.reshape(kv_normed_bf16.to(tl.float32), (256, 2)))
    p256 = tl.arange(0, 256)
    is_rope = p256 >= 224
    rp = tl.maximum(p256 - 224, 0)
    cos_v = tl.load(freqs_ri_ptr + safe_p * 64 + rp * 2, mask=is_rope, other=1.0)
    sin_v = tl.load(freqs_ri_ptr + safe_p * 64 + rp * 2 + 1, mask=is_rope, other=0.0)
    rot_e = tl.where(
        is_rope, (even * cos_v - odd * sin_v).to(tl.bfloat16), even.to(tl.bfloat16)
    )
    rot_o = tl.where(
        is_rope, (odd * cos_v + even * sin_v).to(tl.bfloat16), odd.to(tl.bfloat16)
    )
    tl.store(kv_table_out_ptr + out_row * 512 + d_offs, tl.interleave(rot_e, rot_o))


def ernie_h_dspark_commit_kv(
    kv_raw: torch.Tensor,
    kv_norm_w: torch.Tensor,
    freqs_ri: torch.Tensor,
    pos_i32: torch.Tensor,
    req_ids_i32: torch.Tensor,
    norm_eps: float,
    *,
    swa_2d: Optional[torch.Tensor] = None,
    swa_bt: Optional[torch.Tensor] = None,
    swa_stride_bf16: int = 0,
    swa_tpb: int = 256,
    swa_eb: int = 256,
    committed_ends: Optional[torch.Tensor] = None,
    swa_window: int = 128,
    emit_kv_rot: bool = False,
) -> Optional[torch.Tensor]:
    """RMSNorm + tail-RoPE committed H KVs and optionally scatter to ``swa_kv``."""
    T = int(kv_raw.shape[0])
    write_pool = swa_2d is not None and swa_bt is not None
    kv_rot_out = (
        torch.empty((T, 512), dtype=torch.bfloat16, device=kv_raw.device)
        if emit_kv_rot
        else None
    )
    if T == 0:
        return kv_rot_out
    dummy = kv_raw
    has_ends = committed_ends is not None
    _ernie_h_dspark_kv_commit_write_kernel[(T,)](
        kv_raw,
        kv_norm_w,
        pos_i32,
        req_ids_i32,
        freqs_ri,
        kv_rot_out if kv_rot_out is not None else dummy,
        swa_2d if swa_2d is not None else dummy,
        swa_bt if swa_bt is not None else pos_i32,
        committed_ends if committed_ends is not None else pos_i32,
        T,
        kv_raw.stride(0),
        int(freqs_ri.shape[0]),
        int(swa_bt.stride(0)) if swa_bt is not None else 0,
        int(swa_bt.shape[1]) if swa_bt is not None else 0,
        int(swa_tpb),
        int(swa_eb),
        int(swa_stride_bf16),
        int(committed_ends.numel()) if committed_ends is not None else 0,
        int(swa_window),
        float(norm_eps),
        EMIT_KV_ROT=emit_kv_rot,
        WRITE_POOL=write_pool,
        HAS_COMMITTED_ENDS=has_ends,
        KV_IS_NVFP4=(swa_2d is not None and swa_2d.dtype == torch.uint8),
        num_warps=4,
    )
    return kv_rot_out


def ernie_h_dspark_scatter_kv(
    kv_rot: torch.Tensor,
    pos_i32: torch.Tensor,
    req_ids_i32: torch.Tensor,
    swa_2d: torch.Tensor,
    swa_bt: torch.Tensor,
    swa_stride_bf16: int,
    swa_tpb: int,
    swa_eb: int,
    committed_ends: Optional[torch.Tensor] = None,
    swa_window: int = 128,
) -> None:
    """Scatter pre-rotated ``kv_rot [T, 512]`` rows into ``swa_kv`` (skips ``-1``)."""
    T = int(kv_rot.shape[0])
    if T == 0:
        return
    has_ends = committed_ends is not None
    _ernie_h_dspark_scatter_kv_pool_kernel[(T,)](
        kv_rot,
        pos_i32,
        req_ids_i32,
        swa_2d,
        swa_bt,
        committed_ends if committed_ends is not None else pos_i32,
        T,
        kv_rot.stride(0),
        int(swa_bt.stride(0)),
        int(swa_bt.shape[1]),
        int(swa_tpb),
        int(swa_eb),
        int(swa_stride_bf16),
        int(committed_ends.numel()) if committed_ends is not None else 0,
        int(swa_window),
        HAS_COMMITTED_ENDS=has_ends,
        KV_IS_NVFP4=(swa_2d.dtype == torch.uint8),
        num_warps=4,
    )


def ernie_h_dspark_build_propose_indices(
    prefix_lengths_i32: torch.Tensor,
    batch_size: int,
    gamma: int,
    window: int,
    *,
    indices_out: Optional[torch.Tensor] = None,
    topk_len_out: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build non-causal DSpARK sparse indices ``[B*gamma, 1, K_pad64]`` & lengths."""
    stride_kv = int(window) + int(gamma)
    k_pad64 = _align_sparse_k(stride_kv, prefix_lengths_i32.device)
    total_q = int(batch_size) * int(gamma)
    indices = (
        indices_out
        if indices_out is not None
        else torch.empty(
            (total_q, 1, k_pad64), dtype=torch.int32, device=prefix_lengths_i32.device
        )
    )
    topk_len = (
        topk_len_out
        if topk_len_out is not None
        else torch.empty(
            (total_q,), dtype=torch.int32, device=prefix_lengths_i32.device
        )
    )
    if batch_size > 0 and gamma > 0:
        block_k = 128 if k_pad64 >= 128 else 64
        _ernie_h_dspark_build_propose_indices_kernel[(int(batch_size), int(gamma))](
            prefix_lengths_i32,
            indices,
            topk_len,
            int(batch_size),
            int(gamma),
            int(window),
            stride_kv,
            int(indices.stride(0)),
            k_pad64,
            BLOCK_K=block_k,
            num_warps=4,
        )
    return indices, topk_len


def ernie_h_dspark_propose_kv_gather(
    kv_raw: torch.Tensor,
    kv_norm_w: torch.Tensor,
    freqs_ri: torch.Tensor,
    prefix_lengths_i32: torch.Tensor,
    query_pos_i32: torch.Tensor,
    swa_2d: torch.Tensor,
    swa_bt: torch.Tensor,
    swa_stride_bf16: int,
    swa_tpb: int,
    swa_eb: int,
    batch_size: int,
    gamma: int,
    window: int,
    norm_eps: float,
    *,
    kv_table_out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Gather committed ``swa_kv`` prefix window and append rotated query KVs."""
    stride_kv = int(window) + int(gamma)
    kv_table = (
        kv_table_out
        if kv_table_out is not None
        else torch.empty(
            (max(int(batch_size) * stride_kv, 1), 1, 512),
            dtype=torch.bfloat16,
            device=kv_raw.device,
        )
    )
    if batch_size > 0 and stride_kv > 0:
        _ernie_h_dspark_propose_kv_gather_kernel[(stride_kv, int(batch_size))](
            kv_raw,
            kv_norm_w,
            freqs_ri,
            prefix_lengths_i32,
            query_pos_i32,
            swa_2d,
            swa_bt,
            kv_table,
            int(batch_size),
            int(gamma),
            int(window),
            stride_kv,
            int(kv_raw.stride(0)),
            int(freqs_ri.shape[0]),
            int(swa_bt.stride(0)),
            int(swa_bt.shape[1]),
            int(swa_tpb),
            int(swa_eb),
            int(swa_stride_bf16),
            float(norm_eps),
            KV_IS_NVFP4=(swa_2d.dtype == torch.uint8),
            num_warps=4,
        )
    return kv_table


@triton.jit(do_not_specialize=["num_rows", "num_cols", "src_stride_t", "dst_stride_t"])
def _ernie_h_attn_compact_bf16_kernel(
    src_ptr,
    dst_ptr,
    num_rows,
    num_cols,
    src_stride_t,
    dst_stride_t,
    BLOCK_D: tl.constexpr,
):
    pid_t = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1).to(tl.int64)
    if pid_t >= num_rows:
        return
    cols = pid_c * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
    mask = cols < num_cols
    vals = tl.load(src_ptr + pid_t * src_stride_t + cols, mask=mask, other=0.0)
    tl.store(dst_ptr + pid_t * dst_stride_t + cols, vals, mask=mask)


def _compact_strided_bf16_2d(src: torch.Tensor) -> torch.Tensor:
    if src.is_contiguous():
        return src
    if not src.is_cuda or src.ndim != 2 or src.stride(1) != 1:
        return src.contiguous()
    rows, cols = int(src.shape[0]), int(src.shape[1])
    dst = torch.empty((rows, cols), dtype=src.dtype, device=src.device)
    if rows == 0 or cols == 0:
        return dst
    block_d = (
        4096
        if cols >= 4096
        else (1024 if cols >= 1024 else max(128, triton.next_power_of_2(cols)))
    )
    _ernie_h_attn_compact_bf16_kernel[(rows, triton.cdiv(cols, block_d))](
        src,
        dst,
        rows,
        cols,
        src.stride(0),
        dst.stride(0),
        BLOCK_D=block_d,
        num_warps=8 if block_d >= 4096 else 4,
    )
    return dst
