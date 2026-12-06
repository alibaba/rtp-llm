"""ERNIE-5.5 D-layer fused paged and standalone attention kernels & module."""

from __future__ import annotations

import weakref
from typing import Any, Dict, Optional, Tuple

import torch
import triton
import triton.language as tl

from rtp_llm.models_py.modules.ernie55.args import is_sm103_device as _is_sm103
from rtp_llm.models_py.modules.ernie55.args import rope_table_len as _rope_table_len
from rtp_llm.models_py.modules.ernie55.fp8_linear.deepgemm_linear import (
    ErnieFp8Linear,
    ErnieMergedFp8Linear,
)
from rtp_llm.models_py.modules.ernie55.fused_moe.situ_quant_triton import (
    fp8_group_quant_1x128,
    fused_rmsnorm_fp8_quant_1x128,
)
from rtp_llm.models_py.modules.ernie55.paged_pools import (
    D_KV_TAG,
    INDEXER_KV_TAG,
    fused_indexer_pool_views,
    fused_typed_pool_2d,
    pool_geometry_for_tag,
)
from rtp_llm.models_py.modules.ernie55.quant import Fp8BlockLinear
from rtp_llm.models_py.modules.ernie55.sparse_attn.d_indexer_attn import (
    d_absorb_q,
    d_project_v,
    ernie_d_fp8_indexer,
    ernie_d_indexer_fused_ln_rope_had_quant_cache,
    ernie_d_paged_fp8_indexer,
    ernie_d_sparse_attn,
    flashindexer_select_heads_fused,
)
from rtp_llm.models_py.modules.ernie55.sparse_attn.nvfp4_kv_kernels import (
    _bf16_64_load_u8,
    _d_kv_store_416,
    _nvfp4_load_unpack_512,
    _nvfp4_load_unpack_dequant_only_512,
    fp8_group128_ue8m0_qdq,
    pack_nvfp4_d_kv,
    unpack_nvfp4_d_kv,
)
from rtp_llm.models_py.modules.ernie55.sparse_attn.step_meta import (
    ErnieAttnStepMeta,
    _build_sm103_n_chunks,
    _can_reuse_prequant,
    _forward_sm103_n_chunked,
    _get_cp_async_workspace,
    _get_or_build_hadamard_128_bf16,
    _get_or_build_rope_freqs_ri,
    _linear_scale_ue8m0,
)
from rtp_llm.models_py.modules.ernie55.sparse_attn.vha_gate_triton import (
    build_vha_matrix,
    ernie_vha_sigmoid_gate_mul_fp8_quant,
    is_vha_identity,
)
from rtp_llm.models_py.utils.arch import is_sm12x
from rtp_llm.utils.model_weight import W


@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "packed_stride_bf16",
        "d_bt_stride_b",
        "d_mb",
        "d_tpb",
        "d_eb",
        "d_blk_stride_bf16",
        "idx_bt_stride_b",
        "idx_mb",
        "idx_tpb",
        "idx_eb",
        "idx_block_stride_bytes",
        "idx_entry_bytes",
    ]
)
def _ernie_d_cp_write_paged_pools_kernel(
    packed_bf16_ptr,
    pos_ptr,
    doc_ids_ptr,
    d_pool_bf16_ptr,
    d_bt_ptr,
    idx_pool_fp8_ptr,
    idx_pool_f32_ptr,
    idx_bt_ptr,
    num_tokens,
    packed_stride_bf16,
    d_bt_stride_b,
    d_mb,
    d_tpb,
    d_eb,
    d_blk_stride_bf16,
    idx_bt_stride_b,
    idx_mb,
    idx_tpb,
    idx_eb,
    idx_block_stride_bytes,
    idx_entry_bytes,
    k_fp8_out_ptr,
    k_scale_out_ptr,
    d_kv_out_ptr,
    FP8_PAGED: tl.constexpr,
    FP8_PACKED: tl.constexpr = False,
    EMIT_K_OUT: tl.constexpr = False,
    EMIT_D_KV_OUT: tl.constexpr = False,
    NVFP4_PAGED: tl.constexpr = False,
    NVFP4_PACKED: tl.constexpr = False,
):
    """Write gathered full-sequence [latent_bf16(576) or fp8(656B) | k_idx_fp8(128B) | k_idx_scale(f32)] to D + indexer paged pools."""
    pid_t = tl.program_id(0).to(tl.int64)
    if pid_t >= num_tokens:
        return

    p = tl.load(pos_ptr + pid_t).to(tl.int64)
    valid_p = p >= 0
    doc_id = tl.load(doc_ids_ptr + pid_t, mask=valid_p, other=-1).to(tl.int64)
    row_bf16 = packed_bf16_ptr + pid_t * packed_stride_bf16

    c_offs = tl.arange(0, 512)
    r_offs = 512 + tl.arange(0, 64)

    d_col = tl.where(valid_p, p // d_tpb, d_mb)
    can_d_bt = valid_p & (doc_id >= 0) & (d_col < d_mb)
    d_blk = tl.load(
        d_bt_ptr + doc_id * d_bt_stride_b + d_col,
        mask=can_d_bt,
        other=0,
    ).to(tl.int64)
    write_d = can_d_bt & (d_blk > 0)
    if write_d or (
        EMIT_D_KV_OUT and ((FP8_PAGED and FP8_PACKED) or (NVFP4_PAGED and NVFP4_PACKED))
    ):
        if NVFP4_PAGED and NVFP4_PACKED:
            row_u8 = row_bf16.to(tl.pointer_type(tl.uint8))
            if write_d:
                d_ratio = d_tpb // d_eb
                d_ent = (p % d_tpb) // d_ratio
                dst_u8 = d_pool_bf16_ptr + d_blk * d_blk_stride_bf16 + d_ent * 416
                tl.store(
                    dst_u8 + tl.arange(0, 256), tl.load(row_u8 + tl.arange(0, 256))
                )
                tl.store(
                    dst_u8 + 256 + tl.arange(0, 32),
                    tl.load(row_u8 + 256 + tl.arange(0, 32)),
                )
                tl.store(
                    dst_u8 + 288 + tl.arange(0, 128),
                    tl.load(row_u8 + 288 + tl.arange(0, 128)),
                )
            if EMIT_D_KV_OUT:
                c_kv_bf16 = _nvfp4_load_unpack_512(row_u8)
                k_pe_rot = _bf16_64_load_u8(row_u8 + 288)
                d_kv_dst = d_kv_out_ptr + pid_t * 576
                tl.store(d_kv_dst + c_offs, c_kv_bf16)
                tl.store(d_kv_dst + r_offs, k_pe_rot)
        elif FP8_PAGED and FP8_PACKED:
            row_u8 = row_bf16.to(tl.pointer_type(tl.uint8))
            q_u8 = tl.load(row_u8 + c_offs)
            f32_offs = 128 + tl.arange(0, 4)
            sc4 = tl.load(row_u8.to(tl.pointer_type(tl.float32)) + f32_offs)
            k_pe_rot = tl.load(row_bf16 + 264 + tl.arange(0, 64))
            if write_d:
                d_ratio = d_tpb // d_eb
                d_ent = (p % d_tpb) // d_ratio
                dst_u8 = d_pool_bf16_ptr + d_blk * d_blk_stride_bf16 + d_ent * 656
                tl.store(dst_u8 + c_offs, q_u8)
                tl.store(dst_u8.to(tl.pointer_type(tl.float32)) + f32_offs, sc4)
                tl.store(
                    dst_u8.to(tl.pointer_type(tl.bfloat16)) + 264 + tl.arange(0, 64),
                    k_pe_rot,
                )
            if EMIT_D_KV_OUT:
                q_f32_tiles = tl.reshape(
                    q_u8.to(tl.float8e4nv, bitcast=True).to(tl.float32), (4, 128)
                )
                deq_bf16 = tl.reshape(
                    (q_f32_tiles * sc4[:, None]).to(tl.bfloat16), (512,)
                )
                d_kv_dst = d_kv_out_ptr + pid_t * 576
                tl.store(d_kv_dst + c_offs, deq_bf16)
                tl.store(d_kv_dst + r_offs, k_pe_rot)
        elif write_d and FP8_PAGED:
            d_ratio = d_tpb // d_eb
            d_ent = (p % d_tpb) // d_ratio
            c_kv_bf16 = tl.load(row_bf16 + c_offs)
            k_pe_rot = tl.load(row_bf16 + r_offs)
            dst_u8 = d_pool_bf16_ptr + d_blk * d_blk_stride_bf16 + d_ent * 656
            tiles = tl.reshape(c_kv_bf16.to(tl.float32), (4, 128))
            amax = tl.max(tl.abs(tiles), axis=1)
            scale = tl.exp2(tl.ceil(tl.log2(tl.maximum(amax * (1.0 / 448.0), 1e-30))))
            q = tl.minimum(tl.maximum(tiles / scale[:, None], -448.0), 448.0)
            q8 = q.to(tl.float8e4nv).to(tl.uint8, bitcast=True)
            tl.store(dst_u8 + c_offs, tl.reshape(q8, (512,)))
            f32p = dst_u8.to(tl.pointer_type(tl.float32))
            tl.store(f32p + 128 + tl.arange(0, 4), scale)
            bf16p = dst_u8.to(tl.pointer_type(tl.bfloat16))
            tl.store(bf16p + 264 + tl.arange(0, 64), k_pe_rot)
        elif write_d and NVFP4_PAGED:
            d_ratio = d_tpb // d_eb
            d_ent = (p % d_tpb) // d_ratio
            _d_kv_store_416(
                tl.load(row_bf16 + c_offs),
                tl.load(row_bf16 + r_offs),
                d_pool_bf16_ptr + d_blk * d_blk_stride_bf16 + d_ent * 416,
            )
        elif write_d:
            d_ratio = d_tpb // d_eb
            d_ent = (p % d_tpb) // d_ratio
            c_kv_bf16 = tl.load(row_bf16 + c_offs)
            k_pe_rot = tl.load(row_bf16 + r_offs)
            dst_base = d_pool_bf16_ptr + d_blk * d_blk_stride_bf16 + d_ent * 576
            tl.store(dst_base + c_offs, c_kv_bf16)
            tl.store(dst_base + r_offs, k_pe_rot)

    idx_col = tl.where(valid_p, p // idx_tpb, idx_mb)
    can_idx_bt = valid_p & (doc_id >= 0) & (idx_col < idx_mb)
    idx_blk = tl.load(
        idx_bt_ptr + doc_id * idx_bt_stride_b + idx_col,
        mask=can_idx_bt,
        other=0,
    ).to(tl.int64)
    write_idx = can_idx_bt & (idx_blk > 0)
    if write_idx or EMIT_K_OUT:
        if FP8_PAGED and FP8_PACKED:
            k_q_ptr = (row_bf16 + 328).to(tl.pointer_type(tl.float8e4nv))
            k_sf_ptr = (row_bf16 + 392).to(tl.pointer_type(tl.float32))
        elif NVFP4_PAGED and NVFP4_PACKED:
            k_q_ptr = (row_bf16 + 208).to(tl.pointer_type(tl.float8e4nv))
            k_sf_ptr = (row_bf16 + 272).to(tl.pointer_type(tl.float32))
        else:
            k_q_ptr = (row_bf16 + 576).to(tl.pointer_type(tl.float8e4nv))
            k_sf_ptr = (row_bf16 + 640).to(tl.pointer_type(tl.float32))
        d128 = tl.arange(0, 128)
        k_q = tl.load(k_q_ptr + d128)
        k_scale = tl.load(k_sf_ptr)
        if EMIT_K_OUT:
            tl.store(k_fp8_out_ptr + pid_t * 128 + d128, k_q)
            tl.store(k_scale_out_ptr + pid_t, k_scale)
        if write_idx:
            idx_ratio = idx_tpb // idx_eb
            ent = (p % idx_tpb) // idx_ratio
            is_sp64 = (idx_eb >= 64) & ((idx_eb % 64) == 0) & (idx_entry_bytes == 132)
            sp_eb = tl.where(is_sp64, 64, idx_eb)
            sp_idx = ent // sp_eb
            sp_ent = ent % sp_eb
            sp_base = idx_blk * idx_block_stride_bytes + sp_idx * (64 * 132)
            val_base = sp_base + sp_ent * 128
            sf_base = sp_base + sp_eb * 128 + sp_ent * 4
            tl.store(idx_pool_fp8_ptr + val_base + d128, k_q)
            tl.store(idx_pool_f32_ptr + (sf_base >> 2), k_scale)


@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "q_idx_stride_t",
        "idx_kw_stride_t",
        "rope_max_len",
    ]
)
def _ernie_d_indexer_ln_rope_kernel(
    q_idx_raw_ptr,
    idx_kw_raw_ptr,
    ln_w_ptr,
    ln_b_ptr,
    pos_ptr,
    freqs_ri_ptr,
    qk_rot_out_ptr,
    num_tokens,
    q_idx_stride_t,
    idx_kw_stride_t,
    rope_max_len,
    norm_eps,
    NUM_IDX_HEADS: tl.constexpr,
):
    pid_t = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    if pid_t >= num_tokens:
        return

    p = tl.load(pos_ptr + pid_t).to(tl.int64)
    safe_p = tl.maximum(0, tl.minimum(p, rope_max_len - 1))
    half_offs = tl.arange(0, 32)
    tail_offs = 64 + tl.arange(0, 64)
    cos_v = tl.load(freqs_ri_ptr + safe_p * 64 + half_offs * 2)
    sin_v = tl.load(freqs_ri_ptr + safe_p * 64 + half_offs * 2 + 1)

    if pid_h < NUM_IDX_HEADS:
        in_base = q_idx_raw_ptr + pid_t * q_idx_stride_t + pid_h * 128
        first = tl.load(in_base + half_offs).to(tl.float32)
        second = tl.load(in_base + 32 + half_offs).to(tl.float32)
        rest = tl.load(in_base + tail_offs)
        out_base = qk_rot_out_ptr + (pid_t * NUM_IDX_HEADS + pid_h) * 128
    else:
        kw_base = idx_kw_raw_ptr + pid_t * idx_kw_stride_t
        xf_first = tl.load(kw_base + half_offs).to(tl.float32)
        xf_second = tl.load(kw_base + 32 + half_offs).to(tl.float32)
        xf_rest = tl.load(kw_base + tail_offs).to(tl.float32)
        mean = (
            tl.sum(xf_first, axis=0)
            + tl.sum(xf_second, axis=0)
            + tl.sum(xf_rest, axis=0)
        ) * (1.0 / 128.0)
        sq = (
            tl.sum(xf_first * xf_first, axis=0)
            + tl.sum(xf_second * xf_second, axis=0)
            + tl.sum(xf_rest * xf_rest, axis=0)
        ) * (1.0 / 128.0)
        rstd = tl.rsqrt(tl.maximum(sq - mean * mean, 0.0) + norm_eps)

        w_first = tl.load(ln_w_ptr + half_offs).to(tl.float32)
        b_first = tl.load(ln_b_ptr + half_offs).to(tl.float32)
        w_second = tl.load(ln_w_ptr + 32 + half_offs).to(tl.float32)
        b_second = tl.load(ln_b_ptr + 32 + half_offs).to(tl.float32)
        w_rest = tl.load(ln_w_ptr + tail_offs).to(tl.float32)
        b_rest = tl.load(ln_b_ptr + tail_offs).to(tl.float32)

        # Match LayerNormFp32 single BF16 rounding before half-split RoPE
        first = (
            ((xf_first - mean) * rstd * w_first + b_first)
            .to(tl.bfloat16)
            .to(tl.float32)
        )
        second = (
            ((xf_second - mean) * rstd * w_second + b_second)
            .to(tl.bfloat16)
            .to(tl.float32)
        )
        rest = ((xf_rest - mean) * rstd * w_rest + b_rest).to(tl.bfloat16)
        out_base = qk_rot_out_ptr + (num_tokens * NUM_IDX_HEADS + pid_t) * 128

    out_first = (first * cos_v - second * sin_v).to(tl.bfloat16)
    out_second = (second * cos_v + first * sin_v).to(tl.bfloat16)
    tl.store(out_base + half_offs, out_first)
    tl.store(out_base + 32 + half_offs, out_second)
    tl.store(out_base + tail_offs, rest)


@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "q_raw_stride_t",
        "qn_htd_stride_h",
        "kv_a_stride_t",
        "latent_out_stride_t",
        "rope_max_len",
        "d_bt_stride_b",
        "d_mb",
        "d_tpb",
        "d_eb",
        "d_blk_stride_bf16",
    ]
)
def _ernie_d_attn_q_kv_rope_write_kernel(
    q_raw_ptr,
    kv_a_raw_ptr,
    kv_a_norm_w_ptr,
    pos_ptr,
    doc_ids_ptr,
    freqs_ri_ptr,
    q_nope_htd_ptr,
    q_abs_ptr,
    d_pool_bf16_ptr,
    d_bt_ptr,
    latent_out_ptr,
    num_tokens,
    q_raw_stride_t,
    qn_htd_stride_h,
    kv_a_stride_t,
    latent_out_stride_t,
    rope_max_len,
    d_bt_stride_b,
    d_mb,
    d_tpb,
    d_eb,
    d_blk_stride_bf16,
    norm_eps,
    d_kv_out_ptr,
    HEADS_PER_CTA: tl.constexpr = 8,
    DO_KV: tl.constexpr = True,
    WRITE_PAGED: tl.constexpr = True,
    WRITE_CONTIG: tl.constexpr = False,
    FP8_PAGED: tl.constexpr = False,
    EMIT_DEQUANT_CONTIG: tl.constexpr = False,
    DO_Q: tl.constexpr = True,
    NVFP4_PAGED: tl.constexpr = False,
):
    pid_t = tl.program_id(0).to(tl.int64)
    pid_hb = tl.program_id(1).to(tl.int64)
    if pid_t >= num_tokens:
        return

    p = tl.load(pos_ptr + pid_t).to(tl.int64)
    safe_p = tl.maximum(0, tl.minimum(p, rope_max_len - 1))
    p32 = tl.arange(0, 32)
    cos_v = tl.load(freqs_ri_ptr + safe_p * 64 + p32 * 2)
    sin_v = tl.load(freqs_ri_ptr + safe_p * 64 + p32 * 2 + 1)

    if DO_Q and pid_hb < 8:
        h_offs = pid_hb * HEADS_PER_CTA + tl.arange(0, HEADS_PER_CTA).to(tl.int64)
        in_base = q_raw_ptr + pid_t * q_raw_stride_t + h_offs[:, None] * 256
        c128 = tl.arange(0, 128)
        c64 = 128 + tl.arange(0, 64)
        qn_dst = q_nope_htd_ptr + h_offs[:, None] * qn_htd_stride_h + pid_t * 192
        tl.store(qn_dst + c128[None, :], tl.load(in_base + c128[None, :]))
        tl.store(qn_dst + c64[None, :], tl.load(in_base + c64[None, :]))

        pe_f32 = tl.load(in_base + (192 + tl.arange(0, 64))[None, :]).to(tl.float32)
        pe_even, pe_odd = tl.split(tl.reshape(pe_f32, (HEADS_PER_CTA, 32, 2)))
        rot_e = (pe_even * cos_v[None, :] - pe_odd * sin_v[None, :]).to(tl.bfloat16)
        rot_o = (pe_odd * cos_v[None, :] + pe_even * sin_v[None, :]).to(tl.bfloat16)
        tl.store(
            q_abs_ptr
            + (pid_t * 64 + h_offs[:, None]) * 576
            + 512
            + tl.arange(0, 64)[None, :],
            tl.interleave(rot_e, rot_o),
        )
        return

    if not DO_KV:
        return
    if DO_Q and pid_hb != 8:
        return

    c_offs = tl.arange(0, 512)
    in_base = kv_a_raw_ptr + pid_t * kv_a_stride_t
    c_f32 = tl.load(in_base + c_offs).to(tl.float32)
    w_f32 = tl.load(kv_a_norm_w_ptr + c_offs).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(c_f32 * c_f32, axis=0) * (1.0 / 512.0) + norm_eps)
    c_kv_bf16 = (c_f32 * rstd * w_f32).to(tl.bfloat16)

    k_pe_even = tl.load(in_base + 512 + p32 * 2).to(tl.float32)
    k_pe_odd = tl.load(in_base + 512 + p32 * 2 + 1).to(tl.float32)
    rot_e = (k_pe_even * cos_v - k_pe_odd * sin_v).to(tl.bfloat16)
    rot_o = (k_pe_odd * cos_v + k_pe_even * sin_v).to(tl.bfloat16)
    k_pe_rot = tl.interleave(rot_e, rot_o)
    r_offs = 512 + tl.arange(0, 64)

    if FP8_PAGED and (WRITE_CONTIG or WRITE_PAGED or EMIT_DEQUANT_CONTIG):
        tiles = tl.reshape(c_kv_bf16.to(tl.float32), (4, 128))
        amax = tl.max(tl.abs(tiles), axis=1)
        fp8_scale = tl.exp2(tl.ceil(tl.log2(tl.maximum(amax * (1.0 / 448.0), 1e-30))))
        q_fp8_tiles = tl.minimum(
            tl.maximum(tiles / fp8_scale[:, None], -448.0), 448.0
        ).to(tl.float8e4nv)
        q_u8_flat = tl.reshape(q_fp8_tiles.to(tl.uint8, bitcast=True), (512,))
        if EMIT_DEQUANT_CONTIG:
            deq_bf16 = tl.reshape(
                (q_fp8_tiles.to(tl.float32) * fp8_scale[:, None]).to(tl.bfloat16),
                (512,),
            )
            deq_base = d_kv_out_ptr + pid_t * 576
            tl.store(deq_base + c_offs, deq_bf16)
            tl.store(deq_base + r_offs, k_pe_rot)
    elif NVFP4_PAGED and EMIT_DEQUANT_CONTIG:
        deq_bf16 = _nvfp4_load_unpack_dequant_only_512(c_kv_bf16)
        deq_base = d_kv_out_ptr + pid_t * 576
        tl.store(deq_base + c_offs, deq_bf16)
        tl.store(deq_base + r_offs, k_pe_rot)

    if WRITE_CONTIG:
        out_base = latent_out_ptr + pid_t * latent_out_stride_t
        if FP8_PAGED:
            out_u8 = out_base.to(tl.pointer_type(tl.uint8))
            tl.store(out_u8 + c_offs, q_u8_flat)
            f32p = out_u8.to(tl.pointer_type(tl.float32))
            tl.store(f32p + 128 + tl.arange(0, 4), fp8_scale)
            tl.store(out_base + 264 + tl.arange(0, 64), k_pe_rot)
        elif NVFP4_PAGED:
            _d_kv_store_416(c_kv_bf16, k_pe_rot, out_base.to(tl.pointer_type(tl.uint8)))
        else:
            tl.store(out_base + c_offs, c_kv_bf16)
            tl.store(out_base + r_offs, k_pe_rot)

    if WRITE_PAGED:
        if p < 0:
            return
        doc_id = tl.load(doc_ids_ptr + pid_t).to(tl.int64)
        col = p // d_tpb
        if col >= d_mb:
            return
        phys_blk = tl.load(d_bt_ptr + doc_id * d_bt_stride_b + col).to(tl.int64)
        if phys_blk <= 0:
            return
        d_ratio = d_tpb // d_eb
        ent = (p % d_tpb) // d_ratio
        if FP8_PAGED:
            dst_u8 = d_pool_bf16_ptr + phys_blk * d_blk_stride_bf16 + ent * 656
            tl.store(dst_u8 + c_offs, q_u8_flat)
            f32p = dst_u8.to(tl.pointer_type(tl.float32))
            tl.store(f32p + 128 + tl.arange(0, 4), fp8_scale)
            bf16p = dst_u8.to(tl.pointer_type(tl.bfloat16))
            tl.store(bf16p + 264 + tl.arange(0, 64), k_pe_rot)
        elif NVFP4_PAGED:
            _d_kv_store_416(
                c_kv_bf16,
                k_pe_rot,
                d_pool_bf16_ptr + phys_blk * d_blk_stride_bf16 + ent * 416,
            )
        else:
            dst_base = d_pool_bf16_ptr + phys_blk * d_blk_stride_bf16 + ent * 576
            tl.store(dst_base + c_offs, c_kv_bf16)
            tl.store(dst_base + r_offs, k_pe_rot)


class ErnieFusedDAttention(torch.nn.Module):
    """Fused ERNIE-5.5 D-layer attention (latent MQA + FP8 DSA top-k)."""

    def __init__(
        self,
        args,
        layer_weights: Dict[str, torch.Tensor],
        *,
        consume_weights: bool = False,
    ):
        super().__init__()
        self.args = args
        self.heads = int(args.d_heads)
        self.nope = int(args.d_qk_nope_head_dim)
        self.rope = int(args.d_qk_rope_head_dim)
        self.v_dim = int(args.d_v_head_dim)
        self.c_kv = int(args.d_kv_lora_rank)
        self.window = int(args.window_size)
        self.topk = int(args.index_topk)
        self.index_n_heads = int(args.index_n_heads)
        self.index_head_dim = int(args.index_head_dim)
        self.norm_eps = float(args.norm_eps)
        try:
            self.apply_latent_fp8_qdq = bool(args.is_nvfp4_kv)
        except AttributeError:
            self.apply_latent_fp8_qdq = False
        self.w_total_scale = float(
            (self.index_n_heads**-0.5)
            * (self.index_head_dim**-0.5)
            * (self.index_head_dim**-0.5)
        )

        try:
            is_mutable_weights = callable(layer_weights.pop)
        except AttributeError:
            is_mutable_weights = False
        can_pop = bool(consume_weights and is_mutable_weights)

        def _pop(*keys: str) -> None:
            if can_pop:
                for key in keys:
                    layer_weights.pop(key, None)

        device = layer_weights[W.ernie_attn_q_a_w].device

        self.q_a_kv_a = ErnieMergedFp8Linear(
            [
                (
                    layer_weights[W.ernie_attn_q_a_w],
                    (
                        layer_weights[W.ernie_attn_q_a_s]
                        if W.ernie_attn_q_a_s in layer_weights
                        else None
                    ),
                ),
                (
                    layer_weights[W.ernie_attn_kv_a_w],
                    (
                        layer_weights[W.ernie_attn_kv_a_s]
                        if W.ernie_attn_kv_a_s in layer_weights
                        else None
                    ),
                ),
            ]
        )
        _pop(
            W.ernie_attn_q_a_w,
            W.ernie_attn_q_a_s,
            W.ernie_attn_kv_a_w,
            W.ernie_attn_kv_a_s,
        )

        idx_wk = layer_weights[W.ernie_indexer_wk].to(
            device=device, dtype=torch.bfloat16
        )
        idx_wproj = layer_weights[W.ernie_indexer_weights_proj_w].to(
            device=device, dtype=torch.bfloat16
        )
        self.register_buffer(
            "idx_wk_w_t",
            torch.cat([idx_wk, idx_wproj], dim=0).t().contiguous(),
            persistent=False,
        )
        del idx_wk, idx_wproj
        _pop(W.ernie_indexer_wk, W.ernie_indexer_weights_proj_w)

        self.register_buffer(
            "q_a_norm_w",
            layer_weights[W.ernie_attn_qa_norm]
            .to(device=device, dtype=torch.bfloat16)
            .contiguous(),
            persistent=False,
        )
        self.register_buffer(
            "kv_a_norm_w",
            layer_weights[W.ernie_attn_kva_norm]
            .to(device=device, dtype=torch.bfloat16)
            .contiguous(),
            persistent=False,
        )
        self.register_buffer(
            "idx_k_norm_w_f32",
            layer_weights[W.ernie_indexer_k_norm_w]
            .to(device=device, dtype=torch.float32)
            .contiguous(),
            persistent=False,
        )
        self.register_buffer(
            "idx_k_norm_b_f32",
            layer_weights[W.ernie_indexer_k_norm_b]
            .to(device=device, dtype=torch.float32)
            .contiguous(),
            persistent=False,
        )
        _pop(
            W.ernie_attn_qa_norm,
            W.ernie_attn_kva_norm,
            W.ernie_indexer_k_norm_w,
            W.ernie_indexer_k_norm_b,
        )

        q_b_w = layer_weights[W.ernie_attn_q_b_w]
        q_b_s = (
            layer_weights[W.ernie_attn_q_b_s]
            if W.ernie_attn_q_b_s in layer_weights
            else None
        )
        d_gate_w = layer_weights[W.ernie_attn_gate_w]
        d_gate_s = (
            layer_weights[W.ernie_attn_gate_s]
            if W.ernie_attn_gate_s in layer_weights
            else None
        )
        idx_wq_b_w = layer_weights[W.ernie_indexer_wq_b_w]
        idx_wq_b_s = (
            layer_weights[W.ernie_indexer_wq_b_s]
            if W.ernie_indexer_wq_b_s in layer_weights
            else None
        )
        base_pairs = [(q_b_w, q_b_s), (d_gate_w, d_gate_s)]
        if q_b_s is not None and idx_wq_b_s is None:
            self.q_b_gate_idx = None
            self.q_b_gate = ErnieMergedFp8Linear(base_pairs)
            self.idx_wq_b = ErnieFp8Linear(idx_wq_b_w, None)
            _q_b_gate_target = self.q_b_gate
            _q_b_gate_slice_specs = [(int(w.shape[0]), s) for w, s in base_pairs]
        else:
            all_pairs = [*base_pairs, (idx_wq_b_w, idx_wq_b_s)]
            self.q_b_gate_idx = ErnieMergedFp8Linear(all_pairs)
            self.q_b_gate = None
            self.idx_wq_b = None
            _q_b_gate_target = self.q_b_gate_idx
            _q_b_gate_slice_specs = [(int(w.shape[0]), s) for w, s in all_pairs]
        _pop(
            W.ernie_attn_q_b_w,
            W.ernie_attn_q_b_s,
            W.ernie_attn_gate_w,
            W.ernie_attn_gate_s,
            W.ernie_indexer_wq_b_w,
            W.ernie_indexer_wq_b_s,
        )

        kv_b_deq = Fp8BlockLinear(
            layer_weights[W.ernie_attn_kv_b_w],
            (
                layer_weights[W.ernie_attn_kv_b_s]
                if W.ernie_attn_kv_b_s in layer_weights
                else None
            ),
        ).weight.to(device=device, dtype=torch.bfloat16)
        _pop(W.ernie_attn_kv_b_w, W.ernie_attn_kv_b_s)
        per_head = kv_b_deq.view(self.heads, self.nope + self.v_dim, self.c_kv)
        self.register_buffer(
            "w_uk_t", per_head[:, : self.nope].contiguous(), persistent=False
        )
        self.register_buffer(
            "w_uv_t",
            per_head[:, self.nope :].transpose(1, 2).contiguous(),
            persistent=False,
        )
        del kv_b_deq, per_head

        self.register_buffer(
            "softmax_offset_f32",
            layer_weights[W.ernie_attn_softmax_offset]
            .to(device=device, dtype=torch.float32)
            .contiguous(),
            persistent=False,
        )
        _pop(W.ernie_attn_softmax_offset)

        u_w = layer_weights[W.ernie_vha_u].to(device=device)
        v_w = layer_weights[W.ernie_vha_v].to(device=device)
        self.vha_is_identity = is_vha_identity(v_w)
        vha_mix = (
            None
            if self.vha_is_identity
            else build_vha_matrix(u_w.float(), v_w.float(), dtype=torch.bfloat16)
        )
        self.register_buffer("vha_mix", vha_mix, persistent=False)
        del u_w, v_w
        _pop(W.ernie_vha_u, W.ernie_vha_v)

        self.o_proj = ErnieFp8Linear(
            layer_weights[W.ernie_attn_o_w],
            (
                layer_weights[W.ernie_attn_o_s]
                if W.ernie_attn_o_s in layer_weights
                else None
            ),
        )
        _pop(W.ernie_attn_o_w, W.ernie_attn_o_s)

        init_rope_len = _rope_table_len(max(int(args.max_seq_len) + 256, 8192))
        self.register_buffer(
            "freqs_ri",
            _get_or_build_rope_freqs_ri(
                self.rope,
                init_rope_len,
                0,
                args.rope_theta,
                1.0,
                1,
                32,
                device=device,
            ),
            persistent=False,
        )
        self.register_buffer(
            "hadamard_128_bf16",
            _get_or_build_hadamard_128_bf16(device),
            persistent=False,
        )
        self._freqs_len: int = int(self.freqs_ri.shape[0])
        self._q_a_kv_a_scale_dtype: Optional[torch.dtype] = (
            (torch.int32 if _linear_scale_ue8m0(self.q_a_kv_a) else torch.float32)
            if self.q_a_kv_a.is_deepgemm
            else None
        )
        self._q_b_gate_idx_ue8m0: bool = _linear_scale_ue8m0(_q_b_gate_target)
        self._q_b_gate_idx_sm103_chunks = (
            _build_sm103_n_chunks(
                _q_b_gate_slice_specs,
                int(q_b_w.shape[1]),
            )
            if (
                _is_sm103(device)
                and _q_b_gate_target.is_deepgemm
                and self._q_b_gate_idx_ue8m0
            )
            else None
        )
        del q_b_w, q_b_s, d_gate_w, d_gate_s, idx_wq_b_w, idx_wq_b_s
        self._o_proj_ue8m0: bool = _linear_scale_ue8m0(self.o_proj)
        if bool(args.has_flashindexer):
            gate_w = layer_weights[W.ernie_indexer_gate_w]
            gate_b = (
                layer_weights[W.ernie_indexer_gate_bias]
                if W.ernie_indexer_gate_bias in layer_weights
                else None
            )
        else:
            gate_w = None
            gate_b = None
        self.register_buffer(
            "idx_gate_w",
            (
                None
                if gate_w is None
                else gate_w.to(device=device, dtype=torch.bfloat16).contiguous()
            ),
            persistent=False,
        )
        self.register_buffer(
            "idx_gate_bias_f32",
            (
                None
                if gate_b is None
                else gate_b.to(device=device, dtype=torch.float32).contiguous()
            ),
            persistent=False,
        )
        self.flashindexer_topk_heads: int = int(args.flashindexer_topk_heads)
        _pop(W.ernie_indexer_gate_w, W.ernie_indexer_gate_bias)
        self._paged_pool_cache: Optional[Any] = None

    def _maybe_grow_rope(self, max_pos_hint: int) -> None:
        if (
            max_pos_hint > self._freqs_len
            and not torch.cuda.is_current_stream_capturing()
        ):
            self.freqs_ri = _get_or_build_rope_freqs_ri(
                self.rope,
                max_pos_hint,
                0,
                self.args.rope_theta,
                1.0,
                1,
                32,
                device=self.freqs_ri.device,
            )
            self._freqs_len = int(self.freqs_ri.shape[0])

    def _get_paged_pools(self, kv_cache: Any, layer_id: int) -> Tuple[
        Tuple[torch.Tensor, int, int, int, int, bool],
        Tuple[torch.Tensor, torch.Tensor, int, int, int, int, int],
    ]:
        lid = int(layer_id)
        d_base = kv_cache.get_layer_cache(lid, D_KV_TAG).kv_cache_base
        idx_base = kv_cache.get_layer_cache(lid, INDEXER_KV_TAG).kv_cache_base
        pc = self._paged_pool_cache
        if (
            pc is not None
            and pc[0]() is kv_cache
            and pc[1] == lid
            and pc[2]() is d_base
            and pc[3]() is idx_base
        ):
            return pc[4], pc[5]
        d_tpb_geom, d_eb_geom = pool_geometry_for_tag(kv_cache, D_KV_TAG)
        d_row_bytes = int(d_base.shape[1]) * int(d_base.element_size())
        d_entry_bytes = d_row_bytes // max(1, int(d_eb_geom))
        d_fp8_paged = d_entry_bytes == 656
        d_nvfp4_paged = d_entry_bytes == 416
        if d_fp8_paged:
            d_views_base = fused_typed_pool_2d(
                kv_cache, lid, D_KV_TAG, torch.uint8, 656
            )
        elif d_nvfp4_paged:
            d_views_base = fused_typed_pool_2d(
                kv_cache, lid, D_KV_TAG, torch.uint8, 416
            )
        else:
            d_views_base = fused_typed_pool_2d(
                kv_cache, lid, D_KV_TAG, torch.bfloat16, 576
            )
        d_views = (*d_views_base, d_fp8_paged, d_nvfp4_paged)
        idx_views = fused_indexer_pool_views(kv_cache, lid, INDEXER_KV_TAG)
        try:
            kv_wr = weakref.ref(kv_cache)
        except TypeError:
            kv_wr = None
        if kv_wr is not None:
            self._paged_pool_cache = (
                kv_wr,
                lid,
                weakref.ref(d_base),
                weakref.ref(idx_base),
                d_views,
                idx_views,
            )
        return d_views, idx_views

    def _project_q_b_gate_idx(
        self, q_a_raw: torch.Tensor, num_tokens: int, device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Norm ``q_a_raw`` and compute ``(q_raw, gate_raw, q_idx_raw)``."""
        if self.q_b_gate_idx is not None:
            target = self.q_b_gate_idx
            c_q_fp8, c_q_s = fused_rmsnorm_fp8_quant_1x128(
                q_a_raw,
                self.q_a_norm_w,
                norm_eps=self.norm_eps,
                scale_ue8m0=self._q_b_gate_idx_ue8m0,
            )
            q_idx_raw = None
        else:
            assert self.q_b_gate is not None and self.idx_wq_b is not None
            target = self.q_b_gate
            qf = q_a_raw.to(torch.float32)
            rstd = torch.rsqrt(qf.pow(2).mean(dim=-1, keepdim=True) + self.norm_eps)
            c_q_bf16 = (qf * rstd * self.q_a_norm_w.to(torch.float32)).to(q_a_raw.dtype)
            q_idx_raw = self.idx_wq_b(c_q_bf16)
            c_q_fp8, c_q_s = fp8_group_quant_1x128(
                c_q_bf16, scale_ue8m0=self._q_b_gate_idx_ue8m0
            )

        if num_tokens >= 4096 and self._q_b_gate_idx_sm103_chunks is not None:
            outs = _forward_sm103_n_chunked(
                c_q_fp8,
                c_q_s,
                target.weight,
                self._q_b_gate_idx_sm103_chunks,
                num_tokens,
                device,
            )
        else:
            outs = target.forward_quantized(c_q_fp8, c_q_s)
        return outs if q_idx_raw is None else (outs[0], outs[1], q_idx_raw)

    def _finish_output(
        self, latent_out: torch.Tensor, gate_raw: torch.Tensor
    ) -> torch.Tensor:
        if self.apply_latent_fp8_qdq:
            latent_out = fp8_group128_ue8m0_qdq(latent_out)
        v_proj = d_project_v(latent_out, w_uv_t=self.w_uv_t, contiguous=False)
        y_fp8, y_scale = ernie_vha_sigmoid_gate_mul_fp8_quant(
            v_proj,
            gate_raw,
            vha_mix=self.vha_mix,
            is_identity=self.vha_is_identity,
            scale_ue8m0=self._o_proj_ue8m0,
        )
        return self.o_proj.forward_quantized(y_fp8, y_scale)

    def forward_paged(
        self,
        x: torch.Tensor,
        layer_id: int,
        kv_cache: Any,
        meta: ErnieAttnStepMeta,
        *,
        x_prequant: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Paged forward (prefill, decode, target verify, and CUDA graph)."""
        T = int(x.shape[0])
        if T == 0:
            return torch.empty_like(x)
        x_2d = x.reshape(T, -1)
        self._maybe_grow_rope(meta.max_pos_hint)

        if (
            x_prequant is not None
            and self._q_a_kv_a_scale_dtype is not None
            and x_prequant[1].dtype == self._q_a_kv_a_scale_dtype
        ):
            q_a_raw, kv_a_raw = self.q_a_kv_a.forward_quantized(
                x_prequant[0], x_prequant[1]
            )
        else:
            q_a_raw, kv_a_raw = self.q_a_kv_a(x_2d)
        idx_kw_raw = torch.matmul(x_2d, self.idx_wk_w_t)
        q_raw, gate_raw, q_idx_raw = self._project_q_b_gate_idx(q_a_raw, T, x.device)
        del q_a_raw

        # D-KV pool view: bf16/576, 656 B FP8, or 416 B NVFP4 container.
        (
            (
                d_pool_bf16,
                d_blk_stride_bf16,
                d_num_blocks,
                d_tpb,
                d_eb,
                d_fp8_paged,
                d_nvfp4_paged,
            ),
            (
                idx_pool_fp8,
                idx_pool_f32,
                idx_block_stride_bytes,
                idx_entry_bytes,
                _,
                idx_tpb,
                idx_eb,
            ),
        ) = self._get_paged_pools(kv_cache, layer_id)
        d_bt = meta.block_tables[D_KV_TAG]
        idx_bt = meta.block_tables[INDEXER_KV_TAG]

        fi_gate_w = self.idx_gate_w if meta.is_prefill else None
        fi_gate_bias = self.idx_gate_bias_f32 if meta.is_prefill else None
        fi_hidden = x_2d if (meta.is_prefill and fi_gate_w is not None) else None
        fi_need_q_score = (not meta.is_prefill) or (
            int(meta.d_max_seqlen_k) > int(self.topk) + int(self.window)
        )

        q_nope_htd = torch.empty((64, T, 192), dtype=torch.bfloat16, device=x.device)
        q_abs = torch.empty((T, 64, 576), dtype=torch.bfloat16, device=x.device)

        q_abs_done = False
        pregathered_k_fp8: Optional[torch.Tensor] = None
        pregathered_k_scale: Optional[torch.Tensor] = None
        pregathered_d_kv_mla: Optional[torch.Tensor] = None
        if meta.cp_ctx is not None:
            from rtp_llm.models_py.modules.dsv41.cp import (
                cp_all_gather_full_varlen,
                cp_all_gather_full_varlen_async,
                cp_wait_gather_full_varlen,
                should_async_overlap_cp_varlen,
            )

            assert meta.cp_kv_write_meta is not None
            wmeta = meta.cp_kv_write_meta
            packed_cols = 400 if d_fp8_paged else (280 if d_nvfp4_paged else 648)
            packed_local = torch.empty(
                (T, packed_cols), dtype=torch.bfloat16, device=x.device
            )
            latent_out = (
                packed_local
                if (d_fp8_paged or d_nvfp4_paged)
                else packed_local[:, :576]
            )
            k_fp8_off = 656 if d_fp8_paged else (416 if d_nvfp4_paged else 1152)
            k_scale_idx = 196 if d_fp8_paged else (136 if d_nvfp4_paged else 320)
            k_fp8_local = packed_local.view(torch.uint8)[
                :, k_fp8_off : k_fp8_off + 128
            ].view(torch.float8_e4m3fn)
            k_scale_local = packed_local.view(torch.float32)[:, k_scale_idx]
            d_cp_overlap = (
                not torch.cuda.is_current_stream_capturing()
            ) and should_async_overlap_cp_varlen(
                T,
                meta.cp_ctx.padded_seq_len,
                packed_cols,
                x.element_size(),
            )
            if d_cp_overlap:
                _ernie_d_attn_q_kv_rope_write_kernel[(T, 1)](
                    q_raw,
                    kv_a_raw,
                    self.kv_a_norm_w,
                    meta.positions_i32,
                    meta.doc_ids_i32,
                    self.freqs_ri,
                    q_nope_htd,
                    q_abs,
                    d_pool_bf16,
                    d_bt,
                    latent_out,
                    T,
                    q_raw.stride(0),
                    q_nope_htd.stride(0),
                    kv_a_raw.stride(0),
                    packed_cols,
                    int(self.freqs_ri.shape[0]),
                    d_bt.stride(0),
                    int(d_bt.shape[1]),
                    d_tpb,
                    d_eb,
                    d_blk_stride_bf16,
                    self.norm_eps,
                    q_abs,
                    HEADS_PER_CTA=8,
                    DO_KV=True,
                    WRITE_PAGED=False,
                    WRITE_CONTIG=True,
                    FP8_PAGED=d_fp8_paged,
                    EMIT_DEQUANT_CONTIG=False,
                    DO_Q=False,
                    NVFP4_PAGED=d_nvfp4_paged,
                    num_warps=4,
                )
                del kv_a_raw, latent_out
                ernie_d_indexer_fused_ln_rope_had_quant_cache(
                    q_idx_raw,
                    idx_kw_raw,
                    self.idx_k_norm_w_f32,
                    self.idx_k_norm_b_f32,
                    meta.positions_i32,
                    meta.doc_ids_i32,
                    self.freqs_ri,
                    self.hadamard_128_bf16,
                    idx_pool_fp8,
                    idx_pool_f32,
                    idx_bt,
                    idx_block_stride_bytes,
                    idx_entry_bytes,
                    idx_tpb,
                    idx_eb,
                    norm_eps=self.norm_eps,
                    w_total_scale=self.w_total_scale,
                    num_idx_heads=self.index_n_heads,
                    k_fp8_out=k_fp8_local,
                    k_scale_out=k_scale_local,
                    write_paged=False,
                    need_q_score=False,
                )
                del k_fp8_local, k_scale_local

                cp_handle = cp_all_gather_full_varlen_async(
                    packed_local,
                    meta.cp_ctx,
                    workspace=_get_cp_async_workspace(meta),
                    profile_name="ernie55.cp.d_kv_idx",
                )
                _ernie_d_attn_q_kv_rope_write_kernel[(T, 8)](
                    q_raw,
                    q_raw,
                    self.kv_a_norm_w,
                    meta.positions_i32,
                    meta.doc_ids_i32,
                    self.freqs_ri,
                    q_nope_htd,
                    q_abs,
                    d_pool_bf16,
                    d_bt,
                    q_abs,
                    T,
                    q_raw.stride(0),
                    q_nope_htd.stride(0),
                    1,
                    1,
                    int(self.freqs_ri.shape[0]),
                    d_bt.stride(0),
                    int(d_bt.shape[1]),
                    d_tpb,
                    d_eb,
                    d_blk_stride_bf16,
                    self.norm_eps,
                    q_abs,
                    HEADS_PER_CTA=8,
                    DO_KV=False,
                    WRITE_PAGED=False,
                    WRITE_CONTIG=False,
                    FP8_PAGED=d_fp8_paged,
                    EMIT_DEQUANT_CONTIG=False,
                    DO_Q=True,
                    NVFP4_PAGED=d_nvfp4_paged,
                    num_warps=4,
                )
                del q_raw
                q_fp8, w_fold = ernie_d_indexer_fused_ln_rope_had_quant_cache(
                    q_idx_raw,
                    idx_kw_raw,
                    self.idx_k_norm_w_f32,
                    self.idx_k_norm_b_f32,
                    meta.positions_i32,
                    meta.doc_ids_i32,
                    self.freqs_ri,
                    self.hadamard_128_bf16,
                    idx_pool_fp8,
                    idx_pool_f32,
                    idx_bt,
                    idx_block_stride_bytes,
                    idx_entry_bytes,
                    idx_tpb,
                    idx_eb,
                    norm_eps=self.norm_eps,
                    w_total_scale=self.w_total_scale,
                    num_idx_heads=self.index_n_heads,
                    write_paged=False,
                    flashindexer_gate_w=fi_gate_w,
                    flashindexer_bias=fi_gate_bias,
                    hidden_2d=fi_hidden,
                    flashindexer_topk_heads=self.flashindexer_topk_heads,
                    need_q_score=fi_need_q_score,
                    skip_k=True,
                )
                del q_idx_raw, idx_kw_raw
                if self.apply_latent_fp8_qdq:
                    q_nope_htd = fp8_group128_ue8m0_qdq(q_nope_htd)
                q_abs = d_absorb_q(
                    None,
                    None,
                    None,
                    q_nope_htd=q_nope_htd,
                    w_uk_t=self.w_uk_t,
                    out=q_abs,
                    q_pe_written=True,
                )
                del q_nope_htd
                q_abs_done = True
                packed_full = cp_wait_gather_full_varlen(cp_handle)
                del cp_handle
            else:
                _ernie_d_attn_q_kv_rope_write_kernel[(T, 9)](
                    q_raw,
                    kv_a_raw,
                    self.kv_a_norm_w,
                    meta.positions_i32,
                    meta.doc_ids_i32,
                    self.freqs_ri,
                    q_nope_htd,
                    q_abs,
                    d_pool_bf16,
                    d_bt,
                    latent_out,
                    T,
                    q_raw.stride(0),
                    q_nope_htd.stride(0),
                    kv_a_raw.stride(0),
                    packed_cols,
                    int(self.freqs_ri.shape[0]),
                    d_bt.stride(0),
                    int(d_bt.shape[1]),
                    d_tpb,
                    d_eb,
                    d_blk_stride_bf16,
                    self.norm_eps,
                    q_abs,
                    HEADS_PER_CTA=8,
                    DO_KV=True,
                    WRITE_PAGED=False,
                    WRITE_CONTIG=True,
                    FP8_PAGED=d_fp8_paged,
                    EMIT_DEQUANT_CONTIG=False,
                    NVFP4_PAGED=d_nvfp4_paged,
                    num_warps=4,
                )
                del q_raw, kv_a_raw, latent_out

                q_fp8, w_fold = ernie_d_indexer_fused_ln_rope_had_quant_cache(
                    q_idx_raw,
                    idx_kw_raw,
                    self.idx_k_norm_w_f32,
                    self.idx_k_norm_b_f32,
                    meta.positions_i32,
                    meta.doc_ids_i32,
                    self.freqs_ri,
                    self.hadamard_128_bf16,
                    idx_pool_fp8,
                    idx_pool_f32,
                    idx_bt,
                    idx_block_stride_bytes,
                    idx_entry_bytes,
                    idx_tpb,
                    idx_eb,
                    norm_eps=self.norm_eps,
                    w_total_scale=self.w_total_scale,
                    num_idx_heads=self.index_n_heads,
                    k_fp8_out=k_fp8_local,
                    k_scale_out=k_scale_local,
                    write_paged=False,
                    flashindexer_gate_w=fi_gate_w,
                    flashindexer_bias=fi_gate_bias,
                    hidden_2d=fi_hidden,
                    flashindexer_topk_heads=self.flashindexer_topk_heads,
                    need_q_score=fi_need_q_score,
                )
                del q_idx_raw, idx_kw_raw, k_fp8_local, k_scale_local
                packed_full = cp_all_gather_full_varlen(
                    packed_local, meta.cp_ctx, profile_name="ernie55.cp.d_kv_idx"
                )
            del packed_local
            if wmeta.num_tokens > 0:
                try:
                    restore_pos = meta.cp_ctx.gather_restore_positions
                except AttributeError:
                    restore_pos = None
                cp_bypass = (
                    meta.is_prefill
                    and meta.all_prefix_zero
                    and int(wmeta.num_tokens) == int(meta.d_total_kv)
                    and int(packed_full.shape[0]) == int(wmeta.num_tokens)
                    and restore_pos is None
                )
                if cp_bypass and fi_need_q_score:
                    pregathered_k_fp8 = torch.empty(
                        (int(wmeta.num_tokens), 128),
                        dtype=torch.float8_e4m3fn,
                        device=x.device,
                    )
                    pregathered_k_scale = torch.empty(
                        (int(wmeta.num_tokens),),
                        dtype=torch.float32,
                        device=x.device,
                    )
                if cp_bypass and (d_fp8_paged or d_nvfp4_paged):
                    pregathered_d_kv_mla = torch.empty(
                        (int(wmeta.num_tokens), 1, 576),
                        dtype=torch.bfloat16,
                        device=x.device,
                    )
                _ernie_d_cp_write_paged_pools_kernel[(wmeta.num_tokens,)](
                    packed_full,
                    wmeta.positions_i32,
                    wmeta.doc_ids_i32,
                    d_pool_bf16,
                    d_bt,
                    idx_pool_fp8,
                    idx_pool_f32,
                    idx_bt,
                    wmeta.num_tokens,
                    packed_full.stride(0),
                    d_bt.stride(0),
                    int(d_bt.shape[1]),
                    d_tpb,
                    d_eb,
                    d_blk_stride_bf16,
                    idx_bt.stride(0),
                    int(idx_bt.shape[1]),
                    idx_tpb,
                    idx_eb,
                    idx_block_stride_bytes,
                    idx_entry_bytes,
                    (
                        pregathered_k_fp8
                        if pregathered_k_fp8 is not None
                        else idx_pool_fp8
                    ),
                    (
                        pregathered_k_scale
                        if pregathered_k_scale is not None
                        else idx_pool_f32
                    ),
                    pregathered_d_kv_mla if pregathered_d_kv_mla is not None else q_abs,
                    FP8_PAGED=d_fp8_paged,
                    FP8_PACKED=d_fp8_paged,
                    EMIT_K_OUT=(pregathered_k_fp8 is not None),
                    EMIT_D_KV_OUT=(pregathered_d_kv_mla is not None),
                    NVFP4_PAGED=d_nvfp4_paged,
                    NVFP4_PACKED=d_nvfp4_paged,
                    num_warps=4,
                )
            del packed_full
        else:
            noncp_bypass = (
                meta.is_prefill
                and meta.all_prefix_zero
                and T > 0
                and T == int(meta.d_total_kv)
            )
            if noncp_bypass and (d_fp8_paged or d_nvfp4_paged):
                pregathered_d_kv_mla = torch.empty(
                    (T, 1, 576), dtype=torch.bfloat16, device=x.device
                )
            _ernie_d_attn_q_kv_rope_write_kernel[(T, 9)](
                q_raw,
                kv_a_raw,
                self.kv_a_norm_w,
                meta.positions_i32,
                meta.doc_ids_i32,
                self.freqs_ri,
                q_nope_htd,
                q_abs,
                d_pool_bf16,
                d_bt,
                d_pool_bf16,
                T,
                q_raw.stride(0),
                q_nope_htd.stride(0),
                kv_a_raw.stride(0),
                576,
                int(self.freqs_ri.shape[0]),
                d_bt.stride(0),
                int(d_bt.shape[1]),
                d_tpb,
                d_eb,
                d_blk_stride_bf16,
                self.norm_eps,
                pregathered_d_kv_mla if pregathered_d_kv_mla is not None else q_abs,
                HEADS_PER_CTA=8,
                DO_KV=True,
                WRITE_PAGED=True,
                WRITE_CONTIG=False,
                FP8_PAGED=d_fp8_paged,
                EMIT_DEQUANT_CONTIG=(pregathered_d_kv_mla is not None),
                NVFP4_PAGED=d_nvfp4_paged,
                num_warps=4,
            )
            del q_raw, kv_a_raw

            if noncp_bypass and fi_need_q_score:
                pregathered_k_fp8 = torch.empty(
                    (T, 128), dtype=torch.float8_e4m3fn, device=x.device
                )
                pregathered_k_scale = torch.empty(
                    (T,), dtype=torch.float32, device=x.device
                )
            q_fp8, w_fold = ernie_d_indexer_fused_ln_rope_had_quant_cache(
                q_idx_raw,
                idx_kw_raw,
                self.idx_k_norm_w_f32,
                self.idx_k_norm_b_f32,
                meta.positions_i32,
                meta.doc_ids_i32,
                self.freqs_ri,
                self.hadamard_128_bf16,
                idx_pool_fp8,
                idx_pool_f32,
                idx_bt,
                idx_block_stride_bytes,
                idx_entry_bytes,
                idx_tpb,
                idx_eb,
                norm_eps=self.norm_eps,
                w_total_scale=self.w_total_scale,
                num_idx_heads=self.index_n_heads,
                k_fp8_out=pregathered_k_fp8,
                k_scale_out=pregathered_k_scale,
                write_paged=True,
                flashindexer_gate_w=fi_gate_w,
                flashindexer_bias=fi_gate_bias,
                hidden_2d=fi_hidden,
                flashindexer_topk_heads=self.flashindexer_topk_heads,
                need_q_score=fi_need_q_score,
            )
            del q_idx_raw, idx_kw_raw

        if not q_abs_done:
            if self.apply_latent_fp8_qdq:
                q_nope_htd = fp8_group128_ue8m0_qdq(q_nope_htd)
            q_abs = d_absorb_q(
                None,
                None,
                None,
                q_nope_htd=q_nope_htd,
                w_uk_t=self.w_uk_t,
                out=q_abs,
                q_pe_written=True,
            )
            del q_nope_htd

        assert meta.d_remote_lens_i32 is not None
        d_kv_mla, d_indices, d_topk_len = ernie_d_paged_fp8_indexer(
            q_fp8,
            w_fold,
            meta.positions_i32,
            meta.doc_ids_i32,
            meta.req_seq_end_i32,
            meta.d_remote_lens_i32,
            idx_pool_fp8,
            idx_pool_f32,
            idx_bt,
            idx_block_stride_bytes,
            idx_entry_bytes,
            idx_tpb,
            idx_eb,
            d_pool_bf16,
            d_bt,
            d_blk_stride_bf16,
            d_num_blocks,
            d_tpb,
            d_eb,
            is_prefill=meta.is_prefill,
            window_size=self.window,
            topk=self.topk,
            total_d_kv=meta.d_total_kv,
            max_seqlen_k=meta.d_max_seqlen_k,
            cu_kv_i32=meta.d_cu_kv_i32,
            ks_i32=meta.d_ks_i32,
            ke_i32=meta.d_ke_i32,
            max_ctx_len=meta.d_max_ctx_len,
            zero_offsets_i32=meta.d_zero_offsets_i32,
            logits_buf=meta.d_logits_buf,
            top_remote_buf=meta.d_top_remote_buf,
            out_indices_buf=meta.d_indices_buf,
            topk_len_buf=meta.d_topk_len_buf,
            selected_kv_buf=meta.d_selected_kv_buf,
            topk_workspace_buf=meta.d_topk_workspace_buf,
            batch_size=meta.batch_size,
            q_len_per_req=meta.q_len_per_req,
            is_draft_prefill=meta.is_draft_prefill,
            dg_bt_buf=meta.d_dg_bt_buf,
            dg_bt_precomputed=meta.d_dg_bt_active,
            dg_schedule_precomputed=meta.d_dg_schedule,
            dg_next_n_precomputed=meta.d_dg_next_n,
            flashindexer_gate_w=fi_gate_w,
            flashindexer_bias=fi_gate_bias,
            hidden_2d=fi_hidden,
            flashindexer_topk_heads=self.flashindexer_topk_heads,
            pregathered_k_fp8=pregathered_k_fp8,
            pregathered_k_scale=pregathered_k_scale,
            pregathered_d_kv_mla=pregathered_d_kv_mla,
        )
        del q_fp8, w_fold, pregathered_k_fp8, pregathered_k_scale, pregathered_d_kv_mla

        if d_topk_len is not None and meta.d_mla_sched_cache is None:
            meta.d_mla_sched_cache = {}
        latent_out = ernie_d_sparse_attn(
            q_abs,
            d_kv_mla,
            d_indices,
            self.softmax_offset_f32,
            topk_length=d_topk_len,
            page_size=d_tpb if d_kv_mla.dtype == torch.uint8 else None,
            step_sched_cache=meta.d_mla_sched_cache,
            step_sched_tag=(int(self.window), int(self.topk)),
        )
        del q_abs, d_kv_mla, d_indices, d_topk_len
        return self._finish_output(latent_out, gate_raw)

    def forward(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        cu_seqlens: torch.Tensor,
        *,
        x_prequant: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Standalone non-paged forward ``(x [T, dim], positions [T], cu_seqlens [B+1])``."""
        T = int(x.shape[0])
        if T == 0:
            return torch.empty_like(x)
        x_2d = x.reshape(T, -1)
        pos_i32 = (
            positions
            if (positions.dtype == torch.int32 and positions.is_contiguous())
            else positions.to(torch.int32).contiguous()
        )
        cu_i32 = (
            cu_seqlens
            if (cu_seqlens.dtype == torch.int32 and cu_seqlens.is_contiguous())
            else cu_seqlens.to(torch.int32).contiguous()
        )
        self._maybe_grow_rope(max(T + 256, int(self.args.max_seq_len)))

        if _can_reuse_prequant(self.q_a_kv_a, x_prequant):
            assert x_prequant is not None
            q_a_raw, kv_a_raw = self.q_a_kv_a.forward_quantized(
                x_prequant[0], x_prequant[1]
            )
        else:
            q_a_raw, kv_a_raw = self.q_a_kv_a(x_2d)
        idx_kw_raw = torch.matmul(x_2d, self.idx_wk_w_t)
        q_raw, gate_raw, q_idx_raw = self._project_q_b_gate_idx(q_a_raw, T, x.device)

        latent = torch.empty((T, 576), dtype=torch.bfloat16, device=x.device)
        q_nope_htd = torch.empty((64, T, 192), dtype=torch.bfloat16, device=x.device)
        q_abs = torch.empty((T, 64, 576), dtype=torch.bfloat16, device=x.device)
        _ernie_d_attn_q_kv_rope_write_kernel[(T, 9)](
            q_raw,
            kv_a_raw,
            self.kv_a_norm_w,
            pos_i32,
            pos_i32,
            self.freqs_ri,
            q_nope_htd,
            q_abs,
            latent,
            pos_i32,
            latent,
            T,
            q_raw.stride(0),
            q_nope_htd.stride(0),
            kv_a_raw.stride(0),
            576,
            int(self.freqs_ri.shape[0]),
            0,
            0,
            256,
            256,
            576,
            self.norm_eps,
            q_abs,
            HEADS_PER_CTA=8,
            DO_KV=True,
            WRITE_PAGED=False,
            WRITE_CONTIG=True,
            FP8_PAGED=False,
            EMIT_DEQUANT_CONTIG=False,
            num_warps=4,
        )

        num_idx_h = self.index_n_heads
        qk_rot = torch.empty(
            (T * (num_idx_h + 1), 128), dtype=torch.bfloat16, device=x.device
        )
        _ernie_d_indexer_ln_rope_kernel[(T, num_idx_h + 1)](
            q_idx_raw,
            idx_kw_raw,
            self.idx_k_norm_w_f32,
            self.idx_k_norm_b_f32,
            pos_i32,
            self.freqs_ri,
            qk_rot,
            T,
            q_idx_raw.stride(0),
            idx_kw_raw.stride(0),
            int(self.freqs_ri.shape[0]),
            self.norm_eps,
            NUM_IDX_HEADS=num_idx_h,
            num_warps=2,
        )
        q_idx_rot = qk_rot[: T * num_idx_h].view(T, num_idx_h, 128)
        k_idx_rot = qk_rot[T * num_idx_h :]
        w_scaled = idx_kw_raw[:, 128:].float() * (
            (self.index_n_heads**-0.5) * (self.index_head_dim**-0.5)
        )
        if (
            self.idx_gate_w is not None
            and self.idx_gate_bias_f32 is not None
            and self.flashindexer_topk_heads < num_idx_h
        ):
            q_idx_rot, w_scaled = flashindexer_select_heads_fused(
                q_idx_rot,
                w_scaled,
                self.idx_gate_w,
                self.idx_gate_bias_f32,
                x_2d,
                topk_heads=self.flashindexer_topk_heads,
            )
        d_indices, d_topk_len = ernie_d_fp8_indexer(
            q_idx_rot,
            k_idx_rot,
            w_scaled,
            pos_i32,
            cu_i32,
            window_size=self.window,
            topk=self.topk,
        )

        if self.apply_latent_fp8_qdq:
            q_nope_htd = fp8_group128_ue8m0_qdq(q_nope_htd)
        q_abs = d_absorb_q(
            None,
            None,
            None,
            q_nope_htd=q_nope_htd,
            w_uk_t=self.w_uk_t,
            out=q_abs,
            q_pe_written=True,
        )
        if self.args.is_nvfp4_kv:
            latent = unpack_nvfp4_d_kv(pack_nvfp4_d_kv(latent))
        latent_out = ernie_d_sparse_attn(
            q_abs,
            latent,
            d_indices,
            self.softmax_offset_f32,
            topk_length=d_topk_len,
        )
        return self._finish_output(latent_out, gate_raw)
