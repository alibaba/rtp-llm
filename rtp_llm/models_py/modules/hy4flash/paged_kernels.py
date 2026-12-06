'Fused paged-pool write/read kernels (P3 of the glue-elimination plan).'
from typing import Optional
import torch
from rtp_llm.models_py.modules.hy4flash._utils import _next_pow2
try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU-only pools
    _HAS_TRITON = False
HY_KV_ENTRY_BYTES_FP8 = 656
HY_INDEXER_KV_ENTRY_BYTES_FP8 = 132
HY_KV_ENTRY_BYTES_NVFP4 = 432
HY_INDEXER_KV_ENTRY_BYTES_NVFP4 = 80
_FP8_NOPE_DIM = 512
_FP8_SCALE_OFF_BYTES = 512
_FP8_ROPE_OFF_BYTES = 528
_FP8_ROPE_DIM = 64
_FP8_IDX_DIM = 128


def _paged_gate(*tensors: torch.Tensor) -> bool:
    if not _HAS_TRITON or torch.is_grad_enabled():
        return False
    for t in tensors:
        if t is None:
            continue
        if not t.is_cuda or not t.is_contiguous():
            return False
    return True
from rtp_llm.models_py.modules.hy4flash.nvfp4_kv_kernels import (  # noqa: E402, F401
    pack_indexer_kv_nvfp4,
    pack_mla_kv_nvfp4,
    paged_read_indices_nvfp4,
    paged_read_nvfp4,
    paged_write_nvfp4,
    unpack_indexer_kv_nvfp4,
    unpack_mla_kv_nvfp4,
)
if _HAS_TRITON:
    @triton.jit
    def _quantize_mla_nope_ue8m0_1d(lat_f32):
        'Quantize a [512] float32 NoPE vector ->'
        lat_g = tl.reshape(lat_f32, (4, 128))
        am = tl.maximum(tl.max(tl.abs(lat_g), axis=1), 1e-10)
        bits = (am / 448.0).to(tl.int32, bitcast=True)
        exp = ((bits >> 23) & 0xFF) + tl.where((bits & 0x7FFFFF) != 0, 1, 0)
        exp = tl.minimum(exp, 254)
        scale_f = (exp << 23).to(tl.float32, bitcast=True)
        q_g = tl.clamp(lat_g / scale_f[:, None], -448.0, 448.0).to(tl.float8e4nv)
        return tl.reshape(q_g, (512,)), scale_f
    @triton.jit
    def _quantize_mla_nope_ue8m0_2d(lat_f32, BLOCK_ROWS: tl.constexpr):
        'Quantize a [BLOCK_ROWS, 512] float32 NoPE block ->'
        lat_g = tl.reshape(lat_f32, (BLOCK_ROWS, 4, 128))
        am = tl.maximum(tl.max(tl.abs(lat_g), axis=2), 1e-10)
        bits = (am / 448.0).to(tl.int32, bitcast=True)
        exp = ((bits >> 23) & 0xFF) + tl.where((bits & 0x7FFFFF) != 0, 1, 0)
        exp = tl.minimum(exp, 254)
        scale_f = (exp << 23).to(tl.float32, bitcast=True)
        q_g = tl.clamp(lat_g / scale_f[:, :, None], -448.0, 448.0).to(tl.float8e4nv)
        return tl.reshape(q_g, (BLOCK_ROWS, 512)), scale_f
    @triton.jit
    def _hy4_paged_write_fp8_kernel(lat_ptr, rope_ptr, starts_ptr, table_ptr, pool_fp8_ptr, pool_f32_ptr,
        pool_bf16_ptr, flags_ptr, S, WIDTH, N_BLOCKS, SEQ: tl.constexpr, ROW_BYTES: tl.constexpr,
        VALIDATE: tl.constexpr, ALLOW_SKIP_NULL: tl.constexpr, BLOCK_S: tl.constexpr,):
        pid_s = tl.program_id(0).to(tl.int64)
        pid_b = tl.program_id(1).to(tl.int64)
        b = pid_b
        offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S).to(tl.int64)
        smask = offs_s < S
        start = tl.load(starts_ptr + b)
        slot = start + offs_s
        block = tl.minimum((slot // SEQ).to(tl.int32), WIDTH - 1)
        bid = tl.load(table_ptr + b * WIDTH + block)
        id_ok = (bid >= 0) & (bid < N_BLOCKS)
        if VALIDATE:
            bad = (~id_ok) & smask
            if ALLOW_SKIP_NULL:
                bad = bad & (bid != -1)
            tl.atomic_max(flags_ptr + b, tl.max(bad.to(tl.int32), axis=0))
        row_byte = bid.to(tl.int64) * ROW_BYTES + (slot % SEQ) * 656
        smem = smask & id_ok
        e_l = tl.arange(0, 512)
        ml_src = smask[:, None] & (e_l[None, :] < 512)
        ml_dst = smem[:, None] & (e_l[None, :] < 512)
        lat_src = lat_ptr + (b * S + offs_s[:, None]) * 512 + e_l[None, :]
        lat_bf = tl.load(lat_src, mask=ml_src, other=0.0).to(tl.bfloat16)
        q_flat, scale_f = _quantize_mla_nope_ue8m0_2d(lat_bf.to(tl.float32), BLOCK_S)
        tl.store(pool_fp8_ptr + row_byte[:, None] + e_l[None, :], q_flat, mask=ml_dst,)
        e_sc = tl.arange(0, 4)
        m_sc = smem[:, None] & (e_sc[None, :] < 4)
        tl.store(pool_f32_ptr + (row_byte[:, None] >> 2) + 128 + e_sc[None, :], scale_f, mask=m_sc,)
        e_r = tl.arange(0, 64)
        m_r = smem[:, None] & (e_r[None, :] < 64)
        rope_src = rope_ptr + (b * S + offs_s[:, None]) * 64 + e_r[None, :]
        rope_v = tl.load(rope_src, mask=m_r, other=0.0).to(tl.bfloat16)
        tl.store(pool_bf16_ptr + (row_byte[:, None] >> 1) + 264 + e_r[None, :], rope_v, mask=m_r,)
    @triton.jit
    def _hy4_paged_read_fp8_kernel(pool_fp8_ptr, pool_f32_ptr, pool_bf16_ptr, starts_ptr, pad_ends_ptr, table_ptr,
        out_ptr, flags_ptr, K, WIDTH, N_BLOCKS, SEQ: tl.constexpr, ROW_BYTES: tl.constexpr, HAS_PAD: tl.constexpr,
        VALIDATE: tl.constexpr, BLOCK_K: tl.constexpr,):
        pid_k = tl.program_id(0).to(tl.int64)
        pid_b = tl.program_id(1).to(tl.int64)
        b = pid_b
        offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K).to(tl.int64)
        kmask = offs_k < K
        start = tl.load(starts_ptr + b)
        slot = start + offs_k
        slot_nonneg = tl.maximum(slot, 0)
        block = (slot_nonneg // SEQ).to(tl.int32)
        slot_valid = kmask & (slot >= 0)
        if HAS_PAD:
            pend = tl.load(pad_ends_ptr + b)
            slot_valid = slot_valid & (slot < pend)
            pad_block = (tl.maximum(pend - 1, 0) // SEQ).to(tl.int32)
            block = tl.where(slot < pend, block, pad_block)
        block = tl.maximum(tl.minimum(block, WIDTH - 1), 0)
        bid = tl.load(table_ptr + b * WIDTH + block)
        id_ok = (bid >= 0) & (bid < N_BLOCKS)
        if VALIDATE:
            bad = (~id_ok) & slot_valid
            tl.atomic_max(flags_ptr + b, tl.max(bad.to(tl.int32), axis=0))
        row_byte = bid.to(tl.int64) * ROW_BYTES + (slot_nonneg % SEQ) * 656
        rmem = slot_valid & id_ok
        out_base = (b * K + offs_k[:, None]) * 576
        e_l = tl.arange(0, 512)
        ml_src = rmem[:, None] & (e_l[None, :] < 512)
        ml_dst = kmask[:, None] & (e_l[None, :] < 512)
        q_raw = tl.load(pool_fp8_ptr + row_byte[:, None] + e_l[None, :], mask=ml_src, other=0.0,).to(tl.float32)
        e_sc = tl.arange(0, 4)
        m_sc = rmem[:, None] & (e_sc[None, :] < 4)
        sc = tl.load(pool_f32_ptr + (row_byte[:, None] >> 2) + 128 + e_sc[None, :], mask=m_sc, other=1.0,)
        deq = tl.reshape(tl.reshape(q_raw, (BLOCK_K, 4, 128)) * sc[:, :, None], (BLOCK_K, 512)).to(tl.bfloat16)
        tl.store(out_ptr + out_base + e_l[None, :], deq, mask=ml_dst)
        e_r = tl.arange(0, 64)
        mr_src = rmem[:, None] & (e_r[None, :] < 64)
        mr_dst = kmask[:, None] & (e_r[None, :] < 64)
        rope_v = tl.load(pool_bf16_ptr + (row_byte[:, None] >> 1) + 264 + e_r[None, :], mask=mr_src, other=0.0,
            ).to(tl.bfloat16)
        tl.store(out_ptr + out_base + 512 + e_r[None, :], rope_v, mask=mr_dst,)
    @triton.jit
    def _hy4_paged_read_indices_fp8_kernel(pool_fp8_ptr, pool_f32_ptr, pool_bf16_ptr, indices_ptr, ends_ptr,
        table_ptr, out_ptr, flags_ptr, M, WIDTH, N_BLOCKS, SEQ: tl.constexpr, ROW_BYTES: tl.constexpr,
        VALIDATE: tl.constexpr, BLOCK_M: tl.constexpr,):
        pid_m = tl.program_id(0).to(tl.int64)
        pid_b = tl.program_id(1).to(tl.int64)
        b = pid_b
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        mmask = offs_m < M
        raw_idx = tl.load(indices_ptr + b * M + offs_m, mask=mmask, other=-1).to(tl.int64)
        pend = tl.load(ends_ptr + b)
        slot_ok = mmask & (raw_idx >= 0) & (raw_idx < pend)
        safe_slot = tl.where(slot_ok, raw_idx, 0)
        block = tl.minimum((safe_slot // SEQ).to(tl.int32), WIDTH - 1)
        bid = tl.load(table_ptr + b * WIDTH + block)
        id_ok = (bid >= 0) & (bid < N_BLOCKS)
        if VALIDATE:
            bad = (~id_ok) & slot_ok
            tl.atomic_max(flags_ptr + b, tl.max(bad.to(tl.int32), axis=0))
        row_byte = bid.to(tl.int64) * ROW_BYTES + (safe_slot % SEQ) * 656
        rmem = slot_ok & id_ok
        out_base = (b * M + offs_m[:, None]) * 576
        e_l = tl.arange(0, 512)
        ml_src = rmem[:, None] & (e_l[None, :] < 512)
        ml_dst = mmask[:, None] & (e_l[None, :] < 512)
        q_raw = tl.load(pool_fp8_ptr + row_byte[:, None] + e_l[None, :], mask=ml_src, other=0.0,).to(tl.float32)
        e_sc = tl.arange(0, 4)
        m_sc = rmem[:, None] & (e_sc[None, :] < 4)
        sc = tl.load(pool_f32_ptr + (row_byte[:, None] >> 2) + 128 + e_sc[None, :], mask=m_sc, other=1.0,)
        deq = tl.where(ml_src, tl.reshape(tl.reshape(q_raw, (BLOCK_M, 4, 128)) * sc[:, :, None], (BLOCK_M, 512)
            ).to(tl.bfloat16), tl.zeros((BLOCK_M, 512), dtype=tl.bfloat16),)
        tl.store(out_ptr + out_base + e_l[None, :], deq, mask=ml_dst)
        e_r = tl.arange(0, 64)
        mr_src = rmem[:, None] & (e_r[None, :] < 64)
        mr_dst = mmask[:, None] & (e_r[None, :] < 64)
        rope_v = tl.load(pool_bf16_ptr + (row_byte[:, None] >> 1) + 264 + e_r[None, :], mask=mr_src, other=0.0,
            ).to(tl.bfloat16)
        tl.store(out_ptr + out_base + 512 + e_r[None, :],
            tl.where(mr_src, rope_v, tl.zeros((BLOCK_M, 64), dtype=tl.bfloat16)), mask=mr_dst,)
    @triton.jit
    def _hy4_pack_mla_kv_fp8_kernel(lat_ptr, rope_ptr, idx_ptr, out_fp8_ptr, out_f32_ptr, out_bf16_ptr, T,
        IDX_D: tl.constexpr, HAS_IDX: tl.constexpr, FP8_IDX: tl.constexpr, BLOCK_T: tl.constexpr,
        BLOCK_I: tl.constexpr,):
        pid = tl.program_id(0).to(tl.int64)
        offs_t = pid * BLOCK_T + tl.arange(0, BLOCK_T).to(tl.int64)
        tmask = offs_t < T
        IDX_PACKED: tl.constexpr = (66 if FP8_IDX else IDX_D) if HAS_IDX else 0
        OUT_BF16: tl.constexpr = 328 + IDX_PACKED
        OUT_BYTES: tl.constexpr = OUT_BF16 * 2
        e_l = tl.arange(0, 512)
        m_l = tmask[:, None] & (e_l[None, :] < 512)
        lat_bf = tl.load(lat_ptr + offs_t[:, None] * 512 + e_l[None, :], mask=m_l, other=0.0).to(tl.bfloat16)
        q_flat, scale_f = _quantize_mla_nope_ue8m0_2d(lat_bf.to(tl.float32), BLOCK_T)
        tl.store(out_fp8_ptr + offs_t[:, None] * OUT_BYTES + e_l[None, :], q_flat, mask=m_l,)
        e_sc = tl.arange(0, 4)
        m_sc = tmask[:, None] & (e_sc[None, :] < 4)
        tl.store(out_f32_ptr + offs_t[:, None] * (OUT_BYTES // 4) + 128 + e_sc[None, :], scale_f, mask=m_sc,)
        e_r = tl.arange(0, 64)
        m_r = tmask[:, None] & (e_r[None, :] < 64)
        rope_v = tl.load(rope_ptr + offs_t[:, None] * 64 + e_r[None, :], mask=m_r, other=0.0).to(tl.bfloat16)
        tl.store(out_bf16_ptr + offs_t[:, None] * OUT_BF16 + 264 + e_r[None, :], rope_v, mask=m_r,)
        if HAS_IDX:
            ei = tl.arange(0, BLOCK_I)
            mi = tmask[:, None] & (ei[None, :] < IDX_D)
            if FP8_IDX:
                iv_f = tl.load(idx_ptr + offs_t[:, None] * IDX_D + ei[None, :], mask=mi, other=0.0).to(tl.float32)
                am = tl.maximum(tl.max(tl.abs(iv_f), axis=1), 1e-12)
                isc = am / 448.0
                iq = tl.clamp(iv_f / isc[:, None], -448.0, 448.0).to(tl.float8e4nv)
                tl.store(out_fp8_ptr + offs_t[:, None] * OUT_BYTES + 656 + ei[None, :], iq, mask=mi,)
                tl.store(out_f32_ptr + offs_t * (OUT_BYTES // 4) + 164 + 32, isc, mask=tmask,)
            else:
                iv = tl.load(idx_ptr + offs_t[:, None] * IDX_D + ei[None, :], mask=mi, other=0.0).to(tl.bfloat16)
                tl.store(out_bf16_ptr + offs_t[:, None] * OUT_BF16 + 328 + ei[None, :], iv, mask=mi,)
    @triton.jit
    def _hy4_pack_idx_kv_fp8_kernel(src_ptr, out_fp8_ptr, out_f32_ptr, T, BLOCK_T: tl.constexpr,):
        pid = tl.program_id(0).to(tl.int64)
        offs_t = pid * BLOCK_T + tl.arange(0, BLOCK_T).to(tl.int64)
        tmask = offs_t < T
        e_d = tl.arange(0, 128)
        m_d = tmask[:, None] & (e_d[None, :] < 128)
        vx = tl.load(src_ptr + offs_t[:, None] * 128 + e_d[None, :], mask=m_d, other=0.0).to(tl.float32)
        am = tl.maximum(tl.max(tl.abs(vx), axis=1), 1e-12)
        sc = am / 448.0
        vq = tl.clamp(vx / sc[:, None], -448.0, 448.0).to(tl.float8e4nv)
        tl.store(out_fp8_ptr + offs_t[:, None] * 132 + e_d[None, :], vq, mask=m_d,)
        tl.store(out_f32_ptr + offs_t * 33 + 32, sc, mask=tmask,)
    @triton.jit
    def _hy4_paged_write_kernel(lat_ptr, rope_ptr, starts_ptr, table_ptr, pool_ptr, flags_ptr, S, WIDTH, N_BLOCKS,
        L: tl.constexpr, R: tl.constexpr, SEQ: tl.constexpr, ROW: tl.constexpr, VALIDATE: tl.constexpr,
        ALLOW_SKIP_NULL: tl.constexpr, BLOCK_S: tl.constexpr, BLOCK_L: tl.constexpr, BLOCK_R: tl.constexpr,):
        ENTRY: tl.constexpr = L + R
        pid_s = tl.program_id(0).to(tl.int64)
        pid_b = tl.program_id(1).to(tl.int64)
        b = pid_b
        offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S).to(tl.int64)
        smask = offs_s < S
        start = tl.load(starts_ptr + b)
        slot = start + offs_s
        block = (slot // SEQ).to(tl.int32)
        block = tl.minimum(block, WIDTH - 1)
        bid = tl.load(table_ptr + b * WIDTH + block)
        id_ok = (bid >= 0) & (bid < N_BLOCKS)
        if VALIDATE:
            bad = (~id_ok) & smask
            if ALLOW_SKIP_NULL:
                bad = bad & (bid != -1)
            tl.atomic_max(flags_ptr + b, tl.max(bad.to(tl.int32), axis=0))
        bid64 = bid.to(tl.int64)
        row_base = bid64 * ROW + (slot % SEQ) * ENTRY
        smem = smask & id_ok
        e1 = tl.arange(0, BLOCK_L)
        m1 = smem[:, None] & (e1[None, :] < L)
        src1 = lat_ptr + (b * S + offs_s[:, None]) * L + e1[None, :]
        dst1 = pool_ptr + row_base[:, None] + e1[None, :]
        v1 = tl.load(src1, mask=m1, other=0)
        tl.store(dst1, v1, mask=m1)
        if R > 0:
            e2 = tl.arange(0, BLOCK_R)
            m2 = smem[:, None] & (e2[None, :] < R)
            src2 = rope_ptr + (b * S + offs_s[:, None]) * R + e2[None, :]
            dst2 = pool_ptr + row_base[:, None] + L + e2[None, :]
            v2 = tl.load(src2, mask=m2, other=0)
            tl.store(dst2, v2, mask=m2)
    @triton.jit
    def _hy4_paged_read_kernel(pool_ptr, starts_ptr, pad_ends_ptr, table_ptr, out_ptr, flags_ptr, K, WIDTH, N_BLOCKS,
        L: tl.constexpr, R: tl.constexpr, SEQ: tl.constexpr, ROW: tl.constexpr, HAS_PAD: tl.constexpr,
        VALIDATE: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_L: tl.constexpr, BLOCK_R: tl.constexpr,):
        ENTRY: tl.constexpr = L + R
        pid_k = tl.program_id(0).to(tl.int64)
        pid_b = tl.program_id(1).to(tl.int64)
        b = pid_b
        offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K).to(tl.int64)
        kmask = offs_k < K
        start = tl.load(starts_ptr + b)
        slot = start + offs_k
        slot_nonneg = tl.maximum(slot, 0)
        block = (slot_nonneg // SEQ).to(tl.int32)
        slot_valid = kmask & (slot >= 0)
        if HAS_PAD:
            pend = tl.load(pad_ends_ptr + b)
            slot_valid = slot_valid & (slot < pend)
            pad_block = (tl.maximum(pend - 1, 0) // SEQ).to(tl.int32)
            block = tl.where(slot < pend, block, pad_block)
        block = tl.maximum(tl.minimum(block, WIDTH - 1), 0)
        bid = tl.load(table_ptr + b * WIDTH + block)
        id_ok = (bid >= 0) & (bid < N_BLOCKS)
        if VALIDATE:
            bad = (~id_ok) & slot_valid
            tl.atomic_max(flags_ptr + b, tl.max(bad.to(tl.int32), axis=0))
        bid64 = bid.to(tl.int64)
        row_base = bid64 * ROW + (slot_nonneg % SEQ) * ENTRY
        rmem = slot_valid & id_ok
        out_base = (b * K + offs_k[:, None]) * (L + R)
        e1 = tl.arange(0, BLOCK_L)
        m1 = rmem[:, None] & (e1[None, :] < L)
        src1 = pool_ptr + row_base[:, None] + e1[None, :]
        dst1 = out_ptr + out_base + e1[None, :]
        v1 = tl.load(src1, mask=m1, other=0)
        tl.store(dst1, v1, mask=kmask[:, None] & (e1[None, :] < L))
        if R > 0:
            e2 = tl.arange(0, BLOCK_R)
            m2 = rmem[:, None] & (e2[None, :] < R)
            src2 = pool_ptr + row_base[:, None] + L + e2[None, :]
            dst2 = out_ptr + out_base + L + e2[None, :]
            v2 = tl.load(src2, mask=m2, other=0)
            tl.store(dst2, v2, mask=kmask[:, None] & (e2[None, :] < R))
    @triton.jit
    def _hy4_paged_read_indices_kernel(pool_ptr, indices_ptr, ends_ptr, table_ptr, out_ptr, flags_ptr, M, WIDTH,
        N_BLOCKS, L: tl.constexpr, R: tl.constexpr, SEQ: tl.constexpr, ROW: tl.constexpr, VALIDATE: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_L: tl.constexpr, BLOCK_R: tl.constexpr,):
        'K3 sparse paged gather: reads ONLY the M recalled rows per request'
        ENTRY: tl.constexpr = L + R
        pid_m = tl.program_id(0).to(tl.int64)
        pid_b = tl.program_id(1).to(tl.int64)
        b = pid_b
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        mmask = offs_m < M
        raw_idx = tl.load(indices_ptr + b * M + offs_m, mask=mmask, other=-1).to(tl.int64)
        pend = tl.load(ends_ptr + b)
        slot_ok = mmask & (raw_idx >= 0) & (raw_idx < pend)
        safe_slot = tl.where(slot_ok, raw_idx, 0)
        block = (safe_slot // SEQ).to(tl.int32)
        block = tl.minimum(block, WIDTH - 1)
        bid = tl.load(table_ptr + b * WIDTH + block)
        id_ok = (bid >= 0) & (bid < N_BLOCKS)
        if VALIDATE:
            bad = (~id_ok) & slot_ok
            tl.atomic_max(flags_ptr + b, tl.max(bad.to(tl.int32), axis=0))
        bid64 = bid.to(tl.int64)
        row_base = bid64 * ROW + (safe_slot % SEQ) * ENTRY
        rmem = slot_ok & id_ok
        out_base = (b * M + offs_m[:, None]) * ENTRY
        e1 = tl.arange(0, BLOCK_L)
        m1 = rmem[:, None] & (e1[None, :] < L)
        v1 = tl.load(pool_ptr + row_base[:, None] + e1[None, :], mask=m1, other=0)
        tl.store(out_ptr + out_base + e1[None, :], v1, mask=mmask[:, None] & (e1[None, :] < L),)
        if R > 0:
            e2 = tl.arange(0, BLOCK_R)
            m2 = rmem[:, None] & (e2[None, :] < R)
            v2 = tl.load(pool_ptr + row_base[:, None] + L + e2[None, :], mask=m2, other=0)
            tl.store(out_ptr + out_base + L + e2[None, :], v2, mask=mmask[:, None] & (e2[None, :] < R),)
    @triton.jit
    def _hy4_decode_step_prep_kernel(starts_src_ptr, ids_ptr, win_ptr, combo_ptr, write_starts_ptr, ends_ptr, pos_ptr,
        lookup_ids_ptr, ngram_ptr, live_ptr, B, Q, vocab, win_stride, engram_pad_id, image_token_id, video_token_id,
        SUB_ONE: tl.constexpr, COMPUTE_POS: tl.constexpr, COMBO_MODE: tl.constexpr, HAS_ENGRAM: tl.constexpr,
        MAX_NGRAM: tl.constexpr, BLOCK: tl.constexpr,):
        'Fused 1-launch decode/verify step metadata preparation:'
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        bmask = offs < B
        if pid * BLOCK < B:
            st = tl.load(starts_src_ptr + offs, mask=bmask, other=0).to(tl.int64)
            if SUB_ONE:
                st = st - 1
            tl.store(write_starts_ptr + offs, st, mask=bmask)
            tl.store(ends_ptr + offs, st + Q, mask=bmask)
        T = B * Q
        tmask = offs < T
        if pid * BLOCK < T:
            if COMPUTE_POS:
                if COMBO_MODE == 3:
                    p0 = tl.load(combo_ptr + offs * 3, mask=tmask, other=0).to(tl.int64)
                    p1 = tl.load(combo_ptr + offs * 3 + 1, mask=tmask, other=0).to(tl.int64)
                    p2 = tl.load(combo_ptr + offs * 3 + 2, mask=tmask, other=0).to(tl.int64)
                    tl.store(pos_ptr + offs, p0, mask=tmask)
                    tl.store(pos_ptr + T + offs, p1, mask=tmask)
                    tl.store(pos_ptr + 2 * T + offs, p2, mask=tmask)
                elif COMBO_MODE == 1:
                    p0 = tl.load(combo_ptr + offs, mask=tmask, other=0).to(tl.int64)
                    tl.store(pos_ptr + offs, p0, mask=tmask)
                else:
                    b = offs // Q
                    s = offs % Q
                    st_t = tl.load(starts_src_ptr + b, mask=tmask, other=0).to(tl.int64)
                    if SUB_ONE:
                        st_t = st_t - 1
                    tl.store(pos_ptr + offs, st_t + s, mask=tmask)
            tok_id = tl.load(ids_ptr + offs, mask=tmask, other=0).to(tl.int64)
            valid_tok = (tok_id >= 0) & (tok_id < vocab)
            tl.store(lookup_ids_ptr + offs, tl.where(valid_tok, tok_id, 0), mask=tmask)
            if HAS_ENGRAM:
                cur = tl.load(win_ptr + offs * win_stride, mask=tmask, other=-1).to(tl.int64)
                live = ((cur >= 0) & (cur != image_token_id) & (cur != video_token_id) & (cur != engram_pad_id))
                tl.store(live_ptr + offs, live, mask=tmask)
                for g in tl.static_range(MAX_NGRAM):
                    raw_g = tl.load(win_ptr + offs * win_stride + g, mask=tmask, other=-1).to(tl.int64)
                    val_g = tl.where(raw_g < 0, engram_pad_id, raw_g)
                    tl.store(ngram_ptr + offs * MAX_NGRAM + g, val_g, mask=tmask)
    @triton.jit(do_not_specialize=["n"])
    def _hy4_arange_i64_kernel(out_ptr, n, BLOCK: tl.constexpr):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        tl.store(out_ptr + offs, offs, mask=offs < n)
    @triton.jit(do_not_specialize=["val"])
    def _hy4_scalar_i64_kernel(out_ptr, val):
        tl.store(out_ptr, val.to(tl.int64))

    @triton.jit(
        do_not_specialize=[
            "S",
            "src_row_stride",
            "kv_width",
            "kv_n_blocks",
            "idx_width",
            "idx_n_blocks",
        ]
    )
    def _hy4_paged_write_packed_cp_kernel(
        src_ptr,
        src_idx_ptr,
        starts_ptr,
        kv_table_ptr,
        kv_pool_ptr,
        kv_flags_ptr,
        idx_table_ptr,
        idx_pool_ptr,
        idx_flags_ptr,
        S,
        src_row_stride,
        kv_width,
        kv_n_blocks,
        idx_width,
        idx_n_blocks,
        KV_L: tl.constexpr,
        KV_R: tl.constexpr,
        IDX_D: tl.constexpr,
        KV_SEQ: tl.constexpr,
        KV_ROW: tl.constexpr,
        IDX_SEQ: tl.constexpr,
        IDX_ROW: tl.constexpr,
        HAS_IDX: tl.constexpr,
        HAS_SRC_IDX: tl.constexpr,
        VALIDATE_KV: tl.constexpr,
        VALIDATE_IDX: tl.constexpr,
        ALLOW_SKIP_NULL_KV: tl.constexpr,
        BLOCK_S: tl.constexpr,
        BLOCK_L: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_I: tl.constexpr,
    ):
        """Scatter CP-gathered packed ``[S, 576 (+ 128)]`` rows into KV + optional indexer pools in ONE launch."""
        KV_ENTRY: tl.constexpr = KV_L + KV_R
        pid_s = tl.program_id(0).to(tl.int64)
        offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S).to(tl.int64)
        smask = offs_s < S
        start = tl.load(starts_ptr)
        slot = start + offs_s
        if HAS_SRC_IDX:
            src_i = tl.load(src_idx_ptr + offs_s, mask=smask, other=0).to(tl.int64)
            src_row = src_ptr + src_i[:, None] * src_row_stride
        else:
            src_row = src_ptr + offs_s[:, None] * src_row_stride

        kv_blk = tl.minimum((slot // KV_SEQ).to(tl.int32), kv_width - 1)
        kv_bid = tl.load(kv_table_ptr + kv_blk)
        kv_id_ok = (kv_bid >= 0) & (kv_bid < kv_n_blocks)
        if VALIDATE_KV:
            bad_kv = (~kv_id_ok) & smask
            if ALLOW_SKIP_NULL_KV:
                bad_kv = bad_kv & (kv_bid != -1)
            tl.atomic_max(kv_flags_ptr, tl.max(bad_kv.to(tl.int32), axis=0))
        kv_ok = smask & kv_id_ok
        kv_dst = kv_bid.to(tl.int64) * KV_ROW + (slot % KV_SEQ) * KV_ENTRY

        e1 = tl.arange(0, BLOCK_L)
        m1 = kv_ok[:, None] & (e1[None, :] < KV_L)
        tl.store(
            kv_pool_ptr + kv_dst[:, None] + e1[None, :],
            tl.load(src_row + e1[None, :], mask=m1, other=0),
            mask=m1,
        )
        e2 = tl.arange(0, BLOCK_R)
        m2 = kv_ok[:, None] & (e2[None, :] < KV_R)
        tl.store(
            kv_pool_ptr + kv_dst[:, None] + KV_L + e2[None, :],
            tl.load(src_row + KV_L + e2[None, :], mask=m2, other=0),
            mask=m2,
        )

        if HAS_IDX:
            idx_blk = tl.minimum((slot // IDX_SEQ).to(tl.int32), idx_width - 1)
            idx_bid = tl.load(idx_table_ptr + idx_blk)
            idx_id_ok = (idx_bid >= 0) & (idx_bid < idx_n_blocks)
            if VALIDATE_IDX:
                bad_idx = (~idx_id_ok) & smask
                tl.atomic_max(idx_flags_ptr, tl.max(bad_idx.to(tl.int32), axis=0))
            idx_ok = smask & idx_id_ok
            idx_dst = idx_bid.to(tl.int64) * IDX_ROW + (slot % IDX_SEQ) * IDX_D
            ei = tl.arange(0, BLOCK_I)
            mi = idx_ok[:, None] & (ei[None, :] < IDX_D)
            tl.store(
                idx_pool_ptr + idx_dst[:, None] + ei[None, :],
                tl.load(src_row + KV_ENTRY + ei[None, :], mask=mi, other=0),
                mask=mi,
            )

    @triton.jit(do_not_specialize=["n0", "n_tot", "q0", "q1", "ratio"])
    def _hy4_cp_qpos_2seg_kernel(
        q_pos_ptr,
        q_grp_ptr,
        n0,
        n_tot,
        q0,
        q1,
        ratio,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        mask = offs < n_tot
        pos = tl.where(offs < n0, q0 + offs, q1 + (offs - n0))
        tl.store(q_pos_ptr + offs, pos, mask=mask)
        tl.store(q_grp_ptr + offs, (pos // ratio).to(tl.int32), mask=mask)

    @triton.jit(
        do_not_specialize=[
            "S",
            "src_row_stride",
            "kv_width",
            "kv_n_blocks",
            "idx_width",
            "idx_n_blocks",
        ]
    )
    def _hy4_paged_write_packed_cp_ragged_kernel(
        src_ptr,
        src_idx_ptr,
        req_id_ptr,
        slot_ptr,
        kv_table_ptr,
        kv_pool_ptr,
        kv_flags_ptr,
        idx_table_ptr,
        idx_pool_ptr,
        idx_flags_ptr,
        S,
        src_row_stride,
        kv_width,
        kv_n_blocks,
        idx_width,
        idx_n_blocks,
        KV_L: tl.constexpr,
        KV_R: tl.constexpr,
        IDX_D: tl.constexpr,
        KV_SEQ: tl.constexpr,
        KV_ROW: tl.constexpr,
        IDX_SEQ: tl.constexpr,
        IDX_ROW: tl.constexpr,
        HAS_IDX: tl.constexpr,
        HAS_SRC_IDX: tl.constexpr,
        VALIDATE_KV: tl.constexpr,
        VALIDATE_IDX: tl.constexpr,
        ALLOW_SKIP_NULL_KV: tl.constexpr,
        BLOCK_S: tl.constexpr,
        BLOCK_L: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_I: tl.constexpr,
    ):
        """Scatter ragged CP-gathered rows across all ``B_req`` requests into KV (+ indexer) pools."""
        KV_ENTRY: tl.constexpr = KV_L + KV_R
        pid_s = tl.program_id(0).to(tl.int64)
        offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S).to(tl.int64)
        smask = offs_s < S
        req_b = tl.load(req_id_ptr + offs_s, mask=smask, other=0).to(tl.int64)
        slot = tl.maximum(tl.load(slot_ptr + offs_s, mask=smask, other=0).to(tl.int64), 0)
        if HAS_SRC_IDX:
            src_i = tl.load(src_idx_ptr + offs_s, mask=smask, other=0).to(tl.int64)
            src_row = src_ptr + src_i[:, None] * src_row_stride
        else:
            src_row = src_ptr + offs_s[:, None] * src_row_stride

        kv_w64 = tl.full((), kv_width, dtype=tl.int64)
        kv_blk = tl.minimum((slot // KV_SEQ).to(tl.int64), kv_w64 - 1)
        kv_bid = tl.load(kv_table_ptr + req_b * kv_w64 + kv_blk, mask=smask, other=-1)
        kv_id_ok = (kv_bid >= 0) & (kv_bid < kv_n_blocks)
        if VALIDATE_KV:
            bad_kv = (~kv_id_ok) & smask
            if ALLOW_SKIP_NULL_KV:
                bad_kv = bad_kv & (kv_bid != -1)
            tl.atomic_max(kv_flags_ptr, tl.max(bad_kv.to(tl.int32), axis=0))
        kv_ok = smask & kv_id_ok
        kv_dst = kv_bid.to(tl.int64) * KV_ROW + (slot - (slot // KV_SEQ) * KV_SEQ) * KV_ENTRY

        e1 = tl.arange(0, BLOCK_L)
        m1 = kv_ok[:, None] & (e1[None, :] < KV_L)
        tl.store(
            kv_pool_ptr + kv_dst[:, None] + e1[None, :],
            tl.load(src_row + e1[None, :], mask=m1, other=0),
            mask=m1,
        )
        e2 = tl.arange(0, BLOCK_R)
        m2 = kv_ok[:, None] & (e2[None, :] < KV_R)
        tl.store(
            kv_pool_ptr + kv_dst[:, None] + KV_L + e2[None, :],
            tl.load(src_row + KV_L + e2[None, :], mask=m2, other=0),
            mask=m2,
        )

        if HAS_IDX:
            idx_w64 = tl.full((), idx_width, dtype=tl.int64)
            idx_blk = tl.minimum((slot // IDX_SEQ).to(tl.int64), idx_w64 - 1)
            idx_bid = tl.load(idx_table_ptr + req_b * idx_w64 + idx_blk, mask=smask, other=-1)
            idx_id_ok = (idx_bid >= 0) & (idx_bid < idx_n_blocks)
            if VALIDATE_IDX:
                bad_idx = (~idx_id_ok) & smask
                tl.atomic_max(idx_flags_ptr, tl.max(bad_idx.to(tl.int32), axis=0))
            idx_ok = smask & idx_id_ok
            idx_dst = (
                idx_bid.to(tl.int64) * IDX_ROW
                + (slot - (slot // IDX_SEQ) * IDX_SEQ) * IDX_D
            )
            ei = tl.arange(0, BLOCK_I)
            mi = idx_ok[:, None] & (ei[None, :] < IDX_D)
            tl.store(
                idx_pool_ptr + idx_dst[:, None] + ei[None, :],
                tl.load(src_row + KV_ENTRY + ei[None, :], mask=mi, other=0),
                mask=mi,
            )

    @triton.jit(do_not_specialize=["b_count"])
    def _hy4_build_cp_scatter_meta_kernel(
        meta_ptr,
        out_req_ptr,
        out_slot_ptr,
        b_count,
        BLOCK: tl.constexpr,
    ):
        b = tl.program_id(1).to(tl.int64)
        loc = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        off_b = tl.load(meta_ptr + b)
        len_b = tl.load(meta_ptr + b_count + b)
        pref_b = tl.load(meta_ptr + 2 * b_count + b)
        m = loc < len_b
        tl.store(out_req_ptr + off_b + loc, b.to(tl.int32), mask=m)
        tl.store(out_slot_ptr + off_b + loc, pref_b + loc, mask=m)

    @triton.jit(do_not_specialize=["n_seg", "ratio"])
    def _hy4_build_cp_ragged_attn_meta_kernel(
        meta_ptr,
        out_req_ptr,
        out_pos_ptr,
        out_grp_ptr,
        out_real_ptr,
        n_seg,
        ratio,
        HAS_IS_REAL: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        seg = tl.program_id(1).to(tl.int64)
        loc = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        s0 = tl.load(meta_ptr + seg)
        rq = tl.load(meta_ptr + n_seg + seg)
        req_b = tl.load(meta_ptr + 2 * n_seg + seg).to(tl.int32)
        qs = tl.load(meta_ptr + 3 * n_seg + seg)
        m = loc < rq
        idx = s0 + loc
        pos = qs + loc
        tl.store(out_req_ptr + idx, req_b, mask=m)
        tl.store(out_pos_ptr + idx, pos, mask=m)
        tl.store(out_grp_ptr + idx, (pos // ratio).to(tl.int32), mask=m)
        if HAS_IS_REAL:
            tl.store(out_real_ptr + idx, tl.full((), 1, dtype=tl.uint8), mask=m)

    @triton.jit(do_not_specialize=["n_seg", "s_max", "ratio"])
    def _hy4_build_cp_ragged_group_gather_kernel(
        meta_ptr,
        out_src_ptr,
        out_pos_ptr,
        out_grp_ptr,
        out_dst_ptr,
        n_seg,
        s_max,
        ratio,
        BLOCK: tl.constexpr,
    ):
        seg = tl.program_id(1).to(tl.int64)
        loc = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        s0 = tl.load(meta_ptr + seg)
        rq = tl.load(meta_ptr + n_seg + seg)
        g_row = tl.load(meta_ptr + 2 * n_seg + seg)
        r_off = tl.load(meta_ptr + 3 * n_seg + seg)
        qs = tl.load(meta_ptr + 4 * n_seg + seg)
        m = loc < rq
        dst_flat = g_row * s_max + r_off + loc
        src_flat = s0 + loc
        pos = qs + loc
        tl.store(out_src_ptr + dst_flat, src_flat, mask=m)
        tl.store(out_pos_ptr + dst_flat, pos, mask=m)
        tl.store(out_grp_ptr + dst_flat, (pos // ratio).to(tl.int32), mask=m)
        tl.store(out_dst_ptr + dst_flat, src_flat, mask=m)

    @triton.jit(do_not_specialize=["CAND"])
    def _hy4_ragged_scatter_phys_topk_kernel(
        src_idx_ptr,
        src_len_ptr,
        dst_idx_ptr,
        out_idx_ptr,
        out_len_ptr,
        CAND,
        BLOCK_C: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1)
        dst = tl.load(dst_idx_ptr + row)
        if dst < 0:
            return
        if pid_c == 0:
            tl.store(out_len_ptr + dst, tl.load(src_len_ptr + row))
        offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        m = offs < CAND
        vals = tl.load(src_idx_ptr + row * CAND + offs, mask=m, other=-1)
        tl.store(out_idx_ptr + dst * CAND + offs, vals, mask=m)
def arange_i64_triton(n: int, device: torch.device) -> torch.Tensor:
    """Zero-at::native ``torch.arange(n, dtype=torch.long, device=device)``."""
    dev = torch.device(device)
    if _HAS_TRITON and not torch.is_grad_enabled() and dev.type == "cuda":
        out = torch.empty((n,), dtype=torch.long, device=dev)
        if n > 0:
            block = 1024
            _hy4_arange_i64_kernel[(triton.cdiv(n, block),)](out, int(n), BLOCK=block, num_warps=4)
        return out
    return torch.arange(n, dtype=torch.long, device=dev)
def scalar_i64_triton(val: int, device: torch.device) -> torch.Tensor:
    """1-element int64 CUDA tensor without pageable HtoD ``cudaMemcpyAsync``."""
    dev = torch.device(device)
    if _HAS_TRITON and not torch.is_grad_enabled() and dev.type == "cuda":
        out = torch.empty((1,), dtype=torch.long, device=dev)
        _hy4_scalar_i64_kernel[(1,)](out, int(val), num_warps=1)
        return out
    return torch.tensor([int(val)], dtype=torch.long, device=dev)


def _prepare_packed_cp_args(
    packed: torch.Tensor,
    kv_table: torch.Tensor,
    kv_pool_flat: torch.Tensor,
    kv_row: int,
    kv_l: int,
    kv_r: int,
    idx_table: Optional[torch.Tensor],
    idx_pool_flat: Optional[torch.Tensor],
    idx_row: int,
    idx_d: int,
    kv_seq: int = 1,
    kv_entry: Optional[int] = None,
):
    if (
        not _HAS_TRITON
        or torch.is_grad_enabled()
        or not packed.is_cuda
        or not kv_pool_flat.is_cuda
        or not kv_table.is_cuda
        or packed.dim() != 2
        or packed.stride(1) != 1
    ):
        return None
    if kv_entry is not None:
        is_nvfp4_kv = (
            kv_pool_flat.dtype == torch.uint8
            and int(kv_l) == 512
            and int(kv_r) == 64
            and int(kv_entry) == HY_KV_ENTRY_BYTES_NVFP4
            and int(kv_row) % HY_KV_ENTRY_BYTES_NVFP4 == 0
            and packed.dtype == torch.bfloat16
        )
        is_fp8_kv = (
            kv_pool_flat.dtype == torch.uint8
            and int(kv_entry) == HY_KV_ENTRY_BYTES_FP8
            and int(kv_l) == 512
            and int(kv_r) == 64
            and int(kv_row) % HY_KV_ENTRY_BYTES_FP8 == 0
        )
    else:
        is_nvfp4_kv = (
            kv_pool_flat.dtype == torch.uint8
            and int(kv_l) == 512
            and int(kv_r) == 64
            and int(kv_seq) > 0
            and int(kv_row) == int(kv_seq) * HY_KV_ENTRY_BYTES_NVFP4
            and packed.dtype == torch.bfloat16
        )
        is_fp8_kv = kv_pool_flat.dtype == torch.uint8 and not is_nvfp4_kv
    if is_nvfp4_kv:
        pass
    elif is_fp8_kv:
        if int(kv_l) != 512 or int(kv_r) != 64 or int(kv_row) % HY_KV_ENTRY_BYTES_FP8 != 0:
            return None
    elif kv_pool_flat.dtype == torch.uint8 or packed.dtype != kv_pool_flat.dtype:
        return None
    has_idx = idx_pool_flat is not None and idx_table is not None and idx_d > 0
    is_nvfp4_idx = bool(
        has_idx
        and idx_pool_flat.dtype == torch.uint8
        and int(idx_d) == HY_INDEXER_KV_ENTRY_BYTES_NVFP4
        and int(idx_row) % HY_INDEXER_KV_ENTRY_BYTES_NVFP4 == 0
    )
    is_fp8_idx = bool(has_idx and idx_pool_flat.dtype == torch.uint8 and not is_nvfp4_idx)
    idx_packed_elems = (
        40
        if is_nvfp4_idx
        else (int(idx_d) // 2 if is_fp8_idx else (int(idx_d) if has_idx else 0))
    )
    if is_fp8_idx and (
        int(idx_d) % 2 != 0 or int(idx_row) % int(idx_d) != 0
    ):
        return None
    if is_nvfp4_kv:
        if int(packed.shape[1]) < 216 + idx_packed_elems:
            return None
        packed_arg = packed
        kv_pool_arg = kv_pool_flat.view(torch.bfloat16)
        kv_l_arg = 216
        kv_r_arg = 0
        kv_row_arg = int(kv_row) // 2
    elif is_fp8_kv:
        if packed.dtype == torch.uint8:
            if (
                has_idx
                or int(packed.shape[1]) != HY_KV_ENTRY_BYTES_FP8
                or int(packed.stride(0)) % 2 != 0
            ):
                return None
            packed_arg = packed.view(torch.bfloat16)
        elif packed.dtype == torch.bfloat16:
            if int(packed.shape[1]) < 328 + idx_packed_elems:
                return None
            packed_arg = packed
        else:
            return None
        kv_pool_arg = kv_pool_flat.view(torch.bfloat16)
        kv_l_arg = 256
        kv_r_arg = 72
        kv_row_arg = int(kv_row) // 2
    else:
        if packed.dtype != torch.bfloat16 or int(packed.shape[1]) < int(kv_l) + int(kv_r) + idx_packed_elems:
            return None
        packed_arg = packed
        kv_pool_arg = kv_pool_flat
        kv_l_arg = int(kv_l)
        kv_r_arg = int(kv_r)
        kv_row_arg = int(kv_row)
    if has_idx and (
        not idx_pool_flat.is_cuda
        or not idx_table.is_cuda
        or (not is_fp8_idx and not is_nvfp4_idx and idx_pool_flat.dtype != packed_arg.dtype)
        or ((is_fp8_idx or is_nvfp4_idx) and packed_arg.dtype != torch.bfloat16)
    ):
        return None
    if is_fp8_idx or is_nvfp4_idx:
        idx_pool_arg = idx_pool_flat.view(torch.bfloat16)
        idx_d_arg = idx_packed_elems
        idx_row_arg = int(idx_row) // 2
    else:
        idx_pool_arg = idx_pool_flat
        idx_d_arg = int(idx_d)
        idx_row_arg = int(idx_row)
    return (
        packed_arg,
        kv_pool_arg,
        kv_l_arg,
        kv_r_arg,
        kv_row_arg,
        has_idx,
        idx_pool_arg,
        idx_d_arg,
        idx_row_arg,
    )


def _prepare_cp_write_tables(
    dev: torch.device,
    kv_table: torch.Tensor,
    idx_table: Optional[torch.Tensor],
    has_idx: bool,
    kv_flags: Optional[torch.Tensor],
    idx_flags: Optional[torch.Tensor],
    kv_pool_arg: torch.Tensor,
    idx_pool_arg: Optional[torch.Tensor],
):
    kv_tbl_c = kv_table.to(device=dev, dtype=torch.int32).contiguous()
    if has_idx:
        idx_tbl_c = idx_table.to(device=dev, dtype=torch.int32).contiguous()
    else:
        idx_tbl_c = kv_tbl_c
        idx_pool_arg = kv_pool_arg
    val_kv = kv_flags is not None and kv_flags.is_cuda
    val_idx = has_idx and idx_flags is not None and idx_flags.is_cuda
    if val_kv:
        kv_flags.zero_()
    if val_idx:
        idx_flags.zero_()
    return kv_tbl_c, idx_tbl_c, idx_pool_arg, val_kv, val_idx


def paged_write_packed_cp(
    packed: torch.Tensor,
    starts: torch.Tensor,
    kv_table: torch.Tensor,
    kv_pool_flat: torch.Tensor,
    kv_seq: int,
    kv_row: int,
    kv_width: int,
    kv_n_blocks: int,
    kv_l: int,
    kv_r: int,
    *,
    idx_table: Optional[torch.Tensor] = None,
    idx_pool_flat: Optional[torch.Tensor] = None,
    idx_seq: int = 1,
    idx_row: int = 1,
    idx_width: int = 1,
    idx_n_blocks: int = 0,
    idx_d: int = 0,
    src_idx: Optional[torch.Tensor] = None,
    kv_flags: Optional[torch.Tensor] = None,
    idx_flags: Optional[torch.Tensor] = None,
    allow_null_kv: bool = False,
    kv_entry: Optional[int] = None,
) -> bool:
    """1-launch Triton scatter of CP-gathered rows into KV and optional indexer pools."""
    prep = _prepare_packed_cp_args(
        packed, kv_table, kv_pool_flat, kv_row, kv_l, kv_r,
        idx_table, idx_pool_flat, idx_row, idx_d,
        kv_seq=kv_seq, kv_entry=kv_entry,
    )
    if prep is None:
        return False
    (
        packed_arg,
        kv_pool_arg,
        kv_l_arg,
        kv_r_arg,
        kv_row_arg,
        has_idx,
        idx_pool_arg,
        idx_d_arg,
        idx_row_arg,
    ) = prep
    has_src_idx = src_idx is not None
    if has_src_idx:
        if not src_idx.is_cuda or src_idx.dim() != 1:
            return False
        src_idx_c = src_idx.to(device=kv_pool_flat.device, dtype=torch.long).contiguous()
        S = int(src_idx_c.shape[0])
    else:
        src_idx_c = starts
        S = int(packed_arg.shape[0])
    if S == 0:
        return True
    starts_c = starts.reshape(-1).to(device=kv_pool_flat.device, dtype=torch.long)
    kv_tbl_c, idx_tbl_c, idx_pool_arg, val_kv, val_idx = _prepare_cp_write_tables(
        kv_pool_flat.device, kv_table, idx_table, has_idx, kv_flags, idx_flags, kv_pool_arg, idx_pool_arg
    )
    BLOCK_S = 32
    _hy4_paged_write_packed_cp_kernel[(triton.cdiv(S, BLOCK_S),)](
        packed_arg,
        src_idx_c,
        starts_c,
        kv_tbl_c,
        kv_pool_arg,
        kv_flags if val_kv else kv_tbl_c,
        idx_tbl_c,
        idx_pool_arg,
        idx_flags if val_idx else idx_tbl_c,
        S,
        int(packed_arg.stride(0)),
        int(kv_width),
        int(kv_n_blocks),
        int(idx_width),
        int(idx_n_blocks),
        KV_L=kv_l_arg,
        KV_R=kv_r_arg,
        IDX_D=idx_d_arg if has_idx else 0,
        KV_SEQ=int(kv_seq),
        KV_ROW=kv_row_arg,
        IDX_SEQ=int(idx_seq) if has_idx else 1,
        IDX_ROW=idx_row_arg if has_idx else 1,
        HAS_IDX=has_idx,
        HAS_SRC_IDX=has_src_idx,
        VALIDATE_KV=val_kv,
        VALIDATE_IDX=val_idx,
        ALLOW_SKIP_NULL_KV=bool(allow_null_kv),
        BLOCK_S=BLOCK_S,
        BLOCK_L=_next_pow2(max(kv_l_arg, 16)),
        BLOCK_R=_next_pow2(max(kv_r_arg, 16)),
        BLOCK_I=_next_pow2(max(idx_d_arg, 16)) if has_idx else 16,
        num_warps=4,
    )
    return True


def build_cp_qpos_triton(segs, device: torch.device, ratio: int = 4):
    """Build ``(q_pos [1, n_tot] int64, q_group [1, n_tot] int32)`` for CP ZigZag coordinates."""
    dev = torch.device(device)
    n_seg = len(segs)
    if (
        _HAS_TRITON
        and not torch.is_grad_enabled()
        and dev.type == "cuda"
        and n_seg in (1, 2)
    ):
        n0 = int(segs[0].real_q)
        q0 = int(segs[0].q_start)
        if n_seg == 1:
            n_tot = n0
            q1 = q0
        else:
            n_tot = n0 + int(segs[1].real_q)
            q1 = int(segs[1].q_start)
        q_pos = torch.empty((1, n_tot), dtype=torch.long, device=dev)
        q_grp = torch.empty((1, n_tot), dtype=torch.int32, device=dev)
        if n_tot > 0:
            block = 1024
            _hy4_cp_qpos_2seg_kernel[(triton.cdiv(n_tot, block),)](
                q_pos,
                q_grp,
                n0,
                n_tot,
                q0,
                q1,
                max(int(ratio), 1),
                BLOCK=block,
                num_warps=4,
            )
        return q_pos, q_grp
    q_pos = torch.cat(
        [
            torch.arange(
                sg.q_start, sg.q_start + sg.real_q, device=dev, dtype=torch.long
            )
            for sg in segs
        ]
    ).unsqueeze(0)
    return q_pos, (q_pos // max(int(ratio), 1)).to(torch.int32)


def build_cp_scatter_ragged_meta(req_ranges, total_s: int, device: torch.device):
    """Build ``(scatter_req_id [total_s] i32, scatter_slot [total_s] i64)``."""
    dev = torch.device(device)
    total = int(total_s)
    if total == 0:
        return (
            torch.empty((0,), dtype=torch.int32, device=dev),
            torch.empty((0,), dtype=torch.long, device=dev),
        )
    b_count = len(req_ranges)
    offs = [int(r[0]) for r in req_ranges]
    lens = [int(r[1]) for r in req_ranges]
    prefs = [int(r[2]) for r in req_ranges]
    if _HAS_TRITON and not torch.is_grad_enabled() and dev.type == "cuda" and b_count > 0:
        meta_cpu = torch.tensor([offs, lens, prefs], dtype=torch.long)
        meta_dev = meta_cpu.to(device=dev)
        out_req = torch.empty((total,), dtype=torch.int32, device=dev)
        out_slot = torch.empty((total,), dtype=torch.long, device=dev)
        max_len = max(max(lens), 1)
        block = 1024
        _hy4_build_cp_scatter_meta_kernel[(triton.cdiv(max_len, block), b_count)](
            meta_dev, out_req, out_slot, b_count, BLOCK=block, num_warps=4
        )
        return out_req, out_slot
    out_req = torch.empty((total,), dtype=torch.int32, device=dev)
    out_slot = torch.empty((total,), dtype=torch.long, device=dev)
    for b, (off, length, prefix_b, _) in enumerate(req_ranges):
        if length <= 0:
            continue
        out_req[off : off + length].fill_(b)
        out_slot[off : off + length] = torch.arange(
            prefix_b, prefix_b + length, dtype=torch.long, device=dev
        )
    return out_req, out_slot


def paged_write_packed_cp_ragged(
    packed: torch.Tensor,
    req_id: torch.Tensor,
    slot: torch.Tensor,
    kv_table: torch.Tensor,
    kv_pool_flat: torch.Tensor,
    kv_seq: int,
    kv_row: int,
    kv_width: int,
    kv_n_blocks: int,
    kv_l: int,
    kv_r: int,
    *,
    idx_table: Optional[torch.Tensor] = None,
    idx_pool_flat: Optional[torch.Tensor] = None,
    idx_seq: int = 1,
    idx_row: int = 1,
    idx_width: int = 1,
    idx_n_blocks: int = 0,
    idx_d: int = 0,
    src_idx: Optional[torch.Tensor] = None,
    kv_flags: Optional[torch.Tensor] = None,
    idx_flags: Optional[torch.Tensor] = None,
    allow_null_kv: bool = False,
    kv_entry: Optional[int] = None,
) -> bool:
    """1-launch Triton scatter of ragged CP-gathered rows across all ``B_req`` requests."""
    if not req_id.is_cuda or not slot.is_cuda:
        return False
    prep = _prepare_packed_cp_args(
        packed, kv_table, kv_pool_flat, kv_row, kv_l, kv_r,
        idx_table, idx_pool_flat, idx_row, idx_d,
        kv_seq=kv_seq, kv_entry=kv_entry,
    )
    if prep is None:
        return False
    (
        packed_arg,
        kv_pool_arg,
        kv_l_arg,
        kv_r_arg,
        kv_row_arg,
        has_idx,
        idx_pool_arg,
        idx_d_arg,
        idx_row_arg,
    ) = prep
    has_src_idx = src_idx is not None
    if has_src_idx:
        if not src_idx.is_cuda or src_idx.dim() != 1:
            return False
        src_idx_c = src_idx.to(device=kv_pool_flat.device, dtype=torch.long).contiguous()
        S = int(src_idx_c.shape[0])
    else:
        src_idx_c = slot
        S = int(slot.numel())
    if S == 0:
        return True
    if int(req_id.numel()) != S or int(slot.numel()) != S:
        return False
    req_id_c = req_id.to(device=kv_pool_flat.device, dtype=torch.int32).contiguous()
    slot_c = slot.to(device=kv_pool_flat.device, dtype=torch.long).contiguous()
    kv_tbl_c, idx_tbl_c, idx_pool_arg, val_kv, val_idx = _prepare_cp_write_tables(
        kv_pool_flat.device, kv_table, idx_table, has_idx, kv_flags, idx_flags, kv_pool_arg, idx_pool_arg
    )
    BLOCK_S = 8
    _hy4_paged_write_packed_cp_ragged_kernel[(triton.cdiv(S, BLOCK_S),)](
        packed_arg,
        src_idx_c,
        req_id_c,
        slot_c,
        kv_tbl_c,
        kv_pool_arg,
        kv_flags if val_kv else kv_tbl_c,
        idx_tbl_c,
        idx_pool_arg,
        idx_flags if val_idx else idx_tbl_c,
        S,
        int(packed_arg.stride(0)),
        int(kv_width),
        int(kv_n_blocks),
        int(idx_width),
        int(idx_n_blocks),
        KV_L=kv_l_arg,
        KV_R=kv_r_arg,
        IDX_D=idx_d_arg if has_idx else 0,
        KV_SEQ=int(kv_seq),
        KV_ROW=kv_row_arg,
        IDX_SEQ=int(idx_seq) if has_idx else 1,
        IDX_ROW=idx_row_arg if has_idx else 1,
        HAS_IDX=has_idx,
        HAS_SRC_IDX=has_src_idx,
        VALIDATE_KV=val_kv,
        VALIDATE_IDX=val_idx,
        ALLOW_SKIP_NULL_KV=bool(allow_null_kv),
        BLOCK_S=BLOCK_S,
        BLOCK_L=_next_pow2(max(kv_l_arg, 16)),
        BLOCK_R=_next_pow2(max(kv_r_arg, 16)),
        BLOCK_I=_next_pow2(max(idx_d_arg, 16)) if has_idx else 16,
        num_warps=4,
    )
    return True


def build_cp_ragged_attn_meta(segs_flat, total_s: int, device: torch.device, ratio: int = 4):
    """Build ``(tok_req_id [S] i32, tok_q_pos [S] i64, tok_q_grp [S] i32, tok_is_real [S] uint8|None, all_real: bool)``."""
    dev = torch.device(device)
    total = int(total_s)
    r = max(int(ratio), 1)
    t_real = sum(int(rq) for _, rq, _, _ in segs_flat)
    all_real = (t_real == total)
    if total == 0:
        return (
            torch.empty((0,), dtype=torch.int32, device=dev),
            torch.empty((0,), dtype=torch.long, device=dev),
            torch.empty((0,), dtype=torch.int32, device=dev),
            None,
            True,
        )
    if all_real:
        out_req = torch.empty((total,), dtype=torch.int32, device=dev)
        out_pos = torch.empty((total,), dtype=torch.long, device=dev)
        out_grp = torch.empty((total,), dtype=torch.int32, device=dev)
        out_real = None
    else:
        out_req = torch.zeros((total,), dtype=torch.int32, device=dev)
        out_pos = torch.zeros((total,), dtype=torch.long, device=dev)
        out_grp = torch.zeros((total,), dtype=torch.int32, device=dev)
        out_real = torch.zeros((total,), dtype=torch.uint8, device=dev)
    n_seg = len(segs_flat)
    if n_seg == 0:
        return out_req, out_pos, out_grp, out_real, all_real
    if _HAS_TRITON and not torch.is_grad_enabled() and dev.type == "cuda":
        s0s = [int(s[0]) for s in segs_flat]
        rqs = [int(s[1]) for s in segs_flat]
        rbs = [int(s[2]) for s in segs_flat]
        qss = [int(s[3]) for s in segs_flat]
        meta_dev = torch.tensor([s0s, rqs, rbs, qss], dtype=torch.long).to(device=dev)
        max_rq = max(max(rqs), 1)
        block = 1024
        _hy4_build_cp_ragged_attn_meta_kernel[(triton.cdiv(max_rq, block), n_seg)](
            meta_dev,
            out_req,
            out_pos,
            out_grp,
            out_real if out_real is not None else out_req,
            n_seg,
            r,
            HAS_IS_REAL=(out_real is not None),
            BLOCK=block,
            num_warps=4,
        )
        return out_req, out_pos, out_grp, out_real, all_real
    for s0, rq, req_b, qs in segs_flat:
        pos = torch.arange(qs, qs + rq, dtype=torch.long, device=dev)
        out_req[s0 : s0 + rq].fill_(req_b)
        out_pos[s0 : s0 + rq] = pos
        out_grp[s0 : s0 + rq] = (pos // r).to(torch.int32)
        if out_real is not None:
            out_real[s0 : s0 + rq] = 1
    return out_req, out_pos, out_grp, out_real, all_real


def build_cp_ragged_group_gather_meta(
    seg_rows, b_g: int, s_max_g: int, device: torch.device, ratio: int = 4
):
    """Build ``(src_idx, q_pos, q_grp, scatter_dst)`` for gathering/scattering one ragged indexer bucket."""
    dev = torch.device(device)
    r = max(int(ratio), 1)
    m_g = int(b_g) * int(s_max_g)
    out_src = torch.zeros((m_g,), dtype=torch.long, device=dev)
    out_pos = torch.zeros((m_g,), dtype=torch.long, device=dev)
    out_grp = torch.zeros((m_g,), dtype=torch.int32, device=dev)
    out_dst = torch.full((m_g,), -1, dtype=torch.long, device=dev)
    n_seg = len(seg_rows)
    if n_seg == 0 or m_g == 0:
        return (
            out_src,
            out_pos.view(b_g, s_max_g),
            out_grp.view(b_g, s_max_g),
            out_dst,
        )
    if _HAS_TRITON and not torch.is_grad_enabled() and dev.type == "cuda":
        s0s = [int(x[0]) for x in seg_rows]
        rqs = [int(x[1]) for x in seg_rows]
        grs = [int(x[2]) for x in seg_rows]
        ros = [int(x[3]) for x in seg_rows]
        qss = [int(x[4]) for x in seg_rows]
        meta_dev = torch.tensor([s0s, rqs, grs, ros, qss], dtype=torch.long).to(
            device=dev
        )
        max_rq = max(max(rqs), 1)
        block = 1024
        _hy4_build_cp_ragged_group_gather_kernel[(triton.cdiv(max_rq, block), n_seg)](
            meta_dev,
            out_src,
            out_pos,
            out_grp,
            out_dst,
            n_seg,
            int(s_max_g),
            r,
            BLOCK=block,
            num_warps=4,
        )
    else:
        for s0, rq, g_row, row_off, qs in seg_rows:
            dst0 = g_row * s_max_g + row_off
            src = torch.arange(s0, s0 + rq, dtype=torch.long, device=dev)
            pos = torch.arange(qs, qs + rq, dtype=torch.long, device=dev)
            out_src[dst0 : dst0 + rq] = src
            out_pos[dst0 : dst0 + rq] = pos
            out_grp[dst0 : dst0 + rq] = (pos // r).to(torch.int32)
            out_dst[dst0 : dst0 + rq] = src
    return (
        out_src,
        out_pos.view(b_g, s_max_g),
        out_grp.view(b_g, s_max_g),
        out_dst,
    )


def scatter_ragged_phys_topk(
    src_idx: torch.Tensor,
    src_len: torch.Tensor,
    dst_idx: torch.Tensor,
    out_idx: torch.Tensor,
    out_len: torch.Tensor,
) -> None:
    """Scatter active rows from group physical-slot output into flattened buffers in ONE Triton launch."""
    m_g = int(src_len.numel())
    if m_g == 0:
        return
    cand = int(out_idx.shape[-1])
    src_2d = src_idx.reshape(m_g, cand)
    src_1d = src_len.reshape(m_g)
    if (
        _HAS_TRITON
        and not torch.is_grad_enabled()
        and src_2d.is_cuda
        and out_idx.is_cuda
        and src_2d.is_contiguous()
        and out_idx.is_contiguous()
    ):
        block_c = 256
        _hy4_ragged_scatter_phys_topk_kernel[(m_g, triton.cdiv(cand, block_c))](
            src_2d,
            src_1d.contiguous(),
            dst_idx.contiguous(),
            out_idx,
            out_len,
            cand,
            BLOCK_C=block_c,
            num_warps=4,
        )
        return
    valid = dst_idx >= 0
    if bool(valid.any()):
        d = dst_idx[valid]
        out_idx[d] = src_2d[valid]
        out_len[d] = src_1d[valid]
def pack_mla_kv_fp8(latent: torch.Tensor, rope: torch.Tensor) -> torch.Tensor:
    "Pack ``(latent [..., 512], rope [..., 64])`` bf16 into FlashMLA's 656 B"
    if int(latent.shape[-1]) != _FP8_NOPE_DIM or int(rope.shape[-1]) != _FP8_ROPE_DIM:
        raise ValueError(f"pack_mla_kv_fp8 expects dims (512, 64), got ({latent.shape[-1]}, {rope.shape[-1]})")
    prefix_shape = tuple(latent.shape[:-1])
    T = int(latent[..., 0].numel())
    if T == 0:
        return torch.empty((*prefix_shape, HY_KV_ENTRY_BYTES_FP8), dtype=torch.uint8, device=latent.device,)
    lat_2d = latent.to(torch.bfloat16).reshape(T, _FP8_NOPE_DIM).contiguous()
    rope_2d = rope.to(torch.bfloat16).reshape(T, _FP8_ROPE_DIM).contiguous()
    if _HAS_TRITON and latent.is_cuda and not torch.is_grad_enabled():
        out_bf16 = torch.empty((T, 328), dtype=torch.bfloat16, device=latent.device)
        BLOCK_T = 8
        _hy4_pack_mla_kv_fp8_kernel[(triton.cdiv(T, BLOCK_T),)](lat_2d, rope_2d, rope_2d,
            out_bf16.view(torch.float8_e4m3fn), out_bf16.view(torch.float32), out_bf16, T, IDX_D=0, HAS_IDX=False,
            FP8_IDX=False, BLOCK_T=BLOCK_T, BLOCK_I=16, num_warps=4,)
        return out_bf16.view(torch.uint8).view(*prefix_shape, HY_KV_ENTRY_BYTES_FP8)
    out = torch.empty((T, HY_KV_ENTRY_BYTES_FP8), dtype=torch.uint8, device=latent.device)
    nope_g = lat_2d.float().view(T, 4, 128)
    amax = nope_g.abs().amax(dim=2).clamp(min=1e-10)
    scales = torch.exp2(torch.ceil(torch.log2(amax / 448.0)))
    q = (nope_g / scales.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    out[:, :_FP8_NOPE_DIM].copy_(q.reshape(T, _FP8_NOPE_DIM).view(torch.uint8))
    out[:, _FP8_SCALE_OFF_BYTES:_FP8_ROPE_OFF_BYTES].copy_(scales.to(torch.float32).contiguous().view(torch.uint8))
    out[:, _FP8_ROPE_OFF_BYTES:].copy_(rope_2d.view(torch.uint16).contiguous().view(torch.uint8))
    return out.view(*prefix_shape, HY_KV_ENTRY_BYTES_FP8)
def pack_indexer_kv_fp8(token_keys: torch.Tensor) -> torch.Tensor:
    'Pack ``[..., 128]`` bf16 indexer token keys -> ``[..., 132] uint8``'
    if int(token_keys.shape[-1]) != _FP8_IDX_DIM:
        raise ValueError(f"pack_indexer_kv_fp8 expects dim 128, got {token_keys.shape[-1]}")
    prefix_shape = tuple(token_keys.shape[:-1])
    T = int(token_keys[..., 0].numel())
    if T == 0:
        return torch.empty((*prefix_shape, HY_INDEXER_KV_ENTRY_BYTES_FP8), dtype=torch.uint8,
            device=token_keys.device,)
    src_2d = token_keys.to(torch.bfloat16).reshape(T, _FP8_IDX_DIM).contiguous()
    if _HAS_TRITON and token_keys.is_cuda and not torch.is_grad_enabled():
        out = torch.empty((T, HY_INDEXER_KV_ENTRY_BYTES_FP8), dtype=torch.uint8, device=token_keys.device,)
        BLOCK_T = 16
        _hy4_pack_idx_kv_fp8_kernel[(triton.cdiv(T, BLOCK_T),)](src_2d, out.view(torch.float8_e4m3fn),
            out.view(torch.float32), T, BLOCK_T=BLOCK_T, num_warps=4,)
        return out.view(*prefix_shape, HY_INDEXER_KV_ENTRY_BYTES_FP8)
    out = torch.empty((T, HY_INDEXER_KV_ENTRY_BYTES_FP8), dtype=torch.uint8, device=token_keys.device,)
    x_f = src_2d.float()
    amax = x_f.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    scales = amax / 448.0
    q = (x_f / scales).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    out[:, :_FP8_IDX_DIM].copy_(q.view(torch.uint8))
    out[:, _FP8_IDX_DIM:].copy_(scales.squeeze(-1).contiguous().view(torch.uint8).view(T, 4))
    return out.view(*prefix_shape, HY_INDEXER_KV_ENTRY_BYTES_FP8)
def unpack_indexer_kv_fp8(packed: torch.Tensor) -> torch.Tensor:
    'Dequantize 132 B indexer container ``[..., 132] uint8/e4m3`` (or'
    if packed.dtype == torch.bfloat16 and int(packed.shape[-1]) == 66:
        u8 = packed.contiguous().view(torch.uint8)
        prefix_shape = tuple(packed.shape[:-1])
    elif (packed.dtype in (torch.uint8, torch.float8_e4m3fn)
        and int(packed.shape[-1]) == HY_INDEXER_KV_ENTRY_BYTES_FP8):
        u8 = (packed.contiguous().view(torch.uint8) if packed.dtype != torch.uint8 else packed.contiguous())
        prefix_shape = tuple(packed.shape[:-1])
    else:
        raise ValueError(f"unpack_indexer_kv_fp8 expects uint8/e4m3 [..., 132] or bf16 [..., 66], "
            f"got {packed.dtype} {tuple(packed.shape)}")
    T = int(u8[..., 0].numel())
    if T == 0:
        return torch.empty((*prefix_shape, _FP8_IDX_DIM), dtype=torch.bfloat16, device=packed.device)
    u8_2d = u8.reshape(T, HY_INDEXER_KV_ENTRY_BYTES_FP8)
    q = u8_2d[:, :_FP8_IDX_DIM].view(torch.float8_e4m3fn).float()
    scales = u8_2d[:, _FP8_IDX_DIM:].view(torch.float32)
    return (q * scales).to(torch.bfloat16).view(*prefix_shape, _FP8_IDX_DIM)


def pack_mla_kv_cp_bf16(
    latent: torch.Tensor,
    rope: torch.Tensor,
    indexer: Optional[torch.Tensor] = None,
    *,
    fp8_idx: bool = False,
) -> torch.Tensor:
    """Pack ``(latent [..., 512], rope [..., 64], optional indexer [..., D])`` into bf16."""
    prefix_shape = tuple(latent.shape[:-1])
    T = int(latent[..., 0].numel())
    has_idx = indexer is not None and int(indexer.shape[-1]) > 0
    idx_d = int(indexer.shape[-1]) if has_idx else 0
    use_fp8_idx = bool(fp8_idx and has_idx and idx_d == _FP8_IDX_DIM)
    idx_packed_cols = 66 if use_fp8_idx else idx_d
    out_cols = 328 + idx_packed_cols
    if T == 0:
        return torch.empty(
            (*prefix_shape, out_cols), dtype=torch.bfloat16, device=latent.device
        )
    if (
        _HAS_TRITON
        and latent.is_cuda
        and not torch.is_grad_enabled()
        and idx_d % 2 == 0
    ):
        lat_2d = latent.to(torch.bfloat16).reshape(T, _FP8_NOPE_DIM).contiguous()
        rope_2d = rope.to(torch.bfloat16).reshape(T, _FP8_ROPE_DIM).contiguous()
        idx_2d = (
            indexer.to(torch.bfloat16).reshape(T, idx_d).contiguous()
            if has_idx
            else rope_2d
        )
        out_bf16 = torch.empty(
            (T, out_cols), dtype=torch.bfloat16, device=latent.device
        )
        BLOCK_T = 8
        _hy4_pack_mla_kv_fp8_kernel[(triton.cdiv(T, BLOCK_T),)](
            lat_2d,
            rope_2d,
            idx_2d,
            out_bf16.view(torch.float8_e4m3fn),
            out_bf16.view(torch.float32),
            out_bf16,
            T,
            IDX_D=idx_d,
            HAS_IDX=has_idx,
            FP8_IDX=use_fp8_idx,
            BLOCK_T=BLOCK_T,
            BLOCK_I=_next_pow2(max(idx_d, 16)) if has_idx else 16,
            num_warps=4,
        )
        return out_bf16.view(*prefix_shape, out_cols)
    packed_u8 = pack_mla_kv_fp8(latent, rope).reshape(T, HY_KV_ENTRY_BYTES_FP8)
    packed_bf16 = packed_u8.view(torch.bfloat16)
    if has_idx:
        if use_fp8_idx:
            idx_bf16 = pack_indexer_kv_fp8(indexer).reshape(
                T, HY_INDEXER_KV_ENTRY_BYTES_FP8
            ).view(torch.bfloat16)
        else:
            idx_bf16 = indexer.to(torch.bfloat16).reshape(T, idx_d)
        packed_bf16 = torch.cat([packed_bf16, idx_bf16], dim=-1)
    return packed_bf16.contiguous().view(*prefix_shape, out_cols)


def unpack_mla_kv_fp8(packed: torch.Tensor) -> torch.Tensor:
    'Dequantize FlashMLA 656 B container ``[..., 656] uint8/e4m3`` (or'
    if packed.dtype == torch.bfloat16 and int(packed.shape[-1]) == 328:
        u8 = packed.contiguous().view(torch.uint8)
        prefix_shape = tuple(packed.shape[:-1])
    elif (packed.dtype in (torch.uint8, torch.float8_e4m3fn) and int(packed.shape[-1]) == HY_KV_ENTRY_BYTES_FP8):
        u8 = (packed.contiguous().view(torch.uint8) if packed.dtype != torch.uint8 else packed.contiguous())
        prefix_shape = tuple(packed.shape[:-1])
    else:
        raise ValueError(f"unpack_mla_kv_fp8 expects uint8/e4m3 [..., 656] or bf16 [..., 328], "
            f"got {packed.dtype} {tuple(packed.shape)}")
    T = int(u8[..., 0].numel())
    if T == 0:
        return torch.empty((*prefix_shape, 576), dtype=torch.bfloat16, device=packed.device)
    u8_2d = u8.reshape(T, HY_KV_ENTRY_BYTES_FP8)
    nope_q = u8_2d[:, :_FP8_NOPE_DIM].view(torch.float8_e4m3fn).float().view(T, 4, 128)
    scales = u8_2d[:, _FP8_SCALE_OFF_BYTES:_FP8_ROPE_OFF_BYTES].view(torch.float32)
    nope = (nope_q * scales.unsqueeze(-1)).reshape(T, _FP8_NOPE_DIM).to(torch.bfloat16)
    rope = u8_2d[:, _FP8_ROPE_OFF_BYTES:].view(torch.bfloat16)
    return torch.cat([nope, rope], dim=-1).view(*prefix_shape, 576)
def _is_nvfp4_pool(pool_flat: torch.Tensor, entry: int, row: int, *, allow_idx: bool = True, allow_mla: bool = True,
    ) -> bool:
    if pool_flat.dtype != torch.uint8:
        return False
    return (allow_idx and int(entry) == HY_INDEXER_KV_ENTRY_BYTES_NVFP4
        and int(row) % HY_INDEXER_KV_ENTRY_BYTES_NVFP4 == 0) or (allow_mla and int(entry) == HY_KV_ENTRY_BYTES_NVFP4
        and int(row) % HY_KV_ENTRY_BYTES_NVFP4 == 0)
def paged_write(latent: torch.Tensor, rope: Optional[torch.Tensor], starts: torch.Tensor, table: torch.Tensor,
    pool_flat: torch.Tensor, seq: int, row: int, width: int, n_blocks: int, entry: int, flags: Optional[torch.Tensor],
    validate: bool = True, allow_null: bool = False,) -> None:
    'cat(latent, rope) + scatter into the pool in ONE launch (the'
    S = latent.shape[1]
    B = latent.shape[0]
    starts = starts.reshape(-1).to(device=pool_flat.device, dtype=torch.long)
    table = table.to(device=pool_flat.device)
    flags_t = flags if flags is not None else table
    if validate and flags is not None:
        flags.zero_()
    if pool_flat.dtype == torch.uint8:
        if _is_nvfp4_pool(pool_flat, entry, row, allow_idx=(rope is None), allow_mla=(rope is not None)):
            paged_write_nvfp4(pool_flat, starts, table, latent, rope, seq, row, width, n_blocks, entry, flags,
                validate=validate, allow_null=allow_null,)
            return
        if (rope is None and int(entry) == HY_INDEXER_KV_ENTRY_BYTES_FP8
            and int(row) % HY_INDEXER_KV_ENTRY_BYTES_FP8 == 0):
            if latent.dtype == torch.uint8 and int(latent.shape[2]) == HY_INDEXER_KV_ENTRY_BYTES_FP8:
                lat_bf16 = latent.contiguous().view(torch.bfloat16)
            elif latent.dtype == torch.bfloat16 and int(latent.shape[2]) == 66:
                lat_bf16 = latent.contiguous()
            else:
                lat_bf16 = pack_indexer_kv_fp8(latent).view(torch.bfloat16)
            pool_bf16 = pool_flat.view(torch.bfloat16)
            BLOCK_S = 32
            grid = (triton.cdiv(S, BLOCK_S), B)
            _hy4_paged_write_kernel[grid](lat_bf16, lat_bf16, starts, table, pool_bf16, flags_t, S, width, n_blocks,
                L=66, R=0, SEQ=seq, ROW=row // 2, VALIDATE=validate and flags is not None,
                ALLOW_SKIP_NULL=bool(allow_null), BLOCK_S=BLOCK_S, BLOCK_L=_next_pow2(66), BLOCK_R=16, num_warps=4,)
            return
        assert (rope is not None and int(latent.shape[2]) == _FP8_NOPE_DIM and int(rope.shape[2]) == _FP8_ROPE_DIM
            and int(entry) == HY_KV_ENTRY_BYTES_FP8 and int(row) % HY_KV_ENTRY_BYTES_FP8 == 0)
        BLOCK_S = 8
        grid = (triton.cdiv(S, BLOCK_S), B)
        _hy4_paged_write_fp8_kernel[grid](latent, rope, starts, table, pool_flat.view(torch.float8_e4m3fn),
            pool_flat.view(torch.float32), pool_flat.view(torch.bfloat16), flags_t, S, width, n_blocks, SEQ=seq,
            ROW_BYTES=row, VALIDATE=validate and flags is not None, ALLOW_SKIP_NULL=bool(allow_null), BLOCK_S=BLOCK_S,
            num_warps=4,)
        return
    L = entry if rope is None else latent.shape[2]
    R = 0 if rope is None else rope.shape[2]
    assert L + R == entry
    BLOCK_S = 32
    grid = (triton.cdiv(S, BLOCK_S), B)
    _hy4_paged_write_kernel[grid](latent, latent if rope is None else rope, starts, table, pool_flat, flags_t, S,
        width, n_blocks, L=L, R=R, SEQ=seq, ROW=row, VALIDATE=validate and flags is not None,
        ALLOW_SKIP_NULL=bool(allow_null), BLOCK_S=BLOCK_S, BLOCK_L=_next_pow2(max(L, 16)),
        BLOCK_R=_next_pow2(max(R, 16)), num_warps=4,)
def paged_read(pool_flat: torch.Tensor, starts: torch.Tensor, pad_ends: Optional[torch.Tensor], table: torch.Tensor,
    k_max: int, seq: int, row: int, width: int, n_blocks: int, entry: int, flags: Optional[torch.Tensor],
    validate: bool = True,) -> torch.Tensor:
    '-> [B, k_max, 576 or entry] gathered rows (dequantized bf16 when the'
    starts = starts.reshape(-1).to(device=pool_flat.device, dtype=torch.long)
    if pad_ends is not None:
        pad_ends = pad_ends.reshape(-1).to(device=pool_flat.device, dtype=torch.long)
    table = table.to(device=pool_flat.device)
    B = table.shape[0]
    flags_t = flags if flags is not None else table
    if validate and flags is not None:
        flags.zero_()
    if pool_flat.dtype == torch.uint8:
        if _is_nvfp4_pool(pool_flat, entry, row):
            return paged_read_nvfp4(pool_flat, starts, pad_ends, table, k_max, seq, row, width, n_blocks, entry,
                flags, validate=validate,)
        if (int(entry) == HY_INDEXER_KV_ENTRY_BYTES_FP8 and int(row) % HY_INDEXER_KV_ENTRY_BYTES_FP8 == 0):
            raw_bf16 = torch.empty((B, k_max, 66), dtype=torch.bfloat16, device=pool_flat.device)
            if k_max == 0:
                return torch.empty((B, 0, _FP8_IDX_DIM), dtype=torch.bfloat16, device=pool_flat.device)
            BLOCK_K = 32
            grid = (triton.cdiv(k_max, BLOCK_K), B)
            _hy4_paged_read_kernel[grid](pool_flat.view(torch.bfloat16), starts,
                pad_ends if pad_ends is not None else starts, table, raw_bf16, flags_t, k_max, width, n_blocks, L=66,
                R=0, SEQ=seq, ROW=row // 2, HAS_PAD=pad_ends is not None, VALIDATE=validate and flags is not None,
                BLOCK_K=BLOCK_K, BLOCK_L=_next_pow2(66), BLOCK_R=16, num_warps=4,)
            return unpack_indexer_kv_fp8(raw_bf16)
        assert int(entry) == HY_KV_ENTRY_BYTES_FP8 and int(row) % HY_KV_ENTRY_BYTES_FP8 == 0
        out = torch.empty((B, k_max, 576), dtype=torch.bfloat16, device=pool_flat.device)
        if k_max == 0:
            return out
        BLOCK_K = 16
        grid = (triton.cdiv(k_max, BLOCK_K), B)
        _hy4_paged_read_fp8_kernel[grid](pool_flat.view(torch.float8_e4m3fn), pool_flat.view(torch.float32),
            pool_flat.view(torch.bfloat16), starts, pad_ends if pad_ends is not None else starts, table, out, flags_t,
            k_max, width, n_blocks, SEQ=seq, ROW_BYTES=row, HAS_PAD=pad_ends is not None,
            VALIDATE=validate and flags is not None, BLOCK_K=BLOCK_K, num_warps=4,)
        return out
    L = _LATENT_SPLIT[entry] if entry in _LATENT_SPLIT else entry
    R = entry - L
    out = torch.empty((B, k_max, entry), dtype=pool_flat.dtype, device=pool_flat.device)
    BLOCK_K = 32
    grid = (triton.cdiv(k_max, BLOCK_K), B)
    _hy4_paged_read_kernel[grid](pool_flat, starts, pad_ends if pad_ends is not None else starts, table, out, flags_t,
        k_max, width, n_blocks, L=L, R=R, SEQ=seq, ROW=row, HAS_PAD=pad_ends is not None,
        VALIDATE=validate and flags is not None, BLOCK_K=BLOCK_K, BLOCK_L=_next_pow2(max(L, 16)),
        BLOCK_R=_next_pow2(max(R, 16)), num_warps=4,)
    return out
def paged_read_indices(pool_flat: torch.Tensor, indices: torch.Tensor, ends: torch.Tensor, table: torch.Tensor,
    seq: int, row: int, width: int, n_blocks: int, entry: int, flags: Optional[torch.Tensor], validate: bool = True,
    ) -> torch.Tensor:
    'K3 sparse gather: ``indices [B, M]`` int32 logical slots ->'
    B, M = int(indices.shape[0]), int(indices.shape[1])
    if pool_flat.dtype == torch.uint8:
        if _is_nvfp4_pool(pool_flat, entry, row):
            if M == 0:
                out_dim = 128 if int(entry) == HY_INDEXER_KV_ENTRY_BYTES_NVFP4 else 576
                return torch.empty((B, 0, out_dim), dtype=torch.bfloat16, device=pool_flat.device)
            return paged_read_indices_nvfp4(pool_flat, indices, ends, table, seq, row, width, n_blocks, entry, flags,
                validate=validate,)
        if (int(entry) == HY_INDEXER_KV_ENTRY_BYTES_FP8 and int(row) % HY_INDEXER_KV_ENTRY_BYTES_FP8 == 0):
            raw_bf16 = torch.empty((B, M, 66), dtype=torch.bfloat16, device=pool_flat.device)
            if M == 0:
                return torch.empty((B, 0, _FP8_IDX_DIM), dtype=torch.bfloat16, device=pool_flat.device)
            ends = ends.reshape(-1).to(device=pool_flat.device, dtype=torch.long)
            table = table.to(device=pool_flat.device)
            indices_i32 = indices.to(device=pool_flat.device, dtype=torch.int32).contiguous()
            flags_t = flags if flags is not None else table
            if validate and flags is not None:
                flags.zero_()
            BLOCK_M = 8 if B == 1 else 16
            grid = (triton.cdiv(M, BLOCK_M), B)
            _hy4_paged_read_indices_kernel[grid](pool_flat.view(torch.bfloat16), indices_i32, ends, table, raw_bf16,
                flags_t, M, width, n_blocks, L=66, R=0, SEQ=seq, ROW=row // 2,
                VALIDATE=validate and flags is not None, BLOCK_M=BLOCK_M, BLOCK_L=_next_pow2(66), BLOCK_R=16,
                num_warps=4,)
            return unpack_indexer_kv_fp8(raw_bf16)
        assert int(entry) == HY_KV_ENTRY_BYTES_FP8 and int(row) % HY_KV_ENTRY_BYTES_FP8 == 0
        out = torch.empty((B, M, 576), dtype=torch.bfloat16, device=pool_flat.device)
        if M == 0:
            return out
        ends = ends.reshape(-1).to(device=pool_flat.device, dtype=torch.long)
        table = table.to(device=pool_flat.device)
        indices_i32 = indices.to(device=pool_flat.device, dtype=torch.int32).contiguous()
        flags_t = flags if flags is not None else table
        if validate and flags is not None:
            flags.zero_()
        BLOCK_M = 8 if B == 1 else 16
        grid = (triton.cdiv(M, BLOCK_M), B)
        _hy4_paged_read_indices_fp8_kernel[grid](pool_flat.view(torch.float8_e4m3fn), pool_flat.view(torch.float32),
            pool_flat.view(torch.bfloat16), indices_i32, ends, table, out, flags_t, M, width, n_blocks, SEQ=seq,
            ROW_BYTES=row, VALIDATE=validate and flags is not None, BLOCK_M=BLOCK_M, num_warps=4,)
        return out
    out = torch.empty((B, M, entry), dtype=pool_flat.dtype, device=pool_flat.device)
    if M == 0:
        return out
    ends = ends.reshape(-1).to(device=pool_flat.device, dtype=torch.long)
    table = table.to(device=pool_flat.device)
    indices_i32 = indices.to(device=pool_flat.device, dtype=torch.int32).contiguous()
    L = _LATENT_SPLIT[entry] if entry in _LATENT_SPLIT else entry
    R = entry - L
    flags_t = flags if flags is not None else table
    if validate and flags is not None:
        flags.zero_()
    BLOCK_M = 8 if B == 1 else 16
    grid = (triton.cdiv(M, BLOCK_M), B)
    _hy4_paged_read_indices_kernel[grid](pool_flat, indices_i32, ends, table, out, flags_t, M, width, n_blocks, L=L,
        R=R, SEQ=seq, ROW=row, VALIDATE=validate and flags is not None, BLOCK_M=BLOCK_M,
        BLOCK_L=_next_pow2(max(L, 16)), BLOCK_R=_next_pow2(max(R, 16)), num_warps=4,)
    return out
def prepare_decode_step_meta(starts_src: torch.Tensor, input_ids: torch.Tensor, batch: int, q_len: int, vocab: int, *,
    sub_one: bool = False, compute_pos: bool = True, combo_pos: Optional[torch.Tensor] = None,
    windows: Optional[torch.Tensor] = None, max_ngram: int = 0, engram_pad_id: int = 0, image_token_id: int = -1,
    video_token_id: int = -1,):
    'Fused 1-launch decode/verify step metadata prep ->'
    if not _HAS_TRITON or torch.is_grad_enabled():
        return None
    if (not starts_src.is_cuda or not input_ids.is_cuda or starts_src.device != input_ids.device
        or starts_src.dtype not in (torch.int32, torch.int64) or input_ids.dtype not in (torch.int32, torch.int64)
        or batch < 1 or q_len < 1):
        return None
    starts_1d = starts_src.reshape(-1)[:batch]
    ids_1d = input_ids.reshape(-1)
    if not starts_1d.is_contiguous() or not ids_1d.is_contiguous():
        return None
    T = batch * q_len
    if int(ids_1d.numel()) != T:
        return None
    combo_mode = 0
    combo_1d = ids_1d
    if combo_pos is not None:
        if (combo_pos.is_cuda and combo_pos.device == starts_src.device
            and combo_pos.dtype in (torch.int32, torch.int64) and combo_pos.dim() == 1 and combo_pos.is_contiguous()):
            if int(combo_pos.numel()) == 3 * T:
                combo_mode = 3
                combo_1d = combo_pos
                compute_pos = True
            elif int(combo_pos.numel()) == T:
                combo_mode = 1
                combo_1d = combo_pos
                compute_pos = True
            else:
                compute_pos = False
        else:
            compute_pos = False
    has_engram = windows is not None
    win_stride = 1
    if has_engram:
        if (not windows.is_cuda or windows.device != starts_src.device
            or windows.dtype not in (torch.int32, torch.int64) or windows.dim() != 2 or windows.stride(1) != 1
            or int(windows.shape[0]) < T or max_ngram < 1 or max_ngram > 8 or int(windows.shape[1]) < max_ngram):
            return None
        win_stride = int(windows.stride(0))
    device = starts_src.device
    write_starts_t = torch.empty((batch,), dtype=torch.int64, device=device)
    ends = torch.empty((batch,), dtype=torch.int64, device=device)
    lookup_ids = torch.empty((batch, q_len), dtype=torch.int64, device=device)
    if compute_pos:
        pos_buf = (torch.empty((3, batch, q_len), dtype=torch.int64, device=device) if combo_mode == 3
            else torch.empty((batch, q_len), dtype=torch.int64, device=device))
    else:
        pos_buf = lookup_ids
    if has_engram:
        ngram = torch.empty((batch, q_len, max_ngram), dtype=torch.int64, device=device)
        live = torch.empty((batch, q_len), dtype=torch.bool, device=device)
    else:
        ngram = lookup_ids
        live = lookup_ids
    BLOCK = 64
    grid = (triton.cdiv(max(batch, T), BLOCK),)
    _hy4_decode_step_prep_kernel[grid](starts_1d, ids_1d, windows if has_engram else ids_1d, combo_1d, write_starts_t,
        ends, pos_buf, lookup_ids, ngram, live, int(batch), int(q_len), int(vocab), win_stride, int(engram_pad_id),
        int(image_token_id), int(video_token_id), SUB_ONE=sub_one, COMPUTE_POS=compute_pos, COMBO_MODE=combo_mode,
        HAS_ENGRAM=has_engram, MAX_NGRAM=max_ngram if has_engram else 1, BLOCK=BLOCK, num_warps=2,)
    if not compute_pos:
        pos_3d = None
    elif combo_mode == 3:
        pos_3d = pos_buf
    else:
        pos_3d = pos_buf.unsqueeze(0).expand(3, -1, -1)
    return (write_starts_t, ends, pos_3d, lookup_ids, ngram if has_engram else None, live if has_engram else None,)
_LATENT_SPLIT = {576: 512}
