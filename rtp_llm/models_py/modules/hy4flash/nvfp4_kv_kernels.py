"""NVFP4 (432B MLA/SWA + 80B Indexer) KV cache codec and paged Triton kernels."""

from __future__ import annotations

from typing import Optional

import torch

from rtp_llm.model_loader.online_modelopt_fp4_quant_weight import (
    FLOAT4_E2M1_MAX,
    FLOAT8_E4M3_MAX,
    _cast_to_e2m1,
)

try:
    import triton
    import triton.language as tl

    _HAS_TRITON, _triton_jit = True, triton.jit
except ImportError:  # pragma: no cover - CPU-only builds
    triton, tl, _HAS_TRITON = None, None, False
    _triton_jit = lambda fn: fn  # noqa: E731

HY_KV_ENTRY_BYTES_NVFP4 = 432
HY_INDEXER_KV_ENTRY_BYTES_NVFP4 = 80
_NVFP4_NOPE_DIM, _NVFP4_ROPE_DIM, _NVFP4_IDX_DIM = 512, 64, 128
_NVFP4_GROUP, _NVFP4_GS_FLOOR = 16, 1e-12


def _entry_layout(entry: int) -> tuple[int, bool, int, int]:
    """Return ``(dim, has_rope, out_dim, num_warps)`` for 80B Indexer or 432B MLA."""
    if int(entry) == HY_INDEXER_KV_ENTRY_BYTES_NVFP4:
        return _NVFP4_IDX_DIM, False, _NVFP4_IDX_DIM, 2
    assert int(entry) == HY_KV_ENTRY_BYTES_NVFP4
    return _NVFP4_NOPE_DIM, True, _NVFP4_NOPE_DIM + _NVFP4_ROPE_DIM, 4


def _quantize_rows_ref(
    x: torch.Tensor, dim: int, gs_override: Optional[torch.Tensor] = None
):
    """Reference NVFP4 1x16 quantizer -> (packed u8, scales e4m3, gs f32)."""
    t = int(x.shape[0])
    xf = x.reshape(t, dim).to(torch.float32)
    if gs_override is None:
        gs = (
            xf.abs().amax(dim=-1, keepdim=True) / (FLOAT4_E2M1_MAX * FLOAT8_E4M3_MAX)
        ).clamp_min(_NVFP4_GS_FLOOR)
    else:
        gs = (1.0 / gs_override.clamp_min(_NVFP4_GS_FLOOR)).float().reshape(1, 1)
    blk = xf.view(t, dim // _NVFP4_GROUP, _NVFP4_GROUP)
    ls = (blk.abs().amax(dim=-1) / (FLOAT4_E2M1_MAX * gs)).clamp(max=FLOAT8_E4M3_MAX)
    l_e4m3_raw = ls.to(torch.float8_e4m3fn)
    l_e4m3 = torch.where(
        l_e4m3_raw.to(torch.float32) == 0, torch.ones_like(ls), ls
    ).to(torch.float8_e4m3fn)
    eff = (l_e4m3.to(torch.float32) * gs).unsqueeze(-1).clamp_min(1e-30)
    codes = _cast_to_e2m1(
        (blk / eff).clamp(-FLOAT4_E2M1_MAX, FLOAT4_E2M1_MAX).reshape(t, dim)
    )
    packed = (codes[:, 1::2].to(torch.uint8) << 4) | codes[:, 0::2].to(torch.uint8)
    return packed.contiguous(), l_e4m3.contiguous(), gs.squeeze(-1).float().contiguous()


@_triton_jit
def _round_e2m1(values):
    m = tl.abs(values)
    c = (m > 0.25).to(tl.uint8)
    c += (m >= 0.75).to(tl.uint8)
    c += (m > 1.25).to(tl.uint8)
    c += (m >= 1.75).to(tl.uint8)
    c += (m > 2.5).to(tl.uint8)
    c += (m >= 3.5).to(tl.uint8)
    c += (m > 5.0).to(tl.uint8)
    return c | ((values.to(tl.uint32, bitcast=True) >> 28) & 8).to(tl.uint8)


@_triton_jit
def _quantize_e2m1_blocks(x_f32, gs, DIM: tl.constexpr):
    xg = tl.reshape(x_f32, (DIM // 16, 16))
    ls = tl.minimum(tl.max(tl.abs(xg), axis=1) / (6.0 * gs), 448.0)
    sc_raw = ls.to(tl.float8e4nv, fp_downcast_rounding="rtne")
    sc_f32 = sc_raw.to(tl.float32)
    sc = tl.where(sc_f32 == 0.0, 1.0, sc_f32).to(tl.float8e4nv)
    eff_scale = tl.maximum(sc.to(tl.float32) * gs, 1e-30)
    norm = tl.minimum(tl.maximum(tl.div_rn(xg, eff_scale[:, None]), -6.0), 6.0)
    ev, od = tl.split(_round_e2m1(tl.reshape(norm, (DIM,))).reshape((DIM // 2, 2)))
    return ev | (od << 4), sc.to(tl.uint8, bitcast=True)


@_triton_jit
def _read_nvfp4_slot(
    u8_p, bf16_p, f32_p, row_b, out_p, out_b, DIM: tl.constexpr, HAS_ROPE: tl.constexpr
):
    HALF: tl.constexpr = DIM // 2
    N_SC: tl.constexpr = DIM // 16
    GS_IDX: tl.constexpr = (HALF + N_SC + (128 if HAS_ROPE else 0)) // 4
    ch = tl.arange(0, DIM)
    code = (tl.load(u8_p + row_b + (ch >> 1)).to(tl.int32) >> ((ch & 1) * 4)) & 15
    m = code & 7
    normal = tl.exp2((m >> 1).to(tl.float32) - 1.0) * (
        1.0 + (m & 1).to(tl.float32) * 0.5
    )
    abs_v = tl.where(m < 2, m.to(tl.float32) * 0.5, normal)
    e2m1 = tl.where((code & 8) != 0, -abs_v, abs_v)
    sc = tl.load(u8_p + row_b + HALF + (ch >> 4)).to(tl.float8e4nv, bitcast=True)
    val = e2m1 * sc.to(tl.float32) * tl.load(f32_p + (row_b >> 2) + GS_IDX)
    tl.store(out_p + out_b + ch, val.to(tl.bfloat16))
    if HAS_ROPE:
        cr = tl.arange(0, 64)
        rv = tl.load(bf16_p + (row_b >> 1) + ((HALF + N_SC) >> 1) + cr)
        tl.store(out_p + out_b + DIM + cr, rv)


@_triton_jit
def _hy4_quant_nvfp4_linear_kernel(
    x_ptr, gs_inv_ptr, q_ptr, sf_ptr, M, K, xm, BLOCK_K: tl.constexpr
):
    pm, pk = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    if pm >= M:
        return
    gs = 1.0 / tl.maximum(tl.load(gs_inv_ptr).to(tl.float32), 1e-12)
    ko = pk * BLOCK_K + tl.arange(0, BLOCK_K)
    xf = tl.load(x_ptr + pm * xm + ko, mask=ko < K, other=0.0).to(tl.float32)
    payload, sc_u8 = _quantize_e2m1_blocks(xf, gs, BLOCK_K)
    qk = pk * (BLOCK_K // 2) + tl.arange(0, BLOCK_K // 2)
    sk = pk * (BLOCK_K // 16) + tl.arange(0, BLOCK_K // 16)
    tl.store(q_ptr + pm * (K // 2) + qk, payload, mask=qk < (K // 2))
    tl.store(sf_ptr + pm * (K // 16) + sk, sc_u8, mask=sk < (K // 16))


@_triton_jit
def _hy4_write_nvfp4_kernel(
    src_p,
    rope_p,
    st_p,
    tbl_p,
    u8_p,
    bf16_p,
    f32_p,
    fl_p,
    S,
    W,
    NB,
    SEQ: tl.constexpr,
    ROW_B: tl.constexpr,
    DIM: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    ENTRY_B: tl.constexpr,
    IS_PAGED: tl.constexpr,
    VALIDATE: tl.constexpr,
    SKIP_NULL: tl.constexpr,
):
    si, bi = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    if si >= S:
        return
    row_b = si * ENTRY_B
    if IS_PAGED:
        slot = tl.load(st_p + bi) + si
        blk = tl.minimum(tl.maximum((slot // SEQ).to(tl.int32), 0), W - 1)
        bid = tl.load(tbl_p + bi * W + blk)
        ok = (bid >= 0) & (bid < NB) & (slot >= 0)
        if VALIDATE and ((~ok) & ((not SKIP_NULL) | (bid != -1))):
            tl.atomic_max(fl_p + bi, 1)
        if not ok:
            return
        row_b = bid.to(tl.int64) * ROW_B + (slot % SEQ) * ENTRY_B
    HALF: tl.constexpr = DIM // 2
    N_SC: tl.constexpr = DIM // 16
    GS_IDX: tl.constexpr = (HALF + N_SC + (128 if HAS_ROPE else 0)) // 4
    PAD_OFF: tl.constexpr = GS_IDX * 4 + 4
    tok = bi * S + si
    x = tl.load(src_p + tok * DIM + tl.arange(0, DIM)).to(tl.float32)
    gs = tl.maximum(tl.max(tl.abs(x), axis=0) / (6.0 * 448.0), 1e-12)
    payload, sc_u8 = _quantize_e2m1_blocks(x, gs, DIM)
    tl.store(u8_p + row_b + tl.arange(0, HALF), payload)
    tl.store(u8_p + row_b + HALF + tl.arange(0, N_SC), sc_u8)
    if HAS_ROPE:
        cr = tl.arange(0, 64)
        rv = tl.load(rope_p + tok * 64 + cr).to(tl.bfloat16)
        tl.store(bf16_p + (row_b >> 1) + ((HALF + N_SC) >> 1) + cr, rv)
    tl.store(f32_p + (row_b >> 2) + GS_IDX, gs.to(tl.float32))
    pi = tl.arange(0, 16)
    z16 = tl.zeros((16,), dtype=tl.uint8)
    tl.store(u8_p + row_b + PAD_OFF + pi, z16, mask=pi < (ENTRY_B - PAD_OFF))


@_triton_jit
def _hy4_read_nvfp4_kernel(
    u8_p,
    bf16_p,
    f32_p,
    pos_p,
    aux_p,
    tbl_p,
    out_p,
    fl_p,
    N,
    W,
    NB,
    SEQ: tl.constexpr,
    ROW_B: tl.constexpr,
    DIM: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    ENTRY_B: tl.constexpr,
    MODE: tl.constexpr,
    HAS_PAD: tl.constexpr,
    VALIDATE: tl.constexpr,
):
    i0, bi = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    if i0 >= N:
        return
    OUT_D: tl.constexpr = DIM + (64 if HAS_ROPE else 0)
    out_b = (bi * N + i0) * OUT_D
    if MODE == 0:
        _read_nvfp4_slot(u8_p, bf16_p, f32_p, i0 * ENTRY_B, out_p, out_b, DIM, HAS_ROPE)
        return
    if MODE == 1:
        slot = tl.load(pos_p + i0).to(tl.int64)
        ok = (slot >= 0) & (slot < NB)
        row_b = tl.where(ok, slot, 0) * ENTRY_B
    else:
        if MODE == 2:
            slot = tl.load(pos_p + bi) + i0
            slot_ok, eff_s = slot >= 0, tl.maximum(slot, 0)
            blk = (eff_s // SEQ).to(tl.int32)
            if HAS_PAD:
                pend = tl.load(aux_p + bi)
                slot_ok = slot_ok & (slot < pend)
                pblk = (tl.maximum(pend - 1, 0) // SEQ).to(tl.int32)
                blk = tl.where(slot < pend, blk, pblk)
            blk = tl.maximum(tl.minimum(blk, W - 1), 0)
        else:
            slot = tl.load(pos_p + bi * N + i0).to(tl.int64)
            slot_ok = (slot >= 0) & (slot < tl.load(aux_p + bi))
            eff_s = tl.where(slot_ok, slot, 0)
            blk = tl.minimum((eff_s // SEQ).to(tl.int32), W - 1)
        bid = tl.load(tbl_p + bi * W + blk)
        id_ok = (bid >= 0) & (bid < NB)
        if VALIDATE and slot_ok and (not id_ok):
            tl.atomic_max(fl_p + bi, 1)
        ok = slot_ok & id_ok
        row_b = bid.to(tl.int64) * ROW_B + (eff_s % SEQ) * ENTRY_B
    if ok:
        _read_nvfp4_slot(u8_p, bf16_p, f32_p, row_b, out_p, out_b, DIM, HAS_ROPE)
    else:
        tl.store(out_p + out_b + tl.arange(0, DIM), tl.zeros((DIM,), dtype=tl.bfloat16))
        if HAS_ROPE:
            z64 = tl.zeros((64,), dtype=tl.bfloat16)
            tl.store(out_p + out_b + DIM + tl.arange(0, 64), z64)


def _run_read(u8, pos, aux, tbl, flags, n, b, cfg):
    w, nb, seq, row, entry, mode, pad, val = cfg
    dim, has_rope, out_d, warps = _entry_layout(entry)
    out = torch.empty((b, n, out_d), dtype=torch.bfloat16, device=u8.device)
    if n == 0:
        return out
    td = tbl.to(device=u8.device)
    if val and flags is not None:
        flags.zero_()
    fl = flags if flags is not None else td
    _hy4_read_nvfp4_kernel[(n, b)](
        u8,
        u8.view(torch.bfloat16),
        u8.view(torch.float32),
        pos,
        aux,
        td,
        out,
        fl,
        n,
        w,
        nb,
        SEQ=seq,
        ROW_B=row,
        DIM=dim,
        HAS_ROPE=has_rope,
        ENTRY_B=entry,
        MODE=mode,
        HAS_PAD=pad,
        VALIDATE=bool(val and flags is not None),
        num_warps=warps,
    )
    return out


def _run_write(src, rope, st, tbl, u8, flags, s, b, cfg):
    w, nb, seq, row, entry, paged, val, skip_null = cfg
    dim, has_rope, _, warps = _entry_layout(entry)
    td = tbl.to(device=u8.device)
    if val and flags is not None:
        flags.zero_()
    fl = flags if flags is not None else td
    _hy4_write_nvfp4_kernel[(s, b)](
        src,
        rope,
        st,
        td,
        u8,
        u8.view(torch.bfloat16),
        u8.view(torch.float32),
        fl,
        s,
        w,
        nb,
        SEQ=seq,
        ROW_B=row,
        DIM=dim,
        HAS_ROPE=has_rope,
        ENTRY_B=entry,
        IS_PAGED=paged,
        VALIDATE=bool(val and flags is not None),
        SKIP_NULL=skip_null,
        num_warps=warps,
    )


def _pack_common(src: torch.Tensor, rope: Optional[torch.Tensor], dim: int, entry: int):
    prefix, t = src.shape[:-1], int(src.numel()) // dim
    src_2d = src.reshape(t, dim).contiguous()
    rp = (
        rope.reshape(t, _NVFP4_ROPE_DIM).contiguous()
        if rope is not None
        else src_2d.new_empty((0,))
    )
    out = torch.zeros((t, entry), dtype=torch.uint8, device=src.device)
    if t == 0:
        return out.view(*prefix, entry)
    if _HAS_TRITON and src_2d.is_cuda:
        cfg = (1, t, 1, entry, entry, False, False, False)
        _run_write(src_2d, rp, out, out, out, None, t, 1, cfg)
        return out.view(*prefix, entry)
    packed, sc, gs = _quantize_rows_ref(src_2d, dim)
    half, n_sc = dim // 2, dim // _NVFP4_GROUP
    out[:, :half].copy_(packed)
    out[:, half : half + n_sc].copy_(sc.view(torch.uint8))
    off = half + n_sc
    if rope is not None:
        out[:, off : off + 128].copy_(rp.to(torch.bfloat16).view(torch.uint8))
        off += 128
    out[:, off : off + 4].copy_(gs.unsqueeze(-1).view(torch.uint8))
    return out.view(*prefix, entry)


def _unpack_common(packed: torch.Tensor, entry: int) -> torch.Tensor:
    dim, has_rope, out_d, _ = _entry_layout(entry)
    if packed.dtype != torch.uint8 or int(packed.shape[-1]) != entry:
        raise ValueError(
            f"unpack NVFP4 expects uint8 [..., {entry}], got {packed.dtype}"
        )
    prefix, t = packed.shape[:-1], int(packed.numel()) // entry
    u8 = packed.reshape(t, entry).contiguous()
    if t == 0:
        return torch.empty((*prefix, out_d), dtype=torch.bfloat16, device=packed.device)
    if _HAS_TRITON and u8.is_cuda:
        cfg = (1, t, 1, entry, entry, 0, False, False)
        return _run_read(u8, u8, u8, u8, None, t, 1, cfg).view(*prefix, out_d)
    from rtp_llm.models.hy4flash.nvfp4_weight import dequantize_nvfp4_weight

    half, n_sc = dim // 2, dim // _NVFP4_GROUP
    gs_off = half + n_sc + (128 if has_rope else 0)
    sc = u8[:, half : half + n_sc].view(torch.float8_e4m3fn)
    gs = u8[:, gs_off : gs_off + 4].view(torch.float32).squeeze(-1)
    out = torch.empty((t, out_d), dtype=torch.bfloat16, device=packed.device)
    out[:, :dim].copy_(dequantize_nvfp4_weight(u8[:, :half], sc, gs, torch.bfloat16))
    if has_rope:
        rp = u8[:, half + n_sc : gs_off].contiguous().view(torch.bfloat16).view(t, 64)
        out[:, dim:].copy_(rp)
    return out.view(*prefix, out_d)


def pack_mla_kv_nvfp4(latent: torch.Tensor, rope: torch.Tensor) -> torch.Tensor:
    if (
        int(latent.shape[-1]) != _NVFP4_NOPE_DIM
        or int(rope.shape[-1]) != _NVFP4_ROPE_DIM
    ):
        raise ValueError(
            f"pack_mla_kv_nvfp4 expects (512, 64), got ({latent.shape[-1]}, {rope.shape[-1]})"
        )
    return _pack_common(latent, rope, _NVFP4_NOPE_DIM, HY_KV_ENTRY_BYTES_NVFP4)


def unpack_mla_kv_nvfp4(packed: torch.Tensor) -> torch.Tensor:
    return _unpack_common(packed, HY_KV_ENTRY_BYTES_NVFP4)


def pack_indexer_kv_nvfp4(token_keys: torch.Tensor) -> torch.Tensor:
    if int(token_keys.shape[-1]) != _NVFP4_IDX_DIM:
        raise ValueError(
            f"pack_indexer_kv_nvfp4 expects dim 128, got {token_keys.shape[-1]}"
        )
    return _pack_common(
        token_keys, None, _NVFP4_IDX_DIM, HY_INDEXER_KV_ENTRY_BYTES_NVFP4
    )


def unpack_indexer_kv_nvfp4(packed: torch.Tensor) -> torch.Tensor:
    return _unpack_common(packed, HY_INDEXER_KV_ENTRY_BYTES_NVFP4)


def paged_write_nvfp4(
    pool_flat,
    starts,
    table,
    latent,
    rope,
    seq,
    row,
    width,
    n_blocks,
    entry,
    flags,
    validate=True,
    allow_null=False,
) -> None:
    b, s = int(latent.shape[0]), int(latent.shape[1])
    if s == 0:
        return
    assert (rope is not None) == _entry_layout(entry)[1]
    rp = rope.contiguous() if rope is not None else latent.new_empty((0,))
    st_l = starts.reshape(-1).to(device=pool_flat.device, dtype=torch.long)
    cfg = (width, n_blocks, seq, row, entry, True, validate, bool(allow_null))
    _run_write(latent.contiguous(), rp, st_l, table, pool_flat, flags, s, b, cfg)


def paged_read_nvfp4(
    pool_flat,
    starts,
    pad_ends,
    table,
    k_max,
    seq,
    row,
    width,
    n_blocks,
    entry,
    flags,
    validate=True,
) -> torch.Tensor:
    st_l = starts.reshape(-1).to(device=pool_flat.device, dtype=torch.long)
    hp = pad_ends is not None
    pad_l = (
        pad_ends.reshape(-1).to(device=pool_flat.device, dtype=torch.long)
        if hp
        else st_l
    )
    cfg = (width, n_blocks, seq, row, entry, 2, hp, validate)
    return _run_read(
        pool_flat, st_l, pad_l, table, flags, k_max, int(table.shape[0]), cfg
    )


def paged_read_indices_nvfp4(
    pool_flat,
    indices,
    ends,
    table,
    seq,
    row,
    width,
    n_blocks,
    entry,
    flags,
    validate=True,
) -> torch.Tensor:
    b, m = int(indices.shape[0]), int(indices.shape[1])
    idx_i = indices.to(device=pool_flat.device, dtype=torch.int32).contiguous()
    ends_l = ends.reshape(-1).to(device=pool_flat.device, dtype=torch.long)
    cfg = (width, n_blocks, seq, row, entry, 3, False, validate)
    return _run_read(pool_flat, idx_i, ends_l, table, flags, m, b, cfg)


def gather_nvfp4_phys_slots_to_bf16(
    kv_3d_u8: torch.Tensor, phys_indices: torch.Tensor
) -> torch.Tensor:
    """Gather+dequantize ``phys_indices`` from ``[total_slots, 1, 432]`` -> ``[..., 576]`` bf16."""
    prefix, total, eb = (
        phys_indices.shape,
        int(kv_3d_u8.shape[0]),
        HY_KV_ENTRY_BYTES_NVFP4,
    )
    flat_idx = (
        phys_indices.reshape(-1)
        .to(device=kv_3d_u8.device, dtype=torch.int32)
        .contiguous()
    )
    n = int(flat_idx.numel())
    if n == 0:
        return torch.empty((*prefix, 576), dtype=torch.bfloat16, device=kv_3d_u8.device)
    if _HAS_TRITON and kv_3d_u8.is_cuda:
        cfg = (1, total, 1, eb, eb, 1, False, False)
        out = _run_read(
            kv_3d_u8.reshape(-1).contiguous(),
            flat_idx,
            flat_idx,
            flat_idx,
            None,
            n,
            1,
            cfg,
        )
        return out.view(*prefix, 576)
    valid = (flat_idx >= 0) & (flat_idx < total)
    rows = kv_3d_u8.reshape(total, eb)[torch.where(valid, flat_idx.long(), 0)]
    deq = unpack_mla_kv_nvfp4(rows)
    return torch.where(valid.unsqueeze(-1), deq, torch.zeros_like(deq)).view(
        *prefix, 576
    )


def quantize_nvfp4_linear(x: torch.Tensor, global_scale: torch.Tensor):
    """Quantize ``[M, K]`` activation to linear NVFP4 ``(uint8 [M, K//2], e4m3fn [M, K//16])``."""
    m, k = int(x.shape[0]), int(x.shape[1])
    if (k % _NVFP4_GROUP) != 0:
        raise ValueError(f"NVFP4 width K={k} must be divisible by {_NVFP4_GROUP}")
    out_q = torch.empty((m, k // 2), dtype=torch.uint8, device=x.device)
    out_sf = torch.empty((m, k // _NVFP4_GROUP), dtype=torch.uint8, device=x.device)
    if m == 0:
        return out_q, out_sf.view(torch.float8_e4m3fn)
    x_2d = x if x.is_contiguous() else x.contiguous()
    gs_t = global_scale.to(device=x.device, dtype=torch.float32).reshape(())
    if _HAS_TRITON and x.is_cuda:
        bk = 128
        _hy4_quant_nvfp4_linear_kernel[(m, (k + bk - 1) // bk)](
            x_2d, gs_t, out_q, out_sf, m, k, x_2d.stride(0), BLOCK_K=bk, num_warps=4
        )
        return out_q, out_sf.view(torch.float8_e4m3fn)
    return _quantize_rows_ref(x_2d, k, gs_override=gs_t)[:2]
