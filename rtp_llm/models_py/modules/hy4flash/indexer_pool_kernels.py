"""Fused indexer group-pooling Triton kernels."""
from typing import Optional, Tuple
import torch
try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU-only pools
    _HAS_TRITON = False
if _HAS_TRITON:
    @triton.jit
    def _hy4_pool_epilogue_kernel(values_ptr, gates_ptr, ape_ptr, kn_ptr, out_ptr, total_groups, stride_ape_r,
        D: tl.constexpr, RATIO: tl.constexpr, M_PAD: tl.constexpr, BG: tl.constexpr, EPS: tl.constexpr,):
        pid = tl.program_id(0).to(tl.int64)
        g0 = pid * BG
        offs_m = tl.arange(0, M_PAD)
        offs_d = tl.arange(0, D)
        mmask = offs_m < RATIO
        ape = tl.load(ape_ptr + offs_m[:, None] * stride_ape_r + offs_d[None, :], mask=mmask[:, None], other=0.0,)
        kn = tl.load(kn_ptr + offs_d)
        for gi in tl.static_range(BG):
            gid = g0 + gi
            if gid < total_groups:
                base = gid * (RATIO * D)
                tile_v = tl.load(values_ptr + base + offs_m[:, None] * D + offs_d[None, :], mask=mmask[:, None],
                    other=0.0,)
                tile_g = tl.load(gates_ptr + base + offs_m[:, None] * D + offs_d[None, :], mask=mmask[:, None],
                    other=0.0,)
                gates = tile_g + ape
                gmax = tl.max(tl.where(mmask[:, None], gates, float("-inf")), axis=0)
                e = tl.exp(gates - gmax[None, :])
                esum = tl.sum(tl.where(mmask[:, None], e, 0.0), axis=0)
                sm = e / esum[None, :]
                pooled = tl.sum(tl.where(mmask[:, None], sm * tile_v, 0.0), axis=0)
                var = tl.sum(pooled * pooled, axis=0) / D
                pooled = pooled * tl.rsqrt(var + EPS)
                pooled = pooled * kn
                tl.store(out_ptr + gid * D + offs_d, pooled.to(out_ptr.dtype.element_ty))
    @triton.jit
    def _hy4_ozaki_pool_rope_kernel(src_ptr, table_ptr, wg_a_ptr, wg_b_ptr, wv_a_ptr, wv_b_ptr, ape_ptr, kn_ptr,
        gcos_ptr, gsin_ptr, out_ptr, n_groups, K_stride, WIDTH, N_BLOCKS, stride_ape_r, gcos_stride_b, scale_g, eps_v,
        SEQ: tl.constexpr, ROW: tl.constexpr, BG: tl.constexpr, PAGED: tl.constexpr, SINGLE_PAGE: tl.constexpr,
        TWO_PAGE: tl.constexpr, HAS_ROPE: tl.constexpr, USE_FP16: tl.constexpr, W_TRANSPOSED: tl.constexpr,):
        'Transposed W @ X^T + 2-level pure-register tl.split group pooler + M-RoPE.'
        pid_g = tl.program_id(0).to(tl.int64)
        b = tl.program_id(1).to(tl.int64)
        M: tl.constexpr = BG * 4
        M2: tl.constexpr = BG * 2
        g0 = pid_g * BG
        t0 = g0 * 4
        n_groups_64 = n_groups.to(tl.int64)
        n_tokens_64 = n_groups_64 * 4
        offs_m = tl.arange(0, M).to(tl.int64)
        offs_g = tl.arange(0, BG).to(tl.int64)
        g_row = g0 + offs_g
        gmask = g_row < n_groups_64
        offs_d = tl.arange(0, 128)
        offs_64 = tl.arange(0, 64)
        offs_h1 = 64 + offs_64
        LOG2E: tl.constexpr = 1.4426950408889634
        sg2 = scale_g * LOG2E
        if PAGED:
            if SINGLE_PAGE:
                p0 = (t0 // SEQ).to(tl.int32)
                in0 = t0 - (t0 // SEQ) * SEQ
                bid0 = tl.load(table_ptr + b * WIDTH + tl.minimum(p0, WIDTH - 1), mask=p0 < WIDTH, other=-1,)
                valid_m = ((t0 + offs_m) < n_tokens_64) & (bid0 >= 0) & (bid0 < N_BLOCKS)
                x_raw = tl.load(src_ptr + bid0.to(tl.int64) * ROW + (in0 + offs_m)[:, None] * 128 + offs_d[None, :],
                    mask=valid_m[:, None], other=0.0, eviction_policy="evict_first",)
            elif TWO_PAGE:
                HALF_M: tl.constexpr = M // 2
                p0 = (t0 // SEQ).to(tl.int32)
                in0 = t0 - (t0 // SEQ) * SEQ
                bid0 = tl.load(table_ptr + b * WIDTH + tl.minimum(p0, WIDTH - 1), mask=p0 < WIDTH, other=-1,)
                p1 = ((t0 + HALF_M) // SEQ).to(tl.int32)
                in1 = (t0 + HALF_M) - ((t0 + HALF_M) // SEQ) * SEQ
                bid1 = tl.load(table_ptr + b * WIDTH + tl.minimum(p1, WIDTH - 1), mask=p1 < WIDTH, other=-1,)
                is_hi = offs_m >= HALF_M
                bid = tl.where(is_hi, bid1, bid0)
                in_m = tl.where(is_hi, in1 + (offs_m - HALF_M), in0 + offs_m)
                valid_m = ((t0 + offs_m) < n_tokens_64) & (bid >= 0) & (bid < N_BLOCKS)
                x_raw = tl.load(src_ptr + bid.to(tl.int64)[:, None] * ROW + in_m[:, None] * 128 + offs_d[None, :],
                    mask=valid_m[:, None], other=0.0, eviction_policy="evict_first",)
            else:
                tm = t0 + offs_m
                pg = (tm // SEQ).to(tl.int32)
                of = tm - (tm // SEQ) * SEQ
                ok = (tm < n_tokens_64) & (pg < WIDTH)
                bid = tl.load(table_ptr + b * WIDTH + tl.minimum(pg, WIDTH - 1), mask=ok, other=-1,)
                valid_m = ok & (bid >= 0) & (bid < N_BLOCKS)
                x_raw = tl.load(src_ptr + bid.to(tl.int64)[:, None] * ROW + of[:, None] * 128 + offs_d[None, :],
                    mask=valid_m[:, None], other=0.0, eviction_policy="evict_first",)
        else:
            tm = t0 + offs_m
            valid_m = tm < n_tokens_64
            x_raw = tl.load(src_ptr + (b * K_stride.to(tl.int64) + tm)[:, None] * 128 + offs_d[None, :],
                mask=valid_m[:, None], other=0.0, eviction_policy="evict_first",)
        if USE_FP16:
            fp16_max = tl.full((), 65504.0, tl.float16)
            fp16_min = tl.full((), -65504.0, tl.float16)
            x_t = tl.trans(tl.minimum(tl.maximum(x_raw.to(tl.float16), fp16_min), fp16_max))
        else:
            x_t = tl.trans(x_raw)
        if W_TRANSPOSED:
            wga0 = tl.trans(tl.load(wg_a_ptr + offs_d[:, None] * 128 + offs_64[None, :], eviction_policy="evict_last",
                ))
        else:
            wga0 = tl.load(wg_a_ptr + offs_64[:, None] * 128 + offs_d[None, :], eviction_policy="evict_last",)
        if USE_FP16:
            gt0_t = tl.dot(wga0, x_t, out_dtype=tl.float32) * sg2
        else:
            if W_TRANSPOSED:
                wgb0 = tl.trans(tl.load(wg_b_ptr + offs_d[:, None] * 128 + offs_64[None, :],
                    eviction_policy="evict_last",))
            else:
                wgb0 = tl.load(wg_b_ptr + offs_64[:, None] * 128 + offs_d[None, :], eviction_policy="evict_last",)
            gt0_t = (tl.dot(wgb0, x_t, acc=tl.dot(wga0, x_t, out_dtype=tl.float32), out_dtype=tl.float32,) * LOG2E)
        ge, go = tl.split(tl.reshape(gt0_t, (64, M2, 2)))
        g0_t, g2_t = tl.split(tl.reshape(ge, (64, BG, 2)))
        g1_t, g3_t = tl.split(tl.reshape(go, (64, BG, 2)))
        g0_t = g0_t + (tl.load(ape_ptr + offs_64, eviction_policy="evict_last") * LOG2E)[:, None]
        g1_t = g1_t + (tl.load(ape_ptr + stride_ape_r + offs_64, eviction_policy="evict_last") * LOG2E)[:, None]
        g2_t = g2_t + (tl.load(ape_ptr + 2 * stride_ape_r + offs_64, eviction_policy="evict_last") * LOG2E)[:, None]
        g3_t = g3_t + (tl.load(ape_ptr + 3 * stride_ape_r + offs_64, eviction_policy="evict_last") * LOG2E)[:, None]
        gm = tl.maximum(tl.maximum(g0_t, g1_t), tl.maximum(g2_t, g3_t))
        e0 = tl.exp2(g0_t - gm)
        e1 = tl.exp2(g1_t - gm)
        e2 = tl.exp2(g2_t - gm)
        e3 = tl.exp2(g3_t - gm)
        invs = 1.0 / (e0 + e1 + e2 + e3)
        if W_TRANSPOSED:
            wva0 = tl.trans(tl.load(wv_a_ptr + offs_d[:, None] * 128 + offs_64[None, :], eviction_policy="evict_last",
                ))
        else:
            wva0 = tl.load(wv_a_ptr + offs_64[:, None] * 128 + offs_d[None, :], eviction_policy="evict_last",)
        if USE_FP16:
            val0_t = tl.dot(wva0, x_t, out_dtype=tl.float32)
        else:
            if W_TRANSPOSED:
                wvb0 = tl.trans(tl.load(wv_b_ptr + offs_d[:, None] * 128 + offs_64[None, :],
                    eviction_policy="evict_last",))
            else:
                wvb0 = tl.load(wv_b_ptr + offs_64[:, None] * 128 + offs_d[None, :], eviction_policy="evict_last",)
            val0_t = tl.dot(wvb0, x_t, acc=tl.dot(wva0, x_t, out_dtype=tl.float32), out_dtype=tl.float32,)
        ve, vo = tl.split(tl.reshape(val0_t, (64, M2, 2)))
        v0_t, v2_t = tl.split(tl.reshape(ve, (64, BG, 2)))
        v1_t, v3_t = tl.split(tl.reshape(vo, (64, BG, 2)))
        p0_t = (e0 * v0_t + e1 * v1_t + e2 * v2_t + e3 * v3_t) * invs
        if W_TRANSPOSED:
            wga1 = tl.trans(tl.load(wg_a_ptr + offs_d[:, None] * 128 + offs_h1[None, :], eviction_policy="evict_last",
                ))
        else:
            wga1 = tl.load(wg_a_ptr + offs_h1[:, None] * 128 + offs_d[None, :], eviction_policy="evict_last",)
        if USE_FP16:
            gt1_t = tl.dot(wga1, x_t, out_dtype=tl.float32) * sg2
        else:
            if W_TRANSPOSED:
                wgb1 = tl.trans(tl.load(wg_b_ptr + offs_d[:, None] * 128 + offs_h1[None, :],
                    eviction_policy="evict_last",))
            else:
                wgb1 = tl.load(wg_b_ptr + offs_h1[:, None] * 128 + offs_d[None, :], eviction_policy="evict_last",)
            gt1_t = (tl.dot(wgb1, x_t, acc=tl.dot(wga1, x_t, out_dtype=tl.float32), out_dtype=tl.float32,) * LOG2E)
        ge, go = tl.split(tl.reshape(gt1_t, (64, M2, 2)))
        g0_t, g2_t = tl.split(tl.reshape(ge, (64, BG, 2)))
        g1_t, g3_t = tl.split(tl.reshape(go, (64, BG, 2)))
        g0_t = g0_t + (tl.load(ape_ptr + offs_h1, eviction_policy="evict_last") * LOG2E)[:, None]
        g1_t = g1_t + (tl.load(ape_ptr + stride_ape_r + offs_h1, eviction_policy="evict_last") * LOG2E)[:, None]
        g2_t = g2_t + (tl.load(ape_ptr + 2 * stride_ape_r + offs_h1, eviction_policy="evict_last") * LOG2E)[:, None]
        g3_t = g3_t + (tl.load(ape_ptr + 3 * stride_ape_r + offs_h1, eviction_policy="evict_last") * LOG2E)[:, None]
        gm = tl.maximum(tl.maximum(g0_t, g1_t), tl.maximum(g2_t, g3_t))
        e0 = tl.exp2(g0_t - gm)
        e1 = tl.exp2(g1_t - gm)
        e2 = tl.exp2(g2_t - gm)
        e3 = tl.exp2(g3_t - gm)
        invs = 1.0 / (e0 + e1 + e2 + e3)
        if W_TRANSPOSED:
            wva1 = tl.trans(tl.load(wv_a_ptr + offs_d[:, None] * 128 + offs_h1[None, :], eviction_policy="evict_last",
                ))
        else:
            wva1 = tl.load(wv_a_ptr + offs_h1[:, None] * 128 + offs_d[None, :], eviction_policy="evict_last",)
        if USE_FP16:
            val1_t = tl.dot(wva1, x_t, out_dtype=tl.float32)
        else:
            if W_TRANSPOSED:
                wvb1 = tl.trans(tl.load(wv_b_ptr + offs_d[:, None] * 128 + offs_h1[None, :],
                    eviction_policy="evict_last",))
            else:
                wvb1 = tl.load(wv_b_ptr + offs_h1[:, None] * 128 + offs_d[None, :], eviction_policy="evict_last",)
            val1_t = tl.dot(wvb1, x_t, acc=tl.dot(wva1, x_t, out_dtype=tl.float32), out_dtype=tl.float32,)
        ve, vo = tl.split(tl.reshape(val1_t, (64, M2, 2)))
        v0_t, v2_t = tl.split(tl.reshape(ve, (64, BG, 2)))
        v1_t, v3_t = tl.split(tl.reshape(vo, (64, BG, 2)))
        p1_t = (e0 * v0_t + e1 * v1_t + e2 * v2_t + e3 * v3_t) * invs
        var = (tl.sum(p0_t * p0_t, axis=0) + tl.sum(p1_t * p1_t, axis=0)) / 128.0
        inv_std = tl.rsqrt(var + eps_v)[None, :]
        p0 = tl.trans(p0_t * inv_std * tl.load(kn_ptr + offs_64, eviction_policy="evict_last")[:, None])
        p1 = tl.trans(p1_t * inv_std * tl.load(kn_ptr + offs_h1, eviction_policy="evict_last")[:, None])
        out_row_base = (b * n_groups_64 + g_row[:, None]) * 128
        tl.store(out_ptr + out_row_base + offs_64[None, :], p0.to(out_ptr.dtype.element_ty), mask=gmask[:, None],)
        if HAS_ROPE:
            p1_q = p1.to(tl.bfloat16).to(tl.float32)
            pe, po = tl.split(tl.reshape(p1_q, (BG, 32, 2)))
            offs_32 = tl.arange(0, 32)
            g_flat = b * gcos_stride_b + g_row[:, None] * 64 + offs_32[None, :]
            cq = (tl.load(gcos_ptr + g_flat, mask=gmask[:, None], other=1.0, eviction_policy="evict_last",)
                .to(tl.bfloat16).to(tl.float32))
            sq = (tl.load(gsin_ptr + g_flat, mask=gmask[:, None], other=0.0, eviction_policy="evict_last",)
                .to(tl.bfloat16).to(tl.float32))
            p1_out = tl.reshape(tl.join(pe * cq - po * sq, po * cq + pe * sq), (BG, 64))
            tl.store(out_ptr + out_row_base + offs_h1[None, :], p1_out.to(out_ptr.dtype.element_ty),
                mask=gmask[:, None],)
        else:
            tl.store(out_ptr + out_row_base + offs_h1[None, :], p1.to(out_ptr.dtype.element_ty), mask=gmask[:, None],)
def _can_use_pool_epilogue(values: torch.Tensor, gates: torch.Tensor, ratio: int, ape: Optional[torch.Tensor] = None,
    key_norm: Optional[torch.Tensor] = None,) -> bool:
    if not _HAS_TRITON or torch.is_grad_enabled():
        return False
    if not values.is_cuda or not values.is_contiguous():
        return False
    if values.dim() != 4 or values.dtype != torch.float32:
        return False
    if gates.shape != values.shape or not gates.is_contiguous():
        return False
    if gates.dtype != torch.float32 or not gates.is_cuda:
        return False
    D = values.shape[-1]
    if D not in (64, 128, 256):
        return False
    if ratio < 1 or ratio > 16 or values.shape[2] != ratio:
        return False
    if ape is not None:
        if not ape.is_cuda or ape.dtype != torch.float32:
            return False
        if ape.dim() == 2:
            if ape.shape != (ratio, D) or ape.stride(1) != 1:
                return False
        elif ape.dim() == 1:
            if ape.shape != (D,) or not ape.is_contiguous():
                return False
        else:
            return False
    if key_norm is not None:
        if (not key_norm.is_cuda or key_norm.dtype != torch.float32 or key_norm.shape != (D,)
            or not key_norm.is_contiguous()):
            return False
    return True
def pool_epilogue_fused(values: torch.Tensor, gates: torch.Tensor, ape: torch.Tensor, key_norm: torch.Tensor,
    ratio: int, eps: float,) -> Optional[torch.Tensor]:
    """-> [B, ng, D] bf16 or None on gate miss (the eager tail)."""
    if not _can_use_pool_epilogue(values, gates, ratio, ape=ape, key_norm=key_norm):
        return None
    B, n_groups, _, D = values.shape
    stride_ape_r = ape.stride(0) if ape.dim() == 2 else 0
    out = torch.empty((B, n_groups, D), dtype=torch.bfloat16, device=values.device)
    total_groups = B * n_groups
    if total_groups == 0:
        return out
    m_pad = triton.next_power_of_2(ratio)
    bg = 8 if ratio <= 4 else 4
    _hy4_pool_epilogue_kernel[(triton.cdiv(total_groups, bg),)](values, gates, ape, key_norm, out, total_groups,
        stride_ape_r, D=D, RATIO=ratio, M_PAD=m_pad, BG=bg, EPS=eps, num_warps=4,)
    return out
def pool_groups_fused_bf16(src: torch.Tensor, wv_hi: torch.Tensor, wv_lo: torch.Tensor, wg_hi: torch.Tensor,
    wg_lo: torch.Tensor, ape: torch.Tensor, key_norm: torch.Tensor, eps: float, *, B: int, n_groups: int,
    k_stride: int = 0, table: Optional[torch.Tensor] = None, seq: int = 0, row_stride: int = 0, n_blocks: int = 0,
    g_cos: Optional[torch.Tensor] = None, g_sin: Optional[torch.Tensor] = None,
    fp16_weights: Optional[Tuple[torch.Tensor, torch.Tensor, float, float]] = None, w_transposed: bool = True,
    bg: Optional[int] = None, num_warps: int = 4, num_stages: int = 1, use_cuda: bool = False,
    ) -> Optional[torch.Tensor]:
    'Single-pass transposed ``W @ X^T`` + pure-register ``tl.split`` group'
    if not _HAS_TRITON or torch.is_grad_enabled():
        return None
    if not src.is_cuda or src.dtype != torch.bfloat16 or not src.is_contiguous():
        return None
    if ape.dtype != torch.float32 or key_norm.dtype != torch.float32:
        return None
    if n_groups <= 0 or B <= 0:
        return torch.empty((B, max(n_groups, 0), 128), dtype=torch.bfloat16, device=src.device)
    has_rope = g_cos is not None and g_sin is not None
    if has_rope:
        if (not g_cos.is_cuda or not g_sin.is_cuda or g_cos.dtype != torch.float32 or g_sin.dtype != torch.float32
            or g_cos.dim() != 3 or g_cos.shape[0] not in (1, B) or tuple(g_cos.shape[1:]) != (n_groups, 64)
            or tuple(g_sin.shape) != tuple(g_cos.shape) or g_cos.stride() != g_sin.stride() or g_cos.stride(2) != 1
            or g_cos.stride(1) != 64 or (g_cos.shape[0] > 1 and g_cos.stride(0) not in (0, n_groups * 64))):
            return None
    use_fp16 = fp16_weights is not None
    if use_fp16:
        wvu_f16, wgu_f16, scale_g_val, eps_v_val = fp16_weights
        wg_a, wg_b, wv_a, wv_b = wgu_f16, wgu_f16, wvu_f16, wvu_f16
        w_trans = False
        bg_i = int(bg) if bg is not None else 16
    else:
        wg_a, wg_b, wv_a, wv_b = wg_hi, wg_lo, wv_hi, wv_lo
        scale_g_val = 1.0
        eps_v_val = float(eps)
        w_trans = bool(w_transposed)
        bg_i = int(bg) if bg is not None else 32
    paged = table is not None
    if paged:
        if not table.is_cuda or table.dtype != torch.int32 or not table.is_contiguous():
            table = table.to(device=src.device, dtype=torch.int32).contiguous()
        width = int(table.shape[1])
        single_page = (seq % (bg_i * 4)) == 0 and seq >= bg_i * 4
        two_page = (not single_page) and (seq % (bg_i * 2)) == 0 and seq >= bg_i * 2
    else:
        width = 1
        single_page = False
        two_page = False
        if k_stride <= 0:
            k_stride = int(src.shape[1])
    stride_ape_r = ape.stride(0) if ape.dim() == 2 else 0
    gcos_stride_b = int(g_cos.stride(0)) if (has_rope and g_cos.shape[0] > 1) else 0
    _ = use_cuda
    out = torch.empty((B, n_groups, 128), dtype=torch.bfloat16, device=src.device)
    grid = (triton.cdiv(n_groups, bg_i), B)
    _hy4_ozaki_pool_rope_kernel[grid](src, table if paged else out, wg_a, wg_b, wv_a, wv_b, ape, key_norm,
        g_cos if has_rope else out, g_sin if has_rope else out, out, n_groups, k_stride, width, n_blocks,
        stride_ape_r, gcos_stride_b, float(scale_g_val), float(eps_v_val), SEQ=max(seq, 1), ROW=max(row_stride, 1),
        BG=bg_i, PAGED=paged, SINGLE_PAGE=single_page, TWO_PAGE=two_page, HAS_ROPE=has_rope, USE_FP16=use_fp16,
        W_TRANSPOSED=w_trans, num_warps=int(num_warps), num_stages=int(num_stages),)
    return out
