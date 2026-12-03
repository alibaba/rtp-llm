"""Per-token NVFP4 activation packing (and optional fused SE FP8 packing) for DeepGEMM."""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
except Exception:
    triton = None
    tl = None


if triton is not None:

    @triton.jit
    def _ue8m0_exp_and_inv_f32(raw_scale):
        """Return clamped UE8M0 exponent in [1, 254] and reciprocal 2^-(exp-127).

        For finite BF16/FP32 inputs with amax >= 1e-4 divided by 448.0, exp is
        strictly in [105, 247], so 254 - exp is always a normal IEEE-754 exponent.
        """
        raw_bits = raw_scale.to(tl.int32, bitcast=True)
        ceil_exp = ((raw_bits >> 23) & 0xFF) + ((raw_bits & 0x007FFFFF) != 0)
        exp = tl.minimum(tl.maximum(ceil_exp, 1), 254)
        inv = ((254 - exp) << 23).to(tl.float32, bitcast=True)
        return exp, inv

    @triton.jit
    def _quantize_nvfp4_chunk(x, gsf, inv_gsf, BLOCK_K: tl.constexpr):
        """Quantize a BLOCK_K float32 chunk to DeepGEMM's NVFP4 per-token layout.

        Matches ``deep_gemm.utils.per_token_cast_to_nvfp4`` bit-for-bit
        (``(maxima * (1/6)) / gsf`` + reciprocal scaling order, E2M1 RNE
        thresholds, and preserving ``-0.0`` sign bits). Returns per-16-block
        ``maxima`` so the fused ``HAS_SHARED`` path derives 1x128 UE8M0 FP8
        scales without recomputing reductions.
        """
        blocks = tl.reshape(x, (BLOCK_K // 16, 16))
        maxima = tl.max(tl.abs(blocks), axis=1)
        sf = tl.div_rn(maxima * (1.0 / 6.0), gsf)
        sf = tl.minimum(tl.maximum(sf, 1.0 / 512.0), 448.0).to(tl.float8e4nv)
        inv = tl.div_rn(inv_gsf, sf.to(tl.float32))
        scaled = tl.reshape(blocks * inv[:, None], (BLOCK_K,))
        mag = tl.abs(scaled)
        bins = tl.where(mag > 5.0, 7, 6)
        bins = tl.where(mag < 3.5, 5, bins)
        bins = tl.where(mag <= 2.5, 4, bins)
        bins = tl.where(mag < 1.75, 3, bins)
        bins = tl.where(mag <= 1.25, 2, bins)
        bins = tl.where(mag < 0.75, 1, bins)
        bins = tl.where(mag <= 0.25, 0, bins).to(tl.uint8)
        # Preserve sign bit including -0.0 to match per_token_cast_to_nvfp4.
        sign_bits = ((scaled.to(tl.uint32, bitcast=True) >> 31) << 3).to(tl.uint8)
        lo, hi = tl.split(tl.reshape(bins | sign_bits, (BLOCK_K // 2, 2)))
        return lo | (hi << 4), sf.to(tl.uint8, bitcast=True), maxima

    @triton.jit
    def _store_quantized_chunk(
        x,
        k_start,
        row,
        shared_dest_row,
        gsf,
        inv_gsf,
        Packed,
        Scale,
        SharedFp8,
        SharedSf,
        stride_packed,
        stride_scale,
        stride_shared_fp8,
        stride_shared_sf_m,
        stride_shared_sf_k,
        H: tl.constexpr,
        BLOCK_K: tl.constexpr,
        HAS_SHARED: tl.constexpr,
    ):
        packed_byte, sf_byte, maxima = _quantize_nvfp4_chunk(x, gsf, inv_gsf, BLOCK_K)
        pair = (k_start // 2) + tl.arange(0, BLOCK_K // 2)
        group = (k_start // 16) + tl.arange(0, BLOCK_K // 16)
        tl.store(Packed + row * stride_packed + pair, packed_byte, mask=pair < H // 2)
        tl.store(Scale + row * stride_scale + group, sf_byte, mask=group < H // 16)

        if HAS_SHARED:
            # Shared expert uses 1x128 UE8M0 FP8 activations, expanded losslessly
            # 4x into DeepGEMM's (1, 32) MXFP8 scale layout.
            amax_128 = tl.maximum(
                tl.max(tl.reshape(maxima, (BLOCK_K // 128, 8)), axis=1), 1e-4
            )
            # Use IEEE-754 div_rn so exact 448 * 2^k maxima do not gain +1 ULP
            # and double the UE8M0 scale.
            raw_sf = tl.div_rn(amax_128, 448.0)
            exp, inv_fp8_scale = _ue8m0_exp_and_inv_f32(raw_sf)
            x_fp8 = tl.clamp(
                tl.reshape(x, (BLOCK_K // 128, 128)) * inv_fp8_scale[:, None],
                -448.0,
                448.0,
            ).to(tl.float8e4nv)
            cols = k_start + tl.arange(0, BLOCK_K)
            tl.store(
                SharedFp8 + row * stride_shared_fp8 + cols,
                tl.reshape(x_fp8, (BLOCK_K,)),
                mask=cols < H,
            )
            packed_exp = exp | (exp << 8) | (exp << 16) | (exp << 24)
            k128 = (k_start // 128) + tl.arange(0, BLOCK_K // 128)
            tl.store(
                SharedSf
                + shared_dest_row * stride_shared_sf_m
                + k128.to(tl.int64) * stride_shared_sf_k,
                packed_exp,
                mask=k128 < H // 128,
            )

    @triton.jit(do_not_specialize=["M"])
    def _pack_routed_and_shared_row(
        X,
        Weights,
        Indices,
        Packed,
        Scale,
        Global,
        OutWeights,
        OutIndices,
        SharedFp8,
        SharedSf,
        M,
        stride_x,
        stride_w,
        stride_idx,
        stride_packed,
        stride_scale,
        stride_out_w,
        stride_out_idx,
        stride_shared_fp8,
        stride_shared_sf_m,
        stride_shared_sf_k,
        H: tl.constexpr,
        BLOCK_K: tl.constexpr,
        TOPK: tl.constexpr,
        BLOCK_TOPK: tl.constexpr,
        HAS_SHARED: tl.constexpr,
        SHARED_BLOCK_M: tl.constexpr,
        SHARED_ALIGNED_BLOCK_M: tl.constexpr,
        ZERO_BLOCK_K: tl.constexpr,
    ):
        dest_m = tl.program_id(0).to(tl.int64)
        if HAS_SHARED:
            # Each CTA owns one UTCCP-swizzled destination row: padding rows
            # zero their shared scale row and return; valid rows map directly
            # back to their source token index.
            local_dest = dest_m % SHARED_ALIGNED_BLOCK_M
            row_in_128 = local_dest % 128
            row_in_block = (
                (local_dest // 128) * 128
                + (row_in_128 % 4) * 32
                + (row_in_128 // 4)
            )
            row = (dest_m // SHARED_ALIGNED_BLOCK_M) * SHARED_BLOCK_M + row_in_block
            if (row_in_block >= SHARED_BLOCK_M) or (row >= M):
                k_col = tl.arange(0, ZERO_BLOCK_K)
                tl.store(
                    SharedSf
                    + dest_m * stride_shared_sf_m
                    + k_col.to(tl.int64) * stride_shared_sf_k,
                    tl.zeros((ZERO_BLOCK_K,), dtype=tl.int32),
                    mask=k_col < H // 128,
                )
                return
            shared_dest_row = dest_m
        else:
            row = dest_m
            shared_dest_row = dest_m

        tk_offs = tl.arange(0, BLOCK_TOPK)
        tk_mask = tk_offs < TOPK
        w_val = tl.load(
            Weights + row * stride_w + tk_offs, mask=tk_mask, other=0.0
        ).to(tl.float32)
        idx_val = tl.load(
            Indices + row * stride_idx + tk_offs, mask=tk_mask, other=0
        ).to(tl.int64)
        tl.store(OutWeights + row * stride_out_w + tk_offs, w_val, mask=tk_mask)
        tl.store(OutIndices + row * stride_out_idx + tk_offs, idx_val, mask=tk_mask)

        row_max = tl.zeros((), dtype=tl.float32)
        k_offs = tl.arange(0, BLOCK_K)
        for k_start in range(0, H, BLOCK_K):
            cols = k_start + k_offs
            x = tl.load(X + row * stride_x + cols, mask=cols < H, other=0.0).to(
                tl.float32
            )
            row_max = tl.maximum(row_max, tl.max(tl.abs(x), axis=0))
        gsf = tl.maximum(row_max, 1e-30) * (1.0 / 2688.0)
        inv_gsf = tl.div_rn(1.0, gsf)
        tl.store(Global + row, gsf)

        for k_start in range(0, H, BLOCK_K):
            cols = k_start + k_offs
            x = tl.load(X + row * stride_x + cols, mask=cols < H, other=0.0).to(
                tl.float32
            )
            _store_quantized_chunk(
                x,
                k_start,
                row,
                shared_dest_row,
                gsf,
                inv_gsf,
                Packed,
                Scale,
                SharedFp8,
                SharedSf,
                stride_packed,
                stride_scale,
                stride_shared_fp8,
                stride_shared_sf_m,
                stride_shared_sf_k,
                H,
                BLOCK_K,
                HAS_SHARED,
            )


def pack_nvfp4_mega_moe_inputs(
    x: torch.Tensor,
    weights: torch.Tensor,
    indices: torch.Tensor,
    buf,
    tokens: int,
    *,
    shared_block_m: int = 0,
    pack_shared_fp8: bool = False,
) -> None:
    if triton is None:
        raise RuntimeError("triton is unavailable")
    if tokens == 0:
        if pack_shared_fp8:
            buf.shared_l1_acts_sf.zero_()
        return
    if x.stride(1) != 1:
        x = x.contiguous()
    if weights.stride(1) != 1:
        weights = weights.contiguous()
    if indices.stride(1) != 1:
        indices = indices.contiguous()
    hidden = int(x.size(1))
    topk = int(indices.size(1))
    packed_u8 = buf.x[:tokens].view(torch.uint8)
    scale_u8 = buf.x_sf[:tokens].view(torch.uint8)
    out_gsf = buf.x_gsf[:tokens]
    out_w = buf.topk_weights[:tokens]
    out_idx = buf.topk_idx[:tokens]

    if pack_shared_fp8:
        if shared_block_m <= 0:
            raise ValueError(f"shared_block_m must be positive, got {shared_block_m}")
        aligned_block_m = ((shared_block_m + 127) // 128) * 128
        grid_rows = ((tokens + shared_block_m - 1) // shared_block_m) * aligned_block_m
        shared_fp8 = buf.shared_l1_acts[:tokens]
        shared_sf = buf.shared_l1_acts_sf
        stride_shared_fp8 = shared_fp8.stride(0)
        stride_shared_sf_m = shared_sf.stride(0)
        stride_shared_sf_k = shared_sf.stride(1)
        zero_block_k = triton.next_power_of_2(max(1, hidden // 128))
    else:
        aligned_block_m = 128
        shared_block_m = 128
        grid_rows = tokens
        shared_fp8 = None
        shared_sf = None
        stride_shared_fp8 = 0
        stride_shared_sf_m = 0
        stride_shared_sf_k = 0
        zero_block_k = 1

    block_k = min(1024, max(128, triton.next_power_of_2(hidden)))
    num_warps = 8 if block_k >= 1024 else 4
    _pack_routed_and_shared_row[(grid_rows,)](
        x,
        weights,
        indices,
        packed_u8,
        scale_u8,
        out_gsf,
        out_w,
        out_idx,
        shared_fp8,
        shared_sf,
        tokens,
        x.stride(0),
        weights.stride(0),
        indices.stride(0),
        packed_u8.stride(0),
        scale_u8.stride(0),
        out_w.stride(0),
        out_idx.stride(0),
        stride_shared_fp8,
        stride_shared_sf_m,
        stride_shared_sf_k,
        H=hidden,
        BLOCK_K=block_k,
        TOPK=topk,
        BLOCK_TOPK=max(16, triton.next_power_of_2(topk)),
        HAS_SHARED=pack_shared_fp8,
        SHARED_BLOCK_M=shared_block_m,
        SHARED_ALIGNED_BLOCK_M=aligned_block_m,
        ZERO_BLOCK_K=zero_block_k,
        num_warps=num_warps,
    )
