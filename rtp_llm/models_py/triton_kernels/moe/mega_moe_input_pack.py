"""Triton input packer for the MegaMoE router.

This fuses the hot pre-Mega chain: BF16 activation -> FP8 E4M3, packed UE8M0
group-32 scales, and router tensor copies into DeepGEMM's symmetric-memory
dispatch buffer. It mirrors ``per_token_cast_to_fp8_packed_ue8m0`` but writes
directly into the final buffer instead of materializing temporary tensors.
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
except Exception:  # pragma: no cover - CPU-only import
    triton = None
    tl = None


if triton is not None:

    @triton.jit(do_not_specialize=["M"])
    def _pack_x_kernel(
        x_ptr,
        out_fp8_ptr,
        out_sf_ptr,
        M,
        N: tl.constexpr,
        x_stride_m: tl.constexpr,
        out_stride_m: tl.constexpr,
        sf_stride_m: tl.constexpr,
        eps: tl.constexpr,
        fp8_max: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        pid_blk = tl.program_id(1)
        offs = tl.arange(0, 128)
        col = pid_blk * 128 + offs
        mask = (pid_m < M) & (col < N)
        x = tl.load(x_ptr + pid_m * x_stride_m + col, mask=mask, other=0.0).to(
            tl.float32
        )
        x = tl.where(tl.abs(x) < float("inf"), x, 0.0)
        x_2d = tl.reshape(tl.abs(x), (4, 32))
        block_absmax = tl.maximum(tl.max(x_2d, axis=1), eps)
        scale = tl.math.exp2(tl.ceil(tl.log2(block_absmax / fp8_max)))
        scale_exp = tl.reshape(
            tl.broadcast_to(tl.reshape(scale, (4, 1)), (4, 32)), (128,)
        )
        q = tl.clamp(x / scale_exp, -fp8_max, fp8_max).to(tl.float8e4nv)
        tl.store(out_fp8_ptr + pid_m * out_stride_m + col, q, mask=mask)

        scale_bits = scale.to(tl.int32, bitcast=True)
        ue8m0 = (scale_bits >> 23) & 0xFF
        packed = tl.sum(ue8m0 << (tl.arange(0, 4) * 8))
        tl.store(out_sf_ptr + pid_m * sf_stride_m + pid_blk, packed, mask=pid_m < M)

    @triton.jit(do_not_specialize=["M"])
    def _pack_router_kernel(
        weights_ptr,
        indices_ptr,
        out_weights_ptr,
        out_indices_ptr,
        M,
        K: tl.constexpr,
        weights_stride_m: tl.constexpr,
        indices_stride_m: tl.constexpr,
        out_weights_stride_m: tl.constexpr,
        out_indices_stride_m: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_K)
        mask = (pid < M) & (offs < K)
        w = tl.load(
            weights_ptr + pid * weights_stride_m + offs, mask=mask, other=0.0
        ).to(tl.float32)
        idx = tl.load(
            indices_ptr + pid * indices_stride_m + offs, mask=mask, other=0
        ).to(tl.int64)
        tl.store(out_weights_ptr + pid * out_weights_stride_m + offs, w, mask=mask)
        tl.store(out_indices_ptr + pid * out_indices_stride_m + offs, idx, mask=mask)

    @triton.jit
    def _ue8m0_exp_and_scale(block_absmax, fp8_max: tl.constexpr):
        scale_raw_bits = (block_absmax / fp8_max).to(tl.int32, bitcast=True)
        exp = ((scale_raw_bits >> 23) & 0xFF) + ((scale_raw_bits & 0x7FFFFF) != 0)
        exp = tl.minimum(tl.maximum(exp, 1), 254)
        return exp, (exp << 23).to(tl.float32, bitcast=True)

    @triton.jit
    def _sqrtsoftplus(x):
        threshold = tl.full([1], 20.0, dtype=tl.float32)
        return tl.sqrt(tl.where(x > threshold, x, tl.log(1.0 + tl.exp(x))))

    @triton.jit
    def _quant_store_fp8_ue8m0_tile(
        x_ptr,
        out_fp8_ptr,
        out_sf_ptr,
        offs_m,
        row_mask,
        pid_k,
        N: tl.constexpr,
        x_stride_m: tl.constexpr,
        out_stride_m: tl.constexpr,
        sf_stride_m: tl.constexpr,
        eps: tl.constexpr,
        fp8_max: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        CHECK_COL_BOUNDS: tl.constexpr,
        SANITIZE_NON_FINITE: tl.constexpr,
    ):
        PACKS: tl.constexpr = BLOCK_K // 128
        GROUPS: tl.constexpr = BLOCK_K // 32
        cols = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
        mask = (
            row_mask[:, None] & (cols[None, :] < N)
            if CHECK_COL_BOUNDS
            else row_mask[:, None]
        )
        x = tl.load(
            x_ptr + offs_m[:, None] * x_stride_m + cols[None, :],
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        if SANITIZE_NON_FINITE:
            x = tl.where(tl.abs(x) < float("inf"), x, 0.0)

        x_g = tl.reshape(x, (BLOCK_M, GROUPS, 32))
        exp, scale = _ue8m0_exp_and_scale(
            tl.maximum(tl.max(tl.abs(x_g), axis=2), eps), fp8_max
        )
        q = tl.clamp(x_g / scale[:, :, None], -fp8_max, fp8_max).to(tl.float8e4nv)
        tl.store(
            out_fp8_ptr + offs_m[:, None] * out_stride_m + cols[None, :],
            tl.reshape(q, (BLOCK_M, BLOCK_K)),
            mask=mask,
        )
        packed = tl.sum(
            tl.reshape(exp, (BLOCK_M, PACKS, 4))
            << (tl.arange(0, 4)[None, None, :] * 8),
            axis=2,
        )
        offs_p = pid_k * PACKS + tl.arange(0, PACKS)
        tl.store(
            out_sf_ptr + offs_m[:, None] * sf_stride_m + offs_p[None, :],
            packed,
            mask=row_mask[:, None],
        )
        return packed

    @triton.jit(do_not_specialize=["M"])
    def _pack_mega_moe_inputs_optimized_kernel(
        x_ptr,
        weights_ptr,
        indices_ptr,
        out_fp8_ptr,
        out_sf_ptr,
        out_weights_ptr,
        out_indices_ptr,
        M,
        N: tl.constexpr,
        K: tl.constexpr,
        x_stride_m: tl.constexpr,
        weights_stride_m: tl.constexpr,
        indices_stride_m: tl.constexpr,
        out_stride_m: tl.constexpr,
        sf_stride_m: tl.constexpr,
        out_weights_stride_m: tl.constexpr,
        out_indices_stride_m: tl.constexpr,
        eps: tl.constexpr,
        fp8_max: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        SANITIZE_NON_FINITE: tl.constexpr = True,
    ):
        pid_m_blk = tl.program_id(0).to(tl.int64)
        pid_blk = tl.program_id(1)
        offs_m = pid_m_blk * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        row_mask = offs_m < M

        _quant_store_fp8_ue8m0_tile(
            x_ptr,
            out_fp8_ptr,
            out_sf_ptr,
            offs_m,
            row_mask,
            pid_blk,
            N,
            x_stride_m,
            out_stride_m,
            sf_stride_m,
            eps,
            fp8_max,
            BLOCK_M,
            128,
            True,
            SANITIZE_NON_FINITE,
        )

        if pid_blk == 0:
            router_offs = tl.arange(0, BLOCK_K)
            router_mask = row_mask[:, None] & (router_offs[None, :] < K)
            w = tl.load(
                weights_ptr + offs_m[:, None] * weights_stride_m + router_offs[None, :],
                mask=router_mask,
                other=0.0,
            ).to(tl.float32)
            idx = tl.load(
                indices_ptr + offs_m[:, None] * indices_stride_m + router_offs[None, :],
                mask=router_mask,
                other=0,
            ).to(tl.int64)
            tl.store(
                out_weights_ptr
                + offs_m[:, None] * out_weights_stride_m
                + router_offs[None, :],
                w,
                mask=router_mask,
            )
            tl.store(
                out_indices_ptr
                + offs_m[:, None] * out_indices_stride_m
                + router_offs[None, :],
                idx,
                mask=router_mask,
            )

    @triton.jit
    def _pack_x_block(
        x_ptr,
        out_fp8_ptr,
        out_sf_ptr,
        offs_m,
        pid_blk: tl.constexpr,
        M,
        N: tl.constexpr,
        x_stride_m: tl.constexpr,
        out_stride_m: tl.constexpr,
        sf_stride_m: tl.constexpr,
        eps: tl.constexpr,
        fp8_max: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        offs_32 = tl.arange(0, 32)
        row_mask = offs_m < M
        packed = tl.zeros((BLOCK_M,), dtype=tl.int32)

        for pack_idx in tl.static_range(4):
            cols = pid_blk * 128 + pack_idx * 32 + offs_32
            mask = row_mask[:, None] & (cols[None, :] < N)
            x = tl.load(
                x_ptr + offs_m[:, None] * x_stride_m + cols[None, :],
                mask=mask,
                other=0.0,
            ).to(tl.float32)
            x = tl.where(tl.abs(x) < float("inf"), x, 0.0)

            block_absmax = tl.maximum(tl.max(tl.abs(x), axis=1), eps)
            exp, scale = _ue8m0_exp_and_scale(block_absmax, fp8_max)

            q = tl.clamp(x / scale[:, None], -fp8_max, fp8_max).to(tl.float8e4nv)
            tl.store(
                out_fp8_ptr + offs_m[:, None] * out_stride_m + cols[None, :],
                q,
                mask=mask,
            )
            packed = packed | (exp << (pack_idx * 8))

        tl.store(out_sf_ptr + offs_m * sf_stride_m + pid_blk, packed, mask=row_mask)
        return packed

    @triton.jit
    def _stage_shared_l1_sf_block(
        packed,
        out_shared_l1_sf_ptr,
        offs_m,
        row_mask,
        pid_m_blk,
        pid_k,
        M,
        se_block_m,
        se_aligned_block_m,
        required_destination_rows,
        grid_m,
        shared_sf_stride_m,
        shared_sf_stride_k,
        PACKS: tl.constexpr,
        PACKED_2D: tl.constexpr,
    ):
        se_blk = se_block_m.to(tl.int64)
        se_aligned_blk = se_aligned_block_m.to(tl.int64)
        s_m = shared_sf_stride_m.to(tl.int64)
        s_k = shared_sf_stride_k.to(tl.int64)

        within_block = offs_m % se_blk
        dest_rows = (
            (offs_m // se_blk) * se_aligned_blk
            + (within_block // 128) * 128
            + (within_block % 32) * 4
            + (within_block % 128) // 32
        )
        if PACKED_2D:
            offs_p = pid_k * PACKS + tl.arange(0, PACKS)
            tl.store(
                out_shared_l1_sf_ptr + dest_rows[:, None] * s_m + offs_p[None, :] * s_k,
                packed,
                mask=row_mask[:, None],
            )
        else:
            tl.store(
                out_shared_l1_sf_ptr + dest_rows * s_m + pid_k.to(tl.int64) * s_k,
                packed,
                mask=row_mask,
            )

        # Clear padding/hole rows in [0, required_destination_rows) only for
        # active destination tiles that actually contain holes or tail padding.
        num_dest_tiles = required_destination_rows.to(tl.int64) // 128
        if pid_m_blk < num_dest_tiles:
            grid_m_i64 = grid_m.to(tl.int64)
            M_i64 = M.to(tl.int64)
            tiles_per_se_blk = se_aligned_blk // 128
            n_chunks = tl.cdiv(num_dest_tiles, grid_m_i64)
            offs_128 = tl.arange(0, 128).to(tl.int64)
            perm_in_128 = (offs_128 % 4) * 32 + (offs_128 // 4)
            zero_128 = tl.zeros((128,), dtype=tl.int32)
            for chunk_idx in range(n_chunks):
                tile_id = pid_m_blk + chunk_idx.to(tl.int64) * grid_m_i64
                if tile_id < num_dest_tiles:
                    se_blk_idx = tile_id // tiles_per_se_blk
                    sub_tile = tile_id % tiles_per_se_blk
                    full_tile = ((sub_tile + 1) * 128 <= se_blk) & (
                        (se_blk_idx + 1) * se_blk <= M_i64
                    )
                    if not full_tile:
                        row_in_block = sub_tile * 128 + perm_in_128
                        src_row = se_blk_idx * se_blk + row_in_block
                        is_hole_or_tail = (row_in_block >= se_blk) | (src_row >= M_i64)
                        d_row = tile_id * 128 + offs_128
                        for p_idx in tl.static_range(PACKS):
                            col_p = pid_k.to(tl.int64) * PACKS + p_idx
                            tl.store(
                                out_shared_l1_sf_ptr + d_row * s_m + col_p * s_k,
                                zero_128,
                                mask=is_hole_or_tail,
                            )

    _SHARED_SF_NO_SPEC = [
        "M",
        "se_block_m",
        "se_aligned_block_m",
        "required_destination_rows",
        "grid_m",
        "shared_sf_stride_m",
        "shared_sf_stride_k",
    ]

    @triton.jit(do_not_specialize=_SHARED_SF_NO_SPEC)
    def _mega_moe_gate_pack_kernel(
        x_ptr,
        scores_ptr,
        bias_ptr,
        input_ids_ptr,
        tid2eid_ptr,
        out_fp8_ptr,
        out_sf_ptr,
        out_shared_l1_sf_ptr,
        out_weights_ptr,
        out_indices_ptr,
        M,
        se_block_m,
        se_aligned_block_m,
        required_destination_rows,
        grid_m,
        shared_sf_stride_m,
        shared_sf_stride_k,
        N: tl.constexpr,
        E: tl.constexpr,
        K: tl.constexpr,
        NUM_K_BLOCKS: tl.constexpr,
        x_stride_m: tl.constexpr,
        scores_stride_m: tl.constexpr,
        input_ids_stride: tl.constexpr,
        tid2eid_stride_m: tl.constexpr,
        tid2eid_stride_k: tl.constexpr,
        out_stride_m: tl.constexpr,
        sf_stride_m: tl.constexpr,
        out_weights_stride_m: tl.constexpr,
        out_indices_stride_m: tl.constexpr,
        route_scale: tl.constexpr,
        norm_eps: tl.constexpr,
        eps: tl.constexpr,
        fp8_max: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_E: tl.constexpr,
        BLOCK_K: tl.constexpr,
        STAGE_SHARED_SF: tl.constexpr,
        IS_HASH: tl.constexpr,
    ):
        pid_m_blk = tl.program_id(0).to(tl.int64)
        pid_blk = tl.program_id(1)
        offs_m = pid_m_blk * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        row_mask = offs_m < M

        packed = _pack_x_block(
            x_ptr,
            out_fp8_ptr,
            out_sf_ptr,
            offs_m,
            pid_blk,
            M,
            N,
            x_stride_m,
            out_stride_m,
            sf_stride_m,
            eps,
            fp8_max,
            BLOCK_M,
        )
        if STAGE_SHARED_SF:
            _stage_shared_l1_sf_block(
                packed,
                out_shared_l1_sf_ptr,
                offs_m,
                row_mask,
                pid_m_blk,
                pid_blk,
                M,
                se_block_m,
                se_aligned_block_m,
                required_destination_rows,
                grid_m,
                shared_sf_stride_m,
                shared_sf_stride_k,
                PACKS=1,
                PACKED_2D=False,
            )

        if pid_blk < BLOCK_M:
            k_offs = tl.arange(0, BLOCK_K)
            k_mask_base = k_offs < K
            if not IS_HASH:
                offs_e = tl.arange(0, BLOCK_E)
                e_mask = offs_e < E
                bias_row = tl.load(bias_ptr + offs_e, mask=e_mask, other=0.0).to(
                    tl.float32
                )
                bias_is_finite = tl.abs(bias_row) < float("inf")
                bias_row = tl.where(bias_is_finite, bias_row, 0.0)
            for row_i in range(pid_blk, BLOCK_M, NUM_K_BLOCKS):
                row = pid_m_blk * BLOCK_M + row_i.to(tl.int64)
                r_mask = row < M
                if IS_HASH:
                    token_id = tl.load(
                        input_ids_ptr + row * input_ids_stride, mask=r_mask, other=0
                    ).to(tl.int64)
                    k_mask = r_mask & k_mask_base
                    idx = tl.load(
                        tid2eid_ptr
                        + token_id * tid2eid_stride_m
                        + k_offs * tid2eid_stride_k,
                        mask=k_mask,
                        other=0,
                    ).to(tl.int64)
                    selected = tl.load(
                        scores_ptr + row * scores_stride_m + idx,
                        mask=k_mask,
                        other=0.0,
                    ).to(tl.float32)
                    sel_fin = tl.abs(selected) < float("inf")
                    row_fin = tl.sum((k_mask & ~sel_fin).to(tl.int32), axis=0) == 0
                    weights = _sqrtsoftplus(tl.where(sel_fin, selected, 0.0))
                    denom = tl.sum(tl.where(k_mask, weights, 0.0), axis=0) + norm_eps
                    weights = tl.where(
                        row_fin, weights / denom * route_scale, route_scale / K
                    )
                    tl.store(
                        out_indices_ptr + row * out_indices_stride_m + k_offs,
                        idx,
                        mask=k_mask,
                    )
                    tl.store(
                        out_weights_ptr + row * out_weights_stride_m + k_offs,
                        weights,
                        mask=k_mask,
                    )
                else:
                    scores = tl.load(
                        scores_ptr + row * scores_stride_m + offs_e,
                        mask=r_mask & e_mask,
                        other=0.0,
                    ).to(tl.float32)
                    sc_fin = tl.abs(scores) < float("inf")
                    bad = r_mask & e_mask & (~sc_fin | ~bias_is_finite)
                    row_fin = tl.sum(bad.to(tl.int32), axis=0) == 0
                    active = _sqrtsoftplus(tl.where(sc_fin, scores, 0.0))
                    cur = tl.where(e_mask, active + bias_row, -float("inf"))
                    sel_w = tl.zeros((BLOCK_K,), dtype=tl.float32)
                    for k in tl.static_range(K):
                        idx = tl.argmax(cur, axis=0)
                        weight = tl.sum(tl.where(offs_e == idx, active, 0.0), axis=0)
                        tl.store(
                            out_indices_ptr + row * out_indices_stride_m + k,
                            tl.where(row_fin, idx, k).to(tl.int64),
                            mask=r_mask,
                        )
                        sel_w = tl.where(k_offs == k, weight, sel_w)
                        cur = tl.where(offs_e == idx, -float("inf"), cur)
                    denom = tl.sum(tl.where(k_mask_base, sel_w, 0.0), axis=0)
                    weights = tl.where(
                        row_fin,
                        sel_w / (denom + norm_eps) * route_scale,
                        route_scale / K,
                    )
                    tl.store(
                        out_weights_ptr + row * out_weights_stride_m + k_offs,
                        weights,
                        mask=r_mask & k_mask_base,
                    )

    @triton.jit(do_not_specialize=_SHARED_SF_NO_SPEC)
    def _pack_mega_moe_x_kernel(
        x_ptr,
        out_fp8_ptr,
        out_sf_ptr,
        out_shared_l1_sf_ptr,
        M,
        se_block_m,
        se_aligned_block_m,
        required_destination_rows,
        grid_m,
        shared_sf_stride_m,
        shared_sf_stride_k,
        N: tl.constexpr,
        x_stride_m: tl.constexpr,
        out_stride_m: tl.constexpr,
        sf_stride_m: tl.constexpr,
        eps: tl.constexpr,
        fp8_max: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        STAGE_SHARED_SF: tl.constexpr,
    ):
        PACKS: tl.constexpr = BLOCK_K // 128
        pid_m_blk = tl.program_id(0).to(tl.int64)
        pid_k = tl.program_id(1)
        offs_m = pid_m_blk * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        row_mask = offs_m < M

        packed = _quant_store_fp8_ue8m0_tile(
            x_ptr,
            out_fp8_ptr,
            out_sf_ptr,
            offs_m,
            row_mask,
            pid_k,
            N,
            x_stride_m,
            out_stride_m,
            sf_stride_m,
            eps,
            fp8_max,
            BLOCK_M,
            BLOCK_K,
            False,
            True,
        )
        if STAGE_SHARED_SF:
            _stage_shared_l1_sf_block(
                packed,
                out_shared_l1_sf_ptr,
                offs_m,
                row_mask,
                pid_m_blk,
                pid_k,
                M,
                se_block_m,
                se_aligned_block_m,
                required_destination_rows,
                grid_m,
                shared_sf_stride_m,
                shared_sf_stride_k,
                PACKS=PACKS,
                PACKED_2D=True,
            )


def _validate_tensor_specs(
    specs: tuple[tuple[str, torch.Tensor, tuple[int, ...], torch.dtype], ...],
    *,
    device: torch.device,
    cuda_error_prefix: str,
) -> None:
    for name, tensor, expected_shape, expected_dtype in specs:
        if not tensor.is_cuda:
            raise RuntimeError(f"{cuda_error_prefix}; {name} is on {tensor.device}")
        if tensor.device != device:
            raise ValueError(f"{name} must be on {device}, got {tensor.device}")
        if tuple(tensor.shape) != expected_shape:
            raise ValueError(
                f"{name} shape mismatch: expected {expected_shape}, got {tuple(tensor.shape)}"
            )
        if tensor.dtype != expected_dtype:
            raise ValueError(f"{name} must be {expected_dtype}, got {tensor.dtype}")
        if tensor.dim() > 1 and tensor.stride(-1) != 1:
            raise ValueError(
                f"{name} must be contiguous in its last dimension; got stride={tensor.stride()}"
            )


def _validate_inputs(
    x: torch.Tensor,
    weights: torch.Tensor,
    indices: torch.Tensor,
    out_fp8: torch.Tensor,
    out_sf: torch.Tensor,
    out_indices: torch.Tensor,
    out_weights: torch.Tensor,
    *,
    allow_int32_indices: bool = False,
) -> tuple[int, int, int]:
    if triton is None:
        raise RuntimeError("triton is unavailable")
    if x.dim() != 2:
        raise ValueError(f"x must be [T,D], got {tuple(x.shape)}")
    T, D = x.shape
    if (
        weights.dim() != 2
        or indices.dim() != 2
        or weights.shape != indices.shape
        or weights.size(0) != T
    ):
        raise ValueError(
            "weights and indices must have identical [T,topk] shape matching x"
        )
    if D % 128 != 0:
        raise ValueError(f"fused MegaMoE packer requires D % 128 == 0, got D={D}")
    topk = weights.size(1)
    idx_dtype = (
        torch.int32
        if allow_int32_indices and indices.dtype == torch.int32
        else torch.int64
    )
    _validate_tensor_specs(
        (
            ("x", x, (T, D), torch.bfloat16),
            ("weights", weights, (T, topk), torch.float32),
            ("indices", indices, (T, topk), idx_dtype),
            ("out_fp8", out_fp8, (T, D), torch.float8_e4m3fn),
            ("out_sf", out_sf, (T, D // 128), torch.int32),
            ("out_indices", out_indices, (T, topk), torch.int64),
            ("out_weights", out_weights, (T, topk), torch.float32),
        ),
        device=x.device,
        cuda_error_prefix="fused MegaMoE input packer requires CUDA tensors",
    )
    return T, D, topk


def fused_pack_mega_moe_inputs_legacy(
    x: torch.Tensor,
    weights: torch.Tensor,
    indices: torch.Tensor,
    out_fp8: torch.Tensor,
    out_sf: torch.Tensor,
    out_indices: torch.Tensor,
    out_weights: torch.Tensor,
) -> None:
    T, D, topk = _validate_inputs(
        x, weights, indices, out_fp8, out_sf, out_indices, out_weights
    )
    if T == 0:
        return
    fp8_max = torch.finfo(torch.float8_e4m3fn).max
    _pack_x_kernel[(T, triton.cdiv(D, 128))](
        x,
        out_fp8,
        out_sf,
        T,
        D,
        x.stride(0),
        out_fp8.stride(0),
        out_sf.stride(0),
        1.0e-4,
        fp8_max,
        num_warps=4,
    )
    _pack_router_kernel[(T,)](
        weights,
        indices,
        out_weights,
        out_indices,
        T,
        topk,
        weights.stride(0),
        indices.stride(0),
        out_weights.stride(0),
        out_indices.stride(0),
        BLOCK_K=triton.next_power_of_2(topk),
        num_warps=1,
    )


def fused_pack_mega_moe_inputs_optimized(
    x: torch.Tensor,
    weights: torch.Tensor,
    indices: torch.Tensor,
    out_fp8: torch.Tensor,
    out_sf: torch.Tensor,
    out_indices: torch.Tensor,
    out_weights: torch.Tensor,
    *,
    sanitize_non_finite: bool = True,
    allow_int32_indices: bool = False,
) -> None:
    T, D, topk = _validate_inputs(
        x,
        weights,
        indices,
        out_fp8,
        out_sf,
        out_indices,
        out_weights,
        allow_int32_indices=allow_int32_indices,
    )
    if T == 0:
        return
    block_m = 16 if T >= 512 else (8 if T > 32 else (4 if T > 4 else 1))
    _pack_mega_moe_inputs_optimized_kernel[
        (triton.cdiv(T, block_m), triton.cdiv(D, 128))
    ](
        x,
        weights,
        indices,
        out_fp8,
        out_sf,
        out_weights,
        out_indices,
        T,
        D,
        topk,
        x.stride(0),
        weights.stride(0),
        indices.stride(0),
        out_fp8.stride(0),
        out_sf.stride(0),
        out_weights.stride(0),
        out_indices.stride(0),
        1.0e-4,
        torch.finfo(torch.float8_e4m3fn).max,
        BLOCK_M=block_m,
        BLOCK_K=triton.next_power_of_2(topk),
        SANITIZE_NON_FINITE=sanitize_non_finite,
        num_warps=4,
    )


fused_pack_mega_moe_inputs = fused_pack_mega_moe_inputs_optimized


def _resolve_shared_l1_sf_args(
    out_shared_l1_sf: torch.Tensor | None,
    shared_l1_block_m: int | None,
    *,
    tokens: int,
    dim: int,
    device: torch.device,
) -> tuple[bool, int, int, int]:
    if out_shared_l1_sf is None and shared_l1_block_m is None:
        return False, 128, 128, 0
    if out_shared_l1_sf is None or shared_l1_block_m is None:
        raise ValueError(
            "out_shared_l1_sf and shared_l1_block_m must both be set or both be None"
        )
    block_m = int(shared_l1_block_m)
    if block_m <= 0:
        raise ValueError(f"shared_l1_block_m must be positive, got {block_m}")
    if not out_shared_l1_sf.is_cuda or out_shared_l1_sf.device != device:
        raise ValueError(
            f"out_shared_l1_sf must be on {device}, got {out_shared_l1_sf.device}"
        )
    if out_shared_l1_sf.dtype != torch.int32:
        raise TypeError(f"out_shared_l1_sf must be int32, got {out_shared_l1_sf.dtype}")
    if out_shared_l1_sf.dim() != 2 or out_shared_l1_sf.size(1) != dim // 128:
        raise ValueError(
            f"out_shared_l1_sf must be [rows, {dim // 128}], got {tuple(out_shared_l1_sf.shape)}"
        )
    aligned_block_m = ((block_m + 127) // 128) * 128
    req_rows = (
        ((tokens + block_m - 1) // block_m) * aligned_block_m if tokens > 0 else 0
    )
    if req_rows > out_shared_l1_sf.size(0):
        raise ValueError(
            f"shared FP8 input scale buffer is too small: required_rows={req_rows}/{out_shared_l1_sf.size(0)}"
        )
    return True, block_m, aligned_block_m, req_rows


def _x_pack_launch_config(tokens: int) -> tuple[int, int, int]:
    """Select (BLOCK_M, BLOCK_K, num_warps) for fused_pack_mega_moe_x_inputs."""
    if tokens <= 4:
        return 1, 128, 2
    if tokens <= 32:
        return 4, 256, 4
    if tokens < 256:
        return 8, 256, 4
    return 16, 512, 8


def fused_pack_mega_moe_x_inputs(
    x: torch.Tensor,
    out_fp8: torch.Tensor,
    out_sf: torch.Tensor,
    *,
    out_shared_l1_sf: torch.Tensor | None = None,
    shared_l1_block_m: int | None = None,
) -> None:
    """Pack BF16 activations into MegaMoE FP8 + UE8M0 buffers when routing already ran."""
    if triton is None:
        raise RuntimeError("triton is unavailable")
    if x.dim() != 2 or x.dtype != torch.bfloat16:
        raise ValueError(
            f"MegaMoE x-pack requires [T, D] bfloat16 x, got {tuple(x.shape)} {x.dtype}"
        )
    if not x.is_cuda:
        raise RuntimeError(f"MegaMoE x-pack requires CUDA bf16 x, got {x.device}")
    tokens, dim = int(x.shape[0]), int(x.shape[1])
    if dim <= 0 or dim % 512 != 0:
        raise ValueError(f"dim must be a positive multiple of 512, got {dim}")
    _validate_tensor_specs(
        (
            ("x", x, (tokens, dim), torch.bfloat16),
            ("out_fp8", out_fp8, (tokens, dim), torch.float8_e4m3fn),
            ("out_sf", out_sf, (tokens, dim // 128), torch.int32),
        ),
        device=x.device,
        cuda_error_prefix="MegaMoE x-pack requires CUDA tensors",
    )
    stage_shared_sf, se_block_m, se_aligned_block_m, req_dest_rows = (
        _resolve_shared_l1_sf_args(
            out_shared_l1_sf, shared_l1_block_m, tokens=tokens, dim=dim, device=x.device
        )
    )
    if tokens == 0:
        if stage_shared_sf and out_shared_l1_sf is not None:
            out_shared_l1_sf.zero_()
        return
    shared_sf_ptr = out_shared_l1_sf if stage_shared_sf else out_sf
    assert shared_sf_ptr is not None
    block_m, block_k, num_warps = _x_pack_launch_config(tokens)
    grid_m = triton.cdiv(tokens, block_m)
    _pack_mega_moe_x_kernel[(grid_m, triton.cdiv(dim, block_k))](
        x,
        out_fp8,
        out_sf,
        shared_sf_ptr,
        tokens,
        se_block_m,
        se_aligned_block_m,
        req_dest_rows,
        grid_m,
        int(shared_sf_ptr.stride(0)),
        int(shared_sf_ptr.stride(1)),
        dim,
        x.stride(0),
        out_fp8.stride(0),
        out_sf.stride(0),
        1.0e-4,
        torch.finfo(torch.float8_e4m3fn).max,
        BLOCK_M=block_m,
        BLOCK_K=block_k,
        STAGE_SHARED_SF=stage_shared_sf,
        num_warps=num_warps,
    )


def fused_pack_mega_moe_gate_inputs(
    x: torch.Tensor,
    scores: torch.Tensor,
    out_fp8: torch.Tensor,
    out_sf: torch.Tensor,
    out_indices: torch.Tensor,
    out_weights: torch.Tensor,
    *,
    topk: int,
    score_func: str,
    route_scale: float,
    norm_eps: float = 1.0e-12,
    bias: torch.Tensor | None = None,
    input_ids: torch.Tensor | None = None,
    tid2eid: torch.Tensor | None = None,
    out_shared_l1_sf: torch.Tensor | None = None,
    shared_l1_block_m: int | None = None,
) -> None:
    """Fuse sqrt-softplus routing with MegaMoE activation/input packing."""
    if triton is None:
        raise RuntimeError("triton is unavailable")
    if x.dim() != 2 or scores.dim() != 2:
        raise ValueError(
            f"x and scores must be rank 2, got {tuple(x.shape)} / {tuple(scores.shape)}"
        )
    tokens, dim = x.shape
    score_tokens, experts = scores.shape
    if score_tokens != tokens:
        raise ValueError(f"scores rows={score_tokens} must match input rows={tokens}")
    if dim % 128 != 0:
        raise ValueError(f"MegaMoE gate-pack requires D % 128 == 0, got D={dim}")
    topk = int(topk)
    if not 1 <= topk <= 32:
        raise ValueError(f"MegaMoE gate-pack requires 1 <= topk <= 32, got {topk}")
    if score_func != "sqrtsoftplus":
        raise ValueError(
            f"MegaMoE gate-pack only supports sqrtsoftplus, got {score_func!r}"
        )
    _validate_tensor_specs(
        (
            ("x", x, (tokens, dim), torch.bfloat16),
            ("scores", scores, (tokens, experts), torch.bfloat16),
            ("out_fp8", out_fp8, (tokens, dim), torch.float8_e4m3fn),
            ("out_sf", out_sf, (tokens, dim // 128), torch.int32),
            ("out_indices", out_indices, (tokens, topk), torch.int64),
            ("out_weights", out_weights, (tokens, topk), torch.float32),
        ),
        device=x.device,
        cuda_error_prefix="MegaMoE gate-pack requires CUDA tensors",
    )
    stage_shared_sf, se_block_m, se_aligned_block_m, req_dest_rows = (
        _resolve_shared_l1_sf_args(
            out_shared_l1_sf, shared_l1_block_m, tokens=tokens, dim=dim, device=x.device
        )
    )
    is_hash = input_ids is not None or tid2eid is not None
    if is_hash:
        if input_ids is None or tid2eid is None:
            raise ValueError("hash gate-pack requires both input_ids and tid2eid")
        if bias is not None:
            raise ValueError("hash gate-pack does not accept a routing bias")
        if input_ids.device != x.device or tid2eid.device != x.device:
            raise ValueError("input_ids and tid2eid must be on the input device")
        if input_ids.dim() != 1 or input_ids.numel() != tokens:
            raise ValueError(
                f"input_ids must be [T] with T={tokens}, got {tuple(input_ids.shape)}"
            )
        if tid2eid.dim() != 2 or tuple(tid2eid.shape[1:]) != (topk,):
            raise ValueError(
                f"tid2eid must be [vocab, topk={topk}], got {tuple(tid2eid.shape)}"
            )
    else:
        if bias is None:
            raise ValueError("non-hash gate-pack requires a routing bias")
        if bias.device != x.device:
            raise ValueError(f"bias must be on {x.device}, got {bias.device}")
        if bias.dtype != torch.float32 or bias.dim() != 1 or bias.numel() != experts:
            raise ValueError(
                f"bias must be [E] float32 with E={experts}, got {tuple(bias.shape)} {bias.dtype}"
            )

    if tokens == 0:
        if stage_shared_sf and out_shared_l1_sf is not None:
            out_shared_l1_sf.zero_()
        return

    shared_sf_ptr = out_shared_l1_sf if stage_shared_sf else out_sf
    assert shared_sf_ptr is not None
    block_m = 8 if tokens >= 2048 else (4 if tokens >= 1024 else 2)
    num_k_blocks = triton.cdiv(dim, 128)
    grid_m = triton.cdiv(tokens, block_m)
    _mega_moe_gate_pack_kernel[(grid_m, num_k_blocks)](
        x,
        scores,
        out_weights if is_hash else bias,
        input_ids if is_hash else out_indices,
        tid2eid if is_hash else out_indices,
        out_fp8,
        out_sf,
        shared_sf_ptr,
        out_weights,
        out_indices,
        tokens,
        se_block_m,
        se_aligned_block_m,
        req_dest_rows,
        grid_m,
        int(shared_sf_ptr.stride(0)),
        int(shared_sf_ptr.stride(1)),
        dim,
        experts,
        topk,
        num_k_blocks,
        x.stride(0),
        scores.stride(0),
        input_ids.stride(0) if is_hash and input_ids is not None else 0,
        tid2eid.stride(0) if is_hash and tid2eid is not None else 0,
        tid2eid.stride(1) if is_hash and tid2eid is not None else 0,
        out_fp8.stride(0),
        out_sf.stride(0),
        out_weights.stride(0),
        out_indices.stride(0),
        float(route_scale),
        float(norm_eps),
        1.0e-4,
        torch.finfo(torch.float8_e4m3fn).max,
        BLOCK_M=block_m,
        BLOCK_E=1 if is_hash else triton.next_power_of_2(experts),
        BLOCK_K=triton.next_power_of_2(topk),
        STAGE_SHARED_SF=stage_shared_sf,
        IS_HASH=is_hash,
        num_warps=4,
    )
