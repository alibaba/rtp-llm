"""K3-specific MegaMoE input packer with optional BF16 shared-expert staging.

K3's routed experts operate on a latent width ``D`` while the BF16 shared expert
consumes full hidden activations of width ``2 * D``. Keeping this vectorized
packer separate from ``mega_moe_input_pack.py`` isolates K3's ``[T, 2*D]``
shared-input staging, ``valid_mask`` padding, and ``int32`` routing IDs from
other MegaMoE models.
"""

from __future__ import annotations

import torch

from .mega_moe_input_pack import _validate_inputs

try:
    import triton
    import triton.language as tl

    from .sigmoid_topk import _sigmoid_topk_row
except ImportError:  # pragma: no cover - CPU-only import fallback
    triton = None
    tl = None
    _sigmoid_topk_row = None


if triton is not None:

    @triton.jit
    def _quantize_and_stage_128(
        x_ptr,
        out_fp8_ptr,
        out_sf_ptr,
        shared_input_ptr,
        shared_output_ptr,
        valid_mask_ptr,
        offs_m,
        row_mask,
        pid_blk,
        N: tl.constexpr,
        x_col_offset: tl.constexpr,
        x_stride_m,
        out_stride_m,
        sf_stride_m,
        shared_input_stride_m,
        shared_output_stride_m,
        eps: tl.constexpr,
        fp8_max: tl.constexpr,
        HAS_SHARED: tl.constexpr,
        HAS_VALID_MASK: tl.constexpr,
        BLOCK_M: tl.constexpr,
        SANITIZE_NON_FINITE: tl.constexpr,
        ROUND_TO_BF16: tl.constexpr,
    ):
        cols = pid_blk * 128 + tl.arange(0, 128)
        mask = row_mask[:, None] & (cols[None, :] < N)
        x = tl.load(
            x_ptr + offs_m[:, None] * x_stride_m + (x_col_offset + cols[None, :]),
            mask=mask,
            other=0.0,
        )
        if ROUND_TO_BF16:
            x = x.to(tl.bfloat16)
        x = x.to(tl.float32)
        if SANITIZE_NON_FINITE:
            x = tl.where(tl.abs(x) < float("inf"), x, 0.0)

        # Quantize four E8M0 groups together so FP8 and scale stores remain
        # vectorized across the 128-column dispatch tile.
        groups = tl.reshape(x, (BLOCK_M, 4, 32))
        block_absmax = tl.maximum(tl.max(tl.abs(groups), axis=2), eps)
        scale_raw = block_absmax / fp8_max
        scale_raw_bits = scale_raw.to(tl.uint32, bitcast=True)
        exp = ((scale_raw_bits >> 23) & 0xFF) + ((scale_raw_bits & 0x7FFFFF) != 0)
        exp = tl.minimum(tl.maximum(exp, 1), 254)
        scale = (exp << 23).to(tl.float32, bitcast=True)
        q = tl.reshape(groups * (1.0 / scale)[:, :, None], (BLOCK_M, 128))
        tl.store(
            out_fp8_ptr + offs_m[:, None] * out_stride_m + cols[None, :],
            q.to(tl.float8e4nv),
            mask=mask,
        )
        scale_offsets = tl.arange(0, 4)
        packed = tl.sum(exp << (scale_offsets[None, :] * 8), axis=1).to(tl.int32)
        tl.store(
            out_sf_ptr + offs_m * sf_stride_m + pid_blk,
            packed,
            mask=row_mask,
        )

        if HAS_SHARED:
            shared_cols = pid_blk * 256 + tl.arange(0, 256)
            shared_mask = row_mask[:, None] & (shared_cols[None, :] < 2 * N)
            shared = tl.load(
                shared_input_ptr
                + offs_m[:, None] * shared_input_stride_m
                + shared_cols[None, :],
                mask=shared_mask,
                other=0,
            )
            if HAS_VALID_MASK:
                valid = tl.load(valid_mask_ptr + offs_m, mask=row_mask, other=0)
                shared = tl.where(valid[:, None], shared, 0)
            tl.store(
                shared_output_ptr
                + offs_m[:, None] * shared_output_stride_m
                + shared_cols[None, :],
                shared,
                mask=shared_mask,
            )

    @triton.jit
    def _pack_k3_mega_moe_inputs_kernel(
        x_ptr,
        weights_ptr,
        indices_ptr,
        out_fp8_ptr,
        out_sf_ptr,
        out_weights_ptr,
        out_indices_ptr,
        shared_input_ptr,
        shared_output_ptr,
        valid_mask_ptr,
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
        shared_input_stride_m: tl.constexpr,
        shared_output_stride_m: tl.constexpr,
        eps: tl.constexpr,
        fp8_max: tl.constexpr,
        HAS_SHARED: tl.constexpr,
        HAS_VALID_MASK: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        INDEX_64: tl.constexpr,
        SANITIZE_NON_FINITE: tl.constexpr = True,
    ):
        pid_m_blk = tl.program_id(0)
        pid_blk = tl.program_id(1)

        if INDEX_64:
            pid_m_blk = pid_m_blk.to(tl.int64)
        offs_m = pid_m_blk * BLOCK_M + tl.arange(0, BLOCK_M)
        row_mask = offs_m < M

        _quantize_and_stage_128(
            x_ptr,
            out_fp8_ptr,
            out_sf_ptr,
            shared_input_ptr,
            shared_output_ptr,
            valid_mask_ptr,
            offs_m,
            row_mask,
            pid_blk,
            N,
            0,
            x_stride_m,
            out_stride_m,
            sf_stride_m,
            shared_input_stride_m,
            shared_output_stride_m,
            eps,
            fp8_max,
            HAS_SHARED,
            HAS_VALID_MASK,
            BLOCK_M,
            SANITIZE_NON_FINITE,
            False,
        )

        if pid_blk == 0:
            router_offs = tl.arange(0, BLOCK_K)
            router_mask = row_mask[:, None] & (router_offs[None, :] < K)
            w = tl.load(
                weights_ptr + offs_m[:, None] * weights_stride_m + router_offs[None, :],
                mask=router_mask,
                other=0.0,
            )
            idx = tl.load(
                indices_ptr + offs_m[:, None] * indices_stride_m + router_offs[None, :],
                mask=router_mask,
                other=0,
            ).to(tl.int64)
            if HAS_VALID_MASK:
                valid = tl.load(valid_mask_ptr + offs_m, mask=row_mask, other=0)
                w = tl.where(valid[:, None], w, 0.0)
                idx = tl.where(valid[:, None], idx, -1)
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
    def _fused_router_topk_and_pack_k3_kernel(
        combined_ptr,
        bias_ptr,
        shared_in_ptr,
        out_fp8_ptr,
        out_sf_ptr,
        out_weights_ptr,
        out_indices_ptr,
        shared_out_ptr,
        valid_mask_ptr,
        M,
        stride_comb_m,
        stride_sh_in_m,
        stride_fp8_m,
        stride_sf_m,
        stride_sh_out_m,
        stride_out_w_m,
        stride_out_i_m,
        N_EXP: tl.constexpr,
        N_LAT: tl.constexpr,
        TOP_K: tl.constexpr,
        TOP_K_BLOCK: tl.constexpr,
        EXPERT_BLOCK: tl.constexpr,
        RENORMALIZE: tl.constexpr,
        SCALING_FACTOR: tl.constexpr,
        HAS_VALID_MASK: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        if pid < M:
            row = pid
            row_logits = combined_ptr + row * stride_comb_m
            w_out, index, slot = _sigmoid_topk_row(
                row_logits,
                bias_ptr,
                N_EXP,
                TOP_K,
                EXPERT_BLOCK,
                TOP_K_BLOCK,
                RENORMALIZE,
                SCALING_FACTOR,
            )
            idx_out = index.to(tl.int64)
            if HAS_VALID_MASK:
                v_row = tl.load(valid_mask_ptr + row)
                w_out = tl.where(v_row, w_out, 0.0)
                idx_out = tl.where(v_row, idx_out, -1)
            tl.store(
                out_weights_ptr + row * stride_out_w_m + slot, w_out, slot < TOP_K
            )
            tl.store(
                out_indices_ptr + row * stride_out_i_m + slot, idx_out, slot < TOP_K
            )
        else:
            p = pid - M
            num_n_blks: tl.constexpr = N_LAT // 128
            pid_m_blk = p // num_n_blks
            pid_blk = p % num_n_blks
            offs_m = pid_m_blk * BLOCK_M + tl.arange(0, BLOCK_M)
            row_mask = offs_m < M
            _quantize_and_stage_128(
                combined_ptr,
                out_fp8_ptr,
                out_sf_ptr,
                shared_in_ptr,
                shared_out_ptr,
                valid_mask_ptr,
                offs_m,
                row_mask,
                pid_blk,
                N_LAT,
                N_EXP,
                stride_comb_m,
                stride_fp8_m,
                stride_sf_m,
                stride_sh_in_m,
                stride_sh_out_m,
                1e-12,
                448.0,
                True,
                HAS_VALID_MASK,
                BLOCK_M,
                True,
                True,
            )


def _validate_k3_shared(
    x: torch.Tensor,
    shared_input: torch.Tensor | None,
    shared_out: torch.Tensor | None,
    valid_mask: torch.Tensor | None,
) -> None:
    T, D = int(x.shape[0]), int(x.shape[1])
    if (shared_input is None) != (shared_out is None):
        raise ValueError("shared_input and shared_out must be supplied together")
    if shared_input is not None:
        expected = (T, 2 * D)
        if (
            tuple(shared_input.shape) != expected
            or tuple(shared_out.shape) != expected
            or shared_input.dtype != torch.bfloat16
            or shared_out.dtype != torch.bfloat16
            or shared_input.device != x.device
            or shared_out.device != x.device
            or shared_input.stride(-1) != 1
            or shared_out.stride(-1) != 1
        ):
            raise ValueError(
                "fused shared input/output must be contiguous CUDA BF16 [T, 2*latent]"
            )
    if valid_mask is not None and (
        shared_input is None
        or tuple(valid_mask.shape) != (T,)
        or valid_mask.device != x.device
        or valid_mask.stride(-1) != 1
    ):
        raise ValueError(
            "valid_mask requires fused shared input and contiguous CUDA shape [T]"
        )


def fused_pack_k3_mega_moe_inputs(
    x: torch.Tensor,
    weights: torch.Tensor,
    indices: torch.Tensor,
    out_fp8: torch.Tensor,
    out_sf: torch.Tensor,
    out_indices: torch.Tensor,
    out_weights: torch.Tensor,
    *,
    sanitize_non_finite: bool = True,
    shared_input: torch.Tensor | None = None,
    shared_out: torch.Tensor | None = None,
    valid_mask: torch.Tensor | None = None,
) -> None:
    """Stage FP8 K3 MegaMoE inputs and optional BF16 shared-expert activations."""
    T, D, topk = _validate_inputs(
        x,
        weights,
        indices,
        out_fp8,
        out_sf,
        out_indices,
        out_weights,
        allow_int32_indices=True,
    )
    _validate_k3_shared(x, shared_input, shared_out, valid_mask)
    if T == 0:
        return
    fp8_max = torch.finfo(torch.float8_e4m3fn).max
    block_k = triton.next_power_of_2(topk)
    block_m = 8 if T >= 2048 else 2
    grid = (triton.cdiv(T, block_m), triton.cdiv(D, 128))
    _pack_k3_mega_moe_inputs_kernel[grid](
        x,
        weights,
        indices,
        out_fp8,
        out_sf,
        out_weights,
        out_indices,
        shared_input if shared_input is not None else x,
        shared_out if shared_out is not None else x,
        valid_mask if valid_mask is not None else x,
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
        shared_input.stride(0) if shared_input is not None else 0,
        shared_out.stride(0) if shared_out is not None else 0,
        1e-12,
        fp8_max,
        shared_input is not None,
        valid_mask is not None,
        block_m,
        block_k,
        max(
            T * x.stride(0),
            T * out_fp8.stride(0),
            T * (shared_input.stride(0) if shared_input is not None else 0),
            T * (shared_out.stride(0) if shared_out is not None else 0),
        )
        >= (1 << 31),
        sanitize_non_finite,
        num_warps=4,
    )


def _validate_fused_router_pack_inputs(
    combined: torch.Tensor,
    bias: torch.Tensor,
    shared_input: torch.Tensor,
    out_fp8: torch.Tensor,
    out_sf: torch.Tensor,
    out_indices: torch.Tensor,
    out_weights: torch.Tensor,
    shared_out: torch.Tensor,
    valid_mask: torch.Tensor | None,
) -> tuple[int, int, int, int]:
    if not combined.is_cuda or combined.ndim != 2 or combined.stride(1) != 1:
        raise ValueError(
            "combined must be a row-major 2D CUDA tensor, "
            f"got shape={tuple(combined.shape)} stride={combined.stride()} device={combined.device}"
        )
    if (
        not bias.is_cuda
        or bias.device != combined.device
        or bias.ndim != 1
        or bias.dtype != torch.float32
        or not bias.is_contiguous()
    ):
        raise ValueError(
            "bias must be a contiguous 1D FP32 tensor on combined.device"
        )
    M = int(combined.shape[0])
    n_exp = int(bias.numel())
    if out_fp8.ndim != 2 or out_fp8.device != combined.device or out_fp8.stride(1) != 1:
        raise ValueError("out_fp8 must be a row-major 2D tensor on combined.device")
    n_lat = int(out_fp8.shape[1])
    if n_exp <= 0 or n_lat <= 0 or n_lat % 128 != 0:
        raise ValueError(
            f"n_exp must be > 0 and n_lat must be a positive multiple of 128, got n_exp={n_exp} n_lat={n_lat}"
        )
    if int(combined.shape[1]) != n_exp + n_lat:
        raise ValueError(
            f"combined width {combined.shape[1]} != n_exp ({n_exp}) + n_lat ({n_lat})"
        )
    if int(out_fp8.shape[0]) != M:
        raise ValueError(f"out_fp8 rows {out_fp8.shape[0]} != M ({M})")
    if (
        out_sf.ndim != 2
        or tuple(out_sf.shape) != (M, n_lat // 128)
        or out_sf.device != combined.device
        or out_sf.stride(1) != 1
    ):
        raise ValueError(
            f"out_sf must be row-major ({M}, {n_lat // 128}) on {combined.device}"
        )
    if (
        out_weights.ndim != 2
        or out_indices.ndim != 2
        or out_weights.shape != out_indices.shape
        or int(out_weights.shape[0]) != M
        or int(out_weights.shape[1]) <= 0
        or out_weights.device != combined.device
        or out_indices.device != combined.device
        or out_weights.stride(1) != 1
        or out_indices.stride(1) != 1
    ):
        raise ValueError(
            "out_weights and out_indices must be matching row-major 2D tensors on combined.device"
        )
    top_k = int(out_weights.shape[1])
    _validate_k3_shared(out_fp8, shared_input, shared_out, valid_mask)
    return M, n_exp, n_lat, top_k


_CUDA_FUSED_ROUTER_TOPK_AND_PACK = None
_CUDA_FUSED_ROUTER_TOPK_AND_PACK_RESOLVED = False


def _get_cuda_fused_router_topk_and_pack():
    global _CUDA_FUSED_ROUTER_TOPK_AND_PACK, _CUDA_FUSED_ROUTER_TOPK_AND_PACK_RESOLVED
    if not _CUDA_FUSED_ROUTER_TOPK_AND_PACK_RESOLVED:
        try:
            from rtp_llm.ops.compute_ops import rtp_llm_ops

            _CUDA_FUSED_ROUTER_TOPK_AND_PACK = getattr(
                rtp_llm_ops, "fused_router_topk_and_pack", None
            )
        except Exception:
            _CUDA_FUSED_ROUTER_TOPK_AND_PACK = None
        _CUDA_FUSED_ROUTER_TOPK_AND_PACK_RESOLVED = True
    return _CUDA_FUSED_ROUTER_TOPK_AND_PACK


def fused_router_topk_and_pack_k3(
    combined: torch.Tensor,
    bias: torch.Tensor,
    shared_input: torch.Tensor,
    out_fp8: torch.Tensor,
    out_sf: torch.Tensor,
    out_indices: torch.Tensor,
    out_weights: torch.Tensor,
    shared_out: torch.Tensor,
    *,
    renormalize: bool = True,
    scaling_factor: float = 1.0,
    valid_mask: torch.Tensor | None = None,
) -> None:
    """Fused sigmoid top-k routing + UE8M0 FP8 latent pack + BF16 shared-input stage."""
    M, n_exp, n_lat, top_k = _validate_fused_router_pack_inputs(
        combined,
        bias,
        shared_input,
        out_fp8,
        out_sf,
        out_indices,
        out_weights,
        shared_out,
        valid_mask,
    )
    if M == 0:
        return
    if (
        n_exp == 896
        and top_k == 16
        and combined.dtype == torch.float32
        and shared_input.dtype == torch.bfloat16
        and shared_out.dtype == torch.bfloat16
        and out_fp8.dtype == torch.float8_e4m3fn
        and out_sf.dtype == torch.int32
        and out_indices.dtype == torch.int64
        and out_weights.dtype == torch.float32
        and (
            valid_mask is None
            or (valid_mask.dtype == torch.bool and valid_mask.is_contiguous())
        )
    ):
        cuda_op = _get_cuda_fused_router_topk_and_pack()
        if cuda_op is not None:
            cuda_op(
                combined,
                bias,
                shared_input,
                out_fp8,
                out_sf,
                out_indices,
                out_weights,
                shared_out,
                valid_mask,
                bool(renormalize),
                float(scaling_factor),
            )
            return
    if triton is None:
        raise RuntimeError("Triton is required for fused_router_topk_and_pack_k3")
    block_m = 2
    top_k_block = max(2, triton.next_power_of_2(top_k))
    expert_block = max(top_k_block, triton.next_power_of_2(n_exp))
    grid = (M + triton.cdiv(M, block_m) * (n_lat // 128),)
    _fused_router_topk_and_pack_k3_kernel[grid](
        combined,
        bias,
        shared_input,
        out_fp8,
        out_sf,
        out_weights,
        out_indices,
        shared_out,
        valid_mask if valid_mask is not None else combined,
        M,
        combined.stride(0),
        shared_input.stride(0),
        out_fp8.stride(0),
        out_sf.stride(0),
        shared_out.stride(0),
        out_weights.stride(0),
        out_indices.stride(0),
        n_exp,
        n_lat,
        top_k,
        top_k_block,
        expert_block,
        bool(renormalize),
        float(scaling_factor),
        valid_mask is not None,
        block_m,
        num_warps=4,
    )


_FUSED_ROUTER_PACK_WARMED: set[tuple] = set()


@torch.inference_mode()
def warmup_fused_router_topk_and_pack_k3(
    n_exp: int,
    n_lat: int,
    top_k: int,
    device: torch.device,
    *,
    renormalize: bool = True,
    scaling_factor: float = 1.0,
) -> None:
    """Pre-compile both HAS_VALID_MASK variants before CUDA Graph capture."""
    if triton is None or device.type != "cuda":
        return
    if torch.cuda.is_current_stream_capturing():
        return
    if n_exp <= 0 or n_lat <= 0 or n_lat % 128 != 0 or top_k <= 0:
        return
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (dev_idx, int(n_exp), int(n_lat), int(top_k), bool(renormalize), float(scaling_factor))
    if key in _FUSED_ROUTER_PACK_WARMED:
        return
    m = 1
    combined = torch.zeros((m, n_exp + n_lat), dtype=torch.float32, device=device)
    bias = torch.zeros((n_exp,), dtype=torch.float32, device=device)
    shared_in = torch.zeros((m, 2 * n_lat), dtype=torch.bfloat16, device=device)
    out_fp8 = torch.empty((m, n_lat), dtype=torch.float8_e4m3fn, device=device)
    out_sf = torch.empty((m, n_lat // 128), dtype=torch.int32, device=device)
    out_indices = torch.empty((m, top_k), dtype=torch.int64, device=device)
    out_weights = torch.empty((m, top_k), dtype=torch.float32, device=device)
    shared_out = torch.empty((m, 2 * n_lat), dtype=torch.bfloat16, device=device)
    valid_mask = torch.ones((m,), dtype=torch.bool, device=device)
    for mask in (None, valid_mask):
        fused_router_topk_and_pack_k3(
            combined,
            bias,
            shared_in,
            out_fp8,
            out_sf,
            out_indices,
            out_weights,
            shared_out,
            renormalize=renormalize,
            scaling_factor=scaling_factor,
            valid_mask=mask,
        )
    _FUSED_ROUTER_PACK_WARMED.add(key)
