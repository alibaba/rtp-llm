# SPDX-License-Identifier: Apache-2.0
"""Fused and grouped MLA/DSA Q/KV RMSNorm Triton kernels."""

import torch
import triton
import triton.language as tl

from rtp_llm.models_py.utils.arch import supports_pdl


# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Q/KV RMSNorm adapted from vLLM c3b484463; Apache-2.0 licensed.
@triton.jit
def _fused_q_kv_rmsnorm_kernel(
    q_ptr,
    q_out_ptr,
    q_weight_ptr,
    q_in_stride,
    q_out_stride,
    kv_ptr,
    kv_out_ptr,
    kv_weight_ptr,
    kv_in_stride,
    kv_out_stride,
    eps,
    q_fp8_ptr,
    q_scales_ptr,
    q_amax_ptr,
    scale_rows,
    Q_SIZE: tl.constexpr,
    KV_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    launch_pdl: tl.constexpr,
    QUANTIZE_Q: tl.constexpr,
):
    # num_tokens goes on grid-x (max 2**31 - 1); task goes on grid-y.
    # CUDA's grid-y/z are capped at 65535, so putting num_tokens there crashes
    # the launch at max-num-batched-tokens >= 65536 with "invalid argument".
    # int64: q_in_stride can be ~24K (128 heads × 192) and overflows int32
    # past num_tokens ~87K under large chunked prefill.
    token_idx = tl.program_id(0).to(tl.int64)
    pid_task = tl.program_id(1)

    if pid_task == 0:
        SIZE = Q_SIZE
        row_in = q_ptr + token_idx * q_in_stride
        weight_ptr = q_weight_ptr
        row_out = q_out_ptr + token_idx * q_out_stride
    else:
        SIZE = KV_SIZE
        row_in = kv_ptr + token_idx * kv_in_stride
        weight_ptr = kv_weight_ptr
        row_out = kv_out_ptr + token_idx * kv_out_stride

    # RMSNorm in fp32 throughout — matches csrc/layernorm_kernels.cu's
    # `(scalar_t)(x * s_variance * w)` and DeepseekV4's compressor kernel, which
    # keep x, rrms, and w all in fp32 and perform a single cast at store.
    block = tl.arange(0, BLOCK_SIZE)
    mask = block < SIZE
    # The weight load does not depend on the producer's output, so issue it
    # before the PDL wait: gamma streams in while the producer finishes,
    # leaving a single dependent global round trip (x) after the wait.
    w = tl.load(weight_ptr + block, mask=mask, other=0.0).to(tl.float32)

    if launch_pdl:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()

    x = tl.load(row_in + block, mask=mask, other=0.0).to(tl.float32)
    variance = tl.sum(x * x, axis=0) / SIZE
    rrms = tl.rsqrt(variance + eps)
    y = (x * rrms * w).to(row_out.dtype.element_ty)
    tl.store(row_out + block, y, mask=mask)
    if QUANTIZE_Q and pid_task == 0:
        rounded = tl.where(mask, y.to(tl.float32), 0.0)
        tl.store(q_amax_ptr + token_idx, tl.max(tl.abs(rounded), axis=0))
        groups = tl.reshape(rounded, (BLOCK_SIZE // 128, 128))
        amax = tl.maximum(tl.max(tl.abs(groups), axis=1), 1e-4)
        bits = (amax * (1.0 / 448.0)).to(tl.int32, bitcast=True)
        exponent = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(tl.int32)
        scale = (exponent << 23).to(tl.float32, bitcast=True)
        quantized = tl.reshape(
            tl.clamp(groups / scale[:, None], -448.0, 448.0), (BLOCK_SIZE,)
        )
        tl.store(q_fp8_ptr + token_idx * Q_SIZE + block, quantized, mask=mask)
        packed = tl.sum(
            tl.reshape(exponent, (BLOCK_SIZE // 512, 4))
            << (tl.arange(0, 4)[None, :] * 8),
            axis=1,
        )
        packs = tl.arange(0, BLOCK_SIZE // 512)
        tl.store(
            q_scales_ptr + packs * scale_rows + token_idx, packed, packs < Q_SIZE // 512
        )
        num_tokens = tl.num_programs(0)
        if token_idx == num_tokens - 1:
            pad_offsets = num_tokens + tl.arange(0, 4)
            pad_mask = (packs[:, None] < Q_SIZE // 512) & (
                pad_offsets[None, :] < scale_rows
            )
            tl.store(
                q_scales_ptr + packs[:, None] * scale_rows + pad_offsets[None, :],
                0x7F7F7F7F,
                mask=pad_mask,
            )


def fused_q_kv_rmsnorm(
    q, kv, q_weight, kv_weight, eps, *, packed_output=False, quantize_q=False
):
    if q.ndim != 2 or kv.ndim != 2 or q.shape[0] != kv.shape[0]:
        raise ValueError("MLA Q/KV norms require rank-2 Q/KV with equal token counts")
    for x, weight in ((q, q_weight), (kv, kv_weight)):
        if not x.is_cuda or x.device != q.device or weight.device != q.device:
            raise ValueError("MLA Q/KV norms require CUDA tensors on the same device")
        if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
            raise ValueError("MLA Q/KV norms require BF16 tensors")
        if x.stride(-1) != 1 or not weight.is_contiguous():
            raise ValueError("MLA Q/KV norms require contiguous features and weights")
        if weight.ndim != 1 or weight.numel() != x.shape[1] or x.shape[1] <= 0:
            raise ValueError("MLA norm weight shape does not match input")
    if packed_output:
        packed = q.new_empty((q.shape[0], q.shape[1] + kv.shape[1]))
        q_out, kv_out = packed.split((q.shape[1], kv.shape[1]), dim=-1)
    else:
        q_out = torch.empty(q.shape, device=q.device, dtype=q.dtype)
        kv_out = torch.empty(kv.shape, device=kv.device, dtype=kv.dtype)
    scale_rows = triton.cdiv(q.shape[0], 4) * 4
    if quantize_q:
        if q.shape[1] % 512 or packed_output:
            raise ValueError(
                "Q encoding requires 512-aligned Q and separate Q/KV outputs"
            )
        q_fp8 = q.new_empty(q.shape, dtype=torch.float8_e4m3fn)
        q_scales = q.new_empty((q.shape[1] // 512, scale_rows), dtype=torch.int32)
        q_amax = q.new_empty(q.shape[0], dtype=torch.float32)
    else:
        q_fp8 = q_scales = q_amax = q_out
    if q.shape[0]:
        block = triton.next_power_of_2(max(q.shape[1], kv.shape[1]))
        _fused_q_kv_rmsnorm_kernel[(q.shape[0], 2)](
            q,
            q_out,
            q_weight,
            q.stride(0),
            q_out.stride(0),
            kv,
            kv_out,
            kv_weight,
            kv.stride(0),
            kv_out.stride(0),
            eps,
            q_fp8,
            q_scales,
            q_amax,
            scale_rows,
            Q_SIZE=q.shape[1],
            KV_SIZE=kv.shape[1],
            BLOCK_SIZE=block,
            launch_pdl=supports_pdl(q.device.index),
            QUANTIZE_Q=quantize_q,
            num_warps=8 if block >= 2048 else 4,
        )
    if quantize_q:
        return q_out, kv_out, (q_fp8, q_scales.T[: q.shape[0]]), q_amax
    return packed if packed_output else (q_out, kv_out)


@triton.jit
def _rounded_add_rmsnorm_kernel(
    Hidden,
    Delta,
    Weight,
    Residual,
    Output,
    WIDTH: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    offsets = row * WIDTH + cols
    active = cols < WIDTH
    hidden = tl.load(Hidden + offsets, active, other=0).to(tl.float32)
    delta = tl.load(Delta + offsets, active, other=0).to(tl.float32)
    residual = (hidden + delta).to(Residual.dtype.element_ty)
    tl.store(Residual + offsets, residual, active)
    x = residual.to(tl.float32)
    weight = tl.load(Weight + cols, active, other=0).to(tl.float32)
    rrms = tl.rsqrt(tl.sum(x * x) / WIDTH + EPS)
    tl.store(Output + offsets, x * rrms * weight, active)


def rounded_add_rmsnorm(hidden, delta, weight, eps):
    """Fuse BF16 residual addition and RMSNorm of the rounded sum."""
    if (
        hidden.ndim != 2
        or delta.shape != hidden.shape
        or weight.ndim != 1
        or weight.numel() != hidden.shape[1]
        or not hidden.is_cuda
        or delta.device != hidden.device
        or weight.device != hidden.device
        or hidden.dtype != torch.bfloat16
        or delta.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or not hidden.is_contiguous()
        or not delta.is_contiguous()
        or not weight.is_contiguous()
    ):
        raise ValueError(
            "rounded_add_rmsnorm requires contiguous CUDA BF16 tensors with matching shapes"
        )
    residual, output = torch.empty_like(hidden), torch.empty_like(hidden)
    if hidden.shape[0]:
        width = hidden.shape[1]
        _rounded_add_rmsnorm_kernel[(hidden.shape[0],)](
            hidden,
            delta,
            weight,
            residual,
            output,
            width,
            eps,
            triton.next_power_of_2(width),
            num_warps=8,
        )
    return residual, output


def _validate_q_kv_norm(q, kv, q_weight, kv_weight):
    if q.ndim != 2 or kv.ndim != 2 or q.shape[0] != kv.shape[0]:
        raise ValueError("K3 MLA norms require rank-2 Q/KV with equal token counts")
    for x, weight in ((q, q_weight), (kv, kv_weight)):
        if not x.is_cuda or x.device != q.device or weight.device != q.device:
            raise ValueError("K3 MLA norms require CUDA tensors on the same device")
        if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
            raise ValueError("K3 MLA norms require BF16 tensors")
        if x.stride(-1) != 1 or not weight.is_contiguous():
            raise ValueError("K3 MLA norms require contiguous features and weights")
        if weight.ndim != 1 or weight.numel() != x.shape[1] or x.shape[1] <= 0:
            raise ValueError("K3 MLA norm weight shape does not match input")


@triton.jit(do_not_specialize=["N"])
def _grouped_mla_norm_kernel(
    Q,
    KV,
    QW,
    KVW,
    QO,
    KVO,
    SUFFIX,
    Q_BIAS,
    N,
    QS: tl.constexpr,
    KVS: tl.constexpr,
    KVOS: tl.constexpr,
    SS: tl.constexpr,
    SUFFIX_DIM: tl.constexpr,
    QSIZE: tl.constexpr,
    KVSIZE: tl.constexpr,
    Q_EPS: tl.constexpr,
    KV_EPS: tl.constexpr,
    ROWS: tl.constexpr,
    QB: tl.constexpr,
    KVB: tl.constexpr,
    PDL: tl.constexpr,
    Q_LAYER_NORM: tl.constexpr,
    Q_HAS_BIAS: tl.constexpr,
):
    # Each branch keeps its own reduction width and output layout.
    tile = tl.program_id(0)
    if Q_LAYER_NORM:
        # Eight Indexer rows use one warp per row, preserving the original
        # LayerNorm reduction layout (four adjacent features per lane).
        indexer_tiles = tl.cdiv(N, 8)
        first_branch = tile < indexer_tiles
    else:
        first_branch = tl.program_id(1) == 0
    if first_branch:
        if Q_LAYER_NORM:
            q_rows = (tile * 8 + tl.arange(0, 8)).to(tl.int64)
        else:
            q_rows = (tile * ROWS + tl.arange(0, ROWS)).to(tl.int64)
        qc = tl.arange(0, QB)
        qw = tl.load(QW + qc, qc < QSIZE, other=0).to(tl.float32)
        if PDL:
            tl.extra.cuda.gdc_wait()
            tl.extra.cuda.gdc_launch_dependents()
        qx = tl.load(
            Q + q_rows[:, None] * QS + qc[None, :],
            (q_rows[:, None] < N) & (qc[None, :] < QSIZE),
            other=0,
        ).to(tl.float32)
        if Q_LAYER_NORM:
            centered = qx - (tl.sum(qx, 1) / QSIZE)[:, None]
            centered = tl.where(qc[None, :] < QSIZE, centered, 0.0)
            variance = tl.sum(centered * centered, 1) / QSIZE
            rstd = 1 / tl.sqrt(variance + Q_EPS)
            qy = (centered * rstd[:, None]) * qw[None, :]
            if Q_HAS_BIAS:
                bias = tl.load(Q_BIAS + qc, qc < QSIZE, other=0).to(tl.float32)
                qy = qy + bias[None, :]
        else:
            qy = (
                qx * tl.rsqrt(tl.sum(qx * qx, 1) / QSIZE + Q_EPS)[:, None] * qw[None, :]
            )
        tl.store(
            QO + q_rows[:, None] * QSIZE + qc[None, :],
            qy,
            (q_rows[:, None] < N) & (qc[None, :] < QSIZE),
        )
    else:
        if Q_LAYER_NORM:
            tile -= indexer_tiles
        rows = (tile * ROWS + tl.arange(0, ROWS)).to(tl.int64)
        kc = tl.arange(0, KVB)
        kw = tl.load(KVW + kc, kc < KVSIZE, other=0).to(tl.float32)
        if PDL:
            tl.extra.cuda.gdc_wait()
            tl.extra.cuda.gdc_launch_dependents()
        kx = tl.load(
            KV + rows[:, None] * KVS + kc[None, :],
            (rows[:, None] < N) & (kc[None, :] < KVSIZE),
            other=0,
        ).to(tl.float32)
        ky = kx * tl.rsqrt(tl.sum(kx * kx, 1) / KVSIZE + KV_EPS)[:, None] * kw[None, :]
        tl.store(
            KVO + rows[:, None] * KVOS + kc[None, :],
            ky,
            (rows[:, None] < N) & (kc[None, :] < KVSIZE),
        )
        if SUFFIX_DIM:
            sc = tl.arange(0, KVB)
            sv = tl.load(
                SUFFIX + rows[:, None] * SS + sc[None, :],
                (rows[:, None] < N) & (sc[None, :] < SUFFIX_DIM),
                other=0,
            )
            tl.store(
                KVO + rows[:, None] * KVOS + KVSIZE + sc[None, :],
                sv,
                (rows[:, None] < N) & (sc[None, :] < SUFFIX_DIM),
            )


def grouped_q_kv_rmsnorm(q, kv, q_weight, kv_weight, eps, *, kv_suffix=None):
    """Prefill BF16 norm: four rows per CTA, one launch, FP32 then one cast."""
    _validate_q_kv_norm(q, kv, q_weight, kv_weight)
    if kv_suffix is not None and (
        kv_suffix.ndim != 2
        or kv_suffix.shape[0] != q.shape[0]
        or kv_suffix.shape[1] > kv.shape[1]
        or kv_suffix.device != kv.device
        or kv_suffix.dtype != kv.dtype
        or kv_suffix.stride(-1) != 1
    ):
        raise ValueError(
            "KV suffix must have matching BF16 rows, width <= kv width, and contiguous features"
        )
    if q.shape[0] < 128 or (q.shape[1], kv.shape[1]) != (1536, 512):
        # Keep the established short-input reduction and rounding. Packing is
        # fused only into the grouped producer that already owns long Prefill.
        q_out, kv_out = fused_q_kv_rmsnorm(q, kv, q_weight, kv_weight, eps)
        if kv_suffix is not None:
            kv_out = torch.cat((kv_out, kv_suffix), dim=-1)[:, : kv.shape[1]]
        return q_out, kv_out
    q_out = torch.empty(q.shape, device=q.device, dtype=q.dtype)
    suffix_dim = 0 if kv_suffix is None else kv_suffix.shape[1]
    storage = torch.empty(
        (kv.shape[0], kv.shape[1] + suffix_dim), device=kv.device, dtype=kv.dtype
    )
    kv_out = storage[:, : kv.shape[1]]
    if not q.shape[0]:
        return q_out, kv_out
    _grouped_mla_norm_kernel[(triton.cdiv(q.shape[0], 4), 2)](
        q,
        kv,
        q_weight,
        kv_weight,
        q_out,
        kv_out,
        kv if kv_suffix is None else kv_suffix,
        None,
        q.shape[0],
        q.stride(0),
        kv.stride(0),
        storage.stride(0),
        0 if kv_suffix is None else kv_suffix.stride(0),
        suffix_dim,
        q.shape[1],
        kv.shape[1],
        eps,
        eps,
        4,
        triton.next_power_of_2(q.shape[1]),
        triton.next_power_of_2(kv.shape[1]),
        supports_pdl(q.device.index),
        False,
        False,
        num_warps=8,
    )
    return q_out, kv_out


def grouped_indexer_k_sfa_kv_norm(
    key,
    latent,
    suffix,
    key_weight,
    key_bias,
    kv_weight,
    *,
    key_eps,
    kv_eps,
):
    """Normalize natural-order K3.1 projection slices with one launch."""
    if (
        key.ndim != 2
        or latent.ndim != 2
        or (key.shape[1], latent.shape[1]) != (128, 512)
    ):
        raise ValueError(
            "grouped DSA norm requires 128-column Indexer K and 512-column SFA latent"
        )
    rows = key.shape[0]
    if (
        latent.shape[0] != rows
        or suffix.ndim != 2
        or suffix.shape[0] != rows
        or suffix.shape[1] > latent.shape[1]
    ):
        raise ValueError(
            "grouped DSA norm requires matching token rows and a packed KV suffix"
        )
    if not key.is_cuda or any(
        x.device != key.device or x.dtype != torch.bfloat16 or x.stride(-1) != 1
        for x in (key, latent, suffix)
    ):
        raise ValueError(
            "grouped DSA norm requires BF16 CUDA slices with contiguous features"
        )
    affine = [(key_weight, 128), (kv_weight, 512)]
    if key_bias is not None:
        affine.append((key_bias, 128))
    if any(
        x.device != key.device or x.shape != (width,) or not x.is_contiguous()
        for x, width in affine
    ):
        raise ValueError(
            "grouped DSA norm requires matching contiguous affine parameters"
        )

    key_out = torch.empty(key.shape, device=key.device, dtype=key.dtype)
    suffix_width = suffix.shape[1]
    kv_out = torch.empty(
        (rows, 512 + suffix_width), device=key.device, dtype=latent.dtype
    )
    if rows:
        _grouped_mla_norm_kernel[(triton.cdiv(rows, 8) + triton.cdiv(rows, 4),)](
            key,
            latent,
            key_weight,
            kv_weight,
            key_out,
            kv_out,
            suffix,
            key_bias,
            rows,
            key.stride(0),
            latent.stride(0),
            kv_out.stride(0),
            suffix.stride(0),
            suffix_width,
            128,
            512,
            key_eps,
            kv_eps,
            4,
            128,
            512,
            supports_pdl(key.device.index),
            True,
            key_bias is not None,
            num_warps=8,
        )
    latent_out, suffix_out = kv_out.split((512, suffix_width), dim=-1)
    return key_out, latent_out, suffix_out


@triton.jit(do_not_specialize=["N"])
def _independent_q_kv_rmsnorm_kernel(
    X,
    W,
    OUT,
    SUFFIX,
    N,
    WIDTH: tl.constexpr,
    XS: tl.constexpr,
    OS: tl.constexpr,
    SS: tl.constexpr,
    SUFFIX_DIM: tl.constexpr,
    EPS: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK: tl.constexpr,
    PDL: tl.constexpr,
):
    rows = (tl.program_id(0) * ROWS + tl.arange(0, ROWS)).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    weight = tl.load(W + cols, cols < WIDTH, other=0).to(tl.float32)
    if PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    x = tl.load(
        X + rows[:, None] * XS + cols[None, :],
        (rows[:, None] < N) & (cols[None, :] < WIDTH),
        other=0,
    ).to(tl.float32)
    y = x * tl.rsqrt(tl.sum(x * x, 1) / WIDTH + EPS)[:, None] * weight[None, :]
    tl.store(
        OUT + rows[:, None] * OS + cols[None, :],
        y,
        (rows[:, None] < N) & (cols[None, :] < WIDTH),
    )
    if SUFFIX_DIM:
        suffix = tl.load(
            SUFFIX + rows[:, None] * SS + cols[None, :],
            (rows[:, None] < N) & (cols[None, :] < SUFFIX_DIM),
            other=0,
        )
        tl.store(
            OUT + rows[:, None] * OS + WIDTH + cols[None, :],
            suffix,
            (rows[:, None] < N) & (cols[None, :] < SUFFIX_DIM),
        )


def independent_q_kv_rmsnorm(
    x, weight, eps, *, q_width, kv_width, full_rows, suffix=None
):
    """One Q or KV branch using the original full-extent reduction policy."""
    if (
        x.ndim != 2
        or not x.is_cuda
        or x.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or weight.device != x.device
        or weight.shape != (x.shape[1],)
        or not weight.is_contiguous()
        or x.stride(-1) != 1
        or x.shape[1] not in (q_width, kv_width)
        or not 0 <= x.shape[0] <= full_rows
    ):
        raise ValueError(
            "independent MLA norm requires BF16 Q/KV and original full row extent"
        )
    if suffix is not None and (
        suffix.ndim != 2
        or suffix.shape[0] != x.shape[0]
        or suffix.dtype != x.dtype
        or suffix.device != x.device
        or suffix.stride(-1) != 1
        or x.shape[1] != kv_width
        or suffix.shape[1] > kv_width
    ):
        raise ValueError("packed independent KV norm suffix mismatch")
    grouped = full_rows >= 128 and (q_width, kv_width) == (1536, 512)
    rows = 4 if grouped else 1
    block = triton.next_power_of_2(x.shape[1] if grouped else max(q_width, kv_width))
    suffix_width = 0 if suffix is None else suffix.shape[1]
    storage = torch.empty(
        (x.shape[0], x.shape[1] + suffix_width), dtype=x.dtype, device=x.device
    )
    if x.shape[0]:
        _independent_q_kv_rmsnorm_kernel[(triton.cdiv(x.shape[0], rows),)](
            x,
            weight,
            storage,
            x if suffix is None else suffix,
            x.shape[0],
            x.shape[1],
            x.stride(0),
            storage.stride(0),
            0 if suffix is None else suffix.stride(0),
            suffix_width,
            eps,
            rows,
            block,
            supports_pdl(x.device.index),
            num_warps=8 if grouped or block >= 2048 else 4,
        )
    return storage[:, : x.shape[1]]
