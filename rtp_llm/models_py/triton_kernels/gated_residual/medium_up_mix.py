"""SM120 multi-row FP8 HC up projection with BF16 gate/product boundaries."""

import torch
import triton
import triton.language as tl


@triton.jit
def _hc_medium_up_mix(
    A,
    W,
    SA,
    SW,
    NORM,
    Y,
    M: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    FROM_ROW_MAX: tl.constexpr = False,
):
    r = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    packed = tl.arange(0, 4 * BN)
    c = tl.program_id(1) * BN + packed % BN + (packed // BN) * 2560
    k = tl.arange(0, BK)
    acc = tl.zeros((BM, 4 * BN), tl.float32)
    if FROM_ROW_MAX:
        tl.static_assert(M > 0 and (M & (M - 1)) == 0, "M must be a power of two")
        # SiLU already rounded to BF16. Quantize its tiles using the same
        # tensor-wide FP8 scale as the materialized projection input.
        part = tl.arange(0, M)
        input_scale = tl.max(tl.load(SA + part), 0) * (1.0 / 448.0)
        input_scale = tl.where(input_scale < 1.1754943508222875e-38, 0.0, input_scale)
        inverse = tl.div_rn(1.0, tl.maximum(input_scale, 1.0e-9))
    else:
        input_scale = tl.load(SA)
    for block in range(tl.cdiv(320, BK)):
        kk = block * BK + k
        if FROM_ROW_MAX:
            values = (
                tl.load(
                    A + r[:, None] * 320 + kk[None, :],
                    (r[:, None] < M) & (kk[None, :] < 320),
                    other=0,
                ).to(tl.float32)
                * inverse
            )
            values = tl.where(values == values, values, 448.0)
            a = tl.maximum(-448.0, tl.minimum(448.0, values)).to(tl.float8e4nv)
        else:
            a = tl.load(
                A.to(tl.pointer_type(tl.uint8)) + r[:, None] * 320 + kk[None, :],
                (r[:, None] < M) & (kk[None, :] < 320),
                other=0,
            ).to(tl.float8e4nv, bitcast=True)
        w = tl.load(
            W.to(tl.pointer_type(tl.uint8)) + c[None, :] * 320 + kk[:, None],
            (c[None, :] < 10240) & (kk[:, None] < 320),
            other=0,
        ).to(tl.float8e4nv, bitcast=True)
        acc = tl.dot(a, w, acc)
    logits = (acc * (input_scale * tl.load(SW))).to(tl.bfloat16).to(tl.float32)
    gate = (1.0 / (1.0 + tl.exp(-logits))).to(tl.bfloat16).to(tl.float32)
    norm = tl.load(
        NORM + r[:, None] * 10240 + c[None, :],
        (r[:, None] < M) & (c[None, :] < 10240),
        other=0,
    ).to(tl.float32)
    product = (gate * norm).to(tl.bfloat16).to(tl.float32).reshape(BM, 4, BN)
    branches = tl.arange(0, 4)
    output = tl.zeros((BM, BN), tl.float32)
    for branch in tl.static_range(4):
        output += tl.sum(tl.where(branches[None, :, None] == branch, product, 0.0), 1)
    tl.store(
        Y + r[:, None] * 2560 + n[None, :],
        output / 4.0,
        (r[:, None] < M) & (n[None, :] < 2560),
    )


def _run_up_mix(a, weight, input_scale, weight_scale, normed, *, from_row_max=False):
    m = normed.shape[0]
    out = normed.new_empty((m, 2560))
    _hc_medium_up_mix[(triton.cdiv(m, 16), 80)](
        a,
        weight,
        input_scale,
        weight_scale,
        normed,
        out,
        M=m,
        BM=16,
        BN=32,
        BK=64,
        FROM_ROW_MAX=from_row_max,
        num_warps=4,
        num_stages=2,
        enable_fp_fusion=False,
    )
    return out


def run_quantized(a, weight, input_scale, weight_scale, normed):
    return _run_up_mix(a, weight, input_scale, weight_scale, normed)


def run_with_native_injection(normed, inject_weight, down, up_weight, up_scale):
    from rtp_llm.models_py.triton_kernels.gated_residual.down import (
        separate_down_inject_epilogue,
    )

    # Keep the native BF16 projection for 64-row verify. Its final rounding
    # affects greedy output for long-prefix batches.
    injection = torch.nn.functional.linear(normed, inject_weight)
    row_max = down.new_empty((down.shape[0],), dtype=torch.float32)
    mix, gate = separate_down_inject_epilogue(down, injection, row_max=row_max)
    return (
        _run_up_mix(mix, up_weight, row_max, up_scale, normed, from_row_max=True),
        gate,
    )


def supports_medium_up(x, weight, scale, normed, branches):
    return (
        x.is_cuda
        and torch.version.hip is None
        and x.ndim >= 2
        and x.shape[-1] == 320
        and (8 <= x.numel() // 320 <= 32 or x.numel() // 320 == 64)
        and branches == 4
        and x.dtype == torch.bfloat16
        and tuple(weight.shape) == (10240, 320)
        and weight.dtype == torch.float8_e4m3fn
        and scale.dtype == torch.float32
        and scale.numel() == 1
        and normed.shape == (*x.shape[:-1], 10240)
        and normed.dtype == torch.bfloat16
        and x.device == weight.device == scale.device == normed.device
        and all(
            t.is_contiguous() and not t.requires_grad
            for t in (x, weight, scale, normed)
        )
        and torch.cuda.get_device_capability(x.device) == (12, 0)
    )


def try_fp8_hc_medium_up_mix(x, weight, scale, normed, branches):
    if not supports_medium_up(x, weight, scale, normed, branches):
        return None
    from rtp_llm.models_py.kernels.cuda.fp8_input_quant import (
        _quantize_projection_input,
    )

    rows = x.reshape(-1, 320)
    padding = (-rows.shape[0]) % 16
    padded = (
        torch.empty(
            (rows.shape[0] + padding, 320), device=x.device, dtype=torch.float8_e4m3fn
        )
        if padding
        else None
    )
    quantized, input_scale = _quantize_projection_input(
        rows, role="DECODE", output=padded
    )
    return run_quantized(
        quantized, weight, input_scale, scale, normed.reshape(-1, 10240)
    ).reshape(*x.shape[:-1], 2560)
