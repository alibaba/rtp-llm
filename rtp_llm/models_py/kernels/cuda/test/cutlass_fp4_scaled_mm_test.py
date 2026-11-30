import sys

import pytest
import torch
import torch.nn.functional as F
from flashinfer import fp4_quantize
from rtp_llm.models_py.kernels.cuda.fp4_kernel import (
    cutlass_scaled_fp4_mm_wrapper,
    is_fused_nvfp4_quant_available,
    rms_res_norm_scaled_fp4_quant_wrapper,
    scaled_fp4_quant_wrapper,
    silu_and_mul_scaled_fp4_quant_wrapper,
)
from rtp_llm.models_py.kernels.cuda.fp4_kernel.fp4_kernel import (
    apply_hadamard_16,
    hadamard_16_matrix,
)

skip_condition = torch.cuda.get_device_capability() < (10, 0)

DTYPES = [torch.float16, torch.bfloat16]
# m, n, k
SHAPES = [(128, 128, 64), (128, 128, 128), (256, 128, 64), (128, 256, 128)]
PAD_SHAPES = [(150, 128, 64), (128, 128, 96)]
SHAPES.extend(PAD_SHAPES)

FLOAT4_E2M1_MAX = 6.0
FLOAT8_E4M3_MAX = torch.finfo(torch.float8_e4m3fn).max

kE2M1ToFloatArray = [
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
]


def e2m1_to_fp32(int4_value):
    signBit = int4_value & 0x8
    int4_absValue = int4_value & 0x7
    float_result = kE2M1ToFloatArray[int4_absValue]
    if signBit:
        float_result = -float_result
    return float_result


def break_fp4_bytes(a, dtype):
    assert a.dtype == torch.uint8
    m, n = a.shape
    lut = torch.tensor(
        kE2M1ToFloatArray + [-x for x in kE2M1ToFloatArray],
        dtype=torch.float32,
        device=a.device,
    )
    # Get upper 4 bits and lower 4 bits
    highHalfByte = ((a & 0xF0) >> 4).to(torch.int64)
    lowHalfByte = (a & 0x0F).to(torch.int64)
    # [0xAB, 0xCD] -> [0xB, 0xA, 0xD, 0xC]
    return torch.stack((lut[lowHalfByte], lut[highHalfByte]), dim=-1).reshape(m, n * 2)


def convert_swizzled_to_linear(a_sf_swizzled: torch.Tensor, m, k, block_size):
    sf_m, sf_k = a_sf_swizzled.shape
    m_tiles = (m + 128 - 1) // 128
    f = block_size * 4
    k_tiles = (k + f - 1) // f
    tmp = torch.reshape(a_sf_swizzled, (1, m_tiles, k_tiles, 32, 4, 4))
    tmp = torch.permute(tmp, (0, 1, 4, 3, 2, 5))
    out = tmp.reshape(m_tiles * 128, k_tiles * f // block_size)
    return out[0:m, 0 : k // block_size]


def adapt_fp4_quantize_scale(sf: torch.Tensor, m: int, k: int) -> torch.Tensor:
    """
    Adapt fp4_quantize output scale factors to cutlass_scaled_fp4_mm expected format.
    
    Args:
        sf: Scale factors from fp4_quantize, shape (-1, k // 16), dtype uint8
            In swizzled layout, this is already padded to (rounded_m, rounded_k) internally
        m: Original tensor height
        k: Original tensor width (before packing)
    
    Returns:
        Adapted scale factors, shape (rounded_m, rounded_k), dtype float8_e4m3fn
    """
    block_size = 16
    rounded_m = ((m + 128 - 1) // 128) * 128
    scale_k = k // block_size
    rounded_k = ((scale_k + 4 - 1) // 4) * 4
    
    # fp4_quantize with swizzled layout returns scale as (-1, k // 16)
    # The first dimension is already rounded_m for swizzled layout
    # Convert uint8 to float8_e4m3fn first
    sf_fp8 = sf.view(torch.float8_e4m3fn)
    
    # Reshape to ensure correct dimensions
    if sf_fp8.dim() == 1:
        # If flat, reshape to (rounded_m, rounded_k) for swizzled layout
        sf_fp8 = sf_fp8.reshape(rounded_m, rounded_k)
    elif sf_fp8.dim() == 2:
        current_m, current_k = sf_fp8.shape
        # If shape is (m, k // 16), pad to (rounded_m, rounded_k)
        if current_m < rounded_m or current_k < rounded_k:
            sf_padded = torch.zeros(
                (rounded_m, rounded_k), 
                dtype=sf_fp8.dtype, 
                device=sf_fp8.device
            )
            sf_padded[:current_m, :current_k] = sf_fp8
            return sf_padded
        else:
            # Already correct size, return as is
            return sf_fp8[:rounded_m, :rounded_k]
    
    return sf_fp8


def dequantize_to_dtype(
    tensor_fp4, tensor_sf, global_scale, dtype, device, block_size=16
):
    """Dequantize the fp4 tensor back to high precision."""
    # Two fp4 values are packed into one uint8.
    assert tensor_fp4.dtype == torch.uint8
    m, packed_k = tensor_fp4.shape
    k = packed_k * 2
    tensor_f32 = break_fp4_bytes(tensor_fp4, dtype)
    tensor_f32 = tensor_f32.reshape(m, k // block_size, block_size)
    tensor_sf = tensor_sf.view(torch.float8_e4m3fn)
    tensor_sf = convert_swizzled_to_linear(tensor_sf, m, k, block_size)
    tensor_sf_dtype = tensor_sf.to(torch.float32) / global_scale

    # scale the tensor
    out = (tensor_f32 * tensor_sf_dtype.unsqueeze(-1)).reshape(m, k)
    return out


def get_ref_results(
    a_fp4,
    b_fp4,
    a_sf,
    b_sf,
    a_global_scale,
    b_global_scale,
    m,
    n,
    dtype,
    block_size,
    device,
):
    _, m_k = a_fp4.shape
    _, n_k = b_fp4.shape
    assert m_k == n_k
    a_in_dtype = dequantize_to_dtype(
        a_fp4, a_sf, a_global_scale, dtype=dtype, device=device, block_size=block_size
    )
    b_in_dtype = dequantize_to_dtype(
        b_fp4, b_sf, b_global_scale, dtype=dtype, device=device, block_size=block_size
    )
    return torch.matmul(a_in_dtype, b_in_dtype.t())


@pytest.mark.skipif(
    skip_condition, reason="Nvfp4 Requires compute capability of 10 or above."
)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", SHAPES)
@torch.inference_mode()
def test_nvfp4_gemm(
    dtype: torch.dtype,
    shape: tuple[int, int],
) -> None:
    m, n, packed_k = shape
    k = packed_k * 2
    block_size = 16
    a_dtype = torch.randn((m, k), dtype=dtype, device="cuda")
    b_dtype = torch.randn((n, k), dtype=dtype, device="cuda")

    a_global_scale = (
        (FLOAT8_E4M3_MAX * FLOAT4_E2M1_MAX) / torch.amax(a_dtype.flatten(), dim=-1)
    ).to(torch.float32)
    b_global_scale = (
        (FLOAT8_E4M3_MAX * FLOAT4_E2M1_MAX) / torch.amax(b_dtype.flatten(), dim=-1)
    ).to(torch.float32)
    alpha = 1.0 / (a_global_scale * b_global_scale)
    a_fp4, a_scale_interleaved = scaled_fp4_quant_wrapper(a_dtype, a_global_scale)
    b_fp4, b_scale_interleaved = scaled_fp4_quant_wrapper(b_dtype, b_global_scale)
    # # Use flashinfer's fp4_quantize instead of scaled_fp4_quant
    # a_fp4, a_sf = fp4_quantize(
    #     a_dtype,
    #     a_global_scale,
    #     sf_vec_size=16,
    #     sf_use_ue8m0=False,
    #     is_sf_swizzled_layout=True,
    #     is_sf_8x4_layout=False,
    # )
    # b_fp4, b_sf = fp4_quantize(
    #     b_dtype,
    #     b_global_scale,
    #     sf_vec_size=16,
    #     sf_use_ue8m0=False,
    #     is_sf_swizzled_layout=True,
    #     is_sf_8x4_layout=False,
    # )
    # # Adapt scale factors to cutlass_scaled_fp4_mm expected format
    # a_scale_interleaved = adapt_fp4_quantize_scale(a_sf, m, k)
    # b_scale_interleaved = adapt_fp4_quantize_scale(b_sf, n, k)

    expected_out = get_ref_results(
        a_fp4,
        b_fp4,
        a_scale_interleaved,
        b_scale_interleaved,
        a_global_scale,
        b_global_scale,
        m,
        n,
        dtype,
        block_size,
        "cuda",
    ).to(dtype=dtype)
    out = cutlass_scaled_fp4_mm_wrapper(
        a_fp4, b_fp4, a_scale_interleaved, b_scale_interleaved, alpha, dtype
    )

    print(out)
    print(expected_out)
    torch.testing.assert_close(out, expected_out, atol=1e-1, rtol=1e-1)


def _unswizzle_nvfp4_scales(
    a_sf_swizzled: torch.Tensor, m: int, k: int, block_size: int = 16
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `(valid_scales [m, k // block_size], full_padded_scales)`."""
    if m == 0:
        return (
            torch.empty(
                (0, k // block_size),
                dtype=a_sf_swizzled.dtype,
                device=a_sf_swizzled.device,
            ),
            a_sf_swizzled,
        )
    m_tiles = (m + 127) // 128
    scale_k = k // block_size
    k_tiles = (scale_k + 3) // 4
    tmp = torch.reshape(
        a_sf_swizzled.view(torch.uint8), (1, m_tiles, k_tiles, 32, 4, 4)
    )
    unswizzled = (
        torch.permute(tmp, (0, 1, 4, 3, 2, 5))
        .reshape(m_tiles * 128, k_tiles * 4)
        .view(torch.float8_e4m3fn)
    )
    return unswizzled[:m, :scale_k], unswizzled


def _assert_nvfp4_padding_zero(
    sf_swizzled: torch.Tensor, m: int, k: int, block_size: int = 16
) -> None:
    if m == 0:
        return
    _, unswizzled = _unswizzle_nvfp4_scales(sf_swizzled, m, k, block_size)
    u8 = unswizzled.view(torch.uint8)
    scale_k = k // block_size
    if m < u8.shape[0]:
        assert (
            int(u8[m:, :].sum().item()) == 0
        ), "Non-zero row padding in swizzled NVFP4 scales"
    if scale_k < u8.shape[1]:
        assert (
            int(u8[:, scale_k:].sum().item()) == 0
        ), "Non-zero col padding in swizzled NVFP4 scales"


@pytest.mark.skipif(
    skip_condition, reason="Nvfp4 Requires compute capability of 10 or above."
)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    "m,k",
    [
        (0, 64),
        (1, 16),
        (1, 48),
        (1, 3584),
        (7, 96),
        (127, 128),
        (128, 256),
        (129, 5120),
        (32, 17408),
    ],
)
@torch.inference_mode()
def test_silu_and_mul_scaled_fp4_quant_parity(
    dtype: torch.dtype, m: int, k: int
) -> None:
    assert (
        is_fused_nvfp4_quant_available()
    ), "fused NVFP4 quant op must be built on SM100+"
    torch.manual_seed(1234 + m + k)
    gate_up = torch.randn((m, 2 * k), dtype=dtype, device="cuda") * 0.5
    if m > 0:
        gate, up = gate_up.split(k, dim=-1)
        act_ref = (F.silu(gate.float()) * up.float()).to(dtype)
        amax = act_ref.abs().amax().clamp_min(1e-6).float()
    else:
        act_ref = torch.empty((0, k), dtype=dtype, device="cuda")
        amax = torch.tensor(1.0, dtype=torch.float32, device="cuda")
    global_scale = (
        ((FLOAT8_E4M3_MAX * FLOAT4_E2M1_MAX) / amax).reshape(1).to(torch.float32)
    )

    fused_fp4, fused_sf = silu_and_mul_scaled_fp4_quant_wrapper(gate_up, global_scale)

    padded_m = (m + 127) // 128 * 128
    padded_scale_k = ((k // 16) + 3) // 4 * 4
    assert fused_fp4.shape == (m, k // 2)
    assert fused_fp4.dtype == torch.uint8
    assert fused_sf.shape == (padded_m, padded_scale_k)
    assert fused_sf.dtype == torch.float8_e4m3fn
    _assert_nvfp4_padding_zero(fused_sf, m, k)

    if m == 0:
        return

    ref_fp4, ref_sf = scaled_fp4_quant_wrapper(act_ref, global_scale)
    fused_valid_sf, _ = _unswizzle_nvfp4_scales(fused_sf, m, k)
    ref_valid_sf, _ = _unswizzle_nvfp4_scales(ref_sf, m, k)
    torch.testing.assert_close(
        fused_valid_sf.float(), ref_valid_sf.float(), atol=0.0, rtol=1e-3
    )

    # End-to-end CUTLASS NVFP4 GEMM parity against unfused silu_and_mul + scaled_fp4_quant
    n = 128
    b_dtype = torch.randn((n, k), dtype=dtype, device="cuda") * 0.2
    b_gs = (
        ((FLOAT8_E4M3_MAX * FLOAT4_E2M1_MAX) / b_dtype.abs().amax().clamp_min(1e-6))
        .reshape(1)
        .to(torch.float32)
    )
    b_fp4, b_sf = scaled_fp4_quant_wrapper(b_dtype, b_gs)
    alpha = (1.0 / (global_scale * b_gs)).to(torch.float32)

    if k % 32 == 0:
        out_fused = cutlass_scaled_fp4_mm_wrapper(
            fused_fp4, b_fp4, fused_sf, b_sf, alpha, dtype
        )
        out_unfused = cutlass_scaled_fp4_mm_wrapper(
            ref_fp4, b_fp4, ref_sf, b_sf, alpha, dtype
        )
        torch.testing.assert_close(out_fused, out_unfused, atol=5e-2, rtol=5e-2)

    # Edge cases: all-zero row and overflow clamp must stay finite.
    edge_gu = torch.zeros((4, 2 * k), dtype=dtype, device="cuda")
    edge_gu[1] = 1e4
    edge_fp4, edge_sf = silu_and_mul_scaled_fp4_quant_wrapper(edge_gu, global_scale)
    assert int(edge_fp4[0].sum().item()) == 0
    edge_valid_sf, _ = _unswizzle_nvfp4_scales(edge_sf, 4, k)
    assert int(edge_valid_sf[0].view(torch.uint8).sum().item()) == 0
    assert torch.isfinite(edge_valid_sf.float()).all()


@pytest.mark.skipif(
    skip_condition, reason="Nvfp4 Requires compute capability of 10 or above."
)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("has_residual", [False, True])
@pytest.mark.parametrize("return_bf16", [False, True])
@pytest.mark.parametrize(
    "m,k",
    [
        (0, 128),
        (1, 16),
        (1, 48),
        (1, 5120),
        (7, 96),
        (127, 256),
        (129, 3584),
        (32, 8192),
        (16, 12288),
    ],
)
@torch.inference_mode()
def test_rms_res_norm_scaled_fp4_quant_parity(
    dtype: torch.dtype, has_residual: bool, return_bf16: bool, m: int, k: int
) -> None:
    assert (
        is_fused_nvfp4_quant_available()
    ), "fused NVFP4 quant op must be built on SM100+"
    torch.manual_seed(4321 + m + k)
    eps = 1e-6
    h = torch.randn((m, k), dtype=dtype, device="cuda") * 0.5
    res = (
        torch.randn((m, k), dtype=dtype, device="cuda") * 0.5 if has_residual else None
    )
    w = (torch.randn((k,), dtype=dtype, device="cuda") * 0.25) + 1.0

    r_f = h.float() + res.float() if res is not None else h.float()
    r_ref = r_f.to(dtype)
    if m > 0:
        rstd = torch.rsqrt(r_f.square().mean(dim=-1, keepdim=True) + eps)
        y_ref = (r_f * rstd * w.float()).to(dtype)
        amax = y_ref.abs().amax().clamp_min(1e-6).float()
    else:
        y_ref = torch.empty((0, k), dtype=dtype, device="cuda")
        amax = torch.tensor(1.0, dtype=torch.float32, device="cuda")
    global_scale = (
        ((FLOAT8_E4M3_MAX * FLOAT4_E2M1_MAX) / amax).reshape(1).to(torch.float32)
    )

    res_arg = res.clone() if res is not None else None
    y_fp4, sf, y_norm, r_out = rms_res_norm_scaled_fp4_quant_wrapper(
        h, res_arg, w, global_scale, eps=eps, return_bf16=return_bf16
    )

    padded_m = (m + 127) // 128 * 128
    padded_scale_k = ((k // 16) + 3) // 4 * 4
    assert y_fp4.shape == (m, k // 2) and y_fp4.dtype == torch.uint8
    assert sf.shape == (padded_m, padded_scale_k) and sf.dtype == torch.float8_e4m3fn
    assert r_out.shape == (m, k) and r_out.dtype == dtype
    if res_arg is not None:
        assert r_out.data_ptr() == res_arg.data_ptr()
    if return_bf16:
        assert y_norm is not None and y_norm.shape == (m, k) and y_norm.dtype == dtype
    else:
        assert y_norm is None
    _assert_nvfp4_padding_zero(sf, m, k)

    if m == 0:
        return

    torch.testing.assert_close(r_out, r_ref, atol=2e-2, rtol=2e-2)
    if return_bf16:
        torch.testing.assert_close(y_norm, y_ref, atol=2e-2, rtol=2e-2)
        # Quantizing the exact same normalized BF16/FP16 tensor must match scale factors closely.
        _, exact_sf = scaled_fp4_quant_wrapper(y_norm, global_scale)
        fused_valid_sf, _ = _unswizzle_nvfp4_scales(sf, m, k)
        exact_valid_sf, _ = _unswizzle_nvfp4_scales(exact_sf, m, k)
        torch.testing.assert_close(
            fused_valid_sf.float(), exact_valid_sf.float(), atol=1e-2, rtol=1e-2
        )

    ref_fp4, ref_sf = scaled_fp4_quant_wrapper(y_ref, global_scale)
    fused_valid_sf, _ = _unswizzle_nvfp4_scales(sf, m, k)
    ref_valid_sf, _ = _unswizzle_nvfp4_scales(ref_sf, m, k)
    sf_rel_mismatch = (
        fused_valid_sf.float() - ref_valid_sf.float()
    ).abs() / ref_valid_sf.float().clamp_min(1e-6)
    assert float((sf_rel_mismatch > 0.15).float().mean().item()) == 0.0
    assert float((sf_rel_mismatch > 1e-2).float().mean().item()) <= 0.05

    if k % 32 == 0:
        n = 128
        b_dtype = torch.randn((n, k), dtype=dtype, device="cuda") * 0.2
        b_gs = (
            ((FLOAT8_E4M3_MAX * FLOAT4_E2M1_MAX) / b_dtype.abs().amax().clamp_min(1e-6))
            .reshape(1)
            .to(torch.float32)
        )
        b_fp4, b_sf = scaled_fp4_quant_wrapper(b_dtype, b_gs)
        alpha = (1.0 / (global_scale * b_gs)).to(torch.float32)
        out_fused = cutlass_scaled_fp4_mm_wrapper(y_fp4, b_fp4, sf, b_sf, alpha, dtype)
        out_unfused = cutlass_scaled_fp4_mm_wrapper(
            ref_fp4, b_fp4, ref_sf, b_sf, alpha, dtype
        )
        torch.testing.assert_close(out_fused, out_unfused, atol=8e-2, rtol=5e-2)


@pytest.mark.skipif(
    skip_condition, reason="Nvfp4 Requires compute capability of 10 or above."
)
@torch.inference_mode()
def test_fused_nvfp4_quant_cuda_graph() -> None:
    torch.manual_seed(99)
    m, k = 32, 5120
    gu = torch.randn((m, 2 * k), dtype=torch.bfloat16, device="cuda")
    h = torch.randn((m, k), dtype=torch.bfloat16, device="cuda")
    res = torch.randn((m, k), dtype=torch.bfloat16, device="cuda")
    w = torch.randn((k,), dtype=torch.bfloat16, device="cuda")
    gs = torch.tensor([1.0], dtype=torch.float32, device="cuda")

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for _ in range(3):
            res_w = res.clone()
            silu_and_mul_scaled_fp4_quant_wrapper(gu, gs)
            rms_res_norm_scaled_fp4_quant_wrapper(
                h, res_w, w, gs, eps=1e-6, return_bf16=True
            )
    stream.synchronize()

    res_cap = res.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        out_s_fp4, out_s_sf = silu_and_mul_scaled_fp4_quant_wrapper(gu, gs)
        out_n_fp4, out_n_sf, out_n_bf16, _ = rms_res_norm_scaled_fp4_quant_wrapper(
            h, res_cap, w, gs, eps=1e-6, return_bf16=True
        )
    stream.synchronize()

    for seed in (101, 202):
        torch.manual_seed(seed)
        gu.copy_(torch.randn((m, 2 * k), dtype=torch.bfloat16, device="cuda"))
        h.copy_(torch.randn((m, k), dtype=torch.bfloat16, device="cuda"))
        res_fresh = torch.randn((m, k), dtype=torch.bfloat16, device="cuda")
        res_cap.copy_(res_fresh)
        graph.replay()
        torch.cuda.synchronize()

        ref_s_fp4, ref_s_sf = silu_and_mul_scaled_fp4_quant_wrapper(gu, gs)
        ref_n_fp4, ref_n_sf, ref_n_bf16, ref_r = rms_res_norm_scaled_fp4_quant_wrapper(
            h, res_fresh, w, gs, eps=1e-6, return_bf16=True
        )
        torch.testing.assert_close(out_s_fp4, ref_s_fp4, atol=0, rtol=0)
        torch.testing.assert_close(
            out_s_sf.view(torch.uint8), ref_s_sf.view(torch.uint8), atol=0, rtol=0
        )
        torch.testing.assert_close(out_n_fp4, ref_n_fp4, atol=0, rtol=0)
        torch.testing.assert_close(
            out_n_sf.view(torch.uint8), ref_n_sf.view(torch.uint8), atol=0, rtol=0
        )
        torch.testing.assert_close(out_n_bf16, ref_n_bf16, atol=0, rtol=0)
        torch.testing.assert_close(res_cap, ref_r, atol=0, rtol=0)


def _dequantize_nvfp4_valid(
    tensor_fp4: torch.Tensor,
    tensor_sf: torch.Tensor,
    global_scale: torch.Tensor,
    dtype: torch.dtype,
    block_size: int = 16,
) -> torch.Tensor:
    """Dequantize NVFP4 tensor for arbitrary k divisible by 16 using valid unswizzled scales."""
    m, packed_k = tensor_fp4.shape
    k = packed_k * 2
    tensor_f32 = break_fp4_bytes(tensor_fp4, dtype).reshape(m, k // block_size, block_size)
    valid_sf, _ = _unswizzle_nvfp4_scales(tensor_sf, m, k, block_size=block_size)
    sf_f32 = valid_sf.to(torch.float32) / global_scale
    return (tensor_f32 * sf_f32.unsqueeze(-1)).reshape(m, k)


@pytest.mark.skipif(
    skip_condition, reason="Nvfp4 Requires compute capability of 10 or above."
)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("m", [1, 8, 64, 512, 4096])
@torch.inference_mode()
def test_nvfp4_hadamard_16_bit_exact_identity(dtype: torch.dtype, m: int) -> None:
    """Verify exact (X H_16)(W H_16)^T == X W^T across M={1,8,64,512,4096} and BF16/Half."""
    assert is_fused_nvfp4_quant_available()
    k = 128
    n = 64
    h16 = hadamard_16_matrix("cuda", torch.float32)
    # Orthogonal involution sanity check
    torch.testing.assert_close(h16 @ h16.T, torch.eye(16, device="cuda"), atol=0, rtol=0)

    # Construct inputs where both X and W and their H_16 transforms are exact in E2M1:
    # A single +/-24.0 entry per 16-element block transforms under H_16 to +/-6.0 in every slot,
    # which is exact in E2M1 with E4M3 block scale = 1.0 (since 6.0 / 6.0 = 1.0) and global scale = 1.0!
    torch.manual_seed(777 + m)
    x_raw = torch.zeros((m, k), dtype=dtype, device="cuda")
    w_raw = torch.zeros((n, k), dtype=dtype, device="cuda")
    slot_x = torch.randint(0, 16, (m, k // 16), device="cuda")
    sign_x = torch.randint(0, 2, (m, k // 16), device="cuda") * 2 - 1
    slot_w = torch.randint(0, 16, (n, k // 16), device="cuda")
    sign_w = torch.randint(0, 2, (n, k // 16), device="cuda") * 2 - 1

    x_blk = x_raw.view(m, k // 16, 16)
    x_blk.scatter_(2, slot_x.unsqueeze(-1), (sign_x * 24.0).to(dtype).unsqueeze(-1))
    w_blk = w_raw.view(n, k // 16, 16)
    w_blk.scatter_(2, slot_w.unsqueeze(-1), (sign_w * 24.0).to(dtype).unsqueeze(-1))

    # Reference exact GEMM X @ W^T (every partial product is +/-576, sum <= 4608: exact in BF16 & FP16)
    ref_gemm = torch.matmul(x_raw.float(), w_raw.float().t()).to(dtype)

    # 1. Test rms_res_norm_scaled_fp4_quant(..., hadamard_16=True)
    # Each 16-block has one +/-24.0 -> mean(x^2) = 576/16 = 36 -> rms = 6.0, so norm_w = 6.0 gives y_norm == x_raw.
    norm_w = torch.full((k,), 6.0, dtype=dtype, device="cuda")
    gs_one = torch.tensor([1.0], dtype=torch.float32, device="cuda")
    x_fp4_h16, x_sf_h16, y_norm, r_out = rms_res_norm_scaled_fp4_quant_wrapper(
        x_raw, None, norm_w, gs_one, eps=0.0, return_bf16=True, hadamard_16=True
    )
    torch.testing.assert_close(y_norm, x_raw, atol=0, rtol=0)
    torch.testing.assert_close(r_out, x_raw, atol=0, rtol=0)

    w_h16 = apply_hadamard_16(w_raw.float()).to(dtype)
    w_fp4_h16, w_sf_h16 = scaled_fp4_quant_wrapper(w_h16, gs_one)
    alpha_one = torch.tensor([1.0], dtype=torch.float32, device="cuda")
    out_norm_h16 = cutlass_scaled_fp4_mm_wrapper(
        x_fp4_h16, w_fp4_h16, x_sf_h16, w_sf_h16, alpha_one, dtype
    )
    torch.testing.assert_close(out_norm_h16, ref_gemm, atol=0, rtol=0)

    # 2. Test silu_and_mul_scaled_fp4_quant(..., hadamard_16=True)
    # gate = 16.0 (sigmoid(16) ~ 1 - 1.1e-7), up = +/-1.5 -> silu(gate)*up == +/-24.0 == x_raw!
    gate = torch.zeros((m, k), dtype=dtype, device="cuda")
    up = torch.zeros((m, k), dtype=dtype, device="cuda")
    gate.view(m, k // 16, 16).scatter_(2, slot_x.unsqueeze(-1), 16.0)
    up.view(m, k // 16, 16).scatter_(
        2, slot_x.unsqueeze(-1), (sign_x * 1.5).to(dtype).unsqueeze(-1)
    )
    gate_up = torch.cat([gate, up], dim=-1)

    s_fp4_h16, s_sf_h16 = silu_and_mul_scaled_fp4_quant_wrapper(
        gate_up, gs_one, hadamard_16=True
    )
    out_silu_h16 = cutlass_scaled_fp4_mm_wrapper(
        s_fp4_h16, w_fp4_h16, s_sf_h16, w_sf_h16, alpha_one, dtype
    )
    torch.testing.assert_close(out_silu_h16, ref_gemm, atol=0, rtol=0)

    dq_silu_h16 = _dequantize_nvfp4_valid(s_fp4_h16, s_sf_h16, gs_one, dtype)
    torch.testing.assert_close(
        dq_silu_h16, apply_hadamard_16(x_raw.float()), atol=1e-2, rtol=1e-3
    )


@pytest.mark.skipif(
    skip_condition, reason="Nvfp4 Requires compute capability of 10 or above."
)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("m,k", [(1, 16), (8, 96), (64, 5120), (512, 17408)])
@torch.inference_mode()
def test_fused_nvfp4_quant_hadamard_16_random_and_cuda_graph(
    dtype: torch.dtype, m: int, k: int
) -> None:
    """Verify H_16 fused quantizer parity on random Gaussian + outlier inputs and CUDA Graph."""
    assert is_fused_nvfp4_quant_available()
    torch.manual_seed(9001 + m + k)
    eps = 1e-6

    gu = torch.randn((m, 2 * k), dtype=dtype, device="cuda") * 0.5
    # Inject spike outliers into gate/up to exercise H_16 outlier suppression
    gu[:, ::16] *= 6.0
    g, u = gu.split(k, dim=-1)
    act_h16_ref = apply_hadamard_16((F.silu(g.float()) * u.float())).to(dtype)
    gs_act = (
        (
            (FLOAT8_E4M3_MAX * FLOAT4_E2M1_MAX)
            / act_h16_ref.abs().amax().clamp_min(1e-6).float()
        )
        .reshape(1)
        .to(torch.float32)
    )
    f_fp4, f_sf = silu_and_mul_scaled_fp4_quant_wrapper(gu, gs_act, hadamard_16=True)
    r_fp4, r_sf = scaled_fp4_quant_wrapper(act_h16_ref, gs_act)
    _assert_nvfp4_padding_zero(f_sf, m, k)

    dq_f = _dequantize_nvfp4_valid(f_fp4, f_sf, gs_act, dtype)
    dq_r = _dequantize_nvfp4_valid(r_fp4, r_sf, gs_act, dtype)
    cos_s = F.cosine_similarity(dq_f.reshape(-1), dq_r.reshape(-1), dim=0).item()
    assert cos_s > 0.999, f"silu H_16 cosine too low: {cos_s}"

    if k <= 8192:
        h = torch.randn((m, k), dtype=dtype, device="cuda") * 0.5
        res = torch.randn((m, k), dtype=dtype, device="cuda") * 0.5
        w = (torch.randn((k,), dtype=dtype, device="cuda") * 0.25) + 1.0
        w[::16] *= 4.0
        r_f = h.float() + res.float()
        rstd = torch.rsqrt(r_f.square().mean(dim=-1, keepdim=True) + eps)
        y_ref = (r_f * rstd * w.float()).to(dtype)
        y_h16_ref = apply_hadamard_16(r_f * rstd * w.float()).to(dtype)
        gs_y = (
            (
                (FLOAT8_E4M3_MAX * FLOAT4_E2M1_MAX)
                / y_h16_ref.abs().amax().clamp_min(1e-6).float()
            )
            .reshape(1)
            .to(torch.float32)
        )
        res_arg = res.clone()
        y_fp4, y_sf, y_bf16, r_out = rms_res_norm_scaled_fp4_quant_wrapper(
            h, res_arg, w, gs_y, eps=eps, return_bf16=True, hadamard_16=True
        )
        torch.testing.assert_close(y_bf16, y_ref, atol=2e-2, rtol=2e-2)
        dq_y = _dequantize_nvfp4_valid(y_fp4, y_sf, gs_y, dtype)
        ry_fp4, ry_sf = scaled_fp4_quant_wrapper(y_h16_ref, gs_y)
        dq_ry = _dequantize_nvfp4_valid(ry_fp4, ry_sf, gs_y, dtype)
        cos_n = F.cosine_similarity(dq_y.reshape(-1), dq_ry.reshape(-1), dim=0).item()
        assert cos_n > 0.999, f"norm H_16 cosine too low: {cos_n}"

    # CUDA Graph replay bit-exactness check with hadamard_16=True
    if m == 64 and k == 5120 and dtype == torch.bfloat16:
        h_g = torch.randn((m, k), dtype=dtype, device="cuda")
        res_g = torch.randn((m, k), dtype=dtype, device="cuda")
        w_g = torch.randn((k,), dtype=dtype, device="cuda") + 1.0
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            for _ in range(3):
                rw = res_g.clone()
                silu_and_mul_scaled_fp4_quant_wrapper(gu, gs_act, hadamard_16=True)
                rms_res_norm_scaled_fp4_quant_wrapper(
                    h_g, rw, w_g, gs_act, eps=eps, return_bf16=True, hadamard_16=True
                )
        stream.synchronize()
        res_cap = res_g.clone()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            g_s_fp4, g_s_sf = silu_and_mul_scaled_fp4_quant_wrapper(
                gu, gs_act, hadamard_16=True
            )
            g_n_fp4, g_n_sf, g_n_bf16, _ = rms_res_norm_scaled_fp4_quant_wrapper(
                h_g,
                res_cap,
                w_g,
                gs_act,
                eps=eps,
                return_bf16=True,
                hadamard_16=True,
            )
        stream.synchronize()
        h_g.copy_(torch.randn((m, k), dtype=dtype, device="cuda"))
        res_fresh = torch.randn((m, k), dtype=dtype, device="cuda")
        res_cap.copy_(res_fresh)
        graph.replay()
        torch.cuda.synchronize()
        ref_s_fp4, ref_s_sf = silu_and_mul_scaled_fp4_quant_wrapper(
            gu, gs_act, hadamard_16=True
        )
        ref_n_fp4, ref_n_sf, ref_n_bf16, _ = rms_res_norm_scaled_fp4_quant_wrapper(
            h_g,
            res_fresh,
            w_g,
            gs_act,
            eps=eps,
            return_bf16=True,
            hadamard_16=True,
        )
        torch.testing.assert_close(g_s_fp4, ref_s_fp4, atol=0, rtol=0)
        torch.testing.assert_close(
            g_s_sf.view(torch.uint8), ref_s_sf.view(torch.uint8), atol=0, rtol=0
        )
        torch.testing.assert_close(g_n_fp4, ref_n_fp4, atol=0, rtol=0)
        torch.testing.assert_close(
            g_n_sf.view(torch.uint8), ref_n_sf.view(torch.uint8), atol=0, rtol=0
        )
        torch.testing.assert_close(g_n_bf16, ref_n_bf16, atol=0, rtol=0)


if __name__ == "__main__":
    # test_nvfp4_gemm(dtype=torch.bfloat16, shape=(128, 128, 64))
    sys.exit(pytest.main([__file__, "-v", "-rs"]))
