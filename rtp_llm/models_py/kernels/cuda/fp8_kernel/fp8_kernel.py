import logging
import os
from typing import Optional, Tuple

import torch

from rtp_llm.models_py.kernels.cuda.fp8_kernel.get_best_config import (
    get_cutlass_groupgemm_best_config,
)
from rtp_llm.models_py.kernels.cuda.fp8_quant import (
    _transform_scale_ue8m0 as _fp8_quant_transform_scale_ue8m0,
    align,
    block_quant_dequant,
    ceil_align,
    ceil_div,
    ceil_to_ue8m0,
    create_per_token_group_quant_fp8_output_scale,
    fp8_dtype,
    fp8_max,
    fp8_min,
    per_block_cast_to_fp8,
    quant_weight_ue8m0,
    quant_weight_ue8m0_packed,
    requant_weight_ue8m0,
    scaled_fp8_per_tensor_quant as _fp8_quant_scaled_fp8_per_tensor_quant,
)
from rtp_llm.models_py.utils.arch import is_cuda

fp8_grouped_gemm_ptpc = None

if is_cuda():
    try:
        from rtp_kernel.fp8_group_gemm import fp8_grouped_gemm_ptpc
    except ImportError:
        logging.warning("rtp_kernel is unavailable; FP8 CUTLASS MoE is disabled")

    from rtp_llm.ops.compute_ops import (
        per_tensor_quant_fp8,
        per_token_group_quant_fp8,
        per_token_group_quant_fp8_v2,
        per_token_quant_fp8,
    )
else:
    logging.info("skip import fp8 quant from rtp_llm_ops for non cuda platform")

logger = logging.getLogger(__name__)
finfo = torch.finfo(fp8_dtype)


# NOTE copy and modified from DeepGEMM
def _transform_scale_ue8m0(sf, mn):
    expected_rows = ceil_div(mn, 128)
    if sf.dim() < 2 or sf.shape[-2] != expected_rows:
        raise ValueError(
            f"expected 128-row block scales with {expected_rows} rows, got {tuple(sf.shape)}"
        )
    # Exponent-only UE8M0 values are exactly representable in float32.
    # DeepGEMM's layout conversion accepts float scales before packing.
    if sf.dtype == getattr(torch, "float8_e8m0fnu", None):
        sf = sf.float()
    return _fp8_quant_transform_scale_ue8m0(sf, mn)


def can_use_per_token_group_quant_v3(x: torch.Tensor, eps: float = 1e-10) -> bool:
    """Metadata-only automatic dispatch; finite input is a caller precondition.

    v3 has no runtime epsilon parameter. These epsilon values are hidden by
    the legacy scale floor, so the specialized result is identical to v1.
    """
    return (
        0.0 <= eps <= 1e-10
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and x.ndim == 2
        and x.shape[0] > 0
        and x.shape[1] > 0
        and x.shape[1] % 128 == 0
        and x.is_contiguous()
        and x.data_ptr() % 16 == 0
    )


def sgl_per_token_group_quant_fp8_v3(x: torch.Tensor):
    """Quantize finite BF16 [M,K] to E4M3 and packed UE8M0, K % 128 == 0.

    Scales follow legacy's 1e-10 floor and have shape [M,K/128], dtype
    int32 and column-major TMA-aligned storage. v2's tiny-value scale policy
    is different. Masked and fused-activation inputs use their existing APIs.
    Input storage must be 16-byte aligned (normal PyTorch allocations are).
    Finiteness is a caller precondition, avoiding a synchronizing GPU scan.
    """
    if x.ndim != 2 or x.shape[1] == 0 or x.shape[1] % 128:
        raise ValueError("v3 requires [M,K], K a positive multiple of 128")
    from librtp_compute_ops import rtp_llm_ops

    m, k = x.shape
    q = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    scales = torch.empty(
        (k // 128, (m + 3) // 4 * 4), device=x.device, dtype=torch.int32
    ).T[:m]
    rtp_llm_ops.per_token_group_quant_fp8_v3(x, q, scales)
    return q, scales


def sgl_per_token_group_quant_fp8(
    x: torch.Tensor,
    group_size: int,
    eps: float = 1e-10,
    column_major_scales: bool = False,
    scale_tma_aligned: bool = False,
    scale_ue8m0: bool = False,
    fuse_silu_and_mul: bool = False,
    masked_m: Optional[torch.Tensor] = None,
    preserve_silu_mul_rounding: bool = False,
):
    assert (
        x.shape[-1] % group_size == 0
    ), "the last dimension of `x` cannot be divisible by `group_size`"
    assert x.is_contiguous(), "`x` is not contiguous"
    if preserve_silu_mul_rounding:
        if not (
            fuse_silu_and_mul
            and masked_m is None
            and x.dim() == 2
            and x.dtype == torch.bfloat16
            and group_size == 128
            and x.shape[-1] % 1024 == 0
            and column_major_scales
            and scale_tma_aligned
            and scale_ue8m0
        ):
            raise ValueError(
                "Dense SiLU quant requires BF16 [tokens, 2 * hidden], hidden divisible by 512, group 128, "
                "unmasked input, and TMA-aligned column-major UE8M0 scales"
            )

    quant_kernel = os.environ.get("DSV4_FP8_QUANT_KERNEL", "auto").strip().lower()
    if quant_kernel not in ("auto", "legacy", "v2"):
        raise ValueError(f"Unknown DSV4_FP8_QUANT_KERNEL: {quant_kernel!r}")
    # V4.1 dense group32 always uses legacy numerical rules. Matrix size
    # must not change a group's Q/S. Other layouts/masked/fused APIs retain
    # their existing dispatch, as do explicit legacy and v2 overrides.
    auto_legacy = (
        quant_kernel == "auto"
        and x.ndim == 2
        and group_size == 32
        and scale_ue8m0
        and not fuse_silu_and_mul
        and masked_m is None
    )
    if auto_legacy:
        assert column_major_scales and scale_tma_aligned
        if can_use_per_token_group_quant_v3(x, eps):
            return sgl_per_token_group_quant_fp8_v3(x)

    out_shape = (*x.shape[:-1], x.shape[-1] // (2 if fuse_silu_and_mul else 1))
    x_q = torch.empty(out_shape, device=x.device, dtype=fp8_dtype)
    x_s = create_per_token_group_quant_fp8_output_scale(
        x_shape=out_shape,
        device=x.device,
        group_size=group_size,
        column_major_scales=column_major_scales,
        scale_tma_aligned=scale_tma_aligned,
        scale_ue8m0=scale_ue8m0,
    )
    if x.shape[0] > 0:

        def can_use_v2() -> bool:
            if group_size not in (16, 32, 64, 128):
                return False
            if masked_m is not None and not fuse_silu_and_mul:
                return False
            return True

        def should_auto_use_v2() -> bool:
            if not can_use_v2():
                return False
            if masked_m is not None or fuse_silu_and_mul:
                return True
            # Microbench on the target 16..64K token sweep shows v2 wins
            # consistently once the quantized matrix has at least ~4M elements.
            return x.numel() >= 4 * 1024 * 1024

        # The legacy kernel cannot consume fused or masked output geometry.
        # A caller's rounding contract takes precedence over the kernel override.
        if preserve_silu_mul_rounding or fuse_silu_and_mul or masked_m is not None:
            per_token_group_quant_fp8_v2(
                x,
                x_q,
                x_s,
                group_size,
                eps,
                fp8_min,
                fp8_max,
                scale_ue8m0,
                fuse_silu_and_mul,
                masked_m,
                preserve_silu_mul_rounding=preserve_silu_mul_rounding,
            )
        elif quant_kernel == "legacy" or auto_legacy:
            per_token_group_quant_fp8(
                x, x_q, x_s, group_size, eps, fp8_min, fp8_max, scale_ue8m0
            )
        elif quant_kernel == "v2":
            per_token_group_quant_fp8_v2(
                x,
                x_q,
                x_s,
                group_size,
                eps,
                fp8_min,
                fp8_max,
                scale_ue8m0,
                fuse_silu_and_mul,
                masked_m,
                preserve_silu_mul_rounding=preserve_silu_mul_rounding,
            )
        elif should_auto_use_v2():
            per_token_group_quant_fp8_v2(
                x,
                x_q,
                x_s,
                group_size,
                eps,
                fp8_min,
                fp8_max,
                scale_ue8m0,
                fuse_silu_and_mul,
                masked_m,
            )
        elif masked_m is not None:
            per_token_group_quant_fp8_v2(
                x,
                x_q,
                x_s,
                group_size,
                eps,
                fp8_min,
                fp8_max,
                scale_ue8m0,
                fuse_silu_and_mul,
                masked_m,
            )
        else:
            per_token_group_quant_fp8(
                x, x_q, x_s, group_size, eps, fp8_min, fp8_max, scale_ue8m0
            )
    return x_q, x_s


def scaled_fp8_per_tensor_quant(
    input: torch.Tensor,
    scale: Optional[torch.Tensor] = None,
    output: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if output is None or output.shape == input.shape:
        return _fp8_quant_scaled_fp8_per_tensor_quant(input, scale=scale, output=output)

    # Padded GEMM outputs share the single native kernel launch so trailing rows are zeroed.
    assert input.ndim == 2
    assert output.dtype == torch.float8_e4m3fn
    if scale is None:
        scale = torch.zeros(1, device=input.device, dtype=torch.float32)
        per_tensor_quant_fp8(input, output, scale, False)
    else:
        assert scale.numel() == 1, f"{scale.shape}"
        per_tensor_quant_fp8(input, output, scale, True)
    return output, scale


def scaled_fp8_per_token_quant(
    input: torch.Tensor,
    output: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    scale = torch.zeros(input.size(0), device=input.device, dtype=torch.float32)
    if output is not None:
        assert output.dtype == torch.float8_e4m3fn
    else:
        output = torch.empty(
            input.shape, device=input.device, dtype=torch.float8_e4m3fn
        )

    per_token_quant_fp8(input, output, scale)
    scale = scale.reshape(-1, 1)
    return output, scale


def cutlass_moe_mm_fp8_scaled(
    output,
    aq,
    w,
    aq_scale,
    w_scale,
    expert_offsets,
    problem_sizes,
    a_strides,
    b_strides,
    c_strides,
    per_act_token,
    per_out_ch,
    elements_m,
    swap_ab,
) -> None:

    if fp8_grouped_gemm_ptpc is None:
        raise RuntimeError(
            "FP8 CUTLASS MoE requires the rtp-kernel package, which is not installed"
        )

    assert per_act_token == True
    assert per_out_ch == False

    E, N, _ = w.shape
    M, K = aq.shape
    configs = get_cutlass_groupgemm_best_config(E, N, K)
    if configs:
        # Get the optimal config
        key = min(configs.keys(), key=lambda x: abs(x - elements_m))
        config = configs[min(configs.keys(), key=lambda x: abs(x - elements_m))]
        tile_m, tile_n, tile_k = config["tile_m"], config["tile_n"], config["tile_k"]
        cluster_m, cluster_n, cluster_k = (
            config["cluster_m"],
            config["cluster_n"],
            config["cluster_k"],
        )
        if swap_ab != config["swap_ab"]:
            logging.warning(
                "Using mismatched gemm config swap_ab, potentially causing cutlass groupgemm performance loss."
            )
        fp8_grouped_gemm_ptpc(
            output,
            aq,
            w,
            aq_scale,
            w_scale,
            expert_offsets,
            problem_sizes,
            a_strides,
            b_strides,
            c_strides,
            per_act_token,
            per_out_ch,
            tile_m,
            tile_n,
            tile_k,
            cluster_m,
            cluster_n,
            cluster_k,
            stage_count=0,
            mainloop_sched=0,
            epilogue_sched=0,
            swap_ab=swap_ab,
            profile=True,
        )
    else:
        fp8_grouped_gemm_ptpc(
            output,
            aq,
            w,
            aq_scale,
            w_scale,
            expert_offsets,
            problem_sizes,
            a_strides,
            b_strides,
            c_strides,
            per_act_token,
            per_out_ch,
            tile_m=128,
            tile_n=128,
            tile_k=128,
            cluster_m=1,
            cluster_n=1,
            cluster_k=1,
            stage_count=0,
            mainloop_sched=0,
            epilogue_sched=0,
            swap_ab=swap_ab,
            profile=True,
        )


def get_best_config_swap_ab(
    E: int,
    M: int,
    N: int,
    K: int,
):
    configs = get_cutlass_groupgemm_best_config(E, N, K)
    if configs:
        config = configs[min(configs.keys(), key=lambda x: abs(x - M))]
        return config["swap_ab"]
    else:
        return M <= 64 * E


def per_token_cast_to_fp8(
    x: torch.Tensor, use_ue8m0: bool
) -> Tuple[torch.Tensor, torch.Tensor]:
    assert x.dim() == 2
    m, n = x.shape
    padded_n = align(n, 128)
    x_padded = torch.empty((m, padded_n), dtype=x.dtype, device=x.device).fill_(0)
    x_padded[:, :n] = x
    x_view = x_padded.view(m, -1, 128)
    x_amax = x_view.abs().float().amax(dim=2).view(m, -1).clamp(1e-4)
    sf = x_amax / 448.0
    sf = ceil_to_ue8m0(sf) if use_ue8m0 else sf
    return (x_view * (1.0 / sf.unsqueeze(2))).to(torch.float8_e4m3fn).view(m, padded_n)[
        :, :n
    ].contiguous(), sf
