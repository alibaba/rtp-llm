"""MoE decode specializations and their kernel support domains."""

import inspect
from dataclasses import dataclass

import torch
import triton.language as tl


def supports_bi_masked_fp8_decode(config) -> bool:
    """SM103 Qwen3.5/3.6 35B expert geometry validated for masked FP8 GEMMs."""
    if (
        getattr(config, "batch_invariant", False) is not True
        or config.ep_size != 1
        or config.tp_size != 1
    ):
        return False
    if (
        config.model_config.model_type != "qwen35_moe"
        or (config.expert_num, config.hidden_size, config.moe_inter_dim, config.moe_k)
        != (256, 2048, 512, 8)
    ):
        return False

    from rtp_llm.models_py.kernels.cuda.deepgemm_wrapper import is_deep_gemm_e8m0_used
    from rtp_llm.models_py.utils.arch import get_sm

    return get_sm() == (10, 3) and is_deep_gemm_e8m0_used()


@dataclass(frozen=True)
class DecodeCapabilities:
    alignment: bool
    tuned_tiles: bool
    small_gemv: bool


def masked_histogram_available() -> bool:
    try:
        return "mask" in inspect.signature(getattr(tl, "histogram", None)).parameters
    except (TypeError, ValueError):
        return False


def decode_capabilities(
    weight,
    top_k: int,
    ep_size: int,
    model_type: str = "",
    *,
    batch_invariant: bool = False,
) -> DecodeCapabilities:
    if not batch_invariant and model_type not in ("qwen4_exp", "qwen4_exp_mtp"):
        return DecodeCapabilities(False, False, False)
    cuda_bf16 = (
        weight.dtype == torch.bfloat16 and weight.is_cuda and torch.version.hip is None
    )
    if batch_invariant:
        # Stable integer route packing produces the same padded indices as
        # the generic alignment. Both expert GEMMs keep their fixed BI tiles.
        experts = weight.shape[0]
        aligned = (
            model_type in ("qwen_3_moe", "qwen35_moe")
            and cuda_bf16
            and 0 < experts <= 512
            and experts & (experts - 1) == 0
            and 0 < top_k <= 10
            and masked_histogram_available()
        )
        return DecodeCapabilities(aligned, False, False)
    alignment = (
        cuda_bf16
        and weight.shape[0] == 512
        and top_k == 10
        and masked_histogram_available()
    )
    tuned = (
        cuda_bf16
        and tuple(weight.shape) == (512, 160, 2560)
        and top_k == 10
        and torch.cuda.get_device_capability(weight.device) == (12, 0)
    )
    return DecodeCapabilities(alignment, tuned, tuned and ep_size == 1)
