from rtp_llm.models_py.utils.arch import is_cuda

if is_cuda():
    from .flashinfer_cutedsl_moe import (
        flashinfer_cutedsl_moe_masked,
        scaled_fp4_grouped_quant,
        silu_and_mul_scaled_fp4_grouped_quant,
    )
    from .fp4_kernel import (
        cutlass_scaled_fp4_mm_wrapper,
        is_fused_nvfp4_quant_available,
        rms_res_norm_scaled_fp4_quant_wrapper,
        scaled_fp4_quant_wrapper,
        silu_and_mul_scaled_fp4_quant_wrapper,
    )
else:
    cutlass_scaled_fp4_mm_wrapper = None
    is_fused_nvfp4_quant_available = None
    rms_res_norm_scaled_fp4_quant_wrapper = None
    scaled_fp4_quant_wrapper = None
    silu_and_mul_scaled_fp4_quant_wrapper = None
    scaled_fp4_grouped_quant = None
    silu_and_mul_scaled_fp4_grouped_quant = None
    flashinfer_cutedsl_moe_masked = None
__all__ = [
    "cutlass_scaled_fp4_mm_wrapper",
    "is_fused_nvfp4_quant_available",
    "rms_res_norm_scaled_fp4_quant_wrapper",
    "scaled_fp4_quant_wrapper",
    "silu_and_mul_scaled_fp4_quant_wrapper",
    "scaled_fp4_grouped_quant",
    "silu_and_mul_scaled_fp4_grouped_quant",
    "flashinfer_cutedsl_moe_masked",
]
