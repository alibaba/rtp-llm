"""Fused FP8 Latent MoE, split-feature router, and SiTU-GLU kernels for ERNIE-5.5."""

from rtp_llm.models_py.modules.ernie55.fused_moe.dp_ep_dispatcher import (
    DpEpDispatchHandle,
    ErnieDpEpDispatcher,
)
from rtp_llm.models_py.modules.ernie55.fused_moe.latent_moe_fp8 import (
    ErnieFusedLatentMoe,
)
from rtp_llm.models_py.modules.ernie55.fused_moe.nvfp4_moe import (
    ErnieNvfp4RoutedMoERunner,
    dequantize_nvfp4_weight,
    quantize_dequantize_activation_nvfp4,
)
from rtp_llm.models_py.modules.ernie55.fused_moe.router_ops import (
    ErnieFusedSplitFeatureRouter,
    fused_split_feature_route_from_logits,
    fused_split_feature_scores,
    fused_topk_gather_norm_rho,
)
from rtp_llm.models_py.modules.ernie55.fused_moe.situ_quant_triton import (
    allocate_contiguous_fp8_scale,
    allocate_masked_fp8_scale,
    fp8_group_quant_1x128,
    fused_rmsnorm_fp8_quant_1x128,
    fused_situ_glu_fp8_quant,
    fused_situ_glu_prob_fp8_quant_contiguous,
    fused_situ_glu_prob_fp8_quant_masked,
)

__all__ = [
    "DpEpDispatchHandle",
    "ErnieDpEpDispatcher",
    "ErnieFusedLatentMoe",
    "ErnieFusedSplitFeatureRouter",
    "ErnieNvfp4RoutedMoERunner",
    "allocate_contiguous_fp8_scale",
    "allocate_masked_fp8_scale",
    "fp8_group_quant_1x128",
    "fused_rmsnorm_fp8_quant_1x128",
    "fused_situ_glu_fp8_quant",
    "fused_situ_glu_prob_fp8_quant_contiguous",
    "fused_situ_glu_prob_fp8_quant_masked",
    "fused_split_feature_route_from_logits",
    "fused_split_feature_scores",
    "fused_topk_gather_norm_rho",
    "dequantize_nvfp4_weight",
    "quantize_dequantize_activation_nvfp4",
]
