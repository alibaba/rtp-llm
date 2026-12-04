"""Fused Triton kernels for ERNIE-5.5 FP32/BF16 residual-stream mHC, norms, embed expand, MTP, and MultiMax."""

from rtp_llm.models_py.modules.ernie55.hc_kernels.mhc_triton import (
    cast_f32_to_bf16_triton,
    ernie_embed_stream_expand,
    ernie_mhc_head_rmsnorm,
    ernie_mhc_post,
    ernie_mhc_post_pre_rmsnorm,
    ernie_mhc_pre_rmsnorm,
    ernie_mtp_broadcast_add,
    ernie_mtp_embed_enorm_fp8_quant,
    ernie_multimax,
    pack_ernie_hc_alpha,
    pack_ernie_hc_mapping_bmm,
    pack_ernie_hc_ozaki,
)

__all__ = [
    "pack_ernie_hc_alpha",
    "pack_ernie_hc_ozaki",
    "pack_ernie_hc_mapping_bmm",
    "ernie_mhc_pre_rmsnorm",
    "ernie_mhc_post",
    "ernie_mhc_post_pre_rmsnorm",
    "ernie_mhc_head_rmsnorm",
    "ernie_embed_stream_expand",
    "ernie_mtp_embed_enorm_fp8_quant",
    "ernie_mtp_broadcast_add",
    "ernie_multimax",
    "cast_f32_to_bf16_triton",
]
