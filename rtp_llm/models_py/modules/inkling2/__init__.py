"""Inkling-2 & Inkling-2-Loop SM103 Blackwell model execution modules."""

from rtp_llm.models_py.modules.inkling2.attention import (
    DEFAULT_D_REL, DEFAULT_HEAD_DIM, DEFAULT_LOG_SCALING_ALPHA, DEFAULT_LOG_SCALING_N_FLOOR,
    DEFAULT_QK_L2_CLIP_THRESHOLD, DEFAULT_REL_EXTENT, DEFAULT_REL_L2_CLIP_THRESHOLD,
    DEFAULT_RMS_NORM_EPS, DEFAULT_SLIDING_WINDOW_SIZE, Inkling2Attention,
    fused_qkrv_prep_and_kv_write, fused_sink_gate_epilogue,
    inkling2_paged_decode_attn, inkling2_paged_prefill_attn,
    select_decode_num_splits, shear_rel_logits, unpack_paged_kv_cache,
)
from rtp_llm.models_py.modules.inkling2.attn_res import (
    DEFAULT_MAX_BLOCKS, BlockAttentionResidual, Inkling2AttnResState,
    MessageAttentionResidual, MessageGate,
    fused_attn_res_rmsnorm, fused_dual_rmsnorm_concat, fused_message_gate, fused_message_gate_mix_rmsnorm,
)
from rtp_llm.models_py.modules.inkling2.moe import (
    Inkling2SparseMoe, dequantize_inkling2_nvfp4,
    swizzle_blackwell_block_scale, unswizzle_blackwell_block_scale,
)
from rtp_llm.models_py.modules.inkling2.mtp_kernels import (
    dflash_block_paged_attn, gather_f_rnn, mix_rmsnorm,
    rmsnorm_neox_rope, scatter_draft_kv, scatter_f_rnn,
)
from rtp_llm.models_py.modules.inkling2.sconv import (
    DYNAMIC_INV_SCALE, PAD_SLOT_ID, SCONV_KERNEL_SIZE, SCONV_STATE_LEN, STATIC_INV_SCALE,
    Inkling2DynamicShortConvolution, Inkling2ShortConvolution, LayerSconvStates,
    convert_dynamic_static_weight, convert_static_conv_weight,
    post_mlp_sconv_residual_update, prepare_sconv_prefill_seq_idx,
    sconv_decode_triton, sconv_prefill_triton, slice_layer_sconv_states,
)

__all__ = [
    "BlockAttentionResidual", "DEFAULT_D_REL", "DEFAULT_HEAD_DIM", "DEFAULT_LOG_SCALING_ALPHA",
    "DEFAULT_LOG_SCALING_N_FLOOR", "DEFAULT_MAX_BLOCKS", "DEFAULT_QK_L2_CLIP_THRESHOLD",
    "DEFAULT_REL_EXTENT", "DEFAULT_REL_L2_CLIP_THRESHOLD", "DEFAULT_RMS_NORM_EPS",
    "DEFAULT_SLIDING_WINDOW_SIZE", "DYNAMIC_INV_SCALE", "Inkling2Attention", "Inkling2AttnResState",
    "Inkling2DynamicShortConvolution", "Inkling2ShortConvolution", "Inkling2SparseMoe",
    "LayerSconvStates", "MessageAttentionResidual", "MessageGate", "PAD_SLOT_ID",
    "SCONV_KERNEL_SIZE", "SCONV_STATE_LEN", "STATIC_INV_SCALE",
    "convert_dynamic_static_weight", "convert_static_conv_weight", "dequantize_inkling2_nvfp4",
    "dflash_block_paged_attn", "fused_attn_res_rmsnorm", "fused_dual_rmsnorm_concat",
    "fused_message_gate", "fused_message_gate_mix_rmsnorm", "fused_qkrv_prep_and_kv_write",
    "fused_sink_gate_epilogue", "gather_f_rnn", "inkling2_paged_decode_attn",
    "inkling2_paged_prefill_attn", "mix_rmsnorm", "post_mlp_sconv_residual_update",
    "prepare_sconv_prefill_seq_idx", "rmsnorm_neox_rope", "scatter_draft_kv", "scatter_f_rnn",
    "sconv_decode_triton", "sconv_prefill_triton", "select_decode_num_splits",
    "shear_rel_logits", "slice_layer_sconv_states", "swizzle_blackwell_block_scale",
    "unpack_paged_kv_cache", "unswizzle_blackwell_block_scale",
]
