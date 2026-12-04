"""ERNIE-5.5 sparse attention, FP8 DSA indexer, and fused VHA/gate/H/D Triton kernels."""

from rtp_llm.models_py.modules.ernie55.sparse_attn.d_indexer_attn import (D_SM_SCALE, H_SM_SCALE,
    apply_indexer_half_split_rope_bf16, build_h_window_block_indices, d_absorb_q, d_project_v, ernie_d_fp8_indexer,
    ernie_d_paged_fp8_indexer, ernie_d_sparse_attn, ernie_h_sparse_attn, flashindexer_select_heads_fused,
    flashindexer_select_heads_ref,
)
from rtp_llm.models_py.modules.ernie55.sparse_attn.fused_attn_ops import (
    ErnieAttnStepMeta,
    ErnieCpHCompPlan,
    ErnieFusedDAttention,
    ErnieFusedHAttention,
    allocate_decode_graph_meta,
    build_fused_cp_prefill_meta,
    build_fused_decode_meta,
    build_fused_prefill_meta,
    supports_ernie55_fused_attn,
    update_decode_graph_meta_in_place,
)
from rtp_llm.models_py.modules.ernie55.sparse_attn.vha_gate_triton import (build_vha_matrix, ernie_sigmoid_gate_mul,
    ernie_sigmoid_gate_mul_fp8_quant, ernie_vha_inv_rope, ernie_vha_inv_rope_fp8_quant, is_vha_identity,
)

__all__ = ["H_SM_SCALE", "D_SM_SCALE", "build_vha_matrix", "is_vha_identity", "ernie_vha_inv_rope",
    "ernie_vha_inv_rope_fp8_quant", "ernie_sigmoid_gate_mul", "ernie_sigmoid_gate_mul_fp8_quant",
    "build_h_window_block_indices", "ernie_h_sparse_attn", "d_absorb_q", "d_project_v", "ernie_d_sparse_attn",
    "apply_indexer_half_split_rope_bf16", "ernie_d_fp8_indexer", "ernie_d_paged_fp8_indexer",
    "flashindexer_select_heads_fused", "flashindexer_select_heads_ref", "ErnieAttnStepMeta", "ErnieCpHCompPlan",
    "ErnieFusedHAttention", "ErnieFusedDAttention", "supports_ernie55_fused_attn", "build_fused_cp_prefill_meta",
    "build_fused_prefill_meta", "build_fused_decode_meta", "allocate_decode_graph_meta",
    "update_decode_graph_meta_in_place",
]
