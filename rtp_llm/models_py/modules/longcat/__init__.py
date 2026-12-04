"""LongCat-2.5 Python modules and Triton fused kernels."""

from rtp_llm.models_py.modules.longcat._indexer_common_triton import (
    fused_indexer_q_k_norm_rope,
    fused_indexer_weights_proj,
    resolve_cp_max_kv_len,
    resolve_prefill_length_meta,
    select_indexer_topk,
)
from rtp_llm.models_py.modules.longcat._indexer_fp8_triton import (
    fused_indexer_qk_norm_rope_fp8_quant_cache,
    gather_full_k_fp8,
    indexer_fp8_available,
    quantize_k_rows,
    use_fp8_indexer,
)
from rtp_llm.models_py.modules.longcat._mla_prep_triton import fused_split_qk_rmsnorm
from rtp_llm.models_py.modules.longcat._mtp_eh_norm_triton import (
    fused_mtp_enorm_hnorm_cat,
)
from rtp_llm.models_py.modules.longcat._over_embedding_triton import (
    build_oe_hash_tables,
    compute_oe_ngram_ids_ragged,
    fused_oe_17way_mean,
    fused_oe_partial_mean,
    gather_oe_host_uva,
    lookup_merged_sharded_oe,
    resolve_oe_placement,
    resolve_oe_quant_mode,
    write_and_compute_oe_ngram_ids_paged,
)
from rtp_llm.models_py.modules.longcat._router_zero_expert_triton import (
    fused_add_rmsnorm,
    fused_longcat_router,
    fused_router_linear_fp32,
    fused_scmoe_3way_add,
    fused_scmoe_3way_add_rmsnorm,
    fused_zero_expert_residual,
)
from rtp_llm.models_py.modules.longcat._vision_bridge_triton import (
    fused_rvq_embed_layernorm,
)
from rtp_llm.models_py.modules.longcat.indexer_bf16 import LongCatBf16Indexer
from rtp_llm.models_py.modules.longcat.indexer_fp8 import LongCatFp8Indexer
from rtp_llm.models_py.modules.longcat.mla_attention import LongCatMlaAttention
from rtp_llm.models_py.modules.longcat.over_embedding import FusedOverEmbedding
from rtp_llm.models_py.modules.longcat.scmoe_layer import (
    LongCatDecoderLayer,
    LongCatDpEpFusedMoe,
    LongCatScMoE,
)
from rtp_llm.models_py.triton_kernels.sparse_mla.bmm_reshape_triton import (
    fused_bmm_reshape,
)

__all__ = [
    "FusedOverEmbedding",
    "LongCatBf16Indexer",
    "LongCatDecoderLayer",
    "LongCatDpEpFusedMoe",
    "LongCatFp8Indexer",
    "LongCatMlaAttention",
    "LongCatScMoE",
    "build_oe_hash_tables",
    "compute_oe_ngram_ids_ragged",
    "fused_add_rmsnorm",
    "fused_bmm_reshape",
    "fused_indexer_q_k_norm_rope",
    "fused_indexer_qk_norm_rope_fp8_quant_cache",
    "fused_indexer_weights_proj",
    "fused_longcat_router",
    "fused_mtp_enorm_hnorm_cat",
    "fused_oe_17way_mean",
    "fused_oe_partial_mean",
    "fused_router_linear_fp32",
    "fused_rvq_embed_layernorm",
    "fused_scmoe_3way_add",
    "fused_scmoe_3way_add_rmsnorm",
    "fused_split_qk_rmsnorm",
    "fused_zero_expert_residual",
    "gather_full_k_fp8",
    "gather_oe_host_uva",
    "indexer_fp8_available",
    "lookup_merged_sharded_oe",
    "quantize_k_rows",
    "resolve_cp_max_kv_len",
    "resolve_oe_placement",
    "resolve_oe_quant_mode",
    "resolve_prefill_length_meta",
    "select_indexer_topk",
    "use_fp8_indexer",
    "write_and_compute_oe_ngram_ids_paged",
]
