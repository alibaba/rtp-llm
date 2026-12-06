"""Thin compatibility facade re-exporting split ERNIE-5.5 sparse attention modules."""

from __future__ import annotations

import sys as _sys
import types as _types
from typing import Any as _Any

import rtp_llm.models_py.modules.ernie55.sparse_attn.fused_d_attn as _fused_d_attn
import rtp_llm.models_py.modules.ernie55.sparse_attn.fused_h_attn as _fused_h_attn
import rtp_llm.models_py.modules.ernie55.sparse_attn.h_kv_kernels as _h_kv_kernels
import rtp_llm.models_py.modules.ernie55.sparse_attn.step_meta as _step_meta
from rtp_llm.models_py.modules.ernie55.args import is_sm103_device as _is_sm103
from rtp_llm.models_py.modules.ernie55.hc_kernels.mhc_triton import (  # noqa: F401
    cast_f32_to_bf16_triton,
)
from rtp_llm.models_py.modules.ernie55.paged_pools import (  # noqa: F401
    D_KV_TAG,
    HCA_KV_TAG,
    HCA_STATE_TAG,
    INDEXER_KV_TAG,
    INPUTS_TAG,
    SWA_KV_TAG,
)
from rtp_llm.models_py.modules.ernie55.sparse_attn.fused_d_attn import (
    ErnieFusedDAttention,
    _ernie_d_attn_q_kv_rope_write_kernel,
    _ernie_d_cp_write_paged_pools_kernel,
    _ernie_d_indexer_ln_rope_kernel,
)
from rtp_llm.models_py.modules.ernie55.sparse_attn.fused_h_attn import (
    _CPP_H_COMP_POOL_CHUNK,
    _CPP_H_COMP_POOL_WRITE,
    ErnieFusedHAttention,
)
from rtp_llm.models_py.modules.ernie55.sparse_attn.h_kv_kernels import (
    _CPP_H_KV_GATHER,
    _CPP_H_KV_STATE_WRITE,
    _CPP_H_Q_NORM_ROPE,
    _compact_strided_bf16_2d,
    _ernie_h_attn_comp_pool_chunk_kernel,
    _ernie_h_attn_comp_pool_write_kernel,
    _ernie_h_attn_compact_bf16_kernel,
    _ernie_h_attn_kv_gather_kernel,
    _ernie_h_attn_kv_state_write_kernel,
    _ernie_h_attn_q_norm_rope_kernel,
    _ernie_h_attn_ring_persist_compact_kernel,
    _ernie_h_attn_ring_persist_kernel,
    _ernie_h_attn_standalone_comp_pool_kernel,
    _ernie_h_cp_post_trail_write_kernel,
    _ernie_h_cp_post_unpack_pool_kernel,
    _ernie_h_cp_pre_compress_kernel,
    _ernie_h_cp_pre_trail_kernel,
    _ernie_h_dspark_build_propose_indices_kernel,
    _ernie_h_dspark_kv_commit_write_kernel,
    _ernie_h_dspark_propose_kv_gather_kernel,
    _ernie_h_dspark_scatter_kv_pool_kernel,
    _ernie_h_kv_gather,
    _ernie_h_kv_state_write,
    _load_packed_512,
    _pack_bsearch_row_col,
    _pool_slice_d64_k128,
    _quantize_weight_block_fp8_128x128,
    _store_packed_512,
    ernie_h_dspark_build_propose_indices,
    ernie_h_dspark_commit_kv,
    ernie_h_dspark_propose_kv_gather,
    ernie_h_dspark_scatter_kv,
    ernie_h_q_norm_rope,
    ernie_h_q_norm_rope_triton,
)
from rtp_llm.models_py.modules.ernie55.sparse_attn.step_meta import (
    _CPP_UPDATE_DECODE_GRAPH_META,
    _CPP_UPDATE_DRAFT_PREFILL_GRAPH_META,
    _HADAMARD_128_CACHE,
    _ROPE_FREQ_CACHE,
    _SM103_N_CHUNK,
    ALL_ERNIE55_TAGS,
    ErnieAttnStepMeta,
    ErnieCpHCompPlan,
    _bsearch_steps_bucket,
    _build_cp_h_comp_plan,
    _build_cp_h_comp_plan_cpu,
    _build_cp_h_comp_req_template,
    _build_empty_step_meta,
    _build_fused_prefill_meta_from_lengths,
    _build_h_persist_plan,
    _build_sm103_n_chunks,
    _can_reuse_prequant,
    _canonical_device_key,
    _copy_i32_to_device,
    _ernie_attn_build_cp_q_indices_kernel,
    _ernie_attn_build_prefill_meta_kernel,
    _ernie_attn_update_decode_graph_meta_kernel,
    _ernie_attn_update_draft_prefill_graph_meta_kernel,
    _ernie_h_build_persist_plan_kernel,
    _extract_device_block_tables,
    _forward_sm103_n_chunked,
    _get_cp_async_workspace,
    _get_or_build_hadamard_128_bf16,
    _get_or_build_rope_freqs_ri,
    _linear_scale_ue8m0,
    _pack_slice_scale_int32,
    _to_device_i32,
    allocate_decode_graph_meta,
    build_fused_cp_prefill_meta,
    build_fused_decode_meta,
    build_fused_prefill_meta,
    clear_d_indexer_step_meta,
    prepare_d_indexer_step_meta,
    supports_ernie55_fused_attn,
    update_decode_graph_meta_in_place,
)

__all__ = [
    "ALL_ERNIE55_TAGS",
    "D_KV_TAG",
    "ErnieAttnStepMeta",
    "ErnieCpHCompPlan",
    "ErnieFusedDAttention",
    "ErnieFusedHAttention",
    "HCA_KV_TAG",
    "HCA_STATE_TAG",
    "INDEXER_KV_TAG",
    "INPUTS_TAG",
    "SWA_KV_TAG",
    "_CPP_H_COMP_POOL_CHUNK",
    "_CPP_H_COMP_POOL_WRITE",
    "_CPP_H_KV_GATHER",
    "_CPP_H_KV_STATE_WRITE",
    "_CPP_H_Q_NORM_ROPE",
    "_CPP_UPDATE_DECODE_GRAPH_META",
    "_CPP_UPDATE_DRAFT_PREFILL_GRAPH_META",
    "_HADAMARD_128_CACHE",
    "_ROPE_FREQ_CACHE",
    "_SM103_N_CHUNK",
    "_bsearch_steps_bucket",
    "_build_cp_h_comp_plan",
    "_build_cp_h_comp_plan_cpu",
    "_build_cp_h_comp_req_template",
    "_build_empty_step_meta",
    "_build_fused_prefill_meta_from_lengths",
    "_build_h_persist_plan",
    "_build_sm103_n_chunks",
    "_can_reuse_prequant",
    "_canonical_device_key",
    "_compact_strided_bf16_2d",
    "_copy_i32_to_device",
    "_ernie_attn_build_cp_q_indices_kernel",
    "_ernie_attn_build_prefill_meta_kernel",
    "_ernie_attn_update_decode_graph_meta_kernel",
    "_ernie_attn_update_draft_prefill_graph_meta_kernel",
    "_ernie_d_attn_q_kv_rope_write_kernel",
    "_ernie_d_cp_write_paged_pools_kernel",
    "_ernie_d_indexer_ln_rope_kernel",
    "_ernie_h_attn_comp_pool_chunk_kernel",
    "_ernie_h_attn_comp_pool_write_kernel",
    "_ernie_h_attn_compact_bf16_kernel",
    "_ernie_h_attn_kv_gather_kernel",
    "_ernie_h_attn_kv_state_write_kernel",
    "_ernie_h_attn_q_norm_rope_kernel",
    "_ernie_h_attn_ring_persist_compact_kernel",
    "_ernie_h_attn_ring_persist_kernel",
    "_ernie_h_attn_standalone_comp_pool_kernel",
    "_ernie_h_build_persist_plan_kernel",
    "_ernie_h_cp_post_trail_write_kernel",
    "_ernie_h_cp_post_unpack_pool_kernel",
    "_ernie_h_cp_pre_compress_kernel",
    "_ernie_h_cp_pre_trail_kernel",
    "_ernie_h_dspark_build_propose_indices_kernel",
    "_ernie_h_dspark_kv_commit_write_kernel",
    "_ernie_h_dspark_propose_kv_gather_kernel",
    "_ernie_h_dspark_scatter_kv_pool_kernel",
    "_ernie_h_kv_gather",
    "_ernie_h_kv_state_write",
    "_extract_device_block_tables",
    "_forward_sm103_n_chunked",
    "_get_cp_async_workspace",
    "_get_or_build_hadamard_128_bf16",
    "_get_or_build_rope_freqs_ri",
    "_is_sm103",
    "_linear_scale_ue8m0",
    "_load_packed_512",
    "_pack_bsearch_row_col",
    "_pack_slice_scale_int32",
    "_pool_slice_d64_k128",
    "_quantize_weight_block_fp8_128x128",
    "_store_packed_512",
    "_to_device_i32",
    "allocate_decode_graph_meta",
    "build_fused_cp_prefill_meta",
    "build_fused_decode_meta",
    "build_fused_prefill_meta",
    "cast_f32_to_bf16_triton",
    "clear_d_indexer_step_meta",
    "ernie_h_dspark_build_propose_indices",
    "ernie_h_dspark_commit_kv",
    "ernie_h_dspark_propose_kv_gather",
    "ernie_h_dspark_scatter_kv",
    "ernie_h_q_norm_rope",
    "ernie_h_q_norm_rope_triton",
    "prepare_d_indexer_step_meta",
    "supports_ernie55_fused_attn",
    "update_decode_graph_meta_in_place",
]

_SUBMODULES = (_step_meta, _h_kv_kernels, _fused_h_attn, _fused_d_attn)
_SYMBOL_OWNERS = {
    name: tuple(m for m in _SUBMODULES if name in m.__dict__) for name in __all__
}


class _FacadeModule(_types.ModuleType):
    """Forward attribute patches (e.g. mock.patch.object) to owning submodules."""

    def __setattr__(self, name: str, value: _Any) -> None:
        super().__setattr__(name, value)
        if name in _SYMBOL_OWNERS:
            for mod in _SYMBOL_OWNERS[name]:
                mod.__dict__[name] = value

    def __delattr__(self, name: str) -> None:
        super().__delattr__(name)
        if name in _SYMBOL_OWNERS:
            for mod in _SYMBOL_OWNERS[name]:
                if name in mod.__dict__:
                    del mod.__dict__[name]


_sys.modules[__name__].__class__ = _FacadeModule
