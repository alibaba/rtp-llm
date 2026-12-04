"""Thin re-export facade for ERNIE-5.5 sparse attention and D-layer FP8 DSA indexer."""

from __future__ import annotations

import sys
import types
from typing import Any

from rtp_llm.models_py.modules.ernie55.sparse_attn import (d_indexer_paged as _d_indexer_paged,
    d_indexer_scoring as _d_indexer_scoring, sparse_mla_dispatch as _sparse_mla_dispatch,
)
from rtp_llm.models_py.modules.ernie55.sparse_attn.sparse_mla_dispatch import (Dict, List, Optional, Tuple, Union,
    torch, triton, tl, deep_gemm, _DG_FP8_MQA_LOGITS, _DG_FP8_PAGED_MQA_LOGITS, _DG_GET_PAGED_MQA_LOGITS_METADATA,
    get_sm, is_sm12x, is_sm90, flash_mla_sparse_fwd, _ensure_l2_persist_configured, rtp_llm_ops, _RTP_TOPK_V3,
    _RTP_DSV4_PERSISTENT_TOPK, _RTP_FAST_TOPK_V2_VARIABLE, FP8_E4M3_MAX, H_SM_SCALE, D_SM_SCALE, _FP8_KV_REPLAY_SIM,
    SM120_TOPK_WORKSPACE_BYTES, _SM120_PREFILL_TOPK_WORKSPACE_BYTES, _SM120_TOPK_WORKSPACE_CACHE,
    _SM10X_TOPK_V3_DUMMY_WS, _DG_SM100_MQA_FUNCS, _DG_SM100_MQA_PROBED, _get_dg_sm100_mqa_funcs, _pow2_shift,
    _had128_inline_1d, _can_use_sm10x_topk_v3, _get_sm10x_topk_v3_workspace, _align_up, _sparse_indices_pad_align,
    _align_sparse_k, allocate_sm120_topk_workspace, _get_sm120_topk_workspace, _mla_pad_indices_3d_kernel,
    _ensure_indices_3d_pad64, _ORIG_FLASH_MLA_SPARSE_FWD, _SM_COUNT_CACHE, _get_sm_count, _choose_sparse_split_kv,
    _ernie_splitkv_q_len_pack_kernel, _ernie_splitkv_lse_sink_combine_kernel, _run_flash_mla_sparse_fwd_splitkv_exact,
    _run_flash_mla_sparse_fwd_maybe_splitkv, _build_h_attn_window_block_indices_kernel, build_h_window_block_indices,
    ernie_h_sparse_attn, d_absorb_q, d_project_v, ernie_d_sparse_attn,
)
from rtp_llm.models_py.modules.ernie55.sparse_attn.d_indexer_scoring import (fast_topk_transform_ragged_fused,
    legacy_fp8_mqa_logits, _indexer_half_split_rope_128_bf16_kernel, apply_indexer_half_split_rope_bf16,
    _hadamard_rotate_bf16, build_hadamard_128_bf16, _quant_indexer_q_fold_kernel, _quant_indexer_k_kernel,
    _build_d_indexer_bounds_kernel, _pack_d_indexer_remote_window_indices_kernel, _MAX_PREFILL_LOGITS_ELEMS,
    _MAX_PREFILL_LOGITS_ELEMS_SM10X, _prefill_score_chunk_q, _score_mqa_logits_raw,
    _indexer_add_ks_offset_inplace_kernel, _indexer_pack_ragged_logits_kernel, _indexer_mask_ragged_logits_kernel,
    _indexer_finalize_small_topk_kernel, _run_sm10x_zero_offset_topk, _select_remote_topk,
    _score_and_select_remote_topk_impl, _score_and_select_remote_topk, _flashindexer_fused_gemm_kernel,
    _flashindexer_bias_topk_indices_kernel, _flashindexer_bias_topk_gather_kernel, _compute_flashindexer_gates_f32,
    flashindexer_select_indices, flashindexer_select_heads_ref, flashindexer_select_heads_fused, ernie_d_fp8_indexer,
)
from rtp_llm.models_py.modules.ernie55.sparse_attn.d_indexer_paged import (_DG_PAGED_MQA, _dg_paged_mqa_symbols,
    can_use_dg_paged_indexer, _expand_bt_subpages_indexer_kernel, prepare_d_indexer_dg_paged_step,
    _ernie_d_paged_indexer_score_kernel, _ernie_d_indexer_gather_k_kernel, _d_indexer_pack_phys_indices_kernel,
    _ernie_d_attn_gather_kv_kernel, _ernie_d_attn_gather_selected_kv_kernel,
    _ernie_d_indexer_ln_rope_had_quant_cache_kernel, _ernie_d_indexer_ln_rope_had_quant_cache_flashidx_kernel,
    ernie_d_indexer_fused_ln_rope_had_quant_cache, _indexer_cu_diff_i32_kernel, ernie_d_paged_fp8_indexer,
)

_SUBMODULES = (_sparse_mla_dispatch, _d_indexer_scoring, _d_indexer_paged)

class _FacadeModule(types.ModuleType):
    def __setattr__(self, name: str, value: Any) -> None:
        super().__setattr__(name, value)
        for _submod in _SUBMODULES:
            if name in _submod.__dict__:
                _submod.__dict__[name] = value

sys.modules[__name__].__class__ = _FacadeModule

__all__ = ["Dict", "List", "Optional", "Tuple", "Union", "torch", "triton", "tl", "deep_gemm", "_DG_FP8_MQA_LOGITS",
    "_DG_FP8_PAGED_MQA_LOGITS", "_DG_GET_PAGED_MQA_LOGITS_METADATA", "get_sm", "is_sm12x", "is_sm90",
    "flash_mla_sparse_fwd", "_ensure_l2_persist_configured", "rtp_llm_ops", "_RTP_TOPK_V3",
    "_RTP_DSV4_PERSISTENT_TOPK", "_RTP_FAST_TOPK_V2_VARIABLE", "FP8_E4M3_MAX", "H_SM_SCALE", "D_SM_SCALE",
    "_FP8_KV_REPLAY_SIM", "SM120_TOPK_WORKSPACE_BYTES", "_SM120_PREFILL_TOPK_WORKSPACE_BYTES",
    "_SM120_TOPK_WORKSPACE_CACHE", "_SM10X_TOPK_V3_DUMMY_WS", "_DG_SM100_MQA_FUNCS", "_DG_SM100_MQA_PROBED",
    "_get_dg_sm100_mqa_funcs", "_pow2_shift", "_had128_inline_1d", "_can_use_sm10x_topk_v3",
    "_get_sm10x_topk_v3_workspace", "_align_up", "_sparse_indices_pad_align", "_align_sparse_k",
    "allocate_sm120_topk_workspace", "_get_sm120_topk_workspace", "_mla_pad_indices_3d_kernel",
    "_ensure_indices_3d_pad64", "_ORIG_FLASH_MLA_SPARSE_FWD", "_SM_COUNT_CACHE", "_get_sm_count",
    "_choose_sparse_split_kv", "_ernie_splitkv_q_len_pack_kernel", "_ernie_splitkv_lse_sink_combine_kernel",
    "_run_flash_mla_sparse_fwd_splitkv_exact", "_run_flash_mla_sparse_fwd_maybe_splitkv",
    "_build_h_attn_window_block_indices_kernel", "build_h_window_block_indices", "ernie_h_sparse_attn", "d_absorb_q",
    "d_project_v", "ernie_d_sparse_attn", "fast_topk_transform_ragged_fused", "legacy_fp8_mqa_logits",
    "_indexer_half_split_rope_128_bf16_kernel", "apply_indexer_half_split_rope_bf16", "_hadamard_rotate_bf16",
    "build_hadamard_128_bf16", "_quant_indexer_q_fold_kernel", "_quant_indexer_k_kernel",
    "_build_d_indexer_bounds_kernel", "_pack_d_indexer_remote_window_indices_kernel", "_MAX_PREFILL_LOGITS_ELEMS",
    "_MAX_PREFILL_LOGITS_ELEMS_SM10X", "_prefill_score_chunk_q", "_score_mqa_logits_raw",
    "_indexer_add_ks_offset_inplace_kernel", "_indexer_pack_ragged_logits_kernel",
    "_indexer_mask_ragged_logits_kernel", "_indexer_finalize_small_topk_kernel", "_run_sm10x_zero_offset_topk",
    "_select_remote_topk", "_score_and_select_remote_topk_impl", "_score_and_select_remote_topk",
    "_flashindexer_fused_gemm_kernel", "_flashindexer_bias_topk_indices_kernel",
    "_flashindexer_bias_topk_gather_kernel", "_compute_flashindexer_gates_f32", "flashindexer_select_indices",
    "flashindexer_select_heads_ref", "flashindexer_select_heads_fused", "ernie_d_fp8_indexer", "_DG_PAGED_MQA",
    "_dg_paged_mqa_symbols", "can_use_dg_paged_indexer", "_expand_bt_subpages_indexer_kernel",
    "prepare_d_indexer_dg_paged_step", "_ernie_d_paged_indexer_score_kernel", "_ernie_d_indexer_gather_k_kernel",
    "_d_indexer_pack_phys_indices_kernel", "_ernie_d_attn_gather_kv_kernel",
    "_ernie_d_attn_gather_selected_kv_kernel", "_ernie_d_indexer_ln_rope_had_quant_cache_kernel",
    "_ernie_d_indexer_ln_rope_had_quant_cache_flashidx_kernel", "ernie_d_indexer_fused_ln_rope_had_quant_cache",
    "_indexer_cu_diff_i32_kernel", "ernie_d_paged_fp8_indexer",
]
