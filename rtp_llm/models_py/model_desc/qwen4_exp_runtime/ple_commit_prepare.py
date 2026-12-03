"""Adapt a validated PLE transaction stage to tensor preparation."""

from rtp_llm.models.qwen4_exp.qwen4_exp_kv_cache import PLE_NGRAM_CTX_TAG, PLE_STATE_TAG
from rtp_llm.models_py.kernels.cuda.qwen4_ple.commit_prepare import (
    commit_pair_values as _commit_pair_values,
)
from rtp_llm.models_py.kernels.cuda.qwen4_ple.commit_prepare import (
    prepare_boundary_metadata as _prepare_boundary_metadata,
)
from rtp_llm.models_py.kernels.cuda.qwen4_ple.commit_prepare import (
    prepare_commit_values as _prepare_commit_values,
)
from rtp_llm.models_py.model_desc.qwen4_exp_runtime.ple_cache_views import PLECacheViews


def prepare_commit_values(stage, accepted, state_blocks, ctx_blocks):
    return _prepare_commit_values(
        stage.initial_state,
        stage.candidate_state_inputs,
        stage.initial_context,
        stage.candidate_ids,
        stage.state_pool,
        stage.ctx_pool,
        accepted,
        state_blocks,
        ctx_blocks,
    )


def prepare_boundary_metadata(stage, accepted, state_blocks, ctx_blocks, offset):
    state_table = PLECacheViews._resolve_block_table(stage.state_inputs, PLE_STATE_TAG)
    ctx_table = PLECacheViews._resolve_block_table(stage.ctx_inputs, PLE_NGRAM_CTX_TAG)
    return _prepare_boundary_metadata(
        stage.prefixes,
        accepted,
        state_table,
        ctx_table,
        state_blocks,
        ctx_blocks,
        int(stage.state_pool.shape[0]),
        int(stage.ctx_pool.shape[0]),
        int(stage.page_size),
        int(offset),
    )


def commit_pair_values(
    state_pool, ctx_pool, state_blocks, ctx_blocks, state_values, ctx_values
):
    return _commit_pair_values(
        state_pool,
        ctx_pool,
        state_blocks,
        ctx_blocks,
        state_values,
        ctx_values,
    )
