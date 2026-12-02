"""DeepSeek V4.1 pools declared through the main cache specification API.

Global KV/indexer storage belongs only to producer layers. Consumers use the
producer layer id and the same cache tag; no duplicate physical pools or native
model-specific allocator are needed.
"""

import logging
import os

from rtp_llm.models.dsv4_kv_cache import (
    CSA_KV_TAG,
    HCA_KV_TAG,
    _make_dsv4_desc,
    _use_host_pinned_memory,
    apply_dsv4_explicit_pool_blocks,
    resolve_dsv4_tokens_per_block,
)
from rtp_llm.ops import (
    CacheCpPolicyDesc,
    CacheReusePolicyDesc,
    CpBlockSliceMode,
    CpPrefillSliceLayout,
    DataType,
    HybridAttentionType,
)


def build_v41_kv_cache_spec_descs(
    layer_num,
    ratios,
    source_layers,
    head_dim,
    *,
    bounded_replay=False,
    draft=False,
    fixed_pool_use_host_memory=False,
    compact_indexer=True,
    v4_kv_layout=False,
    fp8_indexer=False,
):
    """Declare byte-exact global, indexer, and sliding-window pools.

    Each indexer page stores only the compressed entries. Distinct ratio tags
    keep the main cache topology's one-physical-prototype-per-tag contract.
    CP sizing and placement use the descriptor's generic policies.
    """
    global_bytes = 584 if v4_kv_layout else 288
    swa_bytes = 584 if v4_kv_layout else 528
    global_pools = {
        ratio: _make_dsv4_desc(tag, "compressed_kv", global_bytes, DataType.TYPE_UINT8, ratio)
        for ratio, tag in ((1, HCA_KV_TAG), (2, CSA_KV_TAG))
    }
    for desc in global_pools.values():
        desc.block_stride_bytes_alignment = 576 if v4_kv_layout else 4608
    indexer_pools = {
        ratio: _make_dsv4_desc(
            "indexer_kv_c2" if compact_indexer and ratio == 2 else "indexer_kv",
            "compressed_kv",
            132 if fp8_indexer else 68,
            DataType.TYPE_UINT8,
            ratio if compact_indexer else 1,
        )
        for ratio in (1, 2)
    }
    state = _make_dsv4_desc(
        "csa_state", "fixed_state", 2 * head_dim, DataType.TYPE_FP32
    )
    state.compression_ratio = 2
    state.state_ring_overlap = 0
    swa = _make_dsv4_desc("swa_kv", "sliding_window_kv", swa_bytes, DataType.TYPE_UINT8)
    # Native TMA needs whole token rows as well as the allocator alignment.
    # Main combines this with CP divisibility before slicing the block.
    swa.block_stride_bytes_alignment = 576 if v4_kv_layout else 16896
    decoder_swa = _make_dsv4_desc(
        "swa_kv", "sliding_window_kv", swa_bytes, DataType.TYPE_UINT8
    )
    decoder_swa.tag = "decoder_swa_kv"
    # The native ring adds the proposal count. Reserve the verification row too.
    decoder_swa.compression_ratio += 1
    decoder_swa.block_stride_bytes_alignment = swa.block_stride_bytes_alignment
    reuse = CacheReusePolicyDesc()
    reuse.enable_prefix_reuse = False
    decoder_swa.reuse = reuse
    if fixed_pool_use_host_memory:
        for desc in (state, swa, decoder_swa):
            _use_host_pinned_memory(desc)
    sources = set(source_layers)
    decoder_start = max(sources) if sources else 0
    descs = []
    for layer_id in range(layer_num):
        ratio = ratios[layer_id] if layer_id < len(ratios) else 0
        layer = [
            (
                decoder_swa
                if bounded_replay and (draft or layer_id >= decoder_start)
                else swa
            )
        ]
        if layer_id in sources:
            layer.extend((global_pools[ratio], indexer_pools[ratio]))
            if ratio == 2:
                layer.append(state)
        descs.append(layer)
    return descs


def configure_v41_kv_cache(model_config, kv_cache_config=None):
    from rtp_llm.models_py.modules.dsv41.attn_type import (
        sm90_indexer_mode,
    )
    from rtp_llm.models_py.modules.dsv41.bounded_replay import enabled
    from rtp_llm.models_py.modules.dsv41.kv_cache_layout import use_v4_kv_cache

    # The inherited legacy hook runs after parsed settings have been applied.
    # Explicit settings may rebuild earlier defaults; the fallback must not.
    if kv_cache_config is None and model_config.kv_cache_spec_descs:
        return

    attn = model_config.attn_config
    promoted = resolve_dsv4_tokens_per_block(int(attn.tokens_per_block))
    if promoted is not None:
        if int(attn.kernel_tokens_per_block) == int(attn.tokens_per_block):
            attn.kernel_tokens_per_block = promoted
        attn.tokens_per_block = promoted
    bounded = enabled()
    v4_layout = use_v4_kv_cache()
    indexer_mode = sm90_indexer_mode()
    draft = bool(model_config.is_mtp)
    compact_indexer_env = os.environ.get("DSV41_COMPACT_INDEXER_KV", "1") == "1"
    compact_indexer = indexer_mode == "fp8_dg" or compact_indexer_env
    model_config.hybrid_attention_config.hybrid_attention_types = [
        HybridAttentionType.NONE
    ] * model_config.num_layers
    descs = build_v41_kv_cache_spec_descs(
        model_config.num_layers,
        list(attn.layer_compress_ratios),
        list(attn.v41_kv_source_layer_ids),
        int(attn.size_per_head),
        bounded_replay=bounded,
        draft=draft,
        fixed_pool_use_host_memory=bool(
            kv_cache_config and kv_cache_config.dsv4_fixed_pool_use_memory
        ),
        compact_indexer=compact_indexer,
        v4_kv_layout=v4_layout,
        fp8_indexer=indexer_mode == "fp8_dg",
    )
    fixed_blocks = (
        int(kv_cache_config.dsv4_fixed_pool_blocks or 0) if kv_cache_config else 0
    )
    if fixed_blocks > 0:
        for tag in ("csa_state", "swa_kv", "decoder_swa_kv"):
            apply_dsv4_explicit_pool_blocks(descs, tag, fixed_blocks)
    decoder_blocks = (
        int(kv_cache_config.dsv41_decoder_swa_pool_blocks) if kv_cache_config else 0
    )
    if decoder_blocks:
        if not 2 <= decoder_blocks <= 2**31 - 1:
            raise ValueError(
                "decoder SWA pool needs block zero and usable blocks within the int32 index range"
            )
        if not bounded:
            raise ValueError("DSV41_DECODER_SWA_POOL_BLOCKS requires bounded replay")
        apply_dsv4_explicit_pool_blocks(descs, "decoder_swa_kv", decoder_blocks)
    logging.info(
        "V4.1 KV pool policy: draft=%s fixed_pool_blocks=%d "
        "decoder_swa_pool_blocks=%d (single-pool override wins; zero uses fallback)",
        draft,
        fixed_blocks,
        decoder_blocks,
    )
    model_config.kv_cache_spec_descs = descs
    model_config.cache_min_replay_tokens = (
        int(attn.sliding_window) + int(model_config.gen_num_per_cycle) + 1
        if bounded
        else 1
    )
    # Token-interleaved FlashMLA bytes must never alias the old planar format.
    # L20 moved between SWA pools; keep the new bounded layout isolated.
    # Keep the seed independent of GPU-only probes (v4_layout, sm90_indexer_mode)
    # so CPU-only frontends compute the exact same routing hash keys as SM90 workers.
    model_config.cache_key_hash_seed = (
        (0x4453563431494432 if bounded else 0x4453563431494632)
        if compact_indexer_env
        else (0x4453563431494431 if bounded else 0x4453563431494631)
    )
