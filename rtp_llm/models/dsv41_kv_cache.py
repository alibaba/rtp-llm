"""DeepSeek V4.1 pools declared through the main cache specification API.

Global KV/indexer storage belongs only to producer layers. Consumers use the
producer layer id and the same cache tag; no duplicate physical pools or native
model-specific allocator are needed.
"""

import hashlib
import logging
import os

from rtp_llm.models.dsv4_kv_cache import (
    CSA_KV_TAG,
    DSV4_SWA_WINDOW_ENTRIES,
    HCA_KV_TAG,
    _make_dsv4_desc,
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
    sliding_window: int = DSV4_SWA_WINDOW_ENTRIES,
    gen_num_per_cycle: int = 0,
    bounded_replay=False,
    draft=False,
    compact_indexer=True,
):
    """Declare byte-exact FP4 global/indexer and FP8 sliding-window pools.

    Each indexer page stores only the compressed entries. Distinct ratio tags
    keep the main cache topology's one-physical-prototype-per-tag contract.
    CP sizing and placement use the descriptor's generic policies.
    """
    if sliding_window <= 0:
        raise ValueError(f"V4.1 sliding_window must be positive, got {sliding_window}")
    if gen_num_per_cycle < 0 or sliding_window + gen_num_per_cycle + 1 >= 2**32 - 1:
        raise ValueError(
            "V4.1 state ring with draft tokens must fit uint32 after alignment"
        )
    global_pools = {
        ratio: _make_dsv4_desc(tag, "compressed_kv", 288, DataType.TYPE_UINT8, ratio)
        for ratio, tag in ((1, HCA_KV_TAG), (2, CSA_KV_TAG))
    }
    for desc in global_pools.values():
        desc.block_stride_bytes_alignment = 4608  # lcm(512, 288)
    indexer_pools = {
        ratio: _make_dsv4_desc(
            "indexer_kv_c2" if compact_indexer and ratio == 2 else "indexer_kv",
            "compressed_kv",
            68,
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
    swa = _make_dsv4_desc("swa_kv", "sliding_window_kv", 528, DataType.TYPE_UINT8)
    swa.compression_ratio = sliding_window
    decoder_swa = _make_dsv4_desc(
        "swa_kv", "sliding_window_kv", 528, DataType.TYPE_UINT8
    )
    decoder_swa.tag = "decoder_swa_kv"
    # Reserve the verification row in addition to the proposal window.
    decoder_swa.compression_ratio = sliding_window + 1
    # Publish the complete ring geometry even on stages without a local draft.
    # STATE_RING still performs native rounding and CP alignment.
    for desc in (state, swa, decoder_swa):
        desc.compression_ratio += gen_num_per_cycle
        desc.state_ring_include_gen_num_per_cycle = False
    # Native TMA needs aligned blocks of whole token rows for every window.
    for desc in (swa, decoder_swa):
        desc.block_stride_bytes_alignment = 16896  # lcm(512, 528)
        desc.block_stride_alignment_min_entries = 0
    reuse = CacheReusePolicyDesc()
    reuse.enable_prefix_reuse = False
    decoder_swa.reuse = reuse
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
    from rtp_llm.models_py.modules.dsv41.bounded_replay import enabled

    # The inherited legacy hook runs after parsed settings have been applied.
    # Explicit settings may rebuild earlier defaults; the fallback must not.
    if kv_cache_config is None and model_config.kv_cache_spec_descs:
        return

    attn = model_config.attn_config
    sliding_window = int(attn.sliding_window)
    promoted = resolve_dsv4_tokens_per_block(int(attn.tokens_per_block))
    if promoted is not None:
        if int(attn.kernel_tokens_per_block) == int(attn.tokens_per_block):
            attn.kernel_tokens_per_block = promoted
        attn.tokens_per_block = promoted
    gen_num_per_cycle = int(model_config.gen_num_per_cycle)
    bounded = enabled()
    draft = bool(model_config.is_mtp)
    compact_indexer = os.environ.get("DSV41_COMPACT_INDEXER_KV", "1") == "1"
    model_config.hybrid_attention_config.hybrid_attention_types = [
        HybridAttentionType.NONE
    ] * model_config.num_layers
    descs = build_v41_kv_cache_spec_descs(
        model_config.num_layers,
        list(attn.layer_compress_ratios),
        list(attn.v41_kv_source_layer_ids),
        int(attn.size_per_head),
        sliding_window=sliding_window,
        gen_num_per_cycle=gen_num_per_cycle,
        bounded_replay=bounded,
        draft=draft,
        compact_indexer=compact_indexer,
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
        sliding_window + gen_num_per_cycle + 1 if bounded else 1
    )
    # This namespace describes the logical cache shared by P/D and PP ranks.
    # Local CP slicing, draft ownership and per-rank capacities do not change it.
    layout = (
        f"dsv41-kv-v3:{int(compact_indexer)}:{int(bounded)}:{sliding_window}:"
        f"{gen_num_per_cycle}:{attn.tokens_per_block}:{attn.kernel_tokens_per_block}:"
        f"{attn.size_per_head}"
    )
    digest = hashlib.blake2b(layout.encode("ascii"), digest_size=8).digest()
    model_config.cache_key_hash_seed = (
        int.from_bytes(digest, "big") & (2**63 - 1)
    ) or 1
