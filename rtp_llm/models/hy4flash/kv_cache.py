"""Hy4-flash KV cache spec descriptors."""
from typing import Optional
from rtp_llm.ops import (CacheCapacityPolicyDesc, CacheGroupType, CacheReusePolicyDesc, CacheTailPolicyDesc, DataType,
    HybridAttentionType, KVCacheSpecDesc, KVCacheSpecType, OpaqueBlockEntryCountMode,)
HY_KV_TAG = "hy_kv"
INDEXER_KV_TAG = "indexer_kv"
SWA_KV_TAG = "swa_kv"
DFLY_ANCHOR_TAG = "dfly_anchor"
HY_KV_ENTRY_ELEMS = 576
HY_KV_ENTRY_BYTES_FP8 = 656
HY_KV_ENTRY_BYTES_NVFP4 = 432
HY_INDEXER_KV_ENTRY_ELEMS = 128
HY_INDEXER_KV_ENTRY_BYTES_FP8 = 132
HY_INDEXER_KV_ENTRY_BYTES_NVFP4 = 80
HY_KV_BLOCK_STRIDE_ALIGNMENT = 4608
HY_CACHE_KEY_HASH_SEED = 0x485934464C415348
def _hy4_desc(tag: str, entry_elems: int, dtype: DataType):
    desc = KVCacheSpecDesc()
    desc.tag = tag
    desc.dtype = dtype
    desc.entry_elems = entry_elems
    desc.entry_dtype = dtype
    desc.cache_type = KVCacheSpecType.OPAQUE_KV
    desc.is_state_cache = False
    desc.entry_count_mode = OpaqueBlockEntryCountMode.KERNEL_BLOCK_COMPRESSED
    desc.compression_ratio = 1
    desc.block_stride_bytes_alignment = (HY_KV_BLOCK_STRIDE_ALIGNMENT
        if dtype != DataType.TYPE_UINT8 and entry_elems == HY_KV_ENTRY_ELEMS else 0)
    return desc
def dfly_anchor_shard_elems(hidden_size: int, num_draft_layers: int) -> int:
    n = max(1, int(num_draft_layers))
    shard = (int(hidden_size) + n - 1) // n
    return max(64, ((shard + 63) // 64) * 64)
def compute_dfly_anchor_active_tail_blocks(gen_num_per_cycle: int, tokens_per_block: int) -> int:
    anchor_window = max(2, max(0, int(gen_num_per_cycle)) + 2)
    return compute_swa_active_tail_blocks(anchor_window, tokens_per_block)
def compute_hy4_dfly_anchor_pool_blocks(tokens_per_block: int, *, max_concurrency: int = 8,
    max_context_batch_size: int = 1, gen_num_per_cycle: int = 5, max_seq_len: int = 0, prefill_chunk_size: int = 0,
    swa_pool_blocks: int = 0,) -> int:
    anchor_window = max(2, max(0, int(gen_num_per_cycle)) + 2)
    base_blocks = compute_hy4_swa_pool_blocks(anchor_window, tokens_per_block, max_concurrency=max_concurrency,
        max_context_batch_size=max_context_batch_size, gen_num_per_cycle=gen_num_per_cycle, max_seq_len=max_seq_len,
        reuse_cache=False, swa_pool_blocks=swa_pool_blocks,)
    if int(swa_pool_blocks or 0) > 0:
        return base_blocks
    chunk_tokens = max(0, int(prefill_chunk_size or 0))
    if chunk_tokens <= 0:
        return base_blocks
    blk = max(1, int(tokens_per_block))
    max_ctx = max(1, int(max_context_batch_size))
    chunk_blocks = (chunk_tokens + blk - 1) // blk
    if int(max_seq_len or 0) > 0:
        chunk_blocks = min(chunk_blocks, (int(max_seq_len) + blk - 1) // blk)
    return base_blocks + max_ctx * chunk_blocks
def _apply_dfly_anchor_policy(desc, *, gen_num_per_cycle: int, tokens_per_block: int, explicit_pool_blocks: int
    ) -> None:
    active_tail = compute_dfly_anchor_active_tail_blocks(gen_num_per_cycle, tokens_per_block)
    desc.group_type = CacheGroupType.SWA
    reuse = CacheReusePolicyDesc()
    reuse.enable_prefix_reuse = False
    desc.reuse = reuse
    tail = CacheTailPolicyDesc()
    tail.active_tail_blocks = int(active_tail)
    tail.validate_tail_blocks = True
    desc.tail = tail
    capacity = CacheCapacityPolicyDesc()
    capacity.explicit_block_num = max(int(active_tail), int(explicit_pool_blocks))
    capacity.charge_to_paged_budget = True
    capacity.allow_draft_only = True
    desc.capacity = capacity
_DEFAULT_TOKENS_PER_BLOCK = 64
_DEFAULT_SWA_ACTIVE_TAIL_BLOCKS = 2
_DEFAULT_CONCURRENCY_LIMIT = 8
_DEFAULT_CONTEXT_BATCH_SIZE = 1
def compute_swa_active_tail_blocks(sliding_window_size: int, tokens_per_block: int) -> int:
    """Minimum active SWA tail blocks covering ``sliding_window_size`` across block boundaries."""
    if sliding_window_size <= 0 or tokens_per_block <= 0:
        return _DEFAULT_SWA_ACTIVE_TAIL_BLOCKS
    window_blocks = (int(sliding_window_size) - 1 + int(tokens_per_block) - 1) // int(tokens_per_block)
    return max(_DEFAULT_SWA_ACTIVE_TAIL_BLOCKS, window_blocks + 1)
def compute_hy4_swa_pool_blocks(sliding_window_size: int, tokens_per_block: int, *,
    max_concurrency: int = _DEFAULT_CONCURRENCY_LIMIT, max_context_batch_size: int = _DEFAULT_CONTEXT_BATCH_SIZE,
    gen_num_per_cycle: int = 0, max_seq_len: int = 0, reuse_cache: bool = False, reuse_cache_tail_blocks: int = 0,
    swa_pool_blocks: int = 0,) -> int:
    'Explicit physical block budget (including reserved block 0) for Hy4 SWA pools.'
    if swa_pool_blocks > 0:
        return max(2, int(swa_pool_blocks))
    blk_toks = (int(tokens_per_block) if int(tokens_per_block) > 0 else _DEFAULT_TOKENS_PER_BLOCK)
    active_tail = compute_swa_active_tail_blocks(sliding_window_size, blk_toks)
    reserve_blocks = ((max(0, int(gen_num_per_cycle)) + blk_toks - 1) // blk_toks if int(gen_num_per_cycle) > 0 else 0
        )
    per_stream_blocks = active_tail + reserve_blocks + 1
    active_decode = max(1, int(max_concurrency))
    active_context = max(0, int(max_context_batch_size))
    total_blocks = (active_decode + active_context) * per_stream_blocks
    if reuse_cache and active_context > 0:
        if max_seq_len > 0:
            max_prompt_blocks = (int(max_seq_len) + blk_toks - 1) // blk_toks
            prefill_tail = (min(max_prompt_blocks, max(active_tail, int(reuse_cache_tail_blocks)))
                if int(reuse_cache_tail_blocks) > 0 else max_prompt_blocks)
            total_blocks += active_context * max(0, prefill_tail - per_stream_blocks)
        elif 0 < int(reuse_cache_tail_blocks) < 1_000_000:
            total_blocks += active_context * max(0, int(reuse_cache_tail_blocks) - per_stream_blocks)
    safety_margin = max(active_tail + 2, active_decode)
    return max(2, 1 + total_blocks + safety_margin)
def _resolve_hy4_swa_pool_blocks(sliding_window_size: int, tokens_per_block: int, *, swa_pool_override: int,
    reuse_cache: bool, max_concurrency: int = _DEFAULT_CONCURRENCY_LIMIT,
    max_context_batch_size: int = _DEFAULT_CONTEXT_BATCH_SIZE, gen_num_per_cycle: int = 0, max_seq_len: int = 0,
    reuse_cache_tail_blocks: int = 0,) -> int:
    """Resolve SWA pool block cap: explicit override > balanced (0) under reuse > decode bound."""
    if int(swa_pool_override) > 0:
        return max(2, int(swa_pool_override))
    if reuse_cache:
        return 0
    return compute_hy4_swa_pool_blocks(sliding_window_size, tokens_per_block, max_concurrency=max_concurrency,
        max_context_batch_size=max_context_batch_size, gen_num_per_cycle=gen_num_per_cycle, max_seq_len=max_seq_len,
        reuse_cache=False, reuse_cache_tail_blocks=reuse_cache_tail_blocks, swa_pool_blocks=0,)
def _apply_swa_policy(desc: KVCacheSpecDesc, *, sliding_window_size: int, tokens_per_block: int,
    explicit_pool_blocks: Optional[int],) -> None:
    desc.group_type = CacheGroupType.SWA
    tail = CacheTailPolicyDesc()
    tail.active_tail_blocks = compute_swa_active_tail_blocks(sliding_window_size, tokens_per_block)
    tail.validate_tail_blocks = True
    desc.tail = tail
    reuse = CacheReusePolicyDesc()
    reuse.enable_prefix_reuse = True
    desc.reuse = reuse
    if explicit_pool_blocks is not None and int(explicit_pool_blocks) > 0:
        capacity = CacheCapacityPolicyDesc()
        capacity.explicit_block_num = max(2, int(explicit_pool_blocks))
        capacity.charge_to_paged_budget = True
        desc.capacity = capacity
    else:
        desc.capacity = None
def build_hy4_kv_cache_spec_descs(layer_types, dtype: DataType = DataType.TYPE_BF16, indexer_types=None,
    indexer_entry_elems: int = HY_INDEXER_KV_ENTRY_ELEMS, *, sliding_window_size: int = 0, tokens_per_block: int = 0,
    swa_pool_blocks: Optional[int] = None, is_mtp: bool = False, gen_num_per_cycle: int = 5,
    dfly_anchor_pool_blocks: Optional[int] = None, fp8_kv: bool = False, fp8_indexer_kv: Optional[bool] = None,
    nvfp4_kv: bool = False, nvfp4_indexer_kv: Optional[bool] = None,):
    """Per-layer desc lists for Hy4 / Hy4-flash schedules."""
    if nvfp4_kv and fp8_kv:
        raise ValueError("HY4_KV_MODE_CONFLICT: fp8_kv and nvfp4_kv cannot both be True")
    if nvfp4_kv:
        mla_entry_elems = HY_KV_ENTRY_BYTES_NVFP4
        mla_dtype = DataType.TYPE_UINT8
    elif fp8_kv:
        mla_entry_elems = HY_KV_ENTRY_BYTES_FP8
        mla_dtype = DataType.TYPE_UINT8
    else:
        mla_entry_elems = HY_KV_ENTRY_ELEMS
        mla_dtype = dtype
    hy_kv = _hy4_desc(HY_KV_TAG, mla_entry_elems, mla_dtype)
    eff_tokens_per_block = (int(tokens_per_block) if int(tokens_per_block) > 0 else _DEFAULT_TOKENS_PER_BLOCK)
    if is_mtp:
        anchor_desc = _hy4_desc(DFLY_ANCHOR_TAG, int(indexer_entry_elems), dtype)
        eff_anchor_blocks = (max(2, int(dfly_anchor_pool_blocks))
            if dfly_anchor_pool_blocks is not None and int(dfly_anchor_pool_blocks) > 0
            else compute_hy4_dfly_anchor_pool_blocks(eff_tokens_per_block, gen_num_per_cycle=gen_num_per_cycle))
        _apply_dfly_anchor_policy(anchor_desc, gen_num_per_cycle=gen_num_per_cycle,
            tokens_per_block=eff_tokens_per_block, explicit_pool_blocks=eff_anchor_blocks,)
        return [[hy_kv, anchor_desc] for _ in layer_types]
    use_nvfp4_idx = (bool(nvfp4_kv and int(indexer_entry_elems) == HY_INDEXER_KV_ENTRY_ELEMS)
        if nvfp4_indexer_kv is None else bool(nvfp4_indexer_kv))
    use_fp8_idx = (bool(not use_nvfp4_idx and fp8_kv and int(indexer_entry_elems) == HY_INDEXER_KV_ENTRY_ELEMS)
        if fp8_indexer_kv is None else bool(fp8_indexer_kv))
    if use_nvfp4_idx:
        idx_entry_elems = HY_INDEXER_KV_ENTRY_BYTES_NVFP4
        idx_dtype = DataType.TYPE_UINT8
    elif use_fp8_idx:
        idx_entry_elems = HY_INDEXER_KV_ENTRY_BYTES_FP8
        idx_dtype = DataType.TYPE_UINT8
    else:
        idx_entry_elems = int(indexer_entry_elems)
        idx_dtype = dtype
    indexer_kv = _hy4_desc(INDEXER_KV_TAG, idx_entry_elems, idx_dtype)
    swa_kv = _hy4_desc(SWA_KV_TAG, mla_entry_elems, mla_dtype)
    if swa_pool_blocks is None:
        eff_swa_blocks = compute_hy4_swa_pool_blocks(sliding_window_size, eff_tokens_per_block)
    elif int(swa_pool_blocks) > 0:
        eff_swa_blocks = max(2, int(swa_pool_blocks))
    else:
        eff_swa_blocks = 0
    _apply_swa_policy(swa_kv, sliding_window_size=int(sliding_window_size), tokens_per_block=eff_tokens_per_block,
        explicit_pool_blocks=eff_swa_blocks,)
    descs = []
    for idx, layer_type in enumerate(layer_types):
        if layer_type == "indexed_attention":
            has_own_indexer = (indexer_types is None or idx >= len(indexer_types) or str(indexer_types[idx]) == "full"
                )
            descs.append([hy_kv, indexer_kv] if has_own_indexer else [hy_kv])
        else:
            descs.append([swa_kv])
    return descs
def resolve_hy4_kv_cache_mode(model_config, kv_cache_config=None) -> str:
    """Resolve effective Hy4-Flash KV cache mode: ``'nvfp4'``, ``'fp8'``, or ``'bf16'``."""
    from rtp_llm.ops import KvCacheDataType
    hy4 = dict(model_config.hy4_config or {})
    explicit = str((hy4["kv_cache_dtype"] if "kv_cache_dtype" in hy4 else "") or "").strip().lower()
    if explicit in ("nvfp4", "fp4", "modelopt_nvfp4"):
        return "nvfp4"
    if explicit == "fp8":
        return "fp8"
    if explicit in ("bf16", "base", "bfloat16"):
        return "bf16"
    if kv_cache_config is not None and bool(kv_cache_config.fp8_kv_cache):
        return "fp8"
    attn_cfg = model_config.attn_config
    if attn_cfg is not None and attn_cfg.kv_cache_dtype == KvCacheDataType.FP8:
        return "fp8"
    quant_cfg = model_config.quant_config
    kv_algo = str((quant_cfg.kv_cache_quant_algo if quant_cfg is not None else "") or "").strip().upper()
    if kv_algo in ("NVFP4", "FP4", "MODELOPT_NVFP4"):
        return "nvfp4"
    if kv_algo == "FP8":
        return "fp8"
    if kv_algo in ("BF16", "BFLOAT16", "BASE"):
        return "bf16"
    if (
        attn_cfg is not None
        and int(attn_cfg.kv_lora_rank or 0) == 512
        and int(attn_cfg.rope_head_dim or 0) == 64
    ):
        return "fp8"
    return "bf16"
def configure_hy4_kv_cache(model_config, kv_cache_config=None):
    '``_apply_kv_cache_config`` entry: full spec replace (the DeepSeekV2'
    from rtp_llm.ops import KvCacheDataType
    kv_mode = resolve_hy4_kv_cache_mode(model_config, kv_cache_config)
    if kv_mode == "fp8":
        model_config.attn_config.kv_cache_dtype = KvCacheDataType.FP8
    fp8_kv = kv_mode == "fp8"
    nvfp4_kv = kv_mode == "nvfp4"
    if fp8_kv or nvfp4_kv:
        kv_lora_rank = int(model_config.attn_config.kv_lora_rank or 0)
        rope_head_dim = int(model_config.attn_config.rope_head_dim or 0)
        if kv_lora_rank != 512 or rope_head_dim != 64:
            err_prefix = ("HY4_NVFP4_KV_GEOMETRY_UNSUPPORTED" if nvfp4_kv else "HY4_FP8_KV_GEOMETRY_UNSUPPORTED")
            mode_label = "NVFP4 432B" if nvfp4_kv else "FlashMLA 656B FP8"
            raise ValueError(f"{err_prefix}: {mode_label} KV cache "
                f"requires kv_lora_rank=512, rope_head_dim=64, got " f"({kv_lora_rank}, {rope_head_dim})")
    hy4 = dict(model_config.hy4_config or {})
    n_layers = int(model_config.num_layers)
    from rtp_llm.models.hy4flash.weight import _layer_type
    def _h(key: str, default=None):
        return hy4[key] if key in hy4 else default

    layer_types = [_layer_type(_h("layer_types") or ["sliding_attention"] * n_layers, idx)
        for idx in range(n_layers)]
    raw_indexer_types = _h("indexer_types")
    indexer_types = ([str(x) for x in raw_indexer_types[:n_layers]] if raw_indexer_types else None)
    is_mtp = bool(model_config.is_mtp)
    idx_dim = int(_h("compressed_indexer_head_dim") or HY_INDEXER_KV_ENTRY_ELEMS)
    use_compressed = bool(
        _h(
            "use_compressed_indexer",
            "compressed_indexer_compress_ratio" in hy4 or "compressed_indexer_group_topk" in hy4,
        )
    )
    fp8_indexer_kv = bool(fp8_kv and (not is_mtp) and use_compressed and idx_dim == HY_INDEXER_KV_ENTRY_ELEMS)
    nvfp4_indexer_kv = bool(nvfp4_kv and (not is_mtp) and use_compressed and idx_dim == HY_INDEXER_KV_ENTRY_ELEMS)
    indexer_entry_elems = (dfly_anchor_shard_elems(int(model_config.hidden_size), n_layers) if is_mtp
        else HY_INDEXER_KV_ENTRY_ELEMS)
    sliding_window_size = int(model_config.attn_config.sliding_window or _h("sliding_window") or 0)
    tokens_per_block = int((kv_cache_config.seq_size_per_block if kv_cache_config else 0)
        or model_config.attn_config.tokens_per_block or _DEFAULT_TOKENS_PER_BLOCK)
    swa_pool_override = (int(kv_cache_config.swa_pool_blocks or 0) if kv_cache_config else 0)
    reuse_cache = bool(kv_cache_config.reuse_cache) if kv_cache_config else False
    reuse_tail = (int(kv_cache_config.reuse_cache_tail_blocks or 0) if kv_cache_config else 0)
    gen_num_per_cycle = max(1, int(model_config.gen_num_per_cycle or 5))
    swa_pool_blocks = _resolve_hy4_swa_pool_blocks(sliding_window_size, tokens_per_block,
        swa_pool_override=swa_pool_override, reuse_cache=reuse_cache, max_seq_len=int(model_config.max_seq_len or 0),
        reuse_cache_tail_blocks=reuse_tail,)
    dfly_anchor_pool_blocks = (compute_hy4_dfly_anchor_pool_blocks(tokens_per_block,
        gen_num_per_cycle=gen_num_per_cycle, max_seq_len=int(model_config.max_seq_len or 0),) if is_mtp else None)
    kv_dtype = DataType.TYPE_BF16
    descs = build_hy4_kv_cache_spec_descs(layer_types, kv_dtype, indexer_types=indexer_types,
        indexer_entry_elems=indexer_entry_elems, sliding_window_size=sliding_window_size,
        tokens_per_block=tokens_per_block, swa_pool_blocks=swa_pool_blocks, is_mtp=is_mtp,
        gen_num_per_cycle=gen_num_per_cycle, dfly_anchor_pool_blocks=dfly_anchor_pool_blocks, fp8_kv=fp8_kv,
        fp8_indexer_kv=fp8_indexer_kv, nvfp4_kv=nvfp4_kv, nvfp4_indexer_kv=nvfp4_indexer_kv,)
    model_config.hybrid_attention_config.hybrid_attention_types = [HybridAttentionType.NONE] * n_layers
    model_config.kv_cache_spec_descs = descs
    model_config.cache_min_replay_tokens = 1
    model_config.cache_key_hash_seed = HY_CACHE_KEY_HASH_SEED
def reconcile_hy4_kv_cache_with_engine_config(model_config, engine_config) -> None:
    """Refine SWA / dfly_anchor pool capacity once ``EngineConfig`` bounds are finalized."""
    descs = model_config.kv_cache_spec_descs
    if not descs:
        return
    hy4 = dict(model_config.hy4_config or {})
    kv_cfg = engine_config.kv_cache_config
    sliding_window_size = int(
        model_config.attn_config.sliding_window
        or (hy4["sliding_window"] if "sliding_window" in hy4 else 0)
        or 0
    )
    tokens_per_block = int(kv_cfg.seq_size_per_block or model_config.attn_config.tokens_per_block
        or _DEFAULT_TOKENS_PER_BLOCK)
    max_concurrency = max(int(engine_config.runtime_config.max_generate_batch_size or 0),
        int(engine_config.concurrency_config.concurrency_limit or 0), 1,)
    scheduler_cfg = engine_config.runtime_config.fifo_scheduler_config
    max_ctx = max(0, int(scheduler_cfg.max_context_batch_size or 0))
    prefill_chunk_size = max(0, int(scheduler_cfg.prefill_chunk_size or 0))
    gen_num_per_cycle = int(engine_config.sp_config.gen_num_per_cycle or 0)
    swa_blocks = _resolve_hy4_swa_pool_blocks(sliding_window_size, tokens_per_block,
        swa_pool_override=int(kv_cfg.swa_pool_blocks or 0), reuse_cache=bool(kv_cfg.reuse_cache),
        max_concurrency=max_concurrency, max_context_batch_size=max_ctx, gen_num_per_cycle=gen_num_per_cycle,
        max_seq_len=int(model_config.max_seq_len or 0),
        reuse_cache_tail_blocks=int(kv_cfg.reuse_cache_tail_blocks or 0),)
    anchor_gen = max(1, int(gen_num_per_cycle or model_config.gen_num_per_cycle or 5))
    anchor_blocks = compute_hy4_dfly_anchor_pool_blocks(tokens_per_block, max_concurrency=max_concurrency,
        max_context_batch_size=max_ctx, gen_num_per_cycle=anchor_gen, max_seq_len=int(model_config.max_seq_len or 0),
        prefill_chunk_size=prefill_chunk_size,)
    updated = False
    new_descs = []
    for layer_descs in descs:
        new_layer = []
        for desc in layer_descs:
            if desc.tag == SWA_KV_TAG:
                _apply_swa_policy(desc, sliding_window_size=sliding_window_size, tokens_per_block=tokens_per_block,
                    explicit_pool_blocks=swa_blocks,)
                updated = True
            elif desc.tag == DFLY_ANCHOR_TAG:
                _apply_dfly_anchor_policy(desc, gen_num_per_cycle=anchor_gen, tokens_per_block=tokens_per_block,
                    explicit_pool_blocks=anchor_blocks,)
                updated = True
            new_layer.append(desc)
        new_descs.append(new_layer)
    if updated:
        model_config.kv_cache_spec_descs = new_descs
