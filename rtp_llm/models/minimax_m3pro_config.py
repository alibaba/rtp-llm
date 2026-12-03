"""Checkpoint configuration for MiniMax-M3Pro."""

import os

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.models.minimax_m3pro_kv_cache import build_m3pro_kv_cache_descs

M3PRO_DIALOGUE_END_TOKEN_ID = 200021


def resolve_m3pro_moe_strategy(strategy, role):
    from rtp_llm.ops import RoleType

    if strategy == "auto":
        return "mega_moe_se"
    if strategy in ("gc_moe", "gc_moe_se") and role != RoleType.DECODE:
        raise ValueError(f"M3Pro {strategy} requires a dedicated decode worker")
    if strategy not in ("mega_moe", "mega_moe_se", "gc_moe", "gc_moe_se"):
        raise ValueError(f"Unsupported M3Pro MoE strategy: {strategy}")
    return strategy


def validate_m3pro_gc_warmup(engine_config, model_config):
    runtime = engine_config.runtime_config
    parallelism = engine_config.parallelism_config
    strategy = resolve_m3pro_moe_strategy(
        engine_config.moe_config.moe_strategy, parallelism.role_type
    )
    if (
        strategy in ("gc_moe", "gc_moe_se")
        and runtime.warm_up
        and runtime.use_batch_decode_scheduler
        and runtime.batch_decode_scheduler_config.batch_decode_scheduler_warmup_type
        and not model_config.mm_model_config.is_multimodal
        and not parallelism.ffn_disaggregate_config.enable_ffn_disaggregate
    ):
        raise ValueError(
            "M3Pro GC MoE on a dedicated decode worker requires decode warmup. "
            "Set --batch_decode_scheduler_warmup_type=0."
        )


def configure_m3pro_model(config: ModelConfig, checkpoint: dict) -> None:
    text = checkpoint.get("text_config", checkpoint)
    sparse = text["sparse_attention_config"]
    quant = checkpoint["quantization_config"]
    layers = int(text["num_hidden_layers"])
    freq = text["moe_layer_freq"]
    sparse_freq = sparse["sparse_attention_freq"]
    # Debug-only bring-up hook: truncate the layer stack so P/D+DSpark
    # protocol bugs iterate in ~1 min instead of ~10 min per cycle.
    # Both roles must set the same value or the KV shapes mismatch.
    _layers_override = os.environ.get("M3PRO_NUM_LAYERS_OVERRIDE")
    if _layers_override:
        _requested = int(_layers_override)
        if 0 < _requested < layers:
            layers = _requested
            freq = freq[:layers]
            sparse_freq = sparse_freq[:layers]
    if len(freq) != layers or len(sparse_freq) != layers or not all(sparse_freq):
        raise ValueError("MiniMax-M3Pro requires all layers and sparse attention")
    if freq[:4] != [0] * 4 or freq[4:] != [1] * (layers - 4):
        raise ValueError("MiniMax-M3Pro requires four dense layers followed by MoE")
    if (
        text.get("scoring_func") != "sigmoid"
        or not text.get("use_routing_bias")
        or not text.get("use_gemma_norm")
        or text.get("rope_position") != "tail"
        or int(text["num_key_value_heads"]) != 1
        or int(text["num_attention_heads"]) != 128
        or int(text["head_dim"]) != 256
    ):
        raise ValueError("MiniMax-M3Pro attention or routing contract is unsupported")
    if (
        not sparse.get("use_sparse_attention")
        or int(sparse["sparse_block_size"]) != 16
        or int(sparse["sparse_topk_blocks"]) != 128
        or sparse.get("sparse_score_type") != "max"
        or not sparse.get("sparse_enable_kv_share")
        or not sparse.get("sparse_index_q4k4")
        or int(sparse["sparse_num_index_heads"]) != 16
        or int(sparse["sparse_index_dim"]) != 128
        or int(sparse["value_head_dim"]) != 192
        or sparse.get("sparse_enable_vo_rope") is not False
        or not sparse.get("sparse_kvshare_value_drop_rope_dim")
        or int(sparse["sparse_indexer_lookahead_num_layers"]) != 2
        or int(sparse["sparse_indexer_lookahead_start_layer"]) != 2
        or sparse.get("sparse_indexer_lookahead_source") != "pre_ffn_norm"
        or sparse.get("sparse_index_compress_type") != "softmax_pool"
        or int(sparse["sparse_index_compress_centroids"]) != 4
        or sparse.get("index_k_quant_type", quant.get("index_k_quant_type")) != "nvfp4"
    ):
        raise ValueError("MiniMax-M3Pro sparse attention contract is unsupported")
    if (
        quant.get("quant_method") != "mxfp8"
        or quant.get("weight_block_size") != [1, 32]
        or quant.get("attention_quant_algo") != "FP8"
        or quant.get("kv_cache_quant_algo") != "FP8"
        or quant.get("moe_quant_algo") != "NVFP4"
        or quant.get("moe_quant_format") != "nvfp4-pack-quantized"
    ):
        raise ValueError("MiniMax-M3Pro checkpoint quantization is unsupported")

    attn = config.attn_config
    config.hidden_size = int(text["hidden_size"])
    config.num_layers = layers
    config.vocab_size = int(text["vocab_size"])
    config.max_seq_len = max(config.max_seq_len, int(text["max_position_embeddings"]))
    config.layernorm_eps = float(text["rms_norm_eps"])
    config.tie_word_embeddings = bool(text["tie_word_embeddings"])
    config.qk_norm = bool(text["use_qk_norm"])
    config.norm_type = "rmsnorm"
    config.activation_type = "SiGLU"
    config.has_pre_decoder_layernorm = False
    config.has_post_decoder_layernorm = True
    config.moe_layer_index = [i for i, enabled in enumerate(freq) if enabled]
    config.expert_num = int(text["num_local_experts"])
    config.moe_k = int(text["num_experts_per_tok"])
    config.moe_inter_size = int(text["intermediate_size"])
    config.inter_size = int(text["dense_intermediate_size"])
    config.n_shared_experts = int(text["n_shared_experts"])
    config.moe_style = 2
    config.scoring_func = 1  # sigmoid
    # The production M3 Pro checkpoint serializes the inherited default as
    # JSON null.  ``bool(None)`` would silently disable the required top-k
    # normalization and amplify that error through every MoE layer.
    norm_topk_prob = text.get("norm_topk_prob")
    if norm_topk_prob not in (None, True):
        raise ValueError("MiniMax-M3Pro requires normalized top-k routing")
    config.has_moe_norm = True
    config.moe_n_group = 1
    config.moe_topk_group = 1
    config.routed_scaling_factor = float(text["routed_scaling_factor"])
    config.swiglu_alpha = float(text["swiglu_alpha"])
    config.swiglu_limit = float(text["swiglu_limit"])
    config.expert_weight_dtype = "fp4"
    config.enable_fp32_lm_head = False
    # The tokenizer exposes 200020 as EOS, but M3 Pro text checkpoints emit
    # 200021 ("]!d~[") to end an assistant turn. Register it model-wide so
    # callers do not need to pass an OpenAI `stop` override on every request.
    config.special_tokens.stop_words_id_list = [[M3PRO_DIALOGUE_END_TOKEN_ID]]

    attn.head_num = int(text["num_attention_heads"])
    attn.kv_head_num = int(text["num_key_value_heads"])
    attn.size_per_head = int(text["head_dim"])
    rope_scaling = text["rope_scaling"]
    if rope_scaling.get("rope_type") != "yarn":
        raise ValueError("MiniMax-M3Pro requires YaRN RoPE")
    attn.rope_config.style = 5
    attn.rope_config.base = int(text["rope_theta"])
    attn.rope_config.dim = int(text["rotary_dim"])
    attn.rope_config.offset = int(text["head_dim"]) - int(text["rotary_dim"])
    attn.rope_config.scale = float(rope_scaling["factor"])
    attn.rope_config.max_pos = int(rope_scaling["original_max_position_embeddings"])
    attn.rope_config.factor1 = float(rope_scaling["beta_slow"])
    attn.rope_config.factor2 = float(rope_scaling["beta_fast"])
    attn.rope_config.mscale = float(rope_scaling["attention_factor"])
    config.m3pro_sparse_config = {
        "index_dim": int(sparse["sparse_index_dim"]),
        "index_heads": int(sparse["sparse_num_index_heads"]),
        "value_dim": int(sparse["value_head_dim"]),
        "block_size": 16,
        "topk_blocks": 128,
        "init_blocks": int(sparse["sparse_init_block"]),
        "local_blocks": int(sparse["sparse_local_block"]),
        "lookahead_layers": int(sparse["sparse_indexer_lookahead_num_layers"]),
        "lookahead_start_layer": int(sparse["sparse_indexer_lookahead_start_layer"]),
        "lookahead_source": sparse["sparse_indexer_lookahead_source"],
        "compress_type": sparse["sparse_index_compress_type"],
        "compress_centroids": int(sparse["sparse_index_compress_centroids"]),
    }
    config.prepacked_nvfp4_moe = True
    config.dspark_noise_token_id = int(text["dflash_config"]["mask_token_id"])
    config.dspark_target_layer_ids = [int(x) for x in text["dspark_target_layer_ids"]]
    config.dspark_markov_rank = int(text["dspark_markov_rank"])


def finalize_m3pro_kv_cache(config: ModelConfig) -> None:
    attn = config.attn_config
    physical = int(attn.tokens_per_block)
    kernel = int(attn.kernel_tokens_per_block)
    if (physical, kernel) in ((8, 0), (64, 64)):
        attn.tokens_per_block = 16
        attn.kernel_tokens_per_block = 16
    elif physical != 16 or kernel != 16:
        raise ValueError(
            "MiniMax-M3Pro requires physical and kernel page size 16; "
            f"got {physical} and {kernel}"
        )
    config.kv_cache_spec_descs = build_m3pro_kv_cache_descs(
        config.num_layers,
        attn.kv_head_num,
        attn.size_per_head,
        config.m3pro_sparse_config["index_dim"],
    )
