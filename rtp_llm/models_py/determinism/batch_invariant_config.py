"""Validate and apply startup settings for batch-invariant inference."""

from typing import TYPE_CHECKING

import torch

from rtp_llm.device.device_type import is_cuda, is_ppu
from rtp_llm.ops import DataType, KvCacheDataType, RoleType, SpeculativeType, TaskType
from rtp_llm.utils.weight_type import WEIGHT_TYPE

if TYPE_CHECKING:
    from rtp_llm.config.engine_config import EngineConfig
    from rtp_llm.config.model_config import ModelConfig


def is_qwen3_8b_dense(model: "ModelConfig") -> bool:
    return (
        model.model_type,
        model.num_layers,
        model.hidden_size,
        model.inter_size,
    ) == ("qwen_3", 36, 4096, 12288)


def apply_batch_invariant_config(engine: "EngineConfig", model: "ModelConfig") -> None:
    if model.model_type == "deepseek_v4":
        _apply_ppu_flash_config(engine, model)
        return

    hw = engine.hw_kernel_config
    attn = model.attn_config
    is_moe = model.model_type == "qwen_3_moe"
    heads = (attn.head_num, attn.kv_head_num, attn.size_per_head)
    if is_moe:
        # The MoE loader uses inter_size for shared experts. The 30B has none.
        ffn = (model.inter_size, model.expert_num, model.moe_k, model.moe_inter_size)
        supported = (model.num_layers, model.hidden_size, heads, ffn) == (
            48,
            2048,
            (32, 4, 128),
            (0, 128, 8, 768),
        )
    else:
        supported = is_qwen3_8b_dense(model) and heads == (32, 8, 128)
    if not supported:
        raise ValueError(
            "RTP_BATCH_INVARIANT=1 requires Qwen3-8B Dense or Qwen3-30B-A3B"
        )

    parallel = engine.parallelism_config
    cp = parallel.prefill_cp_config
    cache = engine.kv_cache_config
    conflicts = []
    if not is_cuda() or torch.cuda.get_device_capability() != (10, 3):
        conflicts.append("requires an SM103 CUDA GPU")
    if (
        parallel.local_world_size != parallel.world_size
        or (parallel.dp_size, parallel.ep_size, parallel.pp_size) != (1, 1, 1)
        or cp.is_enabled()
        or cp.is_prefill_enabled()
        or parallel.role_type != RoleType.PDFUSION
    ):
        conflicts.append(
            "requires single-node PDFUSION (local_world_size=world_size) with "
            "DP=EP=PP=1 and context parallelism disabled"
        )
    try:
        checkpoint_dtype = WEIGHT_TYPE.from_str(str(model.config_dtype))
    except ValueError:
        checkpoint_dtype = None
    if (
        checkpoint_dtype is not WEIGHT_TYPE.BF16
        or model.data_type != DataType.TYPE_BF16
        or model.quant_config is not None
    ):
        conflicts.append("requires unquantized BF16 weights and BF16 activations")
    if model.task_type != TaskType.LANGUAGE_MODEL or model.lora_infos:
        conflicts.append("requires text generation with LoRA disabled")
    if getattr(model, "headwise_config", None):
        conflicts.append("does not support HeadWise attention (headwise_config)")
    if hw.enable_cuda_graph and hw.generation_prefill_capture_token_buckets:
        conflicts.append(
            "supports decode CUDA Graph only. Leave GENERATION_PREFILL_CAPTURE_CONFIG empty"
        )
    if engine.sp_config.type != SpeculativeType.NONE:
        conflicts.append("requires speculative decoding to be disabled")
    if engine.runtime_config.use_batch_decode_scheduler:
        conflicts.append("requires USE_BATCH_DECODE_SCHEDULER to be disabled")
    if attn.kv_cache_dtype != KvCacheDataType.BASE:
        conflicts.append("requires BF16 KV cache")
    if (
        cache.reuse_cache
        or cache.enable_remote_cache
        or cache.enable_disk_cache
        or cache.enable_memory_cache
        or cache.multi_task_prompt
        or cache.multi_task_prompt_str
        or cache.multi_task_prompt_tokens
    ):
        conflicts.append(
            "requires prefix reuse, task prompts and external KV caches to be disabled"
        )
    if is_moe:
        moe = engine.moe_config
        if (
            moe.moe_strategy not in ("auto", "no_quant_cpp")
            or not moe.use_all_gather
            or moe.use_deepep_moe
            or moe.use_mori_ep
        ):
            conflicts.append(
                "requires the local BF16 MoE strategy with USE_ALL_GATHER enabled "
                "and DeepEP and MoriEP disabled"
            )
        if (
            moe.fake_balance_expert
            or model.eplb_config.enable_eplb()
            or model.eplb_config.redundant_expert
            or model.phy2log_path
        ):
            conflicts.append(
                "requires the original expert ordering without EPLB or fake balancing"
            )
    if conflicts:
        raise ValueError("RTP_BATCH_INVARIANT=1:\n" + "\n".join(conflicts))

    hw.enable_dynamic_decode_backend = False
    hw.enable_decode_cascade_attention = False
    # The invariant projection accumulates BF16 products directly into FP32 logits.
    model.enable_fp32_lm_head = False
    if is_moe:
        # Select the BF16 backend that implements fixed-order expert projections.
        engine.moe_config.moe_strategy = "no_quant_cpp"


def _apply_ppu_flash_config(engine: "EngineConfig", model: "ModelConfig") -> None:
    hw = engine.hw_kernel_config
    attn = model.attn_config
    parallel = engine.parallelism_config
    cache = engine.kv_cache_config
    moe = engine.moe_config
    errors = []

    if not is_ppu() or torch.cuda.get_device_capability() != (8, 9):
        errors.append("DeepSeek V4 Flash requires M890P PPU")
    if (
        model.num_layers,
        model.hidden_size,
        (attn.head_num, attn.kv_head_num, attn.size_per_head),
        (attn.sliding_window, attn.indexer_topk),
        (model.expert_num, model.moe_k, model.n_shared_experts, model.moe_inter_size),
    ) != (43, 4096, (64, 1, 512), (128, 512), (256, 6, 1, 2048)):
        errors.append("requires the DeepSeek V4 Flash model geometry")
    if set(attn.layer_compress_ratios) != {0, 4, 128}:
        errors.append("requires the Flash SWA/CSA/HCA attention schedule")
    quant = model.quant_config
    if (
        model.data_type != DataType.TYPE_BF16
        or quant is None
        or quant.get_method() != "FP8_PER_BLOCK"
        or quant.group_size() != 128
        or model.expert_weight_dtype not in ("", None, "fp4")
    ):
        errors.append(
            "requires block-128 FP8 weights, MXFP4 routed experts and BF16 activations"
        )
    if (
        attn.kv_cache_dtype != KvCacheDataType.FP8
        or (attn.tokens_per_block, attn.kernel_tokens_per_block) != (256, 256)
    ):
        errors.append("requires FP8 KV and matching 256-token physical and kernel pages")

    tp, dp, ep = parallel.tp_size, parallel.dp_size, parallel.ep_size
    world = parallel.world_size
    cp = parallel.prefill_cp_config
    if (
        parallel.pp_size != 1
        or parallel.local_world_size != world
        or cp.is_enabled()
        or cp.is_prefill_enabled()
    ):
        errors.append("requires single-node workers with PP1 and CP disabled for each PD role")
    if parallel.role_type == RoleType.PREFILL:
        if tp not in (1, 2, 4, 8) or world != tp or (dp, ep) != (1, 1):
            errors.append("Prefill requires TP1/2/4/8 with DP1 and EP1")
    elif parallel.role_type == RoleType.DECODE:
        if tp != 1 or dp != world or ep != world or ep <= 1 or 256 % ep:
            errors.append("Decode requires TP1 and DP=EP=world_size>1 dividing 256 experts")
        if (
            not moe.use_deepep_moe
            or not moe.use_deepep_low_latency
            or moe.use_deepep_internode
            or moe.use_all_gather
            or moe.use_mori_ep
        ):
            errors.append("Decode requires the local low-latency DeepEP backend")
    else:
        errors.append("requires separate PREFILL and DECODE workers")

    if hw.enable_cuda_graph and hw.generation_prefill_capture_token_buckets:
        errors.append("leave generation-prefill CUDA Graph buckets empty")
    if engine.sp_config.type != SpeculativeType.NONE:
        errors.append("requires speculative decoding to be disabled")
    if engine.runtime_config.use_batch_decode_scheduler:
        errors.append("requires USE_BATCH_DECODE_SCHEDULER to be disabled")
    if model.task_type != TaskType.LANGUAGE_MODEL or model.lora_infos:
        errors.append("requires text generation with LoRA disabled")
    if (
        moe.fake_balance_expert
        or model.eplb_config.enable_eplb()
        or model.eplb_config.redundant_expert
        or model.phy2log_path
    ):
        errors.append("requires checkpoint expert ordering with EPLB and fake balancing disabled")
    if (
        cache.reuse_cache
        or cache.enable_remote_cache
        or cache.enable_disk_cache
        or cache.enable_memory_cache
        or cache.multi_task_prompt
        or cache.multi_task_prompt_str
        or cache.multi_task_prompt_tokens
    ):
        errors.append("requires prefix reuse, task prompts and external KV caches to be disabled")
    if errors:
        raise ValueError("RTP_BATCH_INVARIANT=1 for DeepSeek V4 Flash:\n" + "\n".join(errors))

    hw.enable_dynamic_decode_backend = False
    hw.enable_decode_cascade_attention = False
    model.enable_fp32_lm_head = False
