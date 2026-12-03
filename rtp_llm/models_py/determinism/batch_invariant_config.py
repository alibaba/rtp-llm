"""Validate and apply startup settings for batch-invariant Qwen inference."""

from typing import TYPE_CHECKING

import torch

from rtp_llm.device.device_type import is_cuda
from rtp_llm.ops import (
    DataType,
    HybridAttentionType,
    KvCacheDataType,
    RoleType,
    SpeculativeType,
    TaskType,
    VitSeparation,
)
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


# Qwen3.8-Flash-Next shares M11's qwen4_exp decoder but ships BF16 experts.
# The 8-layer proxy keeps the released 48-layer width, experts and PLE layer.
_QWEN38_LAYERS = (48, 8)
_QWEN38_SHAPE = (2560, (24, 2, 256), (640, 512, 10, 640))
# BF16 MegaMoE moves tokens over NVLink peer memory, so one group must stay
# inside an NVLink domain. Each rank combines its own tokens in a fixed order.
_QWEN38_EP_SIZES = (8, 16, 32)


def _check_qwen4(
    engine: "EngineConfig", model: "ModelConfig", conflicts: list, is_m11: bool
) -> None:
    attn = model.attn_config
    name = "Qwen4-Max M11" if is_m11 else "Qwen3.8-Flash-Next"
    # Use the geometry already parsed by the Qwen4 loader, including layer order.
    cycle = [HybridAttentionType.LINEAR] * 3 + [HybridAttentionType.NONE]
    indexer_heads = 8 if is_m11 else 4
    if (
        getattr(model, "_qwen4_mxfp4_source", False) != is_m11
        or model.quantization
        or not (attn.is_sparse and attn.use_sparse_gqa_fmha)
        or list(model.hybrid_attention_config.hybrid_attention_types)
        != cycle * (model.num_layers // len(cycle))
        or model.hc_mult != 4
        or model._qwen4_ple_layer_ids != [2]
        or (attn.indexer_head_num, attn.indexer_head_dim, model._qwen4_indexer_kv_heads)
        != (indexer_heads, 128, 1)
        or (model._qwen4_indexer_budget, model._qwen4_indexer_compress_ratio)
        != (2048, 4)
    ):
        weights = "MXFP4" if is_m11 else "BF16"
        conflicts.append(f"requires the native {name} {weights} GDN/QSA/PLE checkpoint")
    if model.linear_attention_config.ssm_state_dtype != DataType.TYPE_FP32:
        conflicts.append(f"{name} requires FP32 SSM state")
    if model.vit_separation != VitSeparation.VIT_SEPARATION_REMOTE:
        conflicts.append(f"{name} requires a text worker with vit_separation=2")
    if is_m11 and engine.hw_kernel_config.enable_cuda_graph:
        conflicts.append(f"{name} requires eager execution with CUDA Graph disabled")
    if (attn.tokens_per_block, attn.kernel_tokens_per_block) != (128, 128):
        conflicts.append(f"{name} requires BF16 KV cache with 128-token pages")
    moe = engine.moe_config
    strategies = ("mega_moe",) if is_m11 else ("auto", "bf16_mega_moe")
    if moe.moe_strategy not in strategies or moe.use_deepep_moe or moe.use_mori_ep:
        conflicts.append(
            "M11 requires native mega_moe with DeepEP and MoriEP disabled"
            if is_m11
            else f"{name} requires BF16 MegaMoE (MOE_STRATEGY=auto or "
            "bf16_mega_moe) with DeepEP and MoriEP disabled"
        )


def apply_batch_invariant_config(engine: "EngineConfig", model: "ModelConfig") -> None:
    hw = engine.hw_kernel_config
    attn = model.attn_config
    is_qwen4 = model.model_type == "qwen4_exp"
    is_moe = model.model_type == "qwen_3_moe" or is_qwen4
    is_m11 = is_qwen38 = False
    heads = (attn.head_num, attn.kv_head_num, attn.size_per_head)
    if is_moe:
        # inter_size is the width of the shared expert for these MoE loaders.
        ffn = (model.inter_size, model.expert_num, model.moe_k, model.moe_inter_size)
        shape = (model.num_layers, model.hidden_size, heads, ffn)
        if is_qwen4:
            is_m11 = shape == (60, 8192, (64, 4, 256), (2048, 768, 10, 2048))
            is_qwen38 = shape[0] in _QWEN38_LAYERS and shape[1:] == _QWEN38_SHAPE
            supported = is_m11 or is_qwen38
        else:
            supported = shape == (48, 2048, (32, 4, 128), (0, 128, 8, 768))
    else:
        supported = is_qwen3_8b_dense(model) and heads == (32, 8, 128)
    if not supported:
        raise ValueError(
            "RTP_BATCH_INVARIANT=1 requires Qwen3-8B Dense, Qwen3-30B-A3B, "
            "Qwen4-Max M11 or Qwen3.8-Flash-Next"
        )

    parallel = engine.parallelism_config
    cp = parallel.prefill_cp_config
    cache = engine.kv_cache_config
    conflicts = []
    # Qwen3.8-Flash-Next is also served on B200 and GB200.
    capabilities = ((10, 0), (10, 3)) if is_qwen38 else ((10, 3),)
    if not is_cuda() or torch.cuda.get_device_capability() not in capabilities:
        gpus = " or ".join(f"SM{major}{minor}" for major, minor in capabilities)
        conflicts.append(f"requires an {gpus} CUDA GPU")
    if is_qwen4:
        _check_qwen4(engine, model, conflicts, is_m11)
    if is_m11:
        topology_supported = (
            parallel.tp_size == parallel.ffn_tp_size == 1
            and parallel.world_size == parallel.local_world_size == 8
            and (parallel.dp_size, parallel.ep_size, parallel.pp_size) == (8, 8, 1)
        )
        layout = "single-node PDFUSION TP1/DP8/EP8 with world_size=local_world_size=8"
    elif is_qwen38:
        topology_supported = (
            parallel.tp_size == parallel.ffn_tp_size == 1
            and parallel.world_size in _QWEN38_EP_SIZES
            and parallel.dp_size == parallel.ep_size == parallel.world_size
            and parallel.pp_size == 1
        )
        layout = "PDFUSION TP1 with DP=EP=WORLD_SIZE in {8, 16, 32}"
    else:
        topology_supported = (
            parallel.local_world_size == parallel.world_size
            and (parallel.dp_size, parallel.ep_size, parallel.pp_size) == (1, 1, 1)
        )
        layout = "single-node PDFUSION (local_world_size=world_size) with DP=EP=PP=1"
    if (
        not topology_supported
        or cp.is_enabled()
        or cp.is_prefill_enabled()
        or parallel.role_type != RoleType.PDFUSION
    ):
        conflicts.append(f"requires {layout} and context parallelism disabled")
    try:
        checkpoint_dtype = WEIGHT_TYPE.from_str(str(model.config_dtype))
    except ValueError:
        checkpoint_dtype = None
    if (
        checkpoint_dtype is not WEIGHT_TYPE.BF16
        or model.data_type != DataType.TYPE_BF16
        or model.quant_config is not None
    ):
        conflicts.append(
            "M11 requires BF16 dense weights and activations with native MXFP4 experts"
            if is_m11
            else "requires unquantized BF16 weights and BF16 activations"
        )
    if model.task_type != TaskType.LANGUAGE_MODEL or model.lora_infos:
        conflicts.append("requires text generation with LoRA disabled")
    if getattr(model, "headwise_config", None):
        conflicts.append("does not support HeadWise attention (headwise_config)")
    if (
        not is_m11
        and hw.enable_cuda_graph
        and hw.generation_prefill_capture_token_buckets
    ):
        conflicts.append(
            "supports decode CUDA Graph only. Leave GENERATION_PREFILL_CAPTURE_CONFIG empty"
        )
    if engine.sp_config.type != SpeculativeType.NONE:
        conflicts.append("requires speculative decoding to be disabled")
    if engine.runtime_config.use_batch_decode_scheduler:
        conflicts.append("requires USE_BATCH_DECODE_SCHEDULER to be disabled")
    if attn.kv_cache_dtype != KvCacheDataType.BASE:
        conflicts.append("requires BF16 KV cache")
    # Qwen3.8-Flash-Next restores GDN, PLE and QSA state from 128-token pages
    # written in the same process. Other caches may come from another build.
    if (
        (cache.reuse_cache and not is_qwen38)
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
        if not is_qwen4 and (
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

    hw.enable_decode_cascade_attention = False
    # The invariant projection accumulates BF16 products directly into FP32 logits.
    model.enable_fp32_lm_head = False
    if is_qwen4:
        model.mm_model_config.is_multimodal = False
    if is_qwen38:
        # BF16 MegaMoE is selected by name only. Its kernel owns dispatch, both
        # expert projections and the per-token combine.
        engine.moe_config.moe_strategy = "bf16_mega_moe"
    elif is_moe and not is_m11:
        # Select the BF16 backend that implements fixed-order expert projections.
        engine.moe_config.moe_strategy = "no_quant_cpp"
