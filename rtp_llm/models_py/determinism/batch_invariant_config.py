"""Validate and apply startup settings for batch-invariant text generation."""

import os
from typing import TYPE_CHECKING

import torch

from rtp_llm.device.device_type import is_cuda
from rtp_llm.ops import (
    DataType,
    KvCacheDataType,
    RoleType,
    SpeculativeType,
    TaskType,
    VitSeparation,
)
from rtp_llm.utils.util import get_config_from_path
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


def _supported_topologies(
    model: "ModelConfig",
) -> tuple[tuple[int, int, int], ...] | None:
    """Return supported (TP, DP, EP) layouts. Qwen3 defers TP sizing to its loader."""
    attn = model.attn_config
    if model.model_type == "glm_5":
        if not (
            attn.use_mla
            and attn.is_sparse
            and (
                model.num_layers,
                model.hidden_size,
                model.expert_num,
                model.moe_k,
                model.moe_inter_size,
            )
            == (78, 6144, 256, 8, 2048)
            and (
                attn.head_num,
                attn.q_lora_rank,
                attn.kv_lora_rank,
                attn.nope_head_dim,
                attn.rope_head_dim,
                attn.v_head_dim,
            )
            == (64, 2048, 512, 192, 64, 256)
            and (attn.indexer_head_num, attn.indexer_head_dim, attn.indexer_topk)
            == (32, 128, 2048)
            and (model.moe_n_group, model.moe_topk_group, model.scoring_func)
            == (1, 1, 1)
        ):
            raise ValueError(
                "RTP_BATCH_INVARIANT=1 requires a supported GLM-5 DSA checkpoint"
            )
        return (
            (1, 1, 1),
            (2, 1, 2),
            (4, 1, 4),
            (8, 1, 8),
            (1, 2, 2),
            (1, 4, 4),
            (1, 8, 8),
        )
    if model.model_type in ("deepseek_v4", "deepseek_v41"):
        v41 = model.model_type == "deepseek_v41"
        # These are the unsharded Flash checkpoints. Pro uses the same V4
        # registration, with different dimensions and expert sharding.
        expected = (40, 5120, 384, 2304) if v41 else (43, 4096, 256, 2048)
        if (
            (
                model.num_layers,
                model.hidden_size,
                model.expert_num,
                model.moe_inter_size,
            )
            != expected
            or model.moe_k != 6
            or model.hc_mult != 4
            or (attn.head_num, attn.kv_head_num, attn.size_per_head) != (64, 1, 512)
            or (attn.rope_head_dim, attn.indexer_head_dim) != (64, 128)
            or set(attn.layer_compress_ratios) != ({0, 1, 2} if v41 else {0, 4, 128})
        ):
            raise ValueError(
                "RTP_BATCH_INVARIANT=1 requires a DeepSeek Flash checkpoint"
            )
        return ((4, 1, 4),) if v41 else ((2, 1, 2),)
    ffn = (
        (model.inter_size, model.expert_num, model.moe_k, model.moe_inter_size)
        if model.model_type in ("qwen_3_moe", "qwen35_moe")
        else (model.inter_size,)
    )
    shape = (
        model.model_type,
        model.num_layers,
        model.hidden_size,
        attn.head_num,
        attn.kv_head_num,
        attn.size_per_head,
        ffn,
    )
    if (is_qwen3_8b_dense(model) and shape[3:6] == (32, 8, 128)) or shape == (
        "qwen_3_moe",
        48,
        2048,
        32,
        4,
        128,
        (0, 128, 8, 768),
    ):
        return None
    if shape == ("qwen35_moe", 40, 2048, 16, 2, 256, (512, 256, 8, 512)):
        return ((1, 1, 1), (1, 4, 4))
    if shape == ("qwen35_moe", 60, 4096, 32, 2, 256, (1024, 512, 10, 1024)):
        return ((4, 1, 1), (4, 1, 4))
    raise ValueError(
        "RTP_BATCH_INVARIANT=1 requires Qwen3-8B Dense, Qwen3-30B-A3B, "
        "Qwen3.6-35B-A3B, Qwen3.5-397B-A17B, DeepSeek-V4-Flash, DeepSeek-V4.1-Flash, "
        "GLM-5.1, GLM-5.2 or GLM-5.3"
    )


def apply_batch_invariant_config(engine: "EngineConfig", model: "ModelConfig") -> None:
    hw = engine.hw_kernel_config
    attn = model.attn_config
    layouts = _supported_topologies(model)
    deepseek = model.model_type in ("deepseek_v4", "deepseek_v41")
    v41 = model.model_type == "deepseek_v41"
    hybrid = model.model_type == "qwen35_moe"
    glm = model.model_type == "glm_5"
    is_moe = deepseek or hybrid or glm or model.model_type == "qwen_3_moe"
    parallel = engine.parallelism_config
    cp = parallel.prefill_cp_config
    cache = engine.kv_cache_config
    conflicts = []
    if not is_cuda() or torch.cuda.get_device_capability() != (10, 3):
        conflicts.append("requires an SM103 CUDA GPU")
    if layouts is None:
        supported_parallel = parallel.dp_size == parallel.ep_size == 1
        layout_description = "DP=EP=PP=1"
    else:
        tp = parallel.tp_size
        supported_parallel = (
            (tp, parallel.dp_size, parallel.ep_size) in layouts
            and parallel.world_size == tp * parallel.dp_size
            and parallel.ffn_tp_size == tp
        )
        layout_description = f"TP/DP/EP in {layouts}, FFN TP=TP and PP=1"
    if (
        not supported_parallel
        or parallel.local_world_size != parallel.world_size
        or parallel.pp_size != 1
        or cp.is_enabled()
        or cp.is_prefill_enabled()
        or parallel.role_type != RoleType.PDFUSION
    ):
        conflicts.append(
            "requires single-node PDFUSION (local_world_size=world_size) with "
            f"{layout_description} and context parallelism disabled"
        )
    dtype = model.config_dtype
    if glm and dtype is None:
        # The GLM-5 checkpoints publish the activation dtype under the HF "dtype" key.
        dtype = (get_config_from_path(model.ckpt_path) or {}).get("dtype")
    if hybrid:
        # The official multimodal checkpoints declare the text dtype separately.
        config = get_config_from_path(model.ckpt_path) or {}
        text_config = config.get("text_config") or {}
        dtype = text_config.get("dtype") or text_config.get("torch_dtype")
        if model.linear_attention_config.ssm_state_dtype != DataType.TYPE_FP32:
            conflicts.append("requires FP32 SSM state")
    if (hybrid or v41) and model.vit_separation != VitSeparation.VIT_SEPARATION_LOCAL:
        conflicts.append("requires colocated text generation without a separate ViT")
    try:
        checkpoint_dtype = WEIGHT_TYPE.from_str(str(dtype))
    except ValueError:
        checkpoint_dtype = None
    quant = model.quant_config
    fp8_block = (
        (hybrid or glm)
        and quant is not None
        and quant.get_method() == "FP8_PER_BLOCK"
        and quant.bits == 8
        and quant.group_size() == 128
    )
    valid_dtype = (
        checkpoint_dtype is WEIGHT_TYPE.BF16 and model.data_type == DataType.TYPE_BF16
    )
    if deepseek:
        weight_group = 32 if v41 else 128
        if (
            not valid_dtype
            or quant is None
            or quant.get_method() != "FP8_PER_BLOCK"
            or not quant.is_quanted()
            or quant.group_size() != weight_group
        ):
            conflicts.append(
                f"requires native DeepSeek Flash weights with FP8 group size "
                f"{weight_group}, FP4 routed experts and BF16 activations"
            )
    elif glm:
        expert_dtype = model.expert_weight_dtype
        if not valid_dtype:
            conflicts.append("requires GLM-5 BF16 activations")
        if quant is None:
            if expert_dtype not in (None, "", "bf16", "bfloat16"):
                conflicts.append("requires BF16 experts for unquantized GLM-5 weights")
        elif not fp8_block or not quant.is_quanted():
            conflicts.append(
                "requires native block-128 FP8 for quantized GLM-5 weights"
            )
        elif expert_dtype not in (None, "", "fp8", "fp4"):
            conflicts.append("requires FP8 or packed FP4 experts for block-FP8 GLM-5")
        elif expert_dtype == "fp4" and getattr(quant, "scale_fmt", None) != "ue8m0":
            conflicts.append("requires UE8M0 scales for GLM-5 FP4 experts")
    elif hybrid:
        if not valid_dtype:
            conflicts.append("requires a BF16 text checkpoint and BF16 activations")
        if quant is not None and not fp8_block:
            conflicts.append(
                "only FP8_PER_BLOCK with 128x128 weight blocks is supported"
            )
    elif not valid_dtype or quant is not None:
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
    page_sizes = (attn.tokens_per_block, attn.kernel_tokens_per_block)
    if deepseek:
        required_pages = (128, 128) if v41 else (256, 128)
        if attn.kv_cache_dtype != KvCacheDataType.FP8 or page_sizes != required_pages:
            conflicts.append(
                f"requires FP8 KV cache with logical/kernel pages {required_pages}"
            )
        if v41 and any(
            os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}
            for name in ("DSV41_CED", "DSV41_SWA_BOUNDED_REPLAY")
        ):
            conflicts.append("requires DSV41_CED and DSV41_SWA_BOUNDED_REPLAY disabled")
    elif glm:
        if attn.kv_cache_dtype not in (KvCacheDataType.BASE, KvCacheDataType.FP8):
            conflicts.append("requires BF16 or FP8 MLA KV cache")
    elif attn.kv_cache_dtype != KvCacheDataType.BASE:
        conflicts.append("requires BF16 KV cache")
    elif hybrid and page_sizes != (64, 64):
        conflicts.append("requires 64-token pages for hybrid attention")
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
        if deepseek:
            # The model owns its native FP8/FP4 MoE layer. Its BI route
            # consumes replicated tokens and partitions experts across TP=EP.
            strategy = "auto"
            if moe.moe_strategy != strategy or moe.use_mori_ep:
                conflicts.append(
                    "requires native DeepSeek MoE with --moe_strategy auto"
                )
        elif glm:
            if quant is None:
                strategy = (
                    "no_quant_pure_dp" if parallel.dp_size > 1 else "no_quant_cpp"
                )
            elif model.expert_weight_dtype == "fp4":
                strategy = (
                    "batch_invariant_mxfp4_pure_dp"
                    if parallel.dp_size > 1
                    else "batch_invariant_mxfp4"
                )
            else:
                strategy = (
                    "fp8_per_block_pure_dp"
                    if parallel.dp_size > 1
                    else "fp8_per_block_no_dp"
                )
            if moe.moe_strategy not in ("auto", strategy) or moe.use_mori_ep:
                conflicts.append(f"requires the GLM-5 {strategy} MoE strategy")
        elif parallel.dp_size > 1 and hybrid:
            # The DP/EP router gathers rows and combines expert outputs in rank order.
            strategy, alias = (
                ("fp8_per_block_pure_dp", "fp8_per_block_ep_normal")
                if fp8_block
                else ("no_quant_pure_dp", "no_auant_dp_normal")
            )
            if moe.moe_strategy not in ("auto", strategy, alias) or moe.use_mori_ep:
                conflicts.append(f"requires the {strategy} all-gather DP/EP route")
        else:
            strategy = "fp8_per_block_no_dp" if fp8_block else "no_quant_cpp"
            if (
                moe.moe_strategy not in ("auto", strategy)
                or not moe.use_all_gather
                or moe.use_deepep_moe
                or moe.use_mori_ep
            ):
                backend = "local DeepGEMM MoE" if fp8_block else "local BF16 MoE"
                conflicts.append(
                    f"requires the {backend} strategy with USE_ALL_GATHER enabled "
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
    if glm:
        # Batch-selected CMP and decode-only quantization fusions bypass the DSA projections.
        hw.enable_glm5_cmp = False
        hw.enable_fuse_kernels = False
    # The invariant projection accumulates BF16 products directly into FP32 logits.
    model.enable_fp32_lm_head = False
    if hybrid or v41:
        model.mm_model_config.is_multimodal = False
    if is_moe:
        moe.moe_strategy = strategy
        if parallel.dp_size > 1 or deepseek or glm:
            moe.use_all_gather = True
            moe.use_deepep_moe = False
            moe.use_deepep_low_latency = False
            moe.use_deepep_internode = False
