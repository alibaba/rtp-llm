"""
DeepSeek MLA/MoE language models for newloader.

Top-level model: DeepSeekV32ForCausalLM
  - load_weights() applies WEIGHTS_MAPPER (prefix_mapping={"model.": ""})
    then delegates to RtpModule's streaming dispatch via super().
  - __init__ builds all submodules with HF-compatible names.
  - process_weights_after_loading() fuses QKV projections and KV cache
    projections (kc/vc from kv_b).
  - RoPE cos/sin cache is computed on-the-fly from config.
"""

from __future__ import annotations

import json
import logging
import math
import os
from collections.abc import Callable
from enum import Enum
from typing import TYPE_CHECKING, Any, Dict, Optional

if TYPE_CHECKING:
    from rtp_llm.ops.compute_ops import PyModelInputs

import torch
import torch.nn as nn

from rtp_llm.models_py.downstream_heads import DecoderHandlerOwner, needs_generation_projection
from rtp_llm.models_py.layers.embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
    output_vocab_head_kwargs,
)
from rtp_llm.models_py.layers.norm import RMSResNorm
from rtp_llm.models_py.model_desc.generic_moe import GenericMoeModel
from rtp_llm.models_py.model_desc.module_base import GptModelBase
from rtp_llm.models_py.new_models.resident_decoder import ResidentDecoderOwner
from rtp_llm.models_py.module_base import RtpModule
from rtp_llm.models_py.weight_mapper import WeightsMapper
from rtp_llm.utils.model_weight import W

from .model import DeepSeekV32DecoderLayer
from .moe import normalize_topk_method
from .rope_cache import build_rope_cache
from .score_checkpoint import score_name_filter

logger = logging.getLogger(__name__)


class MlaKernelWeightLayout:
    """Minimal W.* layout consumed by MLA kernels.

    The tensors remain owned by the new-loader modules.  This object only
    provides the legacy internal names required by the attention kernels; it
    is not involved in checkpoint mapping or weight loading.
    """

    def __init__(
        self,
        layer_weights: list[Dict[str, torch.Tensor]],
        cos_sin_cache: torch.Tensor,
    ) -> None:
        self.weights = layer_weights
        self._cos_sin_cache = cos_sin_cache

    def get_global_weight_or_none(self, name: str) -> Optional[torch.Tensor]:
        if name == W.rope_cos_sin_cache:
            return self._cos_sin_cache
        return None


def build_mla_runtime_layout(
    layers: nn.ModuleList,
    cos_sin_cache: torch.Tensor,
) -> MlaKernelWeightLayout:
    """Capture MLA runtime tensor views without mutating checkpoint storage."""
    attentions = [layer.self_attn for layer in layers]
    return MlaKernelWeightLayout(
        [attention._build_mla_kernel_weights() for attention in attentions],
        cos_sin_cache,
    )


class MlaRuntimeLayoutMixin:
    """Shared MLA runtime-layout lifecycle for score and MTP models."""

    use_mla: bool = True

    def _apply(self, fn, recurse: bool = True):
        if not self.use_mla:
            return super()._apply(fn, recurse)
        source_cos_sin_cache = self.cos_sin_cache
        if source_cos_sin_cache is None:
            raise RuntimeError("DeepSeek MLA requires a RoPE cos/sin cache")
        result = super()._apply(fn, recurse)
        # The score/MTP model and every sparse IndexerOp intentionally share
        # one RoPE cache. RtpModule restores aliases after recursively applying
        # ``fn``; because the top-level registration is the alias master, a
        # model-wide ``to(dtype=...)`` can otherwise overwrite the IndexerOp's
        # local FP32 correction with a lower-precision cache. Re-establish the
        # kernel contract once, after alias restoration, and bind every
        # consumer to that canonical tensor.
        cos_sin_cache = self.cos_sin_cache
        if cos_sin_cache.dtype != torch.float32:
            # Use the pre-conversion FP32 values and only adopt the target
            # device. Casting the already-lowered tensor back to FP32 would
            # preserve its dtype but irreversibly keep BF16/FP16 rounding.
            cos_sin_cache = source_cos_sin_cache.to(
                device=cos_sin_cache.device,
                dtype=torch.float32,
            )
        self.cos_sin_cache = cos_sin_cache
        for layer in self.layers:
            indexer = layer.self_attn.indexer
            if indexer is not None:
                indexer.bind_rope_cache(cos_sin_cache)
        if self._mla_kernel_layout is not None:
            # The runtime layout is a lightweight non-Module view, so refresh
            # all of its tensor references after a post-initialize migration.
            self._mla_kernel_layout = build_mla_runtime_layout(
                self.layers,
                cos_sin_cache,
            )
            self.weight = self._mla_kernel_layout
        return result

    def runtime_weight_view(self) -> Dict[str, torch.Tensor]:
        result = {
            "embedding": self.embed_tokens.weight,
            "final_layernorm.gamma": self.norm.weight,
        }
        if self.lm_head is not None:
            result["lm_head"] = self.lm_head.weight
        handler_heads = (
            self._modules["handler_heads"]
            if "handler_heads" in self._modules
            else None
        )
        if handler_heads is not None:
            result.update(handler_heads.exports())
        return result

    def initialize(self, init_resource):
        ok = super().initialize(init_resource)
        if not ok or not self.use_mla:
            return ok
        self._ensure_mla_kernel_layout()
        for layer in self.layers:
            layer.self_attn.release_checkpoint_only_weights()
        return ok

    def _ensure_mla_kernel_layout(self) -> None:
        if not self.use_mla:
            return
        if self._mla_kernel_layout is None:
            self._mla_kernel_layout = build_mla_runtime_layout(
                self.layers,
                self.cos_sin_cache,
            )
            # Main's attention factory consumes a read-only view of the
            # parameters, never an additional checkpoint mapping or copy.
            self.weight = self._mla_kernel_layout

    def prepare_fmha_impl(
        self,
        inputs: PyModelInputs,
        is_cuda_graph: bool = False,
        cuda_graph_selection_mode: Optional[str] = None,
    ) -> Any:
        if self.use_mla:
            self._ensure_mla_kernel_layout()
        # Preserve CUDA graph mode and both sparse MLA cache routes from main.
        return super().prepare_fmha_impl(
            inputs, is_cuda_graph, cuda_graph_selection_mode
        )


def read_config_json(ckpt_path: str) -> Dict[str, Any]:
    """Read config.json from ckpt path, return empty dict if not found."""
    if not ckpt_path:
        return {}
    config_path = os.path.join(ckpt_path, "config.json")
    if not os.path.exists(config_path):
        return {}
    with open(config_path, encoding="utf-8") as handle:
        payload = json.load(handle)
    if type(payload) is not dict:
        raise TypeError(f"{config_path} must contain a JSON object")
    return payload


def checkpoint_path(model_config: Any) -> str:
    value = (
        (model_config["ckpt_path"] if "ckpt_path" in model_config else "")
        if type(model_config) is dict
        else model_config.ckpt_path
    )
    if value is None:
        return ""
    if type(value) is not str:
        raise TypeError(f"model_config.ckpt_path must be a string, got {value!r}")
    return value


def positive_int(value: Any, name: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def nonnegative_int(value: Any, name: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return value


def _positive_float(value: Any, name: str) -> float:
    if (
        type(value) not in (int, float)
        or not math.isfinite(float(value))
        or float(value) <= 0
    ):
        raise ValueError(f"{name} must be finite and positive, got {value!r}")
    return float(value)


def _bool_value(value: Any, name: str) -> bool:
    if type(value) is not bool:
        raise TypeError(f"{name} must be a bool, got {value!r}")
    return value


def _partition(size: Any, rank: Any, prefix: str) -> tuple[int, int]:
    size = positive_int(size, f"{prefix}_size")
    if type(rank) is not int or not 0 <= rank < size:
        raise ValueError(f"invalid {prefix} partition: rank={rank!r}, size={size}")
    return size, rank


def validate_deepseek_newloader_eplb(
    model_config: Any,
    model_name: str,
) -> None:
    """Reject EPLB before constructing a DeepSeek newloader model."""

    eplb_config = (
        (model_config["eplb_config"] if "eplb_config" in model_config else None)
        if type(model_config) is dict
        else model_config.eplb_config
    )
    if eplb_config is None:
        enable_eplb = False
    elif type(eplb_config) is dict:
        enable_eplb = (
            eplb_config["enable_eplb"] if "enable_eplb" in eplb_config else False
        )
    else:
        enable_eplb = eplb_config.enable_eplb
    if callable(enable_eplb):
        enable_eplb = enable_eplb()
    if type(enable_eplb) is not bool:
        raise TypeError("eplb_config.enable_eplb must be a bool")


def validate_deepseek_mla_backend(
    model_config: Any,
    use_mla: bool,
    model_name: str,
) -> None:
    """Reject the legacy expanded-MHA fallback for an MLA checkpoint."""

    # main uses attn_config.use_mla and has no MlaOpsType binding on ModelConfig.
    legacy_backend = (
        model_config["mla_ops_type"]
        if type(model_config) is dict and "mla_ops_type" in model_config
        else None
    )
    backend_name = (
        legacy_backend.name
        if issubclass(type(legacy_backend), Enum)
        else legacy_backend
    )
    if use_mla and backend_name == "MHA":
        raise ValueError(
            f"{model_name} newloader does not support the legacy expanded-MHA "
            "fallback for an MLA checkpoint"
        )


# ------------------------------------------------------------------ #
#  Config extraction (mirrors DeepSeekV2._from_hf)
# ------------------------------------------------------------------ #


def extract_config_values(
    model_config: Any,
    load_config: Any,
    config_json: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Read config from either ModelConfig (C++ pybind) or HF dict.

    config_json is the raw config.json dict; used to resolve fields that
    the old-loader's _create_config overwrites on model_config (e.g.
    inter_size -> n_shared_experts * moe_intermediate_size).
    """

    validate_deepseek_newloader_eplb(model_config, "DeepSeek")

    is_dict = type(model_config) is dict
    if is_dict:
        hidden_size = positive_int(
            model_config["hidden_size"] if "hidden_size" in model_config else 7168,
            "hidden_size",
        )
        num_layers = positive_int(
            (
                model_config["num_layers"]
                if "num_layers" in model_config
                else (
                    model_config["num_hidden_layers"]
                    if "num_hidden_layers" in model_config
                    else 4
                )
            ),
            "num_layers",
        )
        vocab_size = positive_int(
            model_config["vocab_size"] if "vocab_size" in model_config else 102400,
            "vocab_size",
        )
        max_seq_len = positive_int(
            model_config["max_seq_len"] if "max_seq_len" in model_config else 8192,
            "max_seq_len",
        )
        attn_config = (
            model_config["attn_config"] if "attn_config" in model_config else None
        )
    else:
        hidden_size = positive_int(model_config.hidden_size, "hidden_size")
        num_layers = positive_int(model_config.num_layers, "num_layers")
        vocab_size = positive_int(model_config.vocab_size, "vocab_size")
        max_seq_len = positive_int(model_config.max_seq_len, "max_seq_len")
        attn_config = model_config.attn_config

    # Attention config
    if attn_config is not None:
        if type(attn_config) is dict:
            num_heads = attn_config["head_num"] if "head_num" in attn_config else 128
            q_lora_rank = (
                attn_config["q_lora_rank"] if "q_lora_rank" in attn_config else 1536
            )
            kv_lora_rank = (
                attn_config["kv_lora_rank"] if "kv_lora_rank" in attn_config else 512
            )
            nope_head_dim = (
                attn_config["nope_head_dim"] if "nope_head_dim" in attn_config else 128
            )
            rope_head_dim = (
                attn_config["rope_head_dim"] if "rope_head_dim" in attn_config else 64
            )
            v_head_dim = (
                attn_config["v_head_dim"] if "v_head_dim" in attn_config else 128
            )
            is_sparse = (
                attn_config["is_sparse"] if "is_sparse" in attn_config else False
            )
            indexer_head_dim = (
                attn_config["indexer_head_dim"]
                if "indexer_head_dim" in attn_config
                else 128
            )
            indexer_head_num = (
                attn_config["indexer_head_num"]
                if "indexer_head_num" in attn_config
                else 64
            )
            indexer_topk = (
                attn_config["indexer_topk"] if "indexer_topk" in attn_config else 2048
            )
            raw_use_mla = attn_config["use_mla"] if "use_mla" in attn_config else False
        else:
            num_heads = attn_config.head_num
            q_lora_rank = attn_config.q_lora_rank
            kv_lora_rank = attn_config.kv_lora_rank
            nope_head_dim = attn_config.nope_head_dim
            rope_head_dim = attn_config.rope_head_dim
            v_head_dim = attn_config.v_head_dim
            is_sparse = attn_config.is_sparse
            indexer_head_dim = attn_config.indexer_head_dim
            indexer_head_num = attn_config.indexer_head_num
            indexer_topk = attn_config.indexer_topk
            raw_use_mla = attn_config.use_mla
        use_mla = _bool_value(raw_use_mla, "attn_config.use_mla")
        if not use_mla:
            raise ValueError(
                "DeepSeek newloader requires an MLA attention backend; "
                "the legacy expanded-MHA fallback is not supported"
            )
        validate_deepseek_mla_backend(model_config, use_mla, "DeepSeek")
    elif is_dict:
        num_heads = (
            model_config["num_attention_heads"]
            if "num_attention_heads" in model_config
            else 128
        )
        q_lora_rank = (
            model_config["q_lora_rank"] if "q_lora_rank" in model_config else 1536
        )
        kv_lora_rank = (
            model_config["kv_lora_rank"] if "kv_lora_rank" in model_config else 512
        )
        nope_head_dim = (
            model_config["qk_nope_head_dim"]
            if "qk_nope_head_dim" in model_config
            else 128
        )
        rope_head_dim = (
            model_config["qk_rope_head_dim"]
            if "qk_rope_head_dim" in model_config
            else 64
        )
        v_head_dim = model_config["v_head_dim"] if "v_head_dim" in model_config else 128
        is_sparse = model_config["is_sparse"] if "is_sparse" in model_config else False
        indexer_head_dim = (
            model_config["index_head_dim"] if "index_head_dim" in model_config else 128
        )
        indexer_head_num = (
            model_config["index_n_heads"] if "index_n_heads" in model_config else 64
        )
        indexer_topk = (
            model_config["index_topk"] if "index_topk" in model_config else 2048
        )
    else:
        raise ValueError("ModelConfig must provide attn_config for DeepSeek newloader")

    rms_norm_eps = _positive_float(
        (
            (
                model_config["rms_norm_eps"]
                if "rms_norm_eps" in model_config
                else (
                    model_config["layernorm_eps"]
                    if "layernorm_eps" in model_config
                    else 1e-6
                )
            )
            if is_dict
            else model_config.layernorm_eps
        ),
        "rms_norm_eps",
    )

    # MoE config
    num_experts = (
        (
            model_config["expert_num"]
            if "expert_num" in model_config
            else (
                model_config["n_routed_experts"]
                if "n_routed_experts" in model_config
                else 256
            )
        )
        if is_dict
        else model_config.expert_num
    )
    top_k = (
        (
            model_config["moe_k"]
            if "moe_k" in model_config
            else (
                model_config["num_experts_per_tok"]
                if "num_experts_per_tok" in model_config
                else 8
            )
        )
        if is_dict
        else model_config.moe_k
    )
    # ModelConfig.moe_inter_size defaults to 0 and the legacy DeepSeek
    # loader never overwrites it — reading model_config first would yield
    # 0, breaking the expert buffer shapes. Prefer config.json's
    # moe_intermediate_size, fall through to the default only if absent.
    moe_intermediate_size = None
    if config_json and "moe_intermediate_size" in config_json:
        moe_intermediate_size = config_json["moe_intermediate_size"]
    if not moe_intermediate_size:
        mc_moe = (
            (
                model_config["moe_inter_size"]
                if "moe_inter_size" in model_config
                else 0
            )
            or (
                model_config["moe_intermediate_size"]
                if "moe_intermediate_size" in model_config
                else 0
            )
            if is_dict
            else model_config.moe_inter_size
        )
        moe_intermediate_size = mc_moe or 2048
    if is_dict:
        n_shared_experts = (
            model_config["n_shared_experts"]
            if "n_shared_experts" in model_config
            else 1
        )
    else:
        n_shared_experts = model_config.n_shared_experts
        if (
            type(n_shared_experts) is not bool
            and n_shared_experts in (None, 0)
            and model_config.moe_style != 1
        ):
            n_shared_experts = 1
    if config_json and "n_shared_experts" in config_json:
        n_shared_experts = config_json["n_shared_experts"]
    n_shared_experts = nonnegative_int(n_shared_experts, "n_shared_experts")
    shared_expert_intermediate_size = (
        model_config["shared_expert_intermediate_size"]
        if is_dict and "shared_expert_intermediate_size" in model_config
        else None
    )
    if (
        shared_expert_intermediate_size in (None, 0)
        and config_json
        and "shared_expert_intermediate_size" in config_json
    ):
        shared_expert_intermediate_size = config_json[
            "shared_expert_intermediate_size"
        ]
    if shared_expert_intermediate_size in (None, 0):
        shared_expert_intermediate_size = n_shared_experts * moe_intermediate_size

    # NOTE: model_config.inter_size is overridden by the old-loader to
    # n_shared_experts * moe_intermediate_size.  Read the real dense FFN
    # width from config_json (HF ckpt) when available.
    dense_intermediate_size = None
    if config_json and "intermediate_size" in config_json:
        dense_intermediate_size = config_json["intermediate_size"]
    if dense_intermediate_size is None:
        dense_intermediate_size = (
            (
                model_config["intermediate_size"]
                if "intermediate_size" in model_config
                else (
                    model_config["inter_size"]
                    if "inter_size" in model_config
                    else 18432
                )
            )
            if is_dict
            else model_config.inter_size
        )

    # first_k_dense_replace / moe_layer_freq are not propagated onto
    # ModelConfig by the legacy loader either — read from config.json,
    # falling back only as a last resort. Wrong values here mismap dense
    # vs MoE layers and routes dense ckpt tensors into MoEBlock.
    first_k_dense_replace = None
    moe_layer_freq = None
    if config_json:
        if "first_k_dense_replace" in config_json:
            first_k_dense_replace = config_json["first_k_dense_replace"]
        if "moe_layer_freq" in config_json:
            moe_layer_freq = config_json["moe_layer_freq"]
    if first_k_dense_replace is None:
        first_k_dense_replace = (
            model_config["first_k_dense_replace"]
            if is_dict and "first_k_dense_replace" in model_config
            else 1
        )
    if moe_layer_freq is None:
        moe_layer_freq = (
            model_config["moe_layer_freq"]
            if is_dict and "moe_layer_freq" in model_config
            else 1
        )
    first_k_dense_replace = nonnegative_int(
        first_k_dense_replace, "first_k_dense_replace"
    )
    moe_layer_freq = positive_int(moe_layer_freq, "moe_layer_freq")
    moe_layer_index = [
        i
        for i in range(num_layers)
        if i >= first_k_dense_replace and i % moe_layer_freq == 0
    ]

    if is_dict:
        scoring_func = (
            model_config["scoring_func"] if "scoring_func" in model_config else 1
        )  # 0=softmax, 1=sigmoid
        routed_scaling_factor = (
            model_config["routed_scaling_factor"]
            if "routed_scaling_factor" in model_config
            else 1.0
        )
        n_group = (
            model_config["moe_n_group"]
            if "moe_n_group" in model_config
            else (model_config["n_group"] if "n_group" in model_config else None)
        )
        topk_group = (
            model_config["moe_topk_group"]
            if "moe_topk_group" in model_config
            else (model_config["topk_group"] if "topk_group" in model_config else None)
        )
        has_moe_norm = (
            model_config["has_moe_norm"]
            if "has_moe_norm" in model_config
            else (
                model_config["norm_topk_prob"]
                if "norm_topk_prob" in model_config
                else None
            )
        )
    else:
        scoring_func = model_config.scoring_func
        routed_scaling_factor = model_config.routed_scaling_factor
        n_group = model_config.moe_n_group
        topk_group = model_config.moe_topk_group
        has_moe_norm = model_config.has_moe_norm
    if config_json:
        raw_scoring_func = (
            config_json["scoring_func"] if "scoring_func" in config_json else None
        )
        if raw_scoring_func is not None:
            if raw_scoring_func == "softmax":
                scoring_func = 0
            elif raw_scoring_func == "sigmoid":
                scoring_func = 1
            else:
                raise ValueError(f"unsupported scoring_func={raw_scoring_func!r}")
        elif "model_type" in config_json and config_json["model_type"] == "glm4_moe_lite":
            # GLM-4.7-Flash's official config omits scoring_func because its
            # reference router is unconditionally sigmoid-based. Resolve that
            # checkpoint contract here instead of depending on the legacy
            # Glm4MoeLite config adapter to patch ModelConfig. FusedMoe also
            # consumes ModelConfig, so keep its view of the routing contract in
            # sync with the newloader-owned value.
            scoring_func = 1
            if is_dict:
                model_config["scoring_func"] = scoring_func
            else:
                model_config.scoring_func = scoring_func
        if "n_group" in config_json:
            n_group = config_json["n_group"]
        if "topk_group" in config_json:
            topk_group = config_json["topk_group"]
        if "norm_topk_prob" in config_json:
            has_moe_norm = config_json["norm_topk_prob"]
    n_group = n_group if n_group is not None else 1
    topk_group = topk_group if topk_group is not None else 1
    has_moe_norm = has_moe_norm if has_moe_norm is not None else False
    has_moe_norm = _bool_value(has_moe_norm, "norm_topk_prob")
    if config_json and "routed_scaling_factor" in config_json:
        routed_scaling_factor = config_json["routed_scaling_factor"]
    topk_method = (
        config_json["topk_method"]
        if config_json and "topk_method" in config_json
        else "greedy"
    )
    topk_method = normalize_topk_method(topk_method)
    # has_e_score_correction is not a ModelConfig field — the legacy loader
    # detects it from ckpt key presence on the weight class side. Derive it
    # here from config.json's topk_method ("noaux_tc" => correction bias).
    has_e_score_correction = (
        model_config["has_e_score_correction"]
        if is_dict and "has_e_score_correction" in model_config
        else False
    )
    if not has_e_score_correction and config_json:
        has_e_score_correction = topk_method == "noaux_tc"
    has_e_score_correction = _bool_value(
        has_e_score_correction, "has_e_score_correction"
    )

    # The model-level MLA RoPE interleave flag is consumed by the attention
    # backend through ModelConfig. The separate flag below controls only the
    # sparse indexer RoPE layout.
    indexer_rope_interleave = (
        model_config["indexer_rope_interleave"]
        if is_dict and "indexer_rope_interleave" in model_config
        else None
    )
    if indexer_rope_interleave is None and config_json:
        indexer_rope_interleave = (
            config_json["indexer_rope_interleave"]
            if "indexer_rope_interleave" in config_json
            else False
        )
    if indexer_rope_interleave is None:
        indexer_rope_interleave = False
    indexer_rope_interleave = _bool_value(
        indexer_rope_interleave, "indexer_rope_interleave"
    )
    indexer_is_neox_style = not indexer_rope_interleave

    # Parallelism. Attention may be replicated under context parallelism while
    # FFN weights remain sharded across the physical TP group.
    parallelism_config = load_config.parallelism_config
    attn_tp_size, attn_tp_rank = _partition(
        load_config.attn_tp_size, load_config.attn_tp_rank, "attn_tp"
    )
    ffn_tp_size, ffn_tp_rank = _partition(
        load_config.ffn_tp_size, load_config.ffn_tp_rank, "ffn_tp"
    )
    lm_head_tp_size, lm_head_tp_rank = _partition(
        load_config.lm_head_tp_size, load_config.lm_head_tp_rank, "lm_head_tp"
    )
    ep_size, ep_rank = _partition(load_config.ep_size, load_config.ep_rank, "ep")
    quant_config = load_config.quant_config
    params_dtype = load_config.compute_dtype
    if type(params_dtype) is not torch.dtype:
        raise TypeError(f"compute_dtype must be torch.dtype, got {params_dtype!r}")
    enable_fp32_lm_head = _bool_value(
        (
            (
                model_config["enable_fp32_lm_head"]
                if "enable_fp32_lm_head" in model_config
                else True
            )
            if is_dict
            else model_config.enable_fp32_lm_head
        ),
        "enable_fp32_lm_head",
    )
    model_tie_word_embeddings = _bool_value(
        (
            (
                model_config["tie_word_embeddings"]
                if "tie_word_embeddings" in model_config
                else False
            )
            if is_dict
            else model_config.tie_word_embeddings
        ),
        "model_config.tie_word_embeddings",
    )
    checkpoint_tie_word_embeddings = _bool_value(
        (
            config_json["tie_word_embeddings"]
            if config_json and "tie_word_embeddings" in config_json
            else False
        ),
        "config.json tie_word_embeddings",
    )
    tie_word_embeddings = model_tie_word_embeddings or checkpoint_tie_word_embeddings
    moe_config = load_config.moe_config

    # Kernel tokens per block
    blocksize = (
        model_config["kernel_tokens_per_block"]
        if is_dict and "kernel_tokens_per_block" in model_config
        else 64
    )
    if attn_config is not None:
        if type(attn_config) is dict:
            if "kernel_tokens_per_block" in attn_config:
                blocksize = attn_config["kernel_tokens_per_block"]
        else:
            attn_blocksize = attn_config.kernel_tokens_per_block
            if type(attn_blocksize) is bool or attn_blocksize not in (None, 0):
                blocksize = attn_blocksize
    blocksize = positive_int(blocksize, "kernel_tokens_per_block")

    q_lora_rank = nonnegative_int(q_lora_rank, "q_lora_rank")
    kv_lora_rank = positive_int(kv_lora_rank, "kv_lora_rank")
    num_heads = positive_int(num_heads, "num_attention_heads")
    nope_head_dim = positive_int(nope_head_dim, "qk_nope_head_dim")
    rope_head_dim = positive_int(rope_head_dim, "qk_rope_head_dim")
    v_head_dim = positive_int(v_head_dim, "v_head_dim")
    if rope_head_dim % 2:
        raise ValueError("qk_rope_head_dim must be even")
    if num_heads % attn_tp_size:
        raise ValueError(
            f"num_attention_heads={num_heads} must be divisible by "
            f"attn_tp_size={attn_tp_size}"
        )
    is_sparse = _bool_value(is_sparse, "is_sparse")
    dense_intermediate_size = positive_int(dense_intermediate_size, "intermediate_size")
    moe_intermediate_size = positive_int(moe_intermediate_size, "moe_intermediate_size")
    shared_expert_intermediate_size = nonnegative_int(
        shared_expert_intermediate_size, "shared_expert_intermediate_size"
    )
    num_experts = nonnegative_int(num_experts, "num_experts")
    top_k = nonnegative_int(top_k, "num_experts_per_tok")
    if moe_layer_index:
        if num_experts == 0:
            raise ValueError("DeepSeek MoE layers require a positive expert count")
        if not 0 < top_k <= num_experts:
            raise ValueError(
                f"num_experts_per_tok={top_k} must be in [1, {num_experts}]"
            )

    if is_sparse:
        if q_lora_rank == 0:
            raise ValueError("DeepSeek sparse indexer requires q_lora_rank > 0")
        indexer_head_dim = positive_int(indexer_head_dim, "index_head_dim")
        indexer_head_num = positive_int(indexer_head_num, "index_n_heads")
        indexer_topk = positive_int(indexer_topk, "index_topk")
    scoring_func = nonnegative_int(scoring_func, "scoring_func")
    if scoring_func not in (0, 1):
        raise ValueError(f"unsupported scoring_func={scoring_func}")
    routed_scaling_factor = _positive_float(
        routed_scaling_factor, "routed_scaling_factor"
    )
    n_group = positive_int(n_group, "n_group")
    topk_group = positive_int(topk_group, "topk_group")
    if topk_group > n_group:
        raise ValueError(f"topk_group={topk_group} exceeds n_group={n_group}")
    if moe_layer_index and topk_method in {"group_limited_greedy", "noaux_tc"}:
        if num_experts % n_group:
            raise ValueError(
                f"num_experts={num_experts} must be divisible by " f"n_group={n_group}"
            )
        selected_expert_capacity = topk_group * (num_experts // n_group)
        if top_k > selected_expert_capacity:
            raise ValueError(
                f"num_experts_per_tok={top_k} exceeds grouped routing "
                f"capacity={selected_expert_capacity}"
            )

    return dict(
        hidden_size=hidden_size,
        num_heads=num_heads,
        num_layers=num_layers,
        vocab_size=vocab_size,
        max_seq_len=max_seq_len,
        q_lora_rank=q_lora_rank,
        kv_lora_rank=kv_lora_rank,
        nope_head_dim=nope_head_dim,
        rope_head_dim=rope_head_dim,
        v_head_dim=v_head_dim,
        rms_norm_eps=rms_norm_eps,
        num_experts=num_experts,
        top_k=top_k,
        moe_intermediate_size=moe_intermediate_size,
        shared_expert_intermediate_size=shared_expert_intermediate_size,
        dense_intermediate_size=dense_intermediate_size,
        moe_layer_index=moe_layer_index,
        scoring_func=scoring_func,
        routed_scaling_factor=routed_scaling_factor,
        n_group=n_group,
        topk_group=topk_group,
        topk_method=topk_method,
        has_moe_norm=has_moe_norm,
        has_e_score_correction=has_e_score_correction,
        is_sparse=is_sparse,
        indexer_head_dim=indexer_head_dim,
        indexer_head_num=indexer_head_num,
        indexer_topk=indexer_topk,
        indexer_is_neox_style=indexer_is_neox_style,
        blocksize=blocksize,
        tp_size=attn_tp_size,
        tp_rank=attn_tp_rank,
        attn_tp_size=attn_tp_size,
        attn_tp_rank=attn_tp_rank,
        ffn_tp_size=ffn_tp_size,
        ffn_tp_rank=ffn_tp_rank,
        lm_head_tp_size=lm_head_tp_size,
        lm_head_tp_rank=lm_head_tp_rank,
        ep_size=ep_size,
        ep_rank=ep_rank,
        quant_config=quant_config,
        params_dtype=params_dtype,
        lm_head_params_dtype=torch.float32 if enable_fp32_lm_head else params_dtype,
        tie_word_embeddings=tie_word_embeddings,
        model_config=model_config,
        parallelism_config=parallelism_config,
        moe_config=moe_config,
    )


# ------------------------------------------------------------------ #
#  Top-level model
# ------------------------------------------------------------------ #


class DeepSeekV32ForCausalLM(ResidentDecoderOwner, DecoderHandlerOwner, MlaRuntimeLayoutMixin, GenericMoeModel, RtpModule):
    """Config-driven DeepSeek MLA/MoE implementation for newloader.

    WEIGHTS_MAPPER only strips "model." prefix.  All submodule names match
    HF ckpt keys directly, so RtpModule.load_weights can dispatch weights
    without any fusion-time mapping.
    """

    WEIGHTS_MAPPER = WeightsMapper(prefix_mapping={"model.": ""})
    decoder_layer_cls = DeepSeekV32DecoderLayer
    score_appended_layer_marker = None

    def get_eplb_layers(self):
        from .moe import DeepSeekV32MoEBlock

        layers = (
            self.layers.values()
            if issubclass(type(self.layers), nn.ModuleDict)
            else self.layers
        )
        return [
            layer.mlp.experts.eplb_layer
            for layer in layers
            if issubclass(type(layer.mlp), DeepSeekV32MoEBlock)
        ]

    @staticmethod
    def _checkpoint_layer_index(name: str) -> Optional[int]:
        prefix = "model.layers."
        if not name.startswith(prefix):
            return None
        layer_text, separator, _ = name[len(prefix) :].partition(".")
        if not separator or not layer_text.isdigit():
            return None
        return int(layer_text)

    def checkpoint_weight_name_filter(self) -> Callable[[str], bool]:
        def owns(name):
            if name in self._handler_checkpoint_names:
                return True
            if self.WEIGHTS_MAPPER.map_name(name) == "lm_head.weight" and self.lm_head is None:
                return False
            return self._score_name_filter(name)

        return owns

    @staticmethod
    def _read_config_json(ckpt_path: str) -> Dict[str, Any]:
        """Read config.json from ckpt path.

        Overridable by subclasses (e.g. DeepSeek VL V2 merges the nested
        ``language_config`` section into the top-level dict so that
        _extract_config_values can find MLA / MoE fields).
        """
        return read_config_json(ckpt_path)

    def load_weights(self, weights):
        if issubclass(type(weights), dict):
            weights_iter = iter(weights.items())
        else:
            weights_iter = weights

        has_lm_head = False

        def _track(it):
            nonlocal has_lm_head
            for name, tensor in it:
                if name.startswith(("lm_head.", "model.lm_head.")):
                    has_lm_head = True
                yield name, tensor

        mapped_iter = self.WEIGHTS_MAPPER.apply(_track(self._capture_handler_inputs(weights_iter)))
        super().load_weights(mapped_iter)

        if not has_lm_head and self.tie_word_embeddings and self.lm_head is not None:
            logger.info(
                "[DeepSeekV32] lm_head.weight not found in ckpt; "
                "tying lm_head to embed_tokens"
            )
            self.lm_head._copy_local_tied_weight(self.embed_tokens.weight.data)

    def __init__(
        self,
        model_config: Any,
        load_config: Any,
    ):
        parallelism_config = load_config.parallelism_config
        fmha_config = load_config.fmha_config
        # GenericMoeModel's forward, including capture/tagged caches, is
        # shared. Its constructor, which consumes an old weight inventory,
        # is replaced by direct checkpoint parameter owners below.
        GptModelBase.__init__(
            self,
            config=model_config,
            parallelism_config=parallelism_config,
            weight=None,
            max_generate_batch_size=load_config.max_generate_batch_size,
            fmha_config=fmha_config,
            py_hw_kernel_config=load_config.py_hw_kernel_config,
        )
        self._init_capture_context(
            self._capture_canonical_layer, self._capture_canonical_final
        )
        self._mla_kernel_layout: Optional[MlaKernelWeightLayout] = None

        ckpt_path = checkpoint_path(model_config)

        # Read config.json early — _extract_config_values needs it to
        # resolve fields that old-loader's _create_config overwrites on
        # model_config (e.g. inter_size).
        # _read_config_json is overridable so multimodal variants (e.g.
        # DeepSeek VL V2 can merge nested sub-configs into the top level.
        config_json = self._read_config_json(ckpt_path)
        if not config_json:
            raise FileNotFoundError(
                "DeepSeek newloader requires checkpoint config.json to preserve "
                "MLA, RoPE, MoE, and dense-layer topology"
            )

        cfg = extract_config_values(model_config, load_config, config_json)
        marker = self.score_appended_layer_marker
        self._score_name_filter = score_name_filter(
            cfg["num_layers"],
            (
                config_json["num_hidden_layers"]
                if "num_hidden_layers" in config_json
                else cfg["num_layers"]
            ),
            (
                config_json["num_nextn_predict_layers"]
                if "num_nextn_predict_layers" in config_json
                else 0
            ),
            resolve_appended=(lambda: marker(ckpt_path)) if marker is not None else None,
        )
        self.tie_word_embeddings = cfg["tie_word_embeddings"]

        device = torch.device(load_config.device)
        cos_sin_cache = build_rope_cache(
            config_json, cfg["max_seq_len"], device, model_config=model_config
        )
        self.register_buffer("cos_sin_cache", cos_sin_cache, persistent=False)

        # --- Embedding ---
        self.embed_tokens = VocabParallelEmbedding(
            vocab_size=cfg["vocab_size"],
            embedding_dim=cfg["hidden_size"],
            tp_size=cfg["tp_size"],
            tp_rank=cfg["tp_rank"],
            params_dtype=cfg["params_dtype"],
            allow_vocab_padding=True,
        )

        # --- Decoder layers ---
        moe_layer_set = set(cfg["moe_layer_index"])
        self.layers = nn.ModuleList()

        for i in range(cfg["num_layers"]):
            is_moe = i in moe_layer_set
            layer = self.decoder_layer_cls(
                hidden_size=cfg["hidden_size"],
                num_heads=cfg["num_heads"],
                q_lora_rank=cfg["q_lora_rank"],
                kv_lora_rank=cfg["kv_lora_rank"],
                nope_head_dim=cfg["nope_head_dim"],
                rope_head_dim=cfg["rope_head_dim"],
                v_head_dim=cfg["v_head_dim"],
                layer_idx=i,
                attn_tp_size=cfg["attn_tp_size"],
                attn_tp_rank=cfg["attn_tp_rank"],
                ffn_tp_size=cfg["ffn_tp_size"],
                ffn_tp_rank=cfg["ffn_tp_rank"],
                ep_size=cfg["ep_size"],
                ep_rank=cfg["ep_rank"],
                params_dtype=cfg["params_dtype"],
                layernorm_eps=cfg["rms_norm_eps"],
                quant_config=cfg["quant_config"],
                model_config=cfg["model_config"],
                parallelism_config=cfg["parallelism_config"],
                moe_config=cfg["moe_config"],
                is_moe_layer=is_moe,
                dense_intermediate_size=cfg["dense_intermediate_size"],
                moe_intermediate_size=cfg["moe_intermediate_size"],
                num_experts=cfg["num_experts"],
                top_k=cfg["top_k"],
                shared_expert_intermediate_size=cfg["shared_expert_intermediate_size"],
                has_shared_expert=cfg["shared_expert_intermediate_size"] > 0,
                scoring_func=cfg["scoring_func"],
                routed_scaling_factor=cfg["routed_scaling_factor"],
                n_group=cfg["n_group"],
                topk_group=cfg["topk_group"],
                topk_method=cfg["topk_method"],
                has_moe_norm=cfg["has_moe_norm"],
                correction_bias=cfg["has_e_score_correction"],
                is_sparse=cfg["is_sparse"],
                index_n_heads=cfg["indexer_head_num"],
                index_head_dim=cfg["indexer_head_dim"],
                index_topk=cfg["indexer_topk"],
                indexer_is_neox_style=cfg["indexer_is_neox_style"],
                cos_sin_cache=cos_sin_cache,
                blocksize=cfg["blocksize"],
                hw_kernel_config=load_config.py_hw_kernel_config,
                prefix=f"layers.{i}",
            )
            self.layers.append(layer)

        # --- Final norm ---
        self.norm = RMSResNorm(
            cfg["hidden_size"],
            eps=cfg["rms_norm_eps"],
            params_dtype=cfg["params_dtype"],
        )

        # --- LM head ---
        self._init_decoder_handlers(load_config, cfg["hidden_size"])
        self.lm_head = ParallelLMHead(
            vocab_size=cfg["vocab_size"],
            hidden_size=cfg["hidden_size"],
            tp_size=cfg["lm_head_tp_size"],
            tp_rank=cfg["lm_head_tp_rank"],
            params_dtype=cfg["lm_head_params_dtype"],
            **output_vocab_head_kwargs(model_config),
        ) if needs_generation_projection(model_config) else None
        if self.tie_word_embeddings and self.lm_head is not None:
            self.embed_tokens.tie_output_head(self.lm_head)

    def embedding(self, inputs: PyModelInputs) -> torch.Tensor:
        return self.embed_tokens(inputs.input_ids)
