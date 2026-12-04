import json
import os
from typing import Any, Dict, List

from rtp_llm.config.kv_cache_config import KVCacheConfig
from rtp_llm.config.model_config import ModelConfig, ssm_state_dtype_str_to_data_type
from rtp_llm.model_factory_register import register_model
from rtp_llm.models.base_model import BaseModel
from rtp_llm.models.hybrid_kv_cache import build_hybrid_kv_cache_spec_descs
from rtp_llm.models.mrope_utils import apply_mrope_section
from rtp_llm.models.qwen3_next.qwen3_next_weight import (
    Qwen3NextWeight,
    Qwen35DenseWeight,
    Qwen35MoeWeight,
)
from rtp_llm.ops import DataType, HybridAttentionType, KVCacheSpecType, TaskType


class Qwen3NextBase(BaseModel):
    supports_qwen3_next_mtp_weight_sharing: bool = True
    _model_config_cls = ModelConfig

    def _create_python_model(self):
        model_config = self.model_config
        parallelism_config = self.parallelism_config
        fmha_config = self.fmha_config
        py_hw_kernel_config = self.hw_kernel_config
        moe_config = self.moe_config
        max_generate_batch_size = self.max_generate_batch_size

        from rtp_llm.models_py.model_desc.qwen3_next import Qwen3NextModel

        self.py_model = Qwen3NextModel(
            model_config,
            parallelism_config,
            self.weight,
            moe_config,
            max_generate_batch_size=max_generate_batch_size,
            fmha_config=fmha_config,
            py_hw_kernel_config=py_hw_kernel_config,
        )
        return self.py_model

    def support_cuda_graph(self) -> bool:
        return True

    def support_pp(self) -> bool:
        return self.model_config.task_type == TaskType.LANGUAGE_MODEL

    @classmethod
    def _apply_kv_cache_config(
        cls, model_config: ModelConfig, kv_cache_config: KVCacheConfig
    ) -> None:
        remote_cache_enabled = (
            kv_cache_config.reuse_cache and kv_cache_config.enable_remote_cache
        )
        if not remote_cache_enabled:
            return

        # build_model_config resolves SSM_STATE_DTYPE=auto before this hook.
        # Validate explicit dtype overrides here; connector initialization
        # validates whether the resulting cache topology is supported.
        if model_config.linear_attention_config.ssm_state_dtype != DataType.TYPE_BF16:
            raise ValueError(
                "Qwen3 Next remote cache requires BF16 SSM state storage; "
                "use --ssm_state_dtype bf16 or auto"
            )

    @classmethod
    def _create_config(cls, ckpt_path: str) -> ModelConfig:
        config_path = os.path.join(ckpt_path, "config.json")
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"config.json not found in {ckpt_path}")

        with open(config_path) as reader:
            config_json = json.loads(reader.read())

        config_json = cls._preprocess_config_json(config_json)

        config = cls._model_config_cls()
        config.ckpt_path = ckpt_path

        cls._parse_basic_config(config_json, config)
        cls._parse_rope_config(config_json, config)
        cls._parse_normalization_config(config_json, config)
        cls._parse_moe_config(config_json, config)
        cls._parse_hybrid_attention_config(config_json, config)
        cls._parse_linear_attention_config(config_json, config)
        cls._parse_extra_text_config(config_json, config)

        return config

    @classmethod
    def _parse_extra_text_config(cls, config_json: dict, config: ModelConfig) -> None:
        """Hook for fields that only some family members carry."""

    @classmethod
    def _preprocess_config_json(cls, config_json: dict) -> dict:
        return config_json

    @classmethod
    def _parse_basic_config(cls, config_json: dict, config: ModelConfig):
        config.attn_config.head_num = config_json["num_attention_heads"]
        config.attn_config.kv_head_num = config_json["num_key_value_heads"]
        config.attn_config.size_per_head = config_json["head_dim"]
        config.num_layers = config_json["num_hidden_layers"]
        config.hidden_size = config_json["hidden_size"]
        config.vocab_size = config_json["vocab_size"]
        config.max_seq_len = config_json["max_position_embeddings"]
        config.tie_word_embeddings = config_json.get("tie_word_embeddings", False)
        config.config_dtype = (
            config_json["dtype"]
            if ("dtype" in config_json and config_json["dtype"])
            else (
                config_json["torch_dtype"]
                if "torch_dtype" in config_json
                else None
            )
        )

    @classmethod
    def _parse_rope_config(cls, config_json: dict, config: ModelConfig):
        raise NotImplementedError("Subclass must implement _parse_rope_config")

    @classmethod
    def _parse_normalization_config(cls, config_json: dict, config: ModelConfig):
        config.layernorm_eps = config_json["rms_norm_eps"]
        config.norm_type = "rmsnorm"
        config.has_pre_decoder_layernorm = False
        config.has_post_decoder_layernorm = True
        config.qk_norm = True
        config.activation_type = "SiGLU"

    @classmethod
    def _parse_moe_config(cls, config_json: Dict[str, Any], config: ModelConfig):
        config.moe_k = config_json["num_experts_per_tok"]
        config.expert_num = config_json["num_experts"]
        config.moe_inter_size = config_json["moe_intermediate_size"]
        config.inter_size = config_json.get("shared_expert_intermediate_size", 0)
        # Qwen uses one independently-sized shared expert; its width is not a
        # multiple of the routed expert width and must not be used to infer a
        # DeepSeek-style shared-expert count.
        config.n_shared_experts = int(config.inter_size > 0)
        config.has_moe_norm = config_json.get("norm_topk_prob", True)  # 默认 True
        config.moe_style = 2 if config.n_shared_experts > 0 else 1

        moe_step = config_json.get("decoder_sparse_step", 1)
        moe_layer_index = []
        for i in range(config.num_layers):
            if (i + 1) % moe_step == 0:
                moe_layer_index.append(i)
        config.moe_layer_index = moe_layer_index

    @classmethod
    def _parse_hybrid_attention_config(cls, config_json: dict, config: ModelConfig):
        attention_step = config_json["full_attention_interval"]
        config.hybrid_attention_config.enable_hybrid_attention = True
        # Full-attention KV pages and recurrent GDN states have different
        # physical layouts.  Use the generic per-group allocator so each group
        # keeps its native block representation while sharing the same logical
        # 64-token cache/reuse granularity.
        hybrid_layer_types: List[HybridAttentionType] = []
        for i in range(config.num_layers):
            if (i + 1) % attention_step == 0:
                hybrid_layer_types.append(HybridAttentionType.NONE)
            else:
                hybrid_layer_types.append(HybridAttentionType.LINEAR)
        config.hybrid_attention_config.hybrid_attention_types = hybrid_layer_types

    @classmethod
    def _parse_linear_attention_config(cls, config_json: dict, config: ModelConfig):
        config.linear_attention_config.linear_conv_kernel_dim = config_json[
            "linear_conv_kernel_dim"
        ]
        config.linear_attention_config.linear_key_head_dim = config_json[
            "linear_key_head_dim"
        ]
        config.linear_attention_config.linear_num_key_heads = config_json[
            "linear_num_key_heads"
        ]
        config.linear_attention_config.linear_num_value_heads = config_json[
            "linear_num_value_heads"
        ]
        config.linear_attention_config.linear_value_head_dim = config_json[
            "linear_value_head_dim"
        ]
        model_ssm_state_dtype = config_json.get("mamba_ssm_dtype")
        if model_ssm_state_dtype is not None:
            config.linear_attention_config.ssm_state_dtype = (
                ssm_state_dtype_str_to_data_type(model_ssm_state_dtype)
            )

    @classmethod
    def _post_build_model_config(cls, model_config: ModelConfig) -> None:
        model_config.kv_cache_spec_descs = build_hybrid_kv_cache_spec_descs(
            model_config.hybrid_attention_config.hybrid_attention_types,
            KVCacheSpecType.MHA,
        )


class Qwen3Next(Qwen3NextBase):
    @staticmethod
    def get_weight_cls():
        return Qwen3NextWeight

    @classmethod
    def _parse_rope_config(cls, config_json: dict, config: ModelConfig):
        config.attn_config.rope_config.style = 1
        config.attn_config.rope_config.base = config_json["rope_theta"]
        config.partial_rotary_factor = config_json["partial_rotary_factor"]
        config.attn_config.rope_config.dim = int(
            config.attn_config.size_per_head * config.partial_rotary_factor
        )


class Qwen35Moe(Qwen3NextBase):
    @classmethod
    def _parse_linear_attention_config(cls, config_json: dict, config: ModelConfig):
        super()._parse_linear_attention_config(config_json, config)
        # GDN prefill skips null historical checkpoint slots. Decode and verify
        # require the cache manager to retain active and speculative state slots.
        config.linear_attention_config.supports_history_state_reclaim = True

    @staticmethod
    def get_weight_cls():
        return Qwen35MoeWeight

    @classmethod
    def _preprocess_config_json(cls, config_json: dict) -> dict:
        config_json = config_json["text_config"]
        return config_json

    @classmethod
    def _create_config(cls, ckpt_path: str) -> ModelConfig:
        config_path = os.path.join(ckpt_path, "config.json")
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"config.json not found in {ckpt_path}")

        with open(config_path) as reader:
            config_json = json.loads(reader.read())

        return cls._create_config_from_json(ckpt_path, config_json)

    @classmethod
    def _create_config_from_json(cls, ckpt_path: str, config_json: dict) -> ModelConfig:
        text_config_json = config_json["text_config"]

        config = cls._model_config_cls()
        config.ckpt_path = ckpt_path

        cls._parse_basic_config(text_config_json, config)
        cls._parse_rope_config(text_config_json, config)
        cls._parse_normalization_config(text_config_json, config)
        cls._parse_moe_config(text_config_json, config)
        cls._parse_hybrid_attention_config(text_config_json, config)
        cls._parse_linear_attention_config(text_config_json, config)
        cls._parse_mm_config(config_json, config)
        cls._parse_extra_text_config(text_config_json, config)

        return config

    @classmethod
    def _parse_rope_config(cls, config_json: dict, config: ModelConfig):
        rope_parameters = config_json["rope_parameters"]
        mrope_interleaved = rope_parameters.get("mrope_interleaved", True)
        if not mrope_interleaved:
            raise ValueError(
                "Qwen3Next requires rope_parameters.mrope_interleaved to be true"
            )
        config.attn_config.rope_config.style = 7
        config.attn_config.rope_config.base = rope_parameters["rope_theta"]
        config.partial_rotary_factor = rope_parameters["partial_rotary_factor"]
        config.attn_config.rope_config.dim = int(
            config.attn_config.size_per_head * config.partial_rotary_factor
        )
        mrope_section = rope_parameters["mrope_section"]
        apply_mrope_section(
            config.attn_config.rope_config,
            mrope_section,
            model_name="Qwen3.5",
            interleaved=mrope_interleaved,
        )
        config.mm_model_config.mm_position_ids_style = 2

    @classmethod
    def _parse_mm_config(cls, config_json: dict, config: ModelConfig):
        language_model_only = config_json.get("language_model_only")
        if isinstance(language_model_only, str):
            normalized_language_model_only = language_model_only.lower()
            if normalized_language_model_only not in ("true", "1", "false", "0"):
                raise ValueError(
                    "language_model_only must be a boolean or one of "
                    "true, 1, false, 0, "
                    f"got {language_model_only!r}"
                )
            language_model_only = normalized_language_model_only in ("true", "1")
        if language_model_only is True or (
            isinstance(language_model_only, int) and language_model_only == 1
        ):
            return

        config.mm_model_config.is_multimodal = True
        config.mm_model_config.mm_sep_tokens = [
            [config_json["vision_start_token_id"], config_json["vision_end_token_id"]]
        ]

        config.mm_related_params.config["ckpt_path"] = config.ckpt_path

    def _py_model_class(self):
        from rtp_llm.models_py.model_desc.qwen3_next import Qwen35Model

        return Qwen35Model

    def _create_python_model(self):
        model_config = self.model_config
        parallelism_config = self.parallelism_config
        fmha_config = self.fmha_config
        py_hw_kernel_config = self.hw_kernel_config
        moe_config = self.moe_config
        max_generate_batch_size = self.max_generate_batch_size

        from rtp_llm.models_py.utils.arch import (
            get_device_type,
            is_cuda,
            is_hip,
            is_ppu,
        )

        # Per-model allowlist: a device belongs here once it has the attention,
        # MoE and MRoPE impls Qwen35Model needs. Naming the device in the message
        # keeps it truthful as the list grows.
        if not is_cuda() and not is_hip() and not is_ppu():
            raise RuntimeError(
                "Qwen3Next has no python-model implementation for "
                f"{get_device_type().name}"
            )

        self.py_model = self._py_model_class()(
            model_config,
            parallelism_config,
            self.weight,
            moe_config,
            max_generate_batch_size=max_generate_batch_size,
            fmha_config=fmha_config,
            py_hw_kernel_config=py_hw_kernel_config,
        )
        return self.py_model


class Qwen35Dense(Qwen35Moe):
    @staticmethod
    def get_weight_cls():
        return Qwen35DenseWeight

    @classmethod
    def _parse_moe_config(cls, config_json: Dict[str, Any], config: ModelConfig):
        config.inter_size = config_json["intermediate_size"]


register_model("qwen3_next", Qwen3Next, ["Qwen3NextForCausalLM"])
register_model("qwen35_moe", Qwen35Moe, ["Qwen3_5MoeForConditionalGeneration"])
register_model("qwen35_dense", Qwen35Dense, ["Qwen3_5ForConditionalGeneration"])
