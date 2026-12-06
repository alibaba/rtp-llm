import json
import os
from typing import Any, Dict

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.model_factory_register import register_model
from rtp_llm.models.qwen import QWen


class QWenV2(QWen):
    @classmethod
    def _create_config(cls, ckpt_path: str) -> ModelConfig:
        config_path = os.path.join(ckpt_path, "config.json")
        with open(config_path) as reader:
            config_json = json.load(reader)
        return cls._create_config_from_json(ckpt_path, config_json)

    @classmethod
    def _create_config_from_json(
        cls, ckpt_path: str, config_json: Dict[str, Any]
    ) -> ModelConfig:
        config = ModelConfig()
        config.ckpt_path = ckpt_path
        config.vocab_size = 152064
        config.max_seq_len = 8192
        config.attn_config.rope_config.dim = 128
        config.attn_config.rope_config.style = 1
        config.has_pre_decoder_layernorm = False
        config.special_tokens.bos_token_id = -1
        config.special_tokens.eos_token_id = 151643
        # <|im_start|> and <|im_end|>
        config.special_tokens.stop_words_id_list = [[151645], [151644]]

        cls._from_config_json(config, config_json)
        assert (
            config.attn_config.head_num > 0
            and config.attn_config.kv_head_num > 0
            and config.attn_config.size_per_head > 0
            and config.num_layers > 0
            and config.inter_size > 0
        ), f"error config config.attn_config.head_num={config.attn_config.head_num} config.attn_config.kv_head_num={config.attn_config.kv_head_num} config.attn_config.size_per_head={config.attn_config.size_per_head} config.num_layers={config.num_layers} config.inter_size={config.inter_size}"
        return config

    @classmethod
    def _from_hf(cls, config: "ModelConfig", ckpt_path: str):
        config_path = os.path.join(ckpt_path, "config.json")

        if not os.path.exists(config_path):
            return
        with open(config_path) as reader:
            content = reader.read()
            config_json = json.loads(content)
        QWenV2._from_config_json(config, config_json)
        return config

    @staticmethod
    def _from_config_json(config: "ModelConfig", config_json: Dict[str, Any]):
        # config.activation_type = config_json["hidden_act"]
        config.inter_size = config_json["intermediate_size"]
        config.attn_config.head_num = config_json["num_attention_heads"]
        config.attn_config.kv_head_num = config_json.get(
            "num_key_value_heads", config.attn_config.head_num
        )
        config.attn_config.size_per_head = (
            int(config_json.get("head_dim"))
            if "head_dim" in config_json
            else config_json["hidden_size"] // config.attn_config.head_num
        )
        if config_json.get("hidden_size") is not None:
            config.hidden_size = config_json["hidden_size"]
        config.num_layers = config_json["num_hidden_layers"]
        # Transformers 5.2 moved rope_theta under rope_parameters. Preserve
        # the legacy top-level field's precedence when both are present.
        rope_parameters = config_json.get("rope_parameters") or {}
        rope_theta = config_json.get("rope_theta")
        if rope_theta is None and isinstance(rope_parameters, dict):
            rope_theta = rope_parameters.get("rope_theta")
        if rope_theta is not None:
            config.attn_config.rope_config.base = int(rope_theta)
        config.vocab_size = config_json["vocab_size"]
        config.attn_config.rope_config.dim = config.attn_config.size_per_head
        config.layernorm_eps = config_json.get("rms_norm_eps", 1e-06)
        config.tie_word_embeddings = config_json.get("tie_word_embeddings", False)
        config.config_dtype = config_json.get("torch_dtype") or config_json.get("dtype")
        config.headwise_config = config_json.get("headwise_config", None)


class QWenV2Embedding(QWenV2):
    @classmethod
    def _create_config_from_json(
        cls, ckpt_path: str, config_json: Dict[str, Any]
    ) -> ModelConfig:
        config = super()._create_config_from_json(ckpt_path, config_json)
        config.attn_config.is_causal = False
        return config


class QwenV2MTP(QWenV2):
    @classmethod
    def _create_config(cls, ckpt_path: str) -> ModelConfig:
        config = super()._create_config(ckpt_path)
        config.moe_layer_index = [i for i in range(config.num_layers)]
        config.is_mtp = True
        return config


register_model("qwen_2", QWenV2, ["Qwen2ForCausalLM"])
register_model("qwen_agent", QWenV2)
register_model("qwen_2_embedding", QWenV2Embedding)
register_model("qwen_tool", QWenV2)
register_model("qwen_2-mtp", QwenV2MTP)
