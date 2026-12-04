import json
import logging
import os
from typing import Any, Dict

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.model_factory_register import register_model
from rtp_llm.models.deepseek_v2 import DeepSeekV2


class Glm4Moe(DeepSeekV2):
    @classmethod
    def _create_config(cls, ckpt_path: str):
        config = ModelConfig()
        config.attn_config.head_num = 0
        config.attn_config.kv_head_num = 0
        config.attn_config.size_per_head = 0
        config.num_layers = 0
        config.inter_size = 0  # 13696
        config.vocab_size = 152064
        config.max_seq_len = 8192
        config.attn_config.rope_config.style = 1
        config.activation_type = "SiGLU"
        config.has_pre_decoder_layernorm = False
        config.has_post_decoder_layernorm = True
        config.norm_type = "rmsnorm"

        cls._from_hf(config, ckpt_path)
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
        Glm4Moe._from_config_json(config, config_json)
        logging.info(
            f"glm4 moe config use_qk_norm: {config.qk_norm}, routed_scaling_factor: {config.routed_scaling_factor}"
        )
        return config

    @staticmethod
    def _from_config_json(config: "ModelConfig", config_json: Dict[str, Any]):
        config.inter_size = config_json["intermediate_size"]
        config.attn_config.head_num = config_json["num_attention_heads"]
        config.attn_config.kv_head_num = config_json.get(
            "num_key_value_heads", config.attn_config.head_num
        )
        config.attn_config.size_per_head = (
            int(config_json.get("head_dim", 0))
            if "head_dim" in config_json
            else config_json["hidden_size"] // config.attn_config.head_num
        )
        if config_json.get("hidden_size") is not None:
            config.hidden_size = config_json["hidden_size"]
        config.num_layers = config_json["num_hidden_layers"]
        config.attn_config.rope_config.base = int(
            config_json.get("rope_theta", config.attn_config.rope_config.base)
        )
        config.vocab_size = config_json["vocab_size"]
        partial_rotary_factor = config_json.get("partial_rotary_factor", 1.0)
        config.attn_config.rope_config.dim = int(
            config.attn_config.size_per_head * partial_rotary_factor
        )
        config.layernorm_eps = config_json.get("rms_norm_eps", 1e-06)
        config.tie_word_embeddings = config_json.get("tie_word_embeddings", False)

        config.moe_k = config_json["num_experts_per_tok"]
        config.expert_num = config_json["n_routed_experts"]
        # Set inter_size and moe_inter_size for hybrid MoE
        moe_intermediate_size = config_json["moe_intermediate_size"]
        n_shared_experts = config_json["n_shared_experts"]
        config.moe_inter_size = moe_intermediate_size
        config.inter_size = n_shared_experts * moe_intermediate_size
        config.has_moe_norm = config_json.get("norm_topk_prob", False)
        config.moe_style = 2  # shared + expert
        # config.use_qk_norm = config_json.get("use_qk_norm", False)
        config.qk_norm = config_json.get("use_qk_norm", False)
        config.routed_scaling_factor = float(config_json["routed_scaling_factor"])
        config.moe_n_group = config_json.get("n_group", 1)
        config.moe_topk_group = config_json.get("topk_group", 1)
        config.scoring_func = 1  # sigmoid

        first_k_dense_replace = config_json["first_k_dense_replace"]
        config.moe_layer_index = [
            i for i in range(config.num_layers) if i >= first_k_dense_replace
        ]


register_model("glm4_moe", Glm4Moe, [], ["Glm4MoeForCausalLM"])
