import json
import os
from typing import Any, Dict

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.model_factory_register import register_model
from rtp_llm.models.mrope_utils import apply_mrope_section
from rtp_llm.models.qwen import QWen


class QWen2_VL(QWen):
    @classmethod
    def _create_config(cls, ckpt_path: str):
        config = ModelConfig()
        config.ckpt_path = ckpt_path

        config_path = os.path.join(ckpt_path, "config.json")
        if not os.path.exists(config_path):
            return config
        with open(config_path) as reader:
            content = reader.read()
            config_json = json.loads(content)

        QWen2_VL._from_hf(config, config_json)
        QWen2_VL._load_vit_param(config, config_json)
        config.mm_related_params.config["ckpt_path"] = ckpt_path
        config.mm_model_config.is_multimodal = True
        return config

    @staticmethod
    def _load_vit_param(config: ModelConfig, config_json: Dict[str, Any]):
        config.mm_related_params.config = config_json["vision_config"]
        if config.mm_related_params.special_tokens is None:
            from rtp_llm.config.model_config import SpecialTokens

            config.mm_related_params.special_tokens = SpecialTokens()
        config.mm_related_params.special_tokens.update({"default_mm_token": "<img/>"})
        config.mm_model_config.mm_sep_tokens = [
            [config_json["vision_start_token_id"], config_json["vision_end_token_id"]]
        ]

    @staticmethod
    def _from_hf(config: ModelConfig, config_json: Dict[str, Any]):
        config.vocab_size = config_json["vocab_size"]
        config.max_seq_len = 10240
        config.activation_type = "SiGLU"
        config.attn_config.head_num = config_json["num_attention_heads"]
        config.attn_config.kv_head_num = config_json["num_key_value_heads"]
        config.hidden_size = config_json["hidden_size"]
        config.attn_config.size_per_head = (
            int(config_json.get("head_dim"))
            if "head_dim" in config_json
            else config_json["hidden_size"] // config.attn_config.head_num
        )
        config.num_layers = config_json["num_hidden_layers"]
        config.inter_size = config_json["intermediate_size"]
        config.norm_type = "rmsnorm"
        config.layernorm_eps = config_json["rms_norm_eps"]
        config.has_post_decoder_layernorm = True
        config.special_tokens.bos_token_id = config_json.get("bos_token_id", -1)
        config.special_tokens.eos_token_id = config_json.get("eos_token_id", 0)
        config.tie_word_embeddings = config_json.get("tie_word_embeddings", False)
        config.mm_model_config.mm_position_ids_style = 2
        rope_config = config.attn_config.rope_config
        rope_config.style = 7
        rope_config.base = int(config_json["rope_theta"])
        # mrope_section is not available in RopeConfig, using default value
        rope_scaling = config_json.get("rope_scaling", {})
        mrope_section = rope_scaling.get("mrope_section", [16, 24, 24])
        apply_mrope_section(
            rope_config,
            mrope_section,
            model_name="Qwen2-VL",
            interleaved=rope_scaling.get("mrope_interleaved", False),
        )
        rope_config.dim = 128


register_model("qwen2_vl", QWen2_VL, ["Qwen2VLForConditionalGeneration"])
register_model("qwen2_5_vl", QWen2_VL, ["Qwen2_5_VLForConditionalGeneration"])
