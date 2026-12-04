"""DeepSeek V4.1 Flash configuration and model registration."""

import json
import os

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.model_factory_register import register_model
from rtp_llm.models.deepseek_v4 import DeepSeekV4, DeepSeekV4DSpark


_V41_MOE_LAYOUT_ENV = (
    "DSV4_MOE_STRATEGY",
    "DSV4_USE_MEGA_MOE",
    "DSV4_USE_MEGA_MOE_SE",
    "DSV4_USE_GROUPED_FP4",
    "DSV41_MEGA_SHARED_EXPERT",
)


class DeepSeekV41(DeepSeekV4):
    resident_weights_env_vars = (
        DeepSeekV4.resident_weights_env_vars + _V41_MOE_LAYOUT_ENV
    )

    @classmethod
    def _create_config(cls, ckpt_path):
        with open(os.path.join(ckpt_path, "config.json")) as reader:
            raw = json.load(reader)
        text = {**raw, **raw.get("text_config", {})}
        text.pop("text_config", None)
        text["checkpoint_path"] = ckpt_path
        config = ModelConfig()
        config.norm_type = "rmsnorm"
        config.has_post_decoder_layernorm = True
        config.activation_type = "SiGLU"
        DeepSeekV4._from_hf(config, ckpt_path, config_json=text)
        config.is_deepseek_v41 = True
        config.mm_model_config.is_multimodal = True
        image_token_id = int(raw["image_token_id"])
        config.mm_model_config.mm_sep_tokens = [[image_token_id]]
        config.mm_related_params.special_tokens["default_mm_token"] = (
            "<\uff5cdeepseek_image\uff5c>"
        )
        config.deepseek_v41_config = text
        config.mm_related_params.config["v41_config"] = raw
        config.max_seq_len = int(text["max_position_embeddings"])
        config.config_dtype = text.get("dtype", text.get("torch_dtype", "bfloat16"))
        config.attn_config.v41_kv_source_layer_ids = list(text["kv_source_layer_ids"])
        # V4.1 reference scales attention by head_dim**-0.5; YaRN is in RoPE.
        config.attn_config.softmax_extra_scale = 1.0
        config.special_tokens.bos_token_id = int(text.get("bos_token_id", 0))
        config.special_tokens.eos_token_id = int(text.get("eos_token_id", 1))
        return config

    @classmethod
    def _apply_kv_cache_config(cls, model_config, kv_cache_config):
        cls._build_dsv4_kv_cache_config(model_config, kv_cache_config)

    @classmethod
    def _build_dsv4_kv_cache_config(cls, model_config, kv_cache_config):
        from rtp_llm.models.dsv41_kv_cache import configure_v41_kv_cache

        configure_v41_kv_cache(model_config, kv_cache_config)


class DeepSeekV41DSpark(DeepSeekV41, DeepSeekV4DSpark):
    @classmethod
    def _create_config(cls, ckpt_path):
        config = DeepSeekV41._create_config(ckpt_path)
        config.mm_model_config.is_multimodal = False
        text = dict(config.deepseek_v41_config)
        layers = int(text["num_nextn_predict_layers"])
        ratios = text["compress_ratios"][config.num_layers :]
        if len(ratios) != layers or any(ratios):
            raise ValueError("V4.1 DSpark requires trailing SWA-only draft layers")
        config.num_layers = layers
        config.attn_config.layer_compress_ratios = [0] * layers
        config.attn_config.v41_kv_source_layer_ids = []
        config.expert_num = int(text["dspark_n_routed_experts"])
        config.moe_k = int(text["dspark_num_experts_per_tok"])
        config.moe_layer_index = list(range(layers))
        config.num_hash_layers = 0
        config.is_mtp = True
        text.update(
            kv_source_layer_ids=[], index_source_layer_ids=[], engram_layer_ids=[]
        )
        config.deepseek_v41_config = text
        return config


register_model("deepseek_v41", DeepSeekV41, ["DeepseekV41ForCausalLM"])
register_model("deepseek_v41_dspark", DeepSeekV41DSpark)
