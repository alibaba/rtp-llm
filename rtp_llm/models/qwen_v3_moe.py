import json
import os
from typing import Any, Dict

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.model_factory_register import register_model
from rtp_llm.models.qwen_v2 import QWenV2


class Qwen3Moe(QWenV2):
    @classmethod
    def _create_config(cls, ckpt_path: str):
        config = super()._create_config(ckpt_path)
        Qwen3Moe._from_hf(config, ckpt_path)
        config.qk_norm = True
        config.moe_style = 1
        return config

    @classmethod
    def _from_hf(cls, config: ModelConfig, ckpt_path: str):
        config_path = os.path.join(ckpt_path, "config.json")
        if not os.path.exists(config_path):
            raise Exception("qwen3 moe should have config.json")
        with open(config_path) as reader:
            content = reader.read()
            config_json = json.loads(content)
        Qwen3Moe.load_moe_config(config, config_json)

    @classmethod
    def load_moe_config(cls, config: ModelConfig, config_json: Dict[str, Any]):
        config.moe_k = config_json["num_experts_per_tok"]
        config.expert_num = config_json["num_experts"]
        # Set inter_size and moe_inter_size for hybrid MoE
        config.moe_inter_size = config_json["moe_intermediate_size"]
        config.inter_size = (
            config_json["shared_expert_intermediate_size"]
            if "shared_expert_intermediate_size" in config_json
            else 0
        )
        # Qwen MoE has one independently-sized shared expert when the shared
        # width is present; it does not use DeepSeek's width-multiple encoding.
        config.n_shared_experts = int(config.inter_size > 0)
        config.layernorm_eps = (
            config_json["rms_norm_eps"] if "rms_norm_eps" in config_json else 1e-06
        )
        config.has_moe_norm = (
            config_json["norm_topk_prob"] if "norm_topk_prob" in config_json else False
        )
        # step for moe layer
        config.moe_style = 2 if config.n_shared_experts > 0 else 1
        moe_step = config_json["decoder_sparse_step"]

        # todo
        # qwen moe is supposed to have different inter size for moe and normal layers
        # so there should be two config for ffnlayer
        if moe_step != 1:
            raise Exception("Partial moe weights for qwen3 is not implemented yet!")
        config.moe_layer_index = [
            i for i in range(moe_step - 1, config.num_layers, moe_step)
        ]


class Qwen3MoeEagle3(QWenV2):
    @classmethod
    def _create_config(cls, ckpt_path: str):
        from rtp_llm.models_py.new_models.qwen3_moe_eagle3.proposal import (
            Eagle3FullVocabularyDraft,
        )

        with open(os.path.join(ckpt_path, "config.json")) as reader:
            raw = json.load(reader)
        ids = Eagle3FullVocabularyDraft.capture_ids(raw)
        config = cls._create_config_from_json(ckpt_path, raw)
        config.capture_aux_hidden_layer_ids = list(ids)
        scaling = raw["rope_scaling"] if "rope_scaling" in raw and raw["rope_scaling"] else {}
        if scaling:
            rope_type = (
                scaling["rope_type"]
                if "rope_type" in scaling
                else (scaling["type"] if "type" in scaling else None)
            )
            if rope_type != "llama3":
                raise ValueError("unsupported EAGLE3 RoPE scaling")
            rope = config.attn_config.rope_config
            rope.style = 6
            rope.scale = scaling["factor"]
            rope.factor1 = scaling["low_freq_factor"]
            rope.factor2 = scaling["high_freq_factor"]
            rope.max_pos = scaling["original_max_position_embeddings"]
        return config

    @classmethod
    def speculative_weight_alias_names(cls, target_model, draft_config):
        from rtp_llm.models_py.new_models.qwen3_moe_eagle3.proposal import (
            target_vocabulary_loans,
        )

        return target_vocabulary_loans(target_model.model_config)


register_model("qwen_3_moe", Qwen3Moe, ["Qwen3MoeForCausalLM"])
register_model("qwen_3_moe_eagle3", Qwen3MoeEagle3, ["Qwen3MoeForCausalLMEagle"])
register_model("qwen_3_moe-mtp", Qwen3MoeEagle3, [])
register_model("qwen3_coder_moe", Qwen3Moe, [])
