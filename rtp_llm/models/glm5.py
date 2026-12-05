import json
import os

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.model_factory_register import register_model
from rtp_llm.models.deepseek_v2 import DeepSeekV2
from rtp_llm.utils.dsa_indexing import dsa_layer_has_indexer
from rtp_llm.utils.model_weight import W


class Glm5(DeepSeekV2):
    @classmethod
    def _create_config(cls, ckpt_path: str):
        config = super()._create_config(ckpt_path)
        config_path = os.path.join(ckpt_path, "config.json")
        if os.path.exists(config_path):
            with open(config_path) as reader:
                architecture = json.load(reader)
            config.swiglu_limit = float(architecture.get("swiglu_limit", 0.0))
            config.index_topk_freq = int(architecture.get("index_topk_freq", 1))
            config.index_skip_topk_offset = architecture.get("index_skip_topk_offset")
            config.index_topk_pattern = architecture.get("index_topk_pattern")
            config.indexer_types = architecture.get("indexer_types")
        return config

    @classmethod
    def _post_build_model_config(cls, model_config: ModelConfig) -> None:
        if model_config.kv_cache_spec_descs:
            return
        super()._post_build_model_config(model_config)
        if not (
            model_config.attn_config.is_sparse and model_config.attn_config.use_mla
        ):
            return
        if model_config.num_layers and not dsa_layer_has_indexer(model_config, 0):
            raise ValueError("DSA layer 0 cannot share Indexer KV before a full layer")
        model_config.kv_cache_spec_descs = [
            [
                desc
                for desc in layer
                if desc.tag != "indexer_kv" or dsa_layer_has_indexer(model_config, i)
            ]
            for i, layer in enumerate(model_config.kv_cache_spec_descs)
        ]


class Glm5Mtp(Glm5):

    @classmethod
    def speculative_weight_alias_names(cls, target_model, draft_model_config):
        target = target_model.model_config
        draft = draft_model_config
        if (
            target.model_type != "glm_5"
            or draft.model_type != "glm_5_mtp"
            or draft.mtp_layer_offset <= 0
            or not target.ckpt_path
            or not draft.ckpt_path
            or os.path.realpath(target.ckpt_path) != os.path.realpath(draft.ckpt_path)
        ):
            return ()

        # Match direct_checkpoint's static startup-LoRA merge rule:
        # LoraConfig.merge_lora defaults to True even when no adapter is loaded.
        merged_lora = bool(
            target_model.merge_lora and len(target.lora_infos or {}) == 1
        )
        if (
            merged_lora
            or target.enable_output_vocab_pruning
            or draft.enable_output_vocab_pruning
            or target.output_vocab_ids != draft.output_vocab_ids
            or draft.normalize_lm_head_weight
            or draft.logit_scale != 1.0
        ):
            return ()

        def weight_layout(config):
            return (
                config.vocab_size,
                config.hidden_size,
                config.data_type,
                config.tie_word_embeddings,
                config.enable_fp32_lm_head,
                config.normalize_lm_head_weight,
                config.logit_scale,
            )

        layout = weight_layout(target)
        if None in layout or layout != weight_layout(draft):
            return ()
        return (W.embedding, W.lm_head)

    @classmethod
    def _create_config(cls, ckpt_path: str):
        config = super()._create_config(ckpt_path)
        num_main_layers = config.num_layers
        num_mtp_layers = 1
        config_path = os.path.join(ckpt_path, "config.json")
        if os.path.exists(config_path):
            with open(config_path) as reader:
                config_json = json.loads(reader.read())
            num_main_layers = int(config_json.get("num_hidden_layers", num_main_layers))
            num_mtp_layers = int(config_json.get("num_nextn_predict_layers", 1)) or 1
        # Layout A: standalone extracted MTP checkpoint (single layer only).
        # Layout B: full checkpoint where MTP layer is at index num_hidden_layers.
        if num_main_layers <= 1:
            config.mtp_layer_offset = 0
        else:
            config.mtp_layer_offset = num_main_layers
        config.num_layers = num_mtp_layers
        config.moe_layer_index = [i for i in range(config.num_layers)]
        config.is_mtp = True
        # Keep DSA enabled on the MTP layer to match HF ckpt (layer 78 ships
        # indexer weights) and to match sglang/vllm (both build the indexer
        # gated on ``hasattr(config, "index_topk")`` / ``is_deepseek_dsa(config)``
        # independent of ``is_nextn``). Disabling it here drops draft quality
        # (acceptance ~2.0/3 vs expected ~2.7/3) because the draft attention
        # sees full KV instead of the trained top-2048 sparse pattern.
        return config


register_model("glm_5", Glm5, ["GlmMoeDsaForCausalLM"])
register_model("glm_5_mtp", Glm5Mtp, ["GlmMoeDsaMtpForCausalLM"])
