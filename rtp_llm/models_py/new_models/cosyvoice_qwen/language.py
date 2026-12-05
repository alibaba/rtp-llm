"""CosyVoice Qwen2 with separate input/output vocabularies and external features."""

from rtp_llm.models_py.modules import MultimodalEmbeddingInjector
from rtp_llm.models_py.new_models.cosyvoice_qwen.inputs import embed_external_features
from rtp_llm.models_py.new_models.qwen2.language import Qwen2ForCausalLM


class CosyVoiceQwenForCausalLM(Qwen2ForCausalLM):
    def __init__(self, model_config, load_config):
        if issubclass(type(model_config), dict):
            # The runtime requires a native ModelConfig, not an HF mapping.
            from rtp_llm.models.cosyvoice_qwen import CosyVoiceQwen

            raw = model_config
            model_config = CosyVoiceQwen._create_config_from_json(
                raw["model_path"] if "model_path" in raw else "", raw
            )
            if "model_type" in raw:
                model_config.model_type = raw["model_type"]
            if "enable_fp32_lm_head" in raw:
                model_config.enable_fp32_lm_head = raw["enable_fp32_lm_head"]
            if "normalize_lm_head_weight" in raw:
                model_config.normalize_lm_head_weight = raw["normalize_lm_head_weight"]
            if "logit_scale" in raw:
                model_config.logit_scale = raw["logit_scale"]
            if "enable_output_vocab_pruning" in raw:
                model_config.enable_output_vocab_pruning = raw[
                    "enable_output_vocab_pruning"
                ]
            if "output_vocab_ids" in raw:
                model_config.output_vocab_ids = raw["output_vocab_ids"]
            if "output_vocab_padded_size" in raw:
                model_config.output_vocab_padded_size = raw["output_vocab_padded_size"]
            if "hidden_state_capture_layer_ids" in raw:
                model_config.hidden_state_capture_layer_ids = raw[
                    "hidden_state_capture_layer_ids"
                ]
        super().__init__(model_config, load_config)
        self._inject = MultimodalEmbeddingInjector()

    def _input_embeddings(self, inputs):
        return embed_external_features(self.embed_tokens, self._inject, inputs)

    def checkpoint_weight_name_filter(self):
        owns = super().checkpoint_weight_name_filter()
        return lambda name: (
            name.startswith(
                (
                    "model.",
                    "lm_head.",
                    "transformer.",
                    "layers.",
                    "embed_tokens.",
                    "norm.",
                )
            )
            or name in self.handler_heads.sources
        ) and (owns is None or owns(name))
