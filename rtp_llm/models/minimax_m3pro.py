"""MiniMax-M3 Pro text checkpoint registration and capability boundary."""

import json
import os

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.model_factory_register import register_model
from rtp_llm.models.base_model import BaseModel
from rtp_llm.models.minimax_m3pro_config import (
    configure_m3pro_model,
    finalize_m3pro_kv_cache,
)
from rtp_llm.models.minimax_m3pro_weights import MiniMaxM3ProWeight


_OUTER_MODEL_TYPE = "minimax_m3_vl"
_OUTER_ARCHITECTURE = "MiniMaxM3SparseForConditionalGeneration"
_TEXT_ARCHITECTURE = "MiniMaxM3TinyForCausalLM"


def _validate_checkpoint_envelope(checkpoint: dict) -> None:
    """Reject variants that the current text-only adaptation cannot own."""
    if checkpoint.get("model_type") != _OUTER_MODEL_TYPE:
        raise ValueError(
            "MiniMax-M3 Pro requires the minimax_m3_vl checkpoint envelope"
        )
    if checkpoint.get("architectures") != [_OUTER_ARCHITECTURE]:
        raise ValueError("MiniMax-M3 Pro outer checkpoint architecture is unsupported")
    text = checkpoint.get("text_config")
    if not isinstance(text, dict) or text.get("architectures") != [
        _TEXT_ARCHITECTURE
    ]:
        raise ValueError("MiniMax-M3 Pro text checkpoint architecture is unsupported")


class MiniMaxM3Pro(BaseModel):
    """Text target metadata and weights, before the full forward is available."""

    @classmethod
    def _create_config(cls, ckpt_path: str) -> ModelConfig:
        with open(os.path.join(ckpt_path, "config.json")) as reader:
            checkpoint = json.load(reader)
        _validate_checkpoint_envelope(checkpoint)

        index_path = os.path.join(ckpt_path, "model.safetensors.index.json")
        if os.path.isfile(index_path):
            with open(index_path) as reader:
                weight_map = json.load(reader)["weight_map"]
            if not any(name.startswith("language_model.") for name in weight_map):
                raise ValueError(
                    "MiniMax-M3 Pro checkpoint requires language_model weights"
                )

        config = ModelConfig()
        config.ckpt_path = ckpt_path
        config.model_type = "minimax_m3pro"
        configure_m3pro_model(config, checkpoint)
        return config

    @classmethod
    def _apply_kv_cache_config(cls, model_config, kv_cache_config) -> None:
        del kv_cache_config
        finalize_m3pro_kv_cache(model_config)

    @staticmethod
    def get_weight_cls():
        return MiniMaxM3ProWeight

    def load(self, skip_python_model: bool = False):
        del skip_python_model
        raise NotImplementedError(
            "MiniMax-M3 Pro loading is not enabled: the authoritative two-layer "
            "indexer lookahead state machine and main-Q norm/YaRN/per-head "
            "quantization contract are not implemented"
        )

    def _create_python_model(self):
        raise NotImplementedError("MiniMax-M3 Pro Python forward is not implemented")


register_model("minimax_m3pro", MiniMaxM3Pro)
