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
from rtp_llm.models.minimax_m3pro_kv_cache import MAIN_KV_TAG
from rtp_llm.models.minimax_m3pro_weights import MiniMaxM3ProWeight
from rtp_llm.ops import CacheMemoryPlacement, TaskType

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
    if not isinstance(text, dict) or text.get("architectures") != [_TEXT_ARCHITECTURE]:
        raise ValueError("MiniMax-M3 Pro text checkpoint architecture is unsupported")


class MiniMaxM3Pro(BaseModel):
    """Production text model backed by the validated M3 Pro Python forward."""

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
        # PP runs eagerly even when the deployment-wide graph flag is set.
        if (
            self.hw_kernel_config.enable_cuda_graph
            and self.parallelism_config.pp_size == 1
            and any(
                desc.tag == MAIN_KV_TAG
                and desc.memory is not None
                and desc.memory.placement == CacheMemoryPlacement.HOST_PINNED
                for layer in self.model_config.kv_cache_spec_descs
                for desc in layer
            )
        ):
            raise ValueError(
                "M4 Host Main KV requires eager execution. Disable CUDA Graph or "
                "set RTP_LLM_M3PRO_HOST_MAIN_BLOCKS=0."
            )
        return super().load(skip_python_model=skip_python_model)

    def support_cuda_graph(self) -> bool:
        return True

    def support_pp(self) -> bool:
        return self.model_config.task_type == TaskType.LANGUAGE_MODEL

    def _create_python_model(self):
        from rtp_llm.models_py.model_desc.minimax_m3pro import MiniMaxM3ProModel

        self.py_model = MiniMaxM3ProModel(
            self.model_config,
            self.parallelism_config,
            self.weight,
            self.moe_config,
            max_generate_batch_size=self.max_generate_batch_size,
            fmha_config=self.fmha_config,
            py_hw_kernel_config=self.hw_kernel_config,
        )
        return self.py_model


register_model("minimax_m3pro", MiniMaxM3Pro)
