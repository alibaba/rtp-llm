from typing import Any, Optional

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.model_factory_register import register_model
from rtp_llm.models.hybrid_kv_cache import build_hybrid_kv_cache_spec_descs
from rtp_llm.models.qwen3_next.qwen3_next import Qwen3Next, Qwen35Dense, Qwen35Moe
from rtp_llm.ops import HybridAttentionType, KVCacheSpecType, RopeStyle


class Qwen3NextMTPMixin:
    _mtp_moe_layer_index = (0,)
    _mtp_use_base_rope = False

    def support_pp(self) -> bool:
        return False

    @classmethod
    def _create_config(cls, ckpt_path: str) -> ModelConfig:
        config = super()._create_config(ckpt_path)
        # MTP layers always use full MQA, even when the target layer at the same
        # index uses linear attention.
        config.hybrid_attention_config.hybrid_attention_types = [
            HybridAttentionType.NONE
        ]
        # MTP has no recurrent-state pool, even when the target model supports
        # reclaim. Its shared KV-cache options must not imply that capability.
        config.linear_attention_config.supports_history_state_reclaim = False
        config.moe_layer_index = list(cls._mtp_moe_layer_index)
        config.num_layers = 1
        config.is_mtp = True
        if cls._mtp_use_base_rope:
            # Draft MTP consumes text tokens only. Plain RoPE keeps the
            # PyFlashinfer prefill CUDA graph implementation eligible.
            config.attn_config.rope_config.style = RopeStyle.Base
        return config

    @classmethod
    def _post_build_model_config(cls, model_config: ModelConfig) -> None:
        model_config.kv_cache_spec_descs = build_hybrid_kv_cache_spec_descs(
            [HybridAttentionType.NONE],
            KVCacheSpecType.MHA,
        )


class Qwen3NextMTP(Qwen3NextMTPMixin, Qwen3Next):
    pass


class Qwen35MoeMTP(Qwen3NextMTPMixin, Qwen35Moe):
    _mtp_use_base_rope = True


class Qwen35DenseMTP(Qwen3NextMTPMixin, Qwen35Dense):
    _mtp_moe_layer_index = ()
    _mtp_use_base_rope = True


register_model("qwen3_next_mtp", Qwen3NextMTP, ["Qwen3NextMTPForCausalLM"])
register_model("qwen35_moe_mtp", Qwen35MoeMTP, ["Qwen35MoeMTPForCausalLM"])
register_model("qwen35_dense_mtp", Qwen35DenseMTP)
