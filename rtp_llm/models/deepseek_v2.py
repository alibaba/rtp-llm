import json
import logging
import os

from rtp_llm.config.deepseek_yarn import (
    checkpoint_rope_theta,
    resolve_yarn_parameters,
)
from rtp_llm.config.model_config import ModelConfig
from rtp_llm.model_factory_register import register_model
from rtp_llm.models.base_model import BaseModel
from rtp_llm.ops import (
    DataType,
    KVCacheSpecDesc,
    KVCacheSpecType,
    OpaqueBlockEntryCountMode,
)
from rtp_llm.utils.model_weight import yarn_get_mscale


def configure_mla_rope(config: ModelConfig, fields: dict, *, default_base: int) -> None:
    """Keep native attention scaling and the explicit MLA RoPE cache in sync."""
    rope = config.attn_config.rope_config
    rope.base = int(checkpoint_rope_theta(fields, default_base))
    yarn = resolve_yarn_parameters(fields)
    if yarn is None:
        return
    rope.scale = yarn["factor"]
    rope.factor1 = float(yarn["beta_slow"] if "beta_slow" in yarn else 1)
    rope.factor2 = float(yarn["beta_fast"] if "beta_fast" in yarn else 32)
    rope.max_pos = yarn["original_max_position_embeddings"]
    config.deepseek_rope_mscale = yarn["mscale"]
    config.deepseek_mscale_all_dim = yarn["mscale_all_dim"]
    softmax_mscale = yarn_get_mscale(yarn["factor"], yarn["mscale_all_dim"])
    rope.mscale = yarn_get_mscale(yarn["factor"], yarn["mscale"]) / softmax_mscale
    config.attn_config.softmax_extra_scale = softmax_mscale * softmax_mscale


class DeepSeekV2(BaseModel):
    @classmethod
    def _post_build_model_config(cls, model_config: ModelConfig) -> None:
        if model_config.kv_cache_spec_descs:
            return

        super()._post_build_model_config(model_config)
        if not (
            model_config.attn_config.is_sparse and model_config.attn_config.use_mla
        ):
            return

        indexer_head_dim = int(model_config.attn_config.indexer_head_dim)
        if indexer_head_dim <= 0 or indexer_head_dim % 128 != 0:
            raise ValueError(
                "sparse MLA indexer_head_dim must be positive and divisible by 128, "
                f"got {indexer_head_dim}"
            )
        physical_tokens_per_block = int(model_config.attn_config.tokens_per_block)
        if physical_tokens_per_block <= 0:
            raise ValueError(
                "sparse MLA tokens_per_block must be positive, "
                f"got {physical_tokens_per_block}"
            )

        indexer_desc = KVCacheSpecDesc()
        indexer_desc.tag = "indexer_kv"
        indexer_desc.cache_type = KVCacheSpecType.OPAQUE_KV
        indexer_desc.entry_dtype = DataType.TYPE_UINT8
        indexer_desc.entry_elems = indexer_head_dim + indexer_head_dim // 128 * 4
        indexer_desc.entry_count_mode = (
            OpaqueBlockEntryCountMode.KERNEL_BLOCK_COMPRESSED
        )
        indexer_desc.compression_ratio = 1
        descs = model_config.kv_cache_spec_descs
        for layer_descs in descs:
            layer_descs.append(indexer_desc)
        model_config.kv_cache_spec_descs = descs

    @classmethod
    def _create_config(cls, ckpt_path: str):
        config = ModelConfig()
        config.attn_config.head_num = 0
        config.attn_config.kv_head_num = 0
        config.attn_config.size_per_head = 0
        config.num_layers = 0
        config.inter_size = 0
        config.vocab_size = 102400
        config.max_seq_len = 8192
        config.norm_type = "rmsnorm"
        config.has_post_decoder_layernorm = True
        # config.activation_type = "gated-silu"
        config.activation_type = "SiGLU"
        DeepSeekV2._from_hf(config, ckpt_path)
        return config

    def support_cuda_graph(self) -> bool:
        return True

    @staticmethod
    def _from_hf(config: ModelConfig, ckpt_path: str):
        config_path = os.path.join(ckpt_path, "config.json")
        if not os.path.exists(config_path):
            return
        with open(config_path) as reader:
            content = reader.read()
            config_json = json.loads(content)
            config.inter_size = config_json["intermediate_size"]
            config.dense_inter_size = config.inter_size
            config.attn_config.head_num = config_json["num_attention_heads"]
            config.attn_config.kv_head_num = config_json.get(
                "num_key_value_heads", config.attn_config.head_num
            )
            config.num_layers = config_json["num_hidden_layers"]
            configure_mla_rope(
                config, config_json, default_base=config.attn_config.rope_config.base
            )
            logging.info(
                f"config.attn_config.rope_config.base: {config.attn_config.rope_config.base}"
            )
            config.vocab_size = config_json["vocab_size"]
            config.layernorm_eps = config_json.get("rms_norm_eps", 1e-06)
            config.tie_word_embeddings = config_json.get("tie_word_embeddings", False)
            config.hidden_size = config_json["hidden_size"]
            # Narrow routed-expert storage, GLM-5 FP4-expert style: the
            # declaration lives inside ``quantization_config.expert_dtype``
            # (unlike DeepSeek-V4's top-level ``expert_dtype``).  Without it
            # eval_model_weight_size() prices the experts at the model-wide
            # FP8 width (~1.9x inflation) and can misroute the loader to
            # the scratch/CPU path.  See deepseek_v4.py for the V4 twin.
            expert_dtype = (config_json.get("quantization_config") or {}).get(
                "expert_dtype"
            )
            if expert_dtype is not None:
                config.expert_weight_dtype = str(expert_dtype).strip().lower()

            # MLA config
            config.attn_config.use_mla = True
            q_lora_rank = config_json.get("q_lora_rank")
            config.attn_config.q_lora_rank = (
                int(q_lora_rank) if q_lora_rank is not None else 0
            )
            kv_lora_rank = config_json.get("kv_lora_rank")
            config.attn_config.kv_lora_rank = (
                int(kv_lora_rank) if kv_lora_rank is not None else 0
            )
            config.attn_config.nope_head_dim = config_json["qk_nope_head_dim"]
            config.attn_config.rope_head_dim = config_json["qk_rope_head_dim"]
            config.attn_config.v_head_dim = config_json["v_head_dim"]
            config.attn_config.size_per_head = (
                config.attn_config.nope_head_dim + config.attn_config.rope_head_dim
            )
            config.attn_config.rope_config.dim = config.attn_config.rope_head_dim

            # yarn rotary config
            config.attn_config.rope_config.style = 0
            config.attn_config.rope_config.offset = config.attn_config.nope_head_dim
            # rope interleave config
            # default params for deepseek, override params for glm5
            rope_interleave = config_json.get("rope_interleave", True)
            config.attn_config.rope_config.is_neox_style = not rope_interleave
            indexer_rope_interleave = config_json.get("indexer_rope_interleave", False)
            config.attn_config.rope_config.indexer_is_neox_style = (
                not indexer_rope_interleave
            )

            # MOE config
            if "scoring_func" in config_json:
                scoring_func = config_json["scoring_func"]
                if scoring_func == "softmax":
                    config.scoring_func = 0
                elif scoring_func == "sigmoid":
                    config.scoring_func = 1
                else:
                    raise ValueError(f"Unknown scoring_func: {scoring_func}")

            config.routed_scaling_factor = config_json["routed_scaling_factor"]
            config.moe_k = config_json["num_experts_per_tok"]
            config.expert_num = config_json["n_routed_experts"]
            moe_intermediate_size = config_json["moe_intermediate_size"]
            config.moe_inter_size = moe_intermediate_size
            config.moe_n_group = config_json.get("n_group", 1)
            config.moe_topk_group = config_json.get("topk_group", 1)

            n_shared_experts = config_json["n_shared_experts"]
            config.n_shared_experts = n_shared_experts
            config.inter_size = n_shared_experts * moe_intermediate_size

            config.layernorm_eps = config_json.get("rms_norm_eps", 1e-06)
            config.has_moe_norm = config_json.get("norm_topk_prob", False)
            config.moe_style = 2 if n_shared_experts > 0 else 1

            moe_step = config_json.get("moe_layer_freq", 1)
            first_k_dense_replace = config_json["first_k_dense_replace"]
            config.moe_layer_index = [
                i
                for i in range(config.num_layers)
                if i >= first_k_dense_replace and i % moe_step == 0
            ]

            config.config_dtype = config_json.get("torch_dtype", None)

            if config_json.get("index_topk") is not None:
                config.attn_config.is_sparse = True
                config.attn_config.indexer_head_dim = config_json["index_head_dim"]
                config.attn_config.indexer_head_num = config_json["index_n_heads"]
                config.attn_config.indexer_topk = config_json["index_topk"]


class DeepSeekV3Mtp(DeepSeekV2):

    @classmethod
    def _create_config(cls, ckpt_path: str):
        config = super()._create_config(ckpt_path)
        # A combined checkpoint's num_hidden_layers describes the score model,
        # not the one NextN block published to the engine (and its KV cache).
        config.num_layers = 1
        config.moe_layer_index = [i for i in range(config.num_layers)]
        config.reverse_e_h_norm = True
        config.is_mtp = True
        return config


register_model("deepseek2", DeepSeekV2, ["DeepseekV2ForCausalLM"])
register_model("deepseek3", DeepSeekV2, ["DeepseekV3ForCausalLM"])
register_model("deepseek-v3-mtp", DeepSeekV3Mtp, ["DeepseekV3ForCausalLMNextN"])
register_model("kimi_k2", DeepSeekV2, [])
register_model("deepseek_v31", DeepSeekV2, [])
register_model("deepseek_v32", DeepSeekV2, ["DeepseekV32ForCausalLM"])
