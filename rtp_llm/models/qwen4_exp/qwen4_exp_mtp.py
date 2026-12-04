"""Qwen4-Exp one-layer MTP draft model."""

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.config.qwen4_mtp_vocab import MTPVocabPolicy, mtp_vocab_policy
from rtp_llm.model_factory_register import register_model
from rtp_llm.models.qwen4_exp.qwen4_exp import Qwen4Exp
from rtp_llm.ops import HybridAttentionType, RopeStyle
from rtp_llm.utils.model_weight import W


class Qwen4ExpMTP(Qwen4Exp):
    """Released one-layer draft using the restricted QSA MTP correctness path."""

    @staticmethod
    def _configure_precision_recipe(config: ModelConfig) -> None:
        Qwen4Exp._configure_precision_recipe(config)
        if not config.is_mtp:
            return
        # This hook also runs during post-build precision finalization. Keep
        # the draft choice there, rather than letting the target recipe reset
        # it after _create_config has returned.
        mode = getattr(config.quant_config, "mtp_dense_storage", "inherit")
        if mode not in ("inherit", "source_bf16", "source_bf16_shared_vocab"):
            raise ValueError(
                "Qwen4 mtp_dense_storage must be inherit, source_bf16 or source_bf16_shared_vocab"
            )
        config._qwen4_mtp_dense_storage_mode = mode
        if mode == "inherit":
            config._qwen4_vocab_storage = None
            return
        target_storage = config._qwen4_dense_storage
        if target_storage is None:
            target_storage = (
                config.quant_config.dense_storage
                if config.quant_config is not None
                else (
                    "fp8"
                    if config._qwen4_full_fp8_nvfp4 or config._qwen4_fp8_source
                    else "source_bf16"
                )
            )
        config._qwen4_dense_storage = "source_bf16"
        config._qwen4_vocab_storage = (
            target_storage if mode == "source_bf16_shared_vocab" else "source_bf16"
        )
        config.dense_weight_dtype = "bf16"

    @classmethod
    def speculative_weight_alias_names(
        cls, target_model: Qwen4Exp, draft_model_config: ModelConfig
    ) -> tuple[str, ...]:
        if not isinstance(target_model, Qwen4Exp) or isinstance(
            target_model, Qwen4ExpMTP
        ):
            raise TypeError("qwen4_exp MTP requires a Qwen4Exp target owner")
        policy = mtp_vocab_policy(target_model.model_config, draft_model_config)
        if policy is MTPVocabPolicy.LOAD_SOURCE:
            return ()
        # PP loads the draft on the last stage. The target's embedding is only
        # local when that stage also owns the target input.
        share_embedding = target_model.parallelism_config.pp_rank == 0
        names = (W.embedding, W.lm_head) if share_embedding else (W.lm_head,)
        if policy is MTPVocabPolicy.BORROW_SCALED_FP8:
            from rtp_llm.utils.fp8_constants import FP8_STORAGE_SCALE_SUFFIX

            if share_embedding:
                names += (W.embedding + FP8_STORAGE_SCALE_SUFFIX,)
            names += (W.lm_head_s,)
        return names

    @classmethod
    def _create_config_from_json(cls, ckpt_path: str, root_config: dict) -> ModelConfig:
        config = super()._create_config_from_json(ckpt_path, root_config)
        text_config = root_config["text_config"]
        mtp_config = text_config.get("mtp")
        if not isinstance(mtp_config, dict):
            raise ValueError("qwen4_exp checkpoint has no MTP config")
        layer_types = list(mtp_config.get("layer_types", ()))
        if (
            mtp_config.get("hybrid") is not True
            or int(mtp_config.get("num_hidden_layers", 0)) != 1
            or layer_types != ["full_attention"]
        ):
            raise ValueError(
                "qwen4_exp MTP requires one full-attention draft layer, got "
                f"hybrid={mtp_config.get('hybrid')!r}, "
                f"num_hidden_layers={mtp_config.get('num_hidden_layers')!r}, "
                f"layer_types={layer_types!r}"
            )
        use_dedicated = bool(text_config.get("mtp_use_dedicated_embeddings", False))
        if use_dedicated:
            raise ValueError(
                "qwen4_exp MTP dedicated embeddings are not present in the "
                "released checkpoint"
            )
        hidden_source_layer = mtp_config.get("mtp_use_hidden_state_from_layer")
        if hidden_source_layer is not None:
            raise ValueError(
                "qwen4_exp MTP currently requires "
                "mtp_use_hidden_state_from_layer=null so the draft consumes the "
                f"target's final hidden state, got {hidden_source_layer!r}"
            )

        config.model_type = "qwen4_exp_mtp"
        config.num_layers = 1
        config.moe_layer_index = [0]
        config.is_mtp = True
        cls._configure_precision_recipe(config)
        config.hybrid_attention_config.enable_hybrid_attention = True
        config.hybrid_attention_config.hybrid_attention_types = [
            HybridAttentionType.NONE
        ]
        config.attn_config.rope_config.style = RopeStyle.Base
        config.attn_config.rope_config.base = int(mtp_config["rope_theta"])
        config._qwen4_ple_layer_ids = []
        # QSA is the released draft attention contract. Config construction may
        # keep it disabled for checkpoint-inspection tools, but shared load
        # validation refuses a silent dense fallback.
        config.attn_config.is_sparse = config.enable_qwen4_qsa
        config.attn_config.use_sparse_gqa_fmha = config.enable_qwen4_qsa
        # The draft consumes text ids and aliases only the target vocabulary
        # matrices.  Leaving the target's multimodal flag set would make generic
        # sizing/loading code look up a non-existent qwen4_exp_mtp vision mixin.
        config.mm_model_config.is_multimodal = False
        config._extra_weight_bytes = 0.0
        config._replicated_extra_weight_bytes = 0.0
        config._extra_weight_param_count = 0
        config._qwen4_mtp_use_dedicated_embeddings = use_dedicated
        return config


register_model("qwen4_exp_mtp", Qwen4ExpMTP)
