"""Qwen4-Exp one-layer MTP draft model."""

from copy import deepcopy
from typing import Any, Collection, Dict, List

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.config.qwen4_exp_config import resolve_decode_communication_mode
from rtp_llm.model_factory_register import register_model
from rtp_llm.model_loader.weight_module import AtomicWeight, WeightModule
from rtp_llm.models.qwen4_exp.qwen4_exp import Qwen4Exp
from rtp_llm.models.qwen4_exp.qwen4_exp_weight import Qwen4ExpWeight
from rtp_llm.ops import HybridAttentionType, QuantAlgo, RopeStyle
from rtp_llm.utils.model_weight import CkptWeightInfo, W, identity, transpose

_MTP_PREFIX = "mtp."

_MTP_INDEXER_WEIGHTS = (
    (W.qwen4_indexer_qk_proj_w, "indexer.index_qk_proj.weight"),
    (W.qwen4_indexer_q_ln_gamma, "indexer.q_layernorm.weight"),
    (W.qwen4_indexer_k_ln_gamma, "indexer.k_layernorm.weight"),
)


class Qwen4ExpMTPWeight(Qwen4ExpWeight):
    """Map the real ``mtp.*`` namespace without borrowing Qwen3.5's FC ABI."""

    def __init__(self, *args: List[Any], **kwargs: Dict[str, Any]):
        super().__init__(*args, **kwargs)
        self.prefix = _MTP_PREFIX

    def _process_meta(self, meta_dict: Any, weight_keys: Collection[str]):
        anchor = _MTP_PREFIX + "layers.0.attn_hyper_connection.hc_norm.weight"
        if anchor not in weight_keys:
            raise ValueError(
                "Qwen4ExpMTPWeight: checkpoint is missing the one-layer MTP "
                f"anchor {anchor!r}"
            )
        self.prefix = _MTP_PREFIX
        self._has_stacked_ckpt = self._contains(
            weight_keys, _MTP_PREFIX + "layers.0.mlp.experts.gate_up_proj"
        )

    def _append_indexer_weights(self, layer_weights: List[List[WeightModule]]) -> None:
        # The released draft layer always owns these tensors.  Declare them even
        # while QSA is derived from checkpoint geometry so manifest validation cannot
        # silently lose part of the checkpoint.
        if len(layer_weights) != 1:
            raise ValueError(
                "qwen4_exp MTP weight mapping requires exactly one draft layer"
            )
        layer_weights[0].extend(
            AtomicWeight(
                name,
                [CkptWeightInfo(_MTP_PREFIX + "layers.{i}.self_attn." + source)],
            )
            for name, source in _MTP_INDEXER_WEIGHTS
        )

    def _append_ple_weights(self, layer_weights: List[List[WeightModule]]) -> None:
        # PLE belongs to the target backbone only.  There are no ``mtp.*.ple``
        # tensors in the released manifest.
        return

    def _create_global_weights(self) -> List[WeightModule]:
        mixer = _MTP_PREFIX + "hyper_connection_mixer."
        return [
            # The draft checkpoint intentionally omits both vocabulary matrices;
            # BaseModel aliases compatible target storage. A source-BF16 draft
            # may load these same checkpoint tensors independently when the
            # target vocabulary has been quantized to FP8.
            self._embedding_weight("model.language_model.embed_tokens.weight"),
            AtomicWeight(W.lm_head, [CkptWeightInfo("lm_head.weight", identity)]),
            # All Qwen4 plain RMSNorm tensors stay raw.  Their consumers perform
            # ``1 + gamma.float()``; folding here in BF16 changes real values.
            AtomicWeight(
                W.multi_tokens_predict_enorm,
                [CkptWeightInfo(_MTP_PREFIX + "pre_fc_norm_embedding.weight")],
            ),
            AtomicWeight(
                W.multi_tokens_predict_hnorm,
                [CkptWeightInfo(_MTP_PREFIX + "pre_fc_norm_hidden.weight")],
            ),
            AtomicWeight(
                W.qwen4_mtp_fc_embedding_w,
                [CkptWeightInfo(_MTP_PREFIX + "fc_embedding.weight")],
                transpose,
            ),
            AtomicWeight(
                W.qwen4_mtp_fc_hidden_w,
                [CkptWeightInfo(_MTP_PREFIX + "fc_hidden.weight")],
                transpose,
            ),
            AtomicWeight(
                W.qwen4_hc_mixer_norm,
                [CkptWeightInfo(mixer + "hc_norm.weight")],
            ),
            AtomicWeight(
                W.qwen4_hc_mixer_mix_down,
                [CkptWeightInfo(mixer + "input_mix_weight_down.weight")],
            ),
            AtomicWeight(
                W.qwen4_hc_mixer_mix_up,
                [CkptWeightInfo(mixer + "input_mix_weight_up.weight")],
            ),
        ]


class Qwen4ExpMTP(Qwen4Exp):
    """Released one-layer draft using the restricted QSA MTP correctness path."""

    def load(self, skip_python_model: bool = False):
        if getattr(
            self.model_config, "_qwen4_bf16_mtp_source", False
        ) and self.moe_config.moe_strategy in ("nvfp4_cutlass", "nvfp4_marlin"):
            # The packed target's forced executor cannot consume BF16 draft weights.
            self.moe_config = deepcopy(self.moe_config)
            self.moe_config.moe_strategy = "auto"
            self.moe_config.fp4_moe_op = "auto"
        return super().load(skip_python_model=skip_python_model)

    @staticmethod
    def _configure_precision_recipe(config: ModelConfig) -> None:
        if getattr(config, "_qwen4_bf16_mtp_source", False):
            if config.quantization:
                raise ValueError(
                    "Qwen4 BF16 MTP requires an empty draft quantization override"
                )
            # Generic precision initialization reads the target's packed
            # quantization config even when the checkpoint excludes the draft.
            config.quant_config = None
            config.quant_algo = QuantAlgo()
            config._qwen4_dense_storage = "source_bf16"
            config.dense_weight_dtype = "bf16"
            config.expert_weight_dtype = ""
            return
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
            if hasattr(config, "_qwen4_vocab_storage"):
                delattr(config, "_qwen4_vocab_storage")
            return
        target_storage = config._qwen4_dense_storage
        config._qwen4_dense_storage = "source_bf16"
        config._qwen4_vocab_storage = (
            target_storage if mode == "source_bf16_shared_vocab" else "source_bf16"
        )
        config.dense_weight_dtype = "bf16"

    @staticmethod
    def get_weight_cls():
        return Qwen4ExpMTPWeight

    def _py_model_class(self):
        from rtp_llm.models_py.model_desc.qwen4_exp_mtp import Qwen4ExpMTPModel

        return Qwen4ExpMTPModel

    @classmethod
    def speculative_weight_alias_names(
        cls, target_model: Qwen4Exp, draft_model_config: ModelConfig
    ) -> tuple[str, ...]:
        if not isinstance(target_model, Qwen4Exp) or isinstance(
            target_model, Qwen4ExpMTP
        ):
            raise TypeError("qwen4_exp MTP requires a Qwen4Exp target owner")
        if getattr(draft_model_config, "_qwen4_mtp_use_dedicated_embeddings", True):
            raise ValueError(
                "qwen4_exp MTP cannot alias a checkpoint that requests dedicated "
                "draft embeddings"
            )

        target_config = target_model.model_config
        if bool(getattr(target_config, "enable_output_vocab_pruning", False)) or bool(
            getattr(draft_model_config, "enable_output_vocab_pruning", False)
        ):
            raise ValueError(
                "qwen4_exp MTP cannot alias lm_head when output-vocab pruning is "
                "enabled on the target or draft"
            )
        compatible_fields = (
            "vocab_size",
            "hidden_size",
            "data_type",
            "enable_fp32_lm_head",
            "_qwen4_full_fp8_nvfp4",
        )
        mismatches = [
            name
            for name in compatible_fields
            if getattr(target_config, name, False)
            != getattr(draft_model_config, name, False)
        ]
        if mismatches:
            details = ", ".join(
                f"{name}={getattr(target_config, name)!r}/"
                f"{getattr(draft_model_config, name)!r}"
                for name in mismatches
            )
            raise ValueError(
                "qwen4_exp MTP cannot alias semantically incompatible target "
                f"weights: {details}"
            )
        target_storage = getattr(target_config, "_qwen4_dense_storage", "fp8")
        draft_storage = getattr(draft_model_config, "_qwen4_dense_storage", "fp8")
        mode = getattr(draft_model_config, "_qwen4_mtp_dense_storage_mode", "inherit")
        preserve_source = mode in ("source_bf16", "source_bf16_shared_vocab")
        if target_storage != draft_storage and not (
            preserve_source
            and target_storage == "fp8"
            and draft_storage == "source_bf16"
        ):
            raise ValueError("qwen4_exp MTP requires matching dense storage modes")
        # Communication policy and IPC setup outcome also apply to an
        # independently loaded BF16 draft vocabulary. Inherit before either
        # vocabulary path returns and before the draft freezes its options.
        draft_model_config.qwen4_decode_communication_mode = (
            resolve_decode_communication_mode(target_config)
        )
        target_py_model = getattr(target_model, "py_model", None)
        # Keep only the communication resource, not the target's layers and
        # weights: configs may outlive a closed model or a failed build. Always
        # refresh the outcome when the caller reuses a draft config.
        draft_model_config._qwen4_target_decode_reduce = getattr(
            target_py_model, "_decode_reduce", None
        )
        target_vocab = getattr(target_config, "_qwen4_vocab_storage", target_storage)
        draft_vocab = getattr(draft_model_config, "_qwen4_vocab_storage", draft_storage)
        if target_vocab != draft_vocab:
            if (
                mode == "source_bf16"
                and target_vocab == "fp8"
                and draft_vocab == "source_bf16"
            ):
                # Returning no aliases keeps the target owner untouched. The
                # existing loader reads the original BF16 vocabulary from the
                # target checkpoint keys declared above, without FP8 scales.
                return ()
            raise ValueError("qwen4_exp MTP vocabulary storage is incompatible")
        names = (W.embedding, W.lm_head)
        if (
            getattr(target_config, "_qwen4_full_fp8_nvfp4", False) is True
            and target_vocab != "source_bf16"
        ):
            from rtp_llm.model_loader.fp8_weight import FP8_STORAGE_SCALE_SUFFIX

            return names + (W.embedding + FP8_STORAGE_SCALE_SUFFIX, W.lm_head_s)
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
        if config._qwen4_nvfp4_source:
            from rtp_llm.models.qwen4_exp.moe_nvfp4 import nvfp4_excludes_mtp

            if nvfp4_excludes_mtp(root_config["quantization_config"]):
                config._qwen4_bf16_mtp_source = True
                config._qwen4_nvfp4_source = False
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
