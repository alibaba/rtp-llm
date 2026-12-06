import json
from pathlib import Path
from typing import Dict, List

from rtp_llm.config.model_config import ModelConfig, apply_quant_scope_to_pricing
from rtp_llm.config.qwen4_exp_config import (
    Qwen4ModelConfig,
    build_qwen4_quant_config,
    freeze_runtime_config,
    resolve_qwen4_parallelism,
    validate_qwen4_runtime,
)
from rtp_llm.model_factory_register import register_model
from rtp_llm.models.qwen3_next.qwen3_next import Qwen35Moe
from rtp_llm.models.qwen4_exp.qwen4_exp_kv_cache import (
    build_qwen4_exp_kv_cache_spec_descs,
)
from rtp_llm.models.qwen4_exp.qwen4_exp_weight import Qwen4ExpWeight
from rtp_llm.ops import HybridAttentionType

_LAYER_TYPE_TO_HYBRID_ATTENTION: Dict[str, HybridAttentionType] = {
    "linear_attention": HybridAttentionType.LINEAR,
    # NONE means "not hybrid", i.e. a complete attention layer.
    "full_attention": HybridAttentionType.NONE,
}


class Qwen4Exp(Qwen35Moe):
    """Qwen3.8-Flash-Next (``Qwen4ExpForConditionalGeneration``).

    Shares the Qwen3.5 multimodal shell and GDN linear-attention layers. Gated
    residual and checkpoint-required PLE/QSA paths are always connected.
    """

    _model_config_cls = Qwen4ModelConfig

    @classmethod
    def _parse_mm_config(cls, config_json, config):
        super()._parse_mm_config(config_json, config)
        if config.mm_model_config.is_multimodal:
            config.mm_model_config.include_sep_tokens = True

    @staticmethod
    def get_weight_cls():
        return Qwen4ExpWeight

    def support_cuda_graph(self) -> bool:
        # Capability only; common graph settings decide capture.
        # CPU PLE rows are prepared before capture/replay.
        return getattr(self, "model_config", None) is not None

    def load(self, skip_python_model: bool = False):
        config = getattr(self, "model_config", None)
        self.parallelism_config = resolve_qwen4_parallelism(
            config, self.parallelism_config
        )
        validate_qwen4_runtime(config, self.parallelism_config)
        freeze_runtime_config(config, self.parallelism_config)
        self._validate_checkpoint(config)
        return super().load(skip_python_model=skip_python_model)

    @staticmethod
    def _validate_checkpoint(config: ModelConfig) -> None:
        if getattr(config, "_qwen4_nvfp4_source", False):
            from rtp_llm.models.qwen4_exp.moe_nvfp4 import (
                validate_moe_nvfp4_checkpoint,
                validate_nvfp4_manifest,
            )

            root = Path(config.ckpt_path)
            config_json = json.loads((root / "config.json").read_text())
            weight_map = json.loads(
                (root / "model.safetensors.index.json").read_text()
            )["weight_map"]
            try:
                nvfp4_mixed_source = config._qwen4_nvfp4_mixed_source
            except AttributeError:
                nvfp4_mixed_source = False
            if nvfp4_mixed_source:
                validate_moe_nvfp4_checkpoint(config_json, weight_map, root)
            else:
                validate_nvfp4_manifest(config_json, weight_map)
            return
        if not getattr(config, "_qwen4_fp8_source", False):
            return
        from rtp_llm.models.qwen4_exp.moe_fp8 import validate_moe_fp8_checkpoint

        root = Path(config.ckpt_path)
        config_json = json.loads((root / "config.json").read_text())
        index = json.loads((root / "model.safetensors.index.json").read_text())
        validate_moe_fp8_checkpoint(config_json, index["weight_map"], root)

    def _py_model_class(self):
        from rtp_llm.models_py.model_desc.qwen4_exp import Qwen4ExpModel

        return Qwen4ExpModel

    @classmethod
    def _create_config_from_json(cls, ckpt_path: str, config_json: dict) -> ModelConfig:
        config = super()._create_config_from_json(ckpt_path, config_json)
        config.model_type = "qwen4_exp"
        source_quant = config_json.get("quantization_config")
        text_config = config_json.get("text_config", config_json)
        # PLE hashes use the training document boundary, independently of the
        # tokenizer's chat stop token installed later by BaseModel.
        ple_eos = text_config.get("eos_token_id", config_json.get("eos_token_id"))
        if ple_eos is not None and (
            type(ple_eos) is not int or not 0 <= ple_eos < config.vocab_size
        ):
            raise ValueError("qwen4_exp PLE eos_token_id must be a vocabulary ID")
        config._qwen4_ple_eos_token_id = ple_eos
        config.config_dtype = text_config.get("dtype") or text_config.get(
            "torch_dtype", ""
        )
        if not source_quant and config.config_dtype == "bfloat16":
            # Keep BF16 head weights and continue to produce FP32 logits.
            config.enable_fp32_lm_head = False
        from rtp_llm.models.qwen4_exp.moe_nvfp4 import is_qwen4_nvfp4_checkpoint

        config._qwen4_nvfp4_mixed_source = is_qwen4_nvfp4_checkpoint(config_json)
        config._qwen4_nvfp4_source = config._qwen4_nvfp4_mixed_source or bool(
            source_quant
            and source_quant.get("quant_method") == "modelopt"
            and str(source_quant.get("quant_algo", "")).upper() == "NVFP4"
        )
        config._qwen4_fp8_source = bool(source_quant) and not config._qwen4_nvfp4_source
        quantized_layers = (
            source_quant["quantized_layers"]
            if config._qwen4_nvfp4_mixed_source and "quantized_layers" in source_quant
            else {}
        )
        config._qwen4_ple_fp8 = config._qwen4_fp8_source or (
            config._qwen4_nvfp4_mixed_source
            and any(
                name.endswith(".ple_embedding.ngram_embedding")
                and "quant_algo" in spec
                and spec["quant_algo"] == "FP8"
                for name, spec in quantized_layers.items()
            )
        )
        cls._configure_precision_recipe(config)
        return config

    @staticmethod
    def _configure_precision_recipe(config: ModelConfig) -> None:
        try:
            fp8_source = config._qwen4_fp8_source
        except AttributeError:
            fp8_source = False
        config._qwen4_full_fp8 = bool(fp8_source)
        try:
            mixed_nvfp4 = config._qwen4_nvfp4_mixed_source
        except AttributeError:
            mixed_nvfp4 = False
        try:
            nvfp4_source = config._qwen4_nvfp4_source
        except AttributeError:
            nvfp4_source = False
        if nvfp4_source and not mixed_nvfp4:
            from rtp_llm.config.quant_config import ModelOptFp4Config

            if config.quantization:
                raise ValueError(
                    "Qwen4 NVFP4 checkpoints do not support requantization"
                )
            # Routed experts are already packed. Dense weights and PLE tables
            # retain their original BF16 storage without online quantization.
            config._qwen4_full_fp8_nvfp4 = False
            config._qwen4_dense_storage = "source_bf16"
            config.quant_config = ModelOptFp4Config(
                bits=4,
                group_size=16,
                is_quanted=True,
                mixed_attention=True,
                dense_storage="source_bf16",
                require_contiguous_experts=True,
            )
            config.quant_algo.setQuantAlgo("modelopt_fp4", 4, 16)
            config.dense_weight_dtype = "bf16"
            config.expert_weight_dtype = "fp4"
            return
        config.quant_config = build_qwen4_quant_config(
            config.quantization,
            config._qwen4_full_fp8,
            source_nvfp4=mixed_nvfp4,
        )
        config._qwen4_full_fp8_nvfp4 = bool(
            config._qwen4_full_fp8
            and config.quant_config is not None
            and config.quant_config.get_method() == "modelopt_fp4"
        )
        config._qwen4_dense_storage = getattr(
            config.quant_config, "dense_storage", "fp8"
        )
        if config.quant_config is not None:
            if config.enable_fp32_lm_head:
                import logging

                logging.warning(
                    "Qwen4 FP8 uses its configured vocabulary storage; "
                    "disabling enable_fp32_lm_head"
                )
                config.enable_fp32_lm_head = False
            quant = config.quant_config
            config.quant_algo.setQuantAlgo(
                quant.get_algo(), quant.bits, quant.group_size()
            )
            apply_quant_scope_to_pricing(config, quant)
            config.dense_weight_dtype = (
                "bf16" if config._qwen4_dense_storage == "source_bf16" else "fp8"
            )

    @classmethod
    def _parse_extra_text_config(cls, config_json: dict, config: ModelConfig) -> None:
        # hc_mult is the engine-wide name for the internal residual stream width.
        # MTP's cross-model input width is configured independently below. The
        # low-rank dim is inferred from the weights.
        config.hc_mult = config_json["hc_count"]
        # The released MTP head consumes the target residual before the final
        # hyper-connection mixer.  Each row therefore retains all hc branches;
        # the draft applies fc_hidden independently to every branch.
        # Linear-attention output gate activation; upstream falls back to hidden_act.
        config.linear_attn_norm_activation = config_json.get(
            "output_gate_type"
        ) or config_json.get("hidden_act", "silu")
        if config.linear_attn_norm_activation not in ("silu", "sigmoid"):
            raise ValueError("qwen4_exp output gate activation must be silu or sigmoid")
        config._qwen4_ple_layer_ids = list(config_json.get("ple_layer_ids", []))
        try:
            enable_qwen4_ple = config.enable_qwen4_ple
        except AttributeError:
            enable_qwen4_ple = False
        try:
            is_mtp = config.is_mtp
        except AttributeError:
            is_mtp = False
        config.attn_config.enable_engram_token_windows = bool(
            config._qwen4_ple_layer_ids and enable_qwen4_ple and not is_mtp
        )
        config._qwen4_ngram_size = int(config_json.get("ngram_size", 0))
        config._qwen4_ple_conv_kernel_size = int(
            config_json.get("ple_conv_kernel_size", 0)
        )
        config._qwen4_split_ngram_parts = int(config_json.get("split_ngram_parts", 0))
        config._qwen4_ngram_vocab_size_base = int(
            config_json.get("ngram_vocab_size_base", 0)
        )
        config._qwen4_ple_embed_dim = int(config_json.get("ple_embed_dim", 0))
        config._qwen4_heads_per_ngram = int(config_json.get("heads_per_ngram", 8))
        config._extra_weight_bytes = 0.0
        config._replicated_extra_weight_bytes = 0.0
        config._extra_weight_param_count = 0
        cls._set_ple_weight_size_estimate(config)
        # QSA indexer. ``indexer_topk`` counts *blocks*, not tokens: selection is
        # block-wise over ``compress_ratio``-sized groups, so budget/ratio blocks
        # expand back to budget tokens plus the always-kept partial tail.
        head_dim = int(config_json.get("indexer_head_dim", 0))
        ratio = int(config_json.get("indexer_compress_ratio", 0))
        config._qwen4_indexer_head_dim = head_dim
        config._qwen4_indexer_compress_ratio = ratio
        config._qwen4_indexer_budget = int(config_json.get("indexer_budget", 0))
        config._qwen4_indexer_kv_heads = int(config_json.get("indexer_kv_heads", 0))
        if head_dim > 0:
            if ratio <= 0:
                raise ValueError(
                    f"qwen4_exp indexer_head_dim={head_dim} enables the indexer but "
                    f"indexer_compress_ratio is {ratio}"
                )
            config.attn_config.is_sparse = True
            config.attn_config.use_sparse_gqa_fmha = True
            config.attn_config.indexer_head_dim = head_dim
            config.attn_config.indexer_head_num = int(config_json["indexer_n_heads"])
            config.attn_config.indexer_topk = config._qwen4_indexer_budget // ratio

    @staticmethod
    def _set_ple_weight_size_estimate(config: ModelConfig) -> None:
        """Account for the TP-sharded BF16 PLE tensors omitted by generic formulas."""
        ngram_size = int(config._qwen4_ngram_size)
        vocab_base = int(config._qwen4_ngram_vocab_size_base)
        embed_dim = int(config._qwen4_ple_embed_dim)
        heads_per_ngram = int(config._qwen4_heads_per_ngram)
        ple_layers = len(config._qwen4_ple_layer_ids)
        if min(ngram_size - 1, vocab_base, embed_dim, heads_per_ngram, ple_layers) <= 0:
            raise ValueError("qwen4_exp PLE weight-size geometry is incomplete")
        ngram_heads = (ngram_size - 1) * heads_per_ngram
        if embed_dim % ngram_heads:
            raise ValueError(
                f"qwen4_exp ple_embed_dim={embed_dim} is not divisible by "
                f"ngram_heads={ngram_heads}"
            )

        # The checkpoint chooses a nearby prime for every head and pads the
        # concatenated table to split_ngram_parts. The generic estimator is
        # intentionally approximate, so use the config's nominal base here;
        # for the released checkpoint the difference is below 0.001%.
        table_params = vocab_base * embed_dim
        hc_hidden = int(config.hc_mult) * int(config.hidden_size)
        auxiliary_bf16_params = (
            hc_hidden * embed_dim  # key projection
            + int(config.hidden_size) * embed_dim  # value projection
            + hc_hidden * int(config._qwen4_ple_conv_kernel_size)
            + 3 * hc_hidden  # norm key/query/conv
        )
        table_params *= ple_layers
        auxiliary_bf16_params *= ple_layers
        metadata_params = ple_layers * (ngram_size + 2 * ngram_heads)
        config._extra_weight_param_count = (
            table_params + auxiliary_bf16_params + metadata_params
        )
        try:
            ple_fp8 = config._qwen4_ple_fp8
        except AttributeError:
            ple_fp8 = False
        try:
            full_fp8 = config._qwen4_full_fp8
        except AttributeError:
            full_fp8 = False
        table_bytes = float(table_params * (1 if (ple_fp8 or full_fp8) else 2))
        replicated_bytes = float(auxiliary_bf16_params * 2 + metadata_params * 8)
        config._extra_weight_bytes = table_bytes + replicated_bytes
        # Size/parameter APIs describe the full checkpoint independently of
        # loader residency. PLE tables reside in pinned host memory; auxiliary
        # weights remain replicated on the execution device.
        if config.enable_qwen4_ple:
            config._replicated_extra_weight_bytes = replicated_bytes

    @classmethod
    def _post_build_model_config(cls, model_config: ModelConfig) -> None:
        attn = model_config.attn_config
        # Promote framework defaults before compressed pools are materialized.
        if int(attn.tokens_per_block) in (0, 8, 16, 64):
            if int(attn.kernel_tokens_per_block) in (0, int(attn.tokens_per_block)):
                attn.kernel_tokens_per_block = 128
            attn.tokens_per_block = 128
        if int(attn.kernel_tokens_per_block) == 0:
            attn.kernel_tokens_per_block = 128
        if (
            int(attn.tokens_per_block) != 128
            or int(attn.kernel_tokens_per_block) != 128
        ):
            raise ValueError(
                "qwen4_exp requires 128-token physical and kernel cache pages "
                "(tokens_per_block == kernel_tokens_per_block == 128)"
            )
        # Generic precision initialization reads source checkpoint metadata;
        # finalize the complete source-to-runtime recipe after that stage.
        cls._configure_precision_recipe(model_config)
        if not model_config.is_mtp:
            cls._set_ple_weight_size_estimate(model_config)
        ple_layer_ids = (
            getattr(model_config, "_qwen4_ple_layer_ids", [])
            if model_config.enable_qwen4_ple
            else []
        )
        indexer_head_dim = (
            getattr(model_config, "_qwen4_indexer_head_dim", 0)
            if model_config.enable_qwen4_qsa
            else 0
        )
        if not ple_layer_ids and not indexer_head_dim:
            super()._post_build_model_config(model_config)
            return
        # ple_layer_ids are 1-based (upstream indexes them as layer_idx + 1).
        ple_layer_indices = [layer_id - 1 for layer_id in ple_layer_ids]
        model_config.kv_cache_spec_descs = build_qwen4_exp_kv_cache_spec_descs(
            model_config,
            ple_layer_indices,
            model_config._qwen4_ple_conv_kernel_size,
            model_config._qwen4_ngram_size,
            indexer_head_dim,
            getattr(model_config, "_qwen4_indexer_compress_ratio", 0),
        )

    @classmethod
    def _parse_hybrid_attention_config(cls, config_json: dict, config: ModelConfig):
        layer_types = config_json.get("layer_types")
        if not layer_types:
            super()._parse_hybrid_attention_config(config_json, config)
            return

        if len(layer_types) != config.num_layers:
            raise ValueError(
                f"qwen4_exp layer_types has {len(layer_types)} entries but the model "
                f"has {config.num_layers} layers"
            )

        hybrid_layer_types: List[HybridAttentionType] = []
        for idx, layer_type in enumerate(layer_types):
            if layer_type not in _LAYER_TYPE_TO_HYBRID_ATTENTION:
                raise ValueError(
                    f"qwen4_exp layer_types[{idx}] is {layer_type!r}, expected one of "
                    f"{sorted(_LAYER_TYPE_TO_HYBRID_ATTENTION)}"
                )
            hybrid_layer_types.append(_LAYER_TYPE_TO_HYBRID_ATTENTION[layer_type])

        config.hybrid_attention_config.enable_hybrid_attention = True
        config.hybrid_attention_config.hybrid_attention_types = hybrid_layer_types


register_model("qwen4_exp", Qwen4Exp, ["Qwen4ExpForConditionalGeneration"])
register_model("qwen_exp", Qwen4Exp)
