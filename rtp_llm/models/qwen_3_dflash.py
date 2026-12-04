"""Qwen3 DFlash V1 checkpoint loader and model registration."""

from __future__ import annotations

import copy
import logging
from typing import Any

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.device.device_type import is_hip
from rtp_llm.model_factory_register import register_model
from rtp_llm.model_loader.model_weight_info import ModelWeightInfo
from rtp_llm.model_loader.weight_module import AtomicWeight
from rtp_llm.models.qwen_v3 import QwenV3, QWenV3Weight
from rtp_llm.ops import DataType, KvCacheDataType, SpeculativeType
from rtp_llm.utils.model_weight import CkptWeightInfo, W, identity, transpose
from rtp_llm.utils.util import get_config_from_path


class Qwen3DFlashWeight(QWenV3Weight):
    """DFlash omits embedding/lm-head and borrows those target tensors."""

    def _get_weight_info(self) -> ModelWeightInfo:
        info = super()._get_weight_info()
        # Keep embedding/lm-head descriptors so ModelLoader can validate the
        # target aliases and skip their absent draft checkpoint tensors.
        info.weights.extend(
            (
                AtomicWeight(
                    W.dspark_fc_w, [CkptWeightInfo("fc.weight", identity)], transpose
                ),
                AtomicWeight(
                    W.dspark_hidden_norm_gamma,
                    [CkptWeightInfo("hidden_norm.weight", identity)],
                    identity,
                ),
            )
        )
        return info


class Qwen3DFlash(QwenV3):
    """Dense mixed-mask Qwen3 DFlash draft model."""

    _handles_speculative_runtime_config = True

    @classmethod
    def speculative_draft_input_policy(cls, draft_model_config: ModelConfig):
        from rtp_llm.models_py.speculative.draft_interface import (
            DraftInputPolicy,
            MultimodalShiftMode,
        )

        del draft_model_config
        return DraftInputPolicy(
            shift_prefill_tokens=True,
            shift_prefill_positions=True,
            multimodal_shift_mode=MultimodalShiftMode.NONE,
            has_prepare_draft_prefill_hook=False,
        )

    @classmethod
    def prepare_propose_hw_kernel_config(
        cls,
        sp_config: Any,
        propose_model_config: ModelConfig,
        hw_kernel_config: Any,
    ) -> Any:
        del propose_model_config
        try:
            sp_type = sp_config.type
        except AttributeError:
            sp_type = SpeculativeType.DFLASH
        try:
            use_swizzle = hw_kernel_config.use_swizzleA
        except AttributeError:
            use_swizzle = False
        if sp_type == SpeculativeType.DFLASH and is_hip() and use_swizzle:
            adjusted = copy.deepcopy(hw_kernel_config)
            adjusted.use_swizzleA = False
            logging.info(
                "disable ROCm swizzleA for BF16 Qwen3 block-draft propose model"
            )
            return adjusted
        return hw_kernel_config

    @classmethod
    def configure_speculative_runtime(
        cls,
        sp_config: Any,
        target_model_config: ModelConfig,
        draft_model_config: ModelConfig,
    ) -> None:
        """Validate DFlash V1 metadata and wire target hidden capture."""
        try:
            sp_type = sp_config.type
        except AttributeError:
            sp_type = SpeculativeType.DFLASH
        if sp_type != SpeculativeType.DFLASH:
            return
        gamma = int(sp_config.gen_num_per_cycle)
        if gamma not in tuple(range(1, 8)) + (15,):
            raise ValueError(
                "DFlash V1 supports proposal gamma=1..7 or native gamma=15 "
                f"(query width gamma+1), got {gamma}"
            )
        try:
            noise_token_id = draft_model_config.dflash_mask_token_id
        except AttributeError:
            noise_token_id = None
        try:
            layer_ids = draft_model_config.dflash_target_layer_ids
        except AttributeError:
            layer_ids = None
        try:
            layer_types = draft_model_config.dflash_layer_types
        except AttributeError:
            layer_types = None
        try:
            window = draft_model_config.dflash_sliding_window
        except AttributeError:
            window = None
        try:
            native_block_size = draft_model_config.dflash_native_block_size
        except AttributeError:
            native_block_size = None
        if noise_token_id is None or layer_ids is None or layer_types is None:
            raise ValueError(
                "sp_type dflash requires mask token, target layer ids, and layer types"
            )
        try:
            draft_input_vocab = draft_model_config.input_vocab_size
        except AttributeError:
            draft_input_vocab = 0
        input_vocab = int(draft_input_vocab or draft_model_config.vocab_size)
        noise_token_id = int(noise_token_id)
        if noise_token_id < 0 or noise_token_id >= input_vocab:
            raise ValueError(
                f"invalid dflash_mask_token_id {noise_token_id} for input_vocab_size {input_vocab}"
            )
        layer_ids = [int(layer_id) for layer_id in layer_ids]
        if not layer_ids or layer_ids != sorted(set(layer_ids)):
            raise ValueError("dflash target layer ids must be unique and ordered")
        if any(
            layer_id < 0 or layer_id >= target_model_config.num_layers
            for layer_id in layer_ids
        ):
            raise ValueError(
                f"dflash target layer ids {layer_ids} are invalid for target layers={target_model_config.num_layers}"
            )
        layer_types = [str(layer_type) for layer_type in layer_types]
        if len(layer_types) != draft_model_config.num_layers:
            raise ValueError(
                "dflash layer_types count must equal draft num_layers: "
                f"{len(layer_types)} != {draft_model_config.num_layers}"
            )
        if any(
            layer_type not in ("sliding_attention", "full_attention")
            for layer_type in layer_types
        ):
            raise ValueError(f"unsupported dflash layer types: {layer_types}")
        if "sliding_attention" in layer_types and (window is None or int(window) <= 0):
            raise ValueError(
                "dflash sliding_attention requires a positive sliding_window"
            )
        if native_block_size is None:
            raise ValueError(
                "sp_type dflash requires checkpoint dflash_native_block_size "
                "metadata"
            )
        if native_block_size != 16:
            raise ValueError(
                "DFlash V1 requires checkpoint native block_size=16, got "
                f"{native_block_size}"
            )
        if int(draft_model_config.hidden_size) != int(target_model_config.hidden_size):
            raise ValueError(
                "dflash target/draft hidden sizes must match for shared target features: "
                f"{target_model_config.hidden_size} != {draft_model_config.hidden_size}"
            )
        if int(draft_model_config.vocab_size) != int(target_model_config.vocab_size):
            raise ValueError(
                "dflash requires the target full vocabulary for the shared lm head: "
                f"{draft_model_config.vocab_size} != {target_model_config.vocab_size}"
            )
        try:
            raw_target_input_vocab = target_model_config.input_vocab_size
        except AttributeError:
            raw_target_input_vocab = 0
        target_input_vocab = int(
            raw_target_input_vocab or target_model_config.vocab_size
        )
        if input_vocab != target_input_vocab:
            raise ValueError(
                "dflash requires input_vocab_size to match the target shared embedding: "
                f"{input_vocab} != {target_input_vocab}"
            )
        try:
            raw_config_dtype = draft_model_config.config_dtype
        except AttributeError:
            raw_config_dtype = None
        config_dtype = str(raw_config_dtype or "").lower()
        try:
            effective_dtype = draft_model_config.data_type
        except AttributeError:
            effective_dtype = None
        if effective_dtype != DataType.TYPE_BF16 or config_dtype not in (
            "",
            "none",
            "bfloat16",
            "bf16",
        ):
            raise ValueError(
                "DFlash V1 supports BF16 draft weights and activations only, got "
                f"config_dtype={config_dtype!r}, data_type={effective_dtype!r}"
            )
        try:
            quantization = draft_model_config.quantization
        except AttributeError:
            quantization = None
        if quantization not in (None, "", "none"):
            raise ValueError("DFlash V1 does not support quantized draft weights")
        try:
            quant_config = draft_model_config.quant_config
        except AttributeError:
            quant_config = None
        if quant_config is not None:
            raise ValueError("DFlash V1 does not support a draft quant_config")
        try:
            quant_algo = draft_model_config.quant_algo
        except AttributeError:
            quant_algo = None
        if quant_algo is not None and quant_algo.isQuant():
            raise ValueError("DFlash V1 does not support a quantized draft quant_algo")
        try:
            qk_norm = draft_model_config.qk_norm
        except AttributeError:
            qk_norm = False
        if not bool(qk_norm):
            raise ValueError("DFlash V1 requires Qwen3 Q/K RMSNorm and RoPE")
        if target_model_config.attn_config.kv_cache_dtype != KvCacheDataType.BASE:
            raise ValueError(
                "DFlash V1 requires the target KV cache dtype to be BASE (BF16); "
                f"got {target_model_config.attn_config.kv_cache_dtype}. FP8_KV_CACHE on "
                "the target cannot back a BF16-only DFlash draft"
            )
        if int(draft_model_config.attn_config.kv_head_num) != int(
            target_model_config.attn_config.kv_head_num
        ):
            raise ValueError(
                f"DFlash draft/target attention geometry mismatch on "
                f"kv_head_num: draft={int(draft_model_config.attn_config.kv_head_num)}, "
                f"target={int(target_model_config.attn_config.kv_head_num)}; "
                "the draft's default cache group must alias a byte-identical "
                "target group"
            )
        if int(draft_model_config.attn_config.size_per_head) != int(
            target_model_config.attn_config.size_per_head
        ):
            raise ValueError(
                f"DFlash draft/target attention geometry mismatch on "
                f"size_per_head: draft={int(draft_model_config.attn_config.size_per_head)}, "
                f"target={int(target_model_config.attn_config.size_per_head)}; "
                "the draft's default cache group must alias a byte-identical "
                "target group"
            )
        try:
            draft_tpb = draft_model_config.attn_config.tokens_per_block
        except AttributeError:
            draft_tpb = 0
        try:
            target_tpb = target_model_config.attn_config.tokens_per_block
        except AttributeError:
            target_tpb = 0
        draft_tokens_per_block = int(draft_tpb or 0)
        target_tokens_per_block = int(target_tpb or 0)
        if (
            draft_tokens_per_block > 0
            and target_tokens_per_block > 0
            and draft_tokens_per_block != target_tokens_per_block
        ):
            raise ValueError(
                "DFlash draft/target tokens_per_block mismatch: "
                f"draft={draft_tokens_per_block}, target={target_tokens_per_block}; "
                "the draft's default cache group must alias a byte-identical "
                "target group"
            )
        draft_model_config.attn_config.kv_cache_dtype = KvCacheDataType.BASE

        sp_config.sp_dspark_mask_token_id = noise_token_id
        sp_config.sp_dspark_sample_from_anchor = False
        target_model_config.capture_aux_hidden_layer_ids = layer_ids
        draft_model_config.capture_aux_hidden_layer_ids = layer_ids
        logging.info(
            "DFlash fixed-block wiring: gamma=%d, mask_token_id=%d, "
            "target capture layer ids=%s, layer_types=%s",
            gamma,
            noise_token_id,
            layer_ids,
            layer_types,
        )

    @classmethod
    def _create_config(cls, ckpt_path: str) -> ModelConfig:
        raw = get_config_from_path(ckpt_path)
        if not isinstance(raw, dict):
            raise TypeError(f"DFlash config.json missing or invalid under {ckpt_path}")
        dflash = raw.get("dflash_config")
        if not isinstance(dflash, dict):
            raise ValueError("DFlash requires object dflash_config")
        config = cls._create_config_from_json(ckpt_path, raw)
        architectures = raw.get("architectures", ())
        if "DFlashDraftModel" not in architectures:
            raise ValueError(
                "DFlash requires architectures to include DFlashDraftModel"
            )
        config.input_vocab_size = int(raw["vocab_size"])
        mask_token_id = dflash.get("mask_token_id")
        if mask_token_id is None:
            raise ValueError(
                f"DFlash requires dflash_config.mask_token_id under {ckpt_path}"
            )
        config.dflash_mask_token_id = int(mask_token_id)
        target_layer_ids = dflash.get("target_layer_ids")
        if target_layer_ids is None:
            raise ValueError(
                f"DFlash requires dflash_config.target_layer_ids under {ckpt_path}"
            )
        config.dflash_target_layer_ids = [int(value) for value in target_layer_ids]
        layer_types = raw.get("layer_types", dflash.get("layer_types"))
        if not isinstance(layer_types, list):
            raise ValueError("DFlash requires a layer_types list")
        config.dflash_layer_types = [str(value) for value in layer_types]
        config.dflash_sliding_window = int(
            raw.get("sliding_window", dflash.get("sliding_window", 0)) or 0
        )
        block_size = raw.get("block_size", dflash.get("block_size"))
        if block_size is None:
            raise ValueError("DFlash requires native block_size metadata")
        config.dflash_native_block_size = int(block_size)
        # Attention is dispatched per layer by Qwen3DFlashModel.  Avoid
        # treating this mixed checkpoint as globally causal or non-causal.
        config.attn_config.is_causal = False
        return config

    @staticmethod
    def get_weight_cls():
        return Qwen3DFlashWeight

    @classmethod
    def speculative_weight_alias_names(cls, target_model, draft_model_config):
        target_config = target_model.model_config
        # Output-vocabulary pruning shrinks the target lm-head/embedding rows to
        # a padded subset, while DFlash proposals and rejection sampling operate
        # on the full target vocabulary (dflashDraftProbabilities). A borrowed
        # pruned head would silently sample out-of-subset tokens, so refuse the
        # share at config time instead of corrupting generation.
        if getattr(target_config, "enable_output_vocab_pruning", False) or getattr(
            target_config, "output_vocab_ids", None
        ):
            raise ValueError(
                "DFlash cannot borrow the target embedding/lm-head while output "
                "vocabulary pruning is enabled on the target model"
            )
        # The draft checkpoint carries no standalone embedding matrix; the
        # shared W.embedding lives only on PP stage 0 of the target. With
        # pp_size > 1 the last-stage owner does not hold it locally, and
        # resolving the alias would crash with a bare KeyError during weight
        # loading. Fail at config time with an actionable message instead.
        if getattr(target_model, "parallelism_config", None) is not None and (
            getattr(target_model.parallelism_config, "pp_size", 1) > 1
        ):
            raise ValueError(
                "DFlash speculative drafting requires the target embedding "
                "matrix, which is not local to the last pipeline stage; "
                "sp_type=dflash currently supports pp_size=1 only"
            )
        compatible = (
            "hidden_size",
            "vocab_size",
            "data_type",
            "enable_fp32_lm_head",
            "normalize_lm_head_weight",
        )
        mismatches = [
            name
            for name in compatible
            if getattr(target_config, name) != getattr(draft_model_config, name)
        ]
        if mismatches:
            details = ", ".join(
                f"{name}={getattr(target_config, name)!r}/{getattr(draft_model_config, name)!r}"
                for name in mismatches
            )
            raise ValueError(
                "DFlash cannot share semantically incompatible target embedding/lm-head: "
                + details
            )
        return (W.embedding, W.lm_head)

    def _create_python_model(self):
        from rtp_llm.models_py.model_desc.qwen3_dflash_model import Qwen3DFlashModel

        self.py_model = Qwen3DFlashModel(
            self.model_config,
            self.parallelism_config,
            self.weight,
            max_generate_batch_size=self.max_generate_batch_size,
            quant_config=self.model_config.quant_config,
            fmha_config=self.fmha_config,
            py_hw_kernel_config=self.hw_kernel_config,
        )
        return self.py_model


register_model("qwen_3_dflash", Qwen3DFlash, ["DFlashDraftModel"])
