import json
import logging
import math
import os
from copy import copy
from typing import Any, Dict, Optional

import torch

from rtp_llm.config.py_config_modules import VitConfig
from rtp_llm.config.quant_config import (
    CompressedW4A8Int4PerChannelQuantConfig,
    CompressedW8A8Int8PerChannelQuantConfig,
    Fp8BlockWiseQuantConfig,
    ModelOptFp4Config,
    MXFp4QuarkQuantConfig,
    QuantizationConfig,
    W4a8Int4PerChannelQuantConfig,
    init_quant_config,
)
from rtp_llm.multimodal.multimodal_mixin_register import get_model_multimodal_mixin_cls
from rtp_llm.ops import DataType, HiddenStateCaptureDtype, KvCacheDataType
from rtp_llm.ops import ModelConfig as CppModelConfig
from rtp_llm.ops import TaskType, VitSeparation
from rtp_llm.utils.base_model_datatypes import VitParameters
from rtp_llm.utils.util import get_config_from_path, to_torch_dtype
from rtp_llm.utils.weight_type import WEIGHT_TYPE


def apply_quant_scope_to_pricing(model_config: "ModelConfig", quant_config) -> None:
    """Declare the dense/expert pricing scope of an expert-only quantization.

    Called from init_precision_config right after quant_algo is set.  The
    model-wide quant_algo feeds eval_model_weight_size() its default width,
    which is only correct when the checkpoint stores *every* layer weight at
    that width.  The classes handled here are expert-only or online-quant
    schemes whose dense slice (attention, dense FFN, shared experts, norms)
    stays BF16 on disk; without the declaration the estimate under-counts
    load-time residency and can route the loader into the
    fastsafetensors/GPU path with too little headroom (the mirror image of
    the V4-Pro overestimate misroute).

    Declarations already present on the model config (e.g. an explicit
    expert_weight_dtype from the model's config parsing) always win.
    """
    if isinstance(quant_config, CompressedW4A8Int4PerChannelQuantConfig):
        # Kimi-K2.5: routed experts int4-g32; the ignore list keeps
        # attention/shared-expert/lm_head weights BF16.
        model_config.dense_weight_dtype = "bf16"
    elif isinstance(quant_config, W4a8Int4PerChannelQuantConfig):
        # Online W4A8 (--quantization W4A8_INT4_PER_CHANNEL on a BF16
        # checkpoint): routed experts are int4-g128 in flight while the
        # dense slice stays BF16.
        model_config.dense_weight_dtype = "bf16"
    elif isinstance(quant_config, MXFp4QuarkQuantConfig):
        # quark MXFP4 checkpoints quantize the routed experts (and MoE
        # linears) while the dense slice ships BF16.
        model_config.dense_weight_dtype = "bf16"
    elif isinstance(quant_config, ModelOptFp4Config):
        if not quant_config.is_quanted():
            # Online NVFP4 (--quantization MODELOPT_FP4 on a BF16 MoE
            # checkpoint): experts are quantized to FP4 in flight (resident
            # ~0.53 B/param) while the dense slice stays BF16.
            model_config.dense_weight_dtype = "bf16"
            if not (model_config.expert_weight_dtype or "").strip():
                model_config.expert_weight_dtype = "fp4"
        elif quant_config.mixed_attention:
            # Mixed-attention NVFP4 checkpoints: full-attention layers and
            # the ignore-list modules are BF16; only linear/SWA layers and
            # the routed experts carry FP4.
            model_config.dense_weight_dtype = "bf16"


def kv_cache_dtype_to_torch_dtype(
    kv_cache_dtype: KvCacheDataType, data_type: WEIGHT_TYPE
) -> torch.dtype:
    """Convert KvCacheDataType enum to torch.dtype.

    Args:
        kv_cache_dtype: KvCacheDataType enum value
        data_type: WEIGHT_TYPE enum value to use for BASE case

    Returns:
        torch.dtype value
    """
    if kv_cache_dtype == KvCacheDataType.FP8:
        return torch.float8_e4m3fn
    else:  # BASE
        return data_type.to_torch_dtype()


def ssm_state_dtype_str_to_data_type(ssm_state_dtype: str) -> DataType:
    ssm_state_dtype = ssm_state_dtype.lower()
    if ssm_state_dtype in ("bf16", "bfloat16"):
        return DataType.TYPE_BF16
    if ssm_state_dtype in ("fp16", "float16"):
        return DataType.TYPE_FP16
    if ssm_state_dtype in ("fp32", "float32"):
        return DataType.TYPE_FP32
    raise ValueError(f"Unsupported ssm_state_dtype: {ssm_state_dtype}")


def resolve_ssm_state_dtype(
    configured_ssm_state_dtype: str,
    model_ssm_state_dtype: DataType,
    enable_remote_cache: bool,
) -> DataType:
    configured_ssm_state_dtype = configured_ssm_state_dtype.lower()
    if configured_ssm_state_dtype != "auto":
        return ssm_state_dtype_str_to_data_type(configured_ssm_state_dtype)

    # The legacy remote connector addresses KV cache through one contiguous
    # BlockPool. A model-declared recurrent-state dtype that differs from the
    # attention cache dtype requires independent physical pools, which that
    # connector explicitly rejects. Keep ``auto`` backward compatible for this
    # connector while preserving an explicit user override for fail-fast
    # validation once independent pools are requested deliberately.
    if enable_remote_cache and model_ssm_state_dtype != DataType.TYPE_BF16:
        logging.warning(
            "SSM_STATE_DTYPE=auto resolved to %s, but remote cache requires a "
            "contiguous shared KV cache pool; falling back to bf16",
            model_ssm_state_dtype,
        )
        return DataType.TYPE_BF16

    return model_ssm_state_dtype


def _resolve_explicit_w8a8_method(quantization: Optional[str]) -> Optional[str]:
    """Resolve the W8A8 method of an explicit QUANTIZATION request.

    Both spellings construct the same CompressedW8A8Int8PerChannelQuantConfig
    in init_quant_config: the W8A8_INT8_PER_CHANNEL alias and the JSON dict
    form (``{"method": "W8A8_INT8_PER_CHANNEL_COMPRESSED", ...}``). The
    qwen35_moe-only gate below must see both spellings, otherwise the JSON
    form silently bypasses it and reaches the load-time W8A8 quantizer with
    an unsupported stacked-MoE layout (e.g. qwen3_vl_moe's permute merge).
    """
    request = (quantization or "").strip()
    if not request:
        return None
    if request.upper() == "W8A8_INT8_PER_CHANNEL":
        return request.upper()
    if request.startswith("{"):
        try:
            parsed = json.loads(request)
        except ValueError:
            return None
        if isinstance(parsed, dict):
            method = parsed.get("method")
            if isinstance(method, str) and method.upper() in (
                "W8A8_INT8_PER_CHANNEL",
                "W8A8_INT8_PER_CHANNEL_COMPRESSED",
            ):
                return method.upper()
    return None


class ModelConfig(CppModelConfig):
    # Model-specific weight estimators add to these fields when needed. Class
    # defaults keep the generic estimator statically visible and zero-cost for
    # every existing model.
    _extra_weight_bytes: float = 0.0
    _replicated_extra_weight_bytes: float = 0.0
    _extra_weight_param_count: int = 0

    # Python-only fields that are allowed to be set
    _python_fields = {
        "is_mtp",
        "is_deepseek_v41",
        "deepseek_v41_config",
        "dspark_noise_token_id",
        "dspark_target_layer_ids",
        "dspark_markov_rank",
        "dspark_sample_from_anchor",
        "dspark_share_target_lm_head",
        "dflash_mask_token_id",
        "dflash_target_layer_ids",
        "dflash_layer_types",
        "dflash_sliding_window",
        "dflash_native_block_size",
        "capture_aux_hidden_layer_ids",
        "mtp_layer_offset",
        "normalize_lm_head_weight",
        "enable_fp32_lm_head",
        "enable_output_vocab_pruning",
        "has_lm_head_bias",
        "tie_word_embeddings",
        "quantization",
        "mm_related_params",
        "vit_separation",
        "src_quantization_bit",
        "config_dtype",
        "expert_weight_dtype",
        "dense_weight_dtype",
        "template_type",
        "model_name",
        "quant_config",
        "w8a8_quant_chunk_rows",
        "inter_size",
        "dense_inter_size",
        "moe_inter_size",
        "moe_w1_layout",
        "moe_prefill_max_tokens_per_rank",
        "glm5_loop_aux_prefill_max_tokens_per_rank",
        "n_shared_experts",
        "generate_env_config",
        "render_config",
        "phy2log_path",
        "lora_infos",
        "headwise_config",
        "index_topk_freq",
        "index_skip_topk_offset",
        "index_topk_pattern",
        "indexer_types",
    }

    # Known C++ ModelConfig members (from ModelConfig.h)
    # These may not be explicitly exposed via pybind11 but exist in C++
    _cpp_members = {
        "use_page_rr_kv_cache",
        "num_layers",
        "max_seq_len",
        "vocab_size",
        "hidden_size",
        "hidden_state_capture_layer_ids",
        "hidden_state_capture_dtype",
        "attn_config",
        "special_tokens",
        "quant_algo",
        "eplb_config",
        "ckpt_path",
        "tokenizer_path",
        "position_ids_style",
        "pre_seq_len",
        "use_kvcache",
        "logit_scale",
        "qk_norm",
        "expert_num",
        "moe_n_group",
        "moe_k",
        "moe_style",
        "moe_layer_index",
        "data_type",
        "activation_type",
        "norm_type",
        "layernorm_type",
        "task_type",
        "extra_data_path",
        "local_extra_data_path",
        "model_type",
        "ptuning_path",
        "mm_model_config",
        "deepseek_rope_mscale",
        "deepseek_mscale_all_dim",
        "moe_topk_group",
        "routed_scaling_factor",
        "layernorm_eps",
        "partial_rotary_factor",
        "input_embedding_scalar",
        "residual_scalar",
        "use_norm_input_residual",
        "use_norm_attn_out_residual",
        "input_vocab_size",
        "type_vocab_size",
        "gen_num_per_cycle",
        "embedding_size",
        "moe_normalize_expert_scale",
        "scoring_func",
        "hc_mult",
        "hc_sinkhorn_iters",
        "hc_eps",
        "swiglu_limit",
        "num_hash_layers",
        "has_positional_encoding",
        "has_pre_decoder_layernorm",
        "has_post_decoder_layernorm",
        "has_lm_head",
        "use_attention_linear_bias",
        "use_fp32_to_compute_logit",
        "add_bias_linear",
        "has_moe_norm",
        "prefix_projection",
        "reverse_e_h_norm",
        "output_vocab_ids",
        "output_vocab_padded_size",
    }

    def __setattr__(self, name: str, value: Any) -> None:
        """Override __setattr__ to prevent assignment of undefined Python attributes.

        This allows C++ binding attributes (managed by pybind11) to work normally,
        while preventing assignment of undefined Python attributes.
        """
        # Allow setting attributes that are:
        # 1. In _python_fields (Python-only fields)
        # 2. Start with underscore (private attributes)
        # 3. In _cpp_members (known C++ members)
        if (
            name.startswith("_")
            or name in self._python_fields
            or name in self._cpp_members
        ):
            super().__setattr__(name, value)
        else:
            # For other attributes, check if they exist (C++ binding attributes)
            # Try hasattr first - it catches AttributeError internally
            # If hasattr returns True or raises TypeError, the attribute exists
            try:
                if hasattr(self, name):
                    # Attribute exists (likely a C++ binding attribute), allow setting
                    super().__setattr__(name, value)
                else:
                    # hasattr returned False, but try accessing anyway in case it's a C++ member
                    # that pybind11 hasn't exposed yet but exists in C++
                    try:
                        # Try to get the attribute - this will work if it exists
                        getattr(self, name)
                        # If we get here, attribute exists, allow setting
                        super().__setattr__(name, value)
                    except AttributeError:
                        # Attribute doesn't exist, raise error
                        raise AttributeError(
                            f"'{self.__class__.__name__}' object has no attribute '{name}'. "
                            f"Valid Python-only attributes: {', '.join(sorted(self._python_fields))}"
                        )
            except TypeError:
                # TypeError can occur when property getter returns unregistered C++ type
                # This means the attribute exists (as a property), so allow setting
                super().__setattr__(name, value)

    @property
    def compute_dtype(self) -> torch.dtype:
        """Get compute dtype as torch.dtype from model_config.data_type.

        Returns:
            torch.dtype: The compute dtype converted from data_type
        """
        return to_torch_dtype(self.data_type)

    def is_multimodal(self) -> bool:
        return self.mm_model_config.is_multimodal

    def eval_model_weight_size(self) -> float:
        weight_layers = getattr(self, "_glm5_checkpoint_num_layers", self.num_layers)
        weight_moe_layers = getattr(
            self, "_glm5_checkpoint_moe_layers", self.moe_layer_index
        )
        non_expert_size, expert_size = self.eval_model_weight_size_parts(
            weight_layers, len(weight_moe_layers), 2
        )
        return non_expert_size + expert_size

    def eval_model_weight_size_parts(
        self,
        layer_count: int,
        moe_layer_count: int,
        vocab_weight_count: int,
    ) -> tuple[float, float]:
        """
        Evaluate non-expert and routed-expert weight sizes for a pipeline stage.
        All required parameters (quant_algo, task_type, vocab_size) are obtained from self.

        Returns:
            Non-expert and routed-expert weight sizes in bytes.
        """
        quant_algo = self.quant_algo
        vocab_size = self.vocab_size

        layer_param_bytes = 2
        if quant_algo.getWeightBits() == 8:
            layer_param_bytes = 1
        elif quant_algo.getWeightBits() == 4:
            layer_param_bytes = 0.54

        # Routed experts can be stored narrower than the model-wide
        # quant_algo width.  DeepSeek-V4 checkpoints, for instance, keep the
        # dense weights in FP8 block-wise (all that ``quantization_config``
        # describes) while the routed experts are FP4 values packed two per
        # I8 byte plus a UE8M0 group-32 scale byte per 32 values (~0.53
        # bytes/param on disk).  Pricing those experts at the model-wide
        # 8-bit width inflated the V4-Pro estimate to 1562GB against 893GB
        # on disk -- the experts hold 99.3% of the parameters, so the expert
        # slice alone accounted for the 1.81x overestimate and pushed
        # v4_pro off the fastsafetensors load path.  Reuse the 0.54
        # bytes/param figure of the whole-model 4-bit branch above: packed
        # 4-bit weights plus group-scale overhead, with a little headroom.
        expert_param_bytes = layer_param_bytes
        expert_weight_dtype = (self.expert_weight_dtype or "").strip().lower()
        if expert_weight_dtype:
            # Checkpoints spell the narrow-expert dtype several ways ("fp4",
            # "fp4_e2m1", "float4_e2m1fn", "nvfp4", "uint8", ...).  Normalize
            # by family instead of exact match, and price an unrecognized
            # spelling at the model-wide width -- what an uninterpreted
            # declaration already meant before this field existed -- instead
            # of failing startup before the weights load.
            four_bit = (
                expert_weight_dtype in ("fp4", "int4", "nf4")
                or "fp4" in expert_weight_dtype
                or "e2m1" in expert_weight_dtype
            )
            eight_bit = (
                expert_weight_dtype in ("fp8", "int8")
                or "fp8" in expert_weight_dtype
                or "e4m3" in expert_weight_dtype
            )
            if four_bit:
                expert_param_bytes = 0.54
            elif not eight_bit:
                logging.warning(
                    "expert_weight_dtype %r is not a recognized routed-expert "
                    "storage dtype; pricing experts at the model-wide width",
                    self.expert_weight_dtype,
                )

        # The complementary scope: expert-only quantization keeps the dense
        # slice (attention, dense FFN, shared experts, norms) at its original
        # width while ``quant_algo`` describes the narrow routed experts.
        # Kimi-K2.5 int4-g32 experts, quark MXFP4 and mixed-attention NVFP4
        # checkpoints all leave their dense weights in BF16 on disk; without
        # this declaration the dense slice is priced at the model-wide 4-bit
        # width and the estimate under-counts load-time residency (~1.46
        # bytes/param on the dense slice), which can push the loader into
        # the fastsafetensors/GPU path with too little headroom.
        dense_param_bytes = layer_param_bytes
        dense_weight_dtype = (self.dense_weight_dtype or "").strip().lower()
        if dense_weight_dtype:
            if dense_weight_dtype in ("bf16", "fp16"):
                dense_param_bytes = 2.0
            elif dense_weight_dtype in ("fp8", "int8"):
                dense_param_bytes = 1.0
            else:
                raise ValueError(
                    f"dense_weight_dtype {self.dense_weight_dtype!r} is not a "
                    "supported dense-slice storage dtype; expected 'bf16'/'fp16' "
                    "(unquantized dense) or 'fp8'/'int8' (8-bit dense)"
                )

        layer_param_count = self.layer_weight_param_count(layer_count, moe_layer_count)
        moe_param_count = self.moe_weight_param_count(moe_layer_count)
        non_expert_size = (
            self.word_emb_param_count(vocab_size) * 2 * vocab_weight_count
            + max(layer_param_count - moe_param_count, 0) * dense_param_bytes
        )  # maybe some model donot have lm_head
        expert_size = moe_param_count * expert_param_bytes

        if (
            self.mm_model_config.is_multimodal
            and not getattr(self, "is_mtp", False)
            and self.vit_separation != VitSeparation.VIT_SEPARATION_REMOTE
        ):
            non_expert_size += get_model_multimodal_mixin_cls(self).eval_mm_model_size(
                self.mm_related_params, self.extra_data_path, self.local_extra_data_path
            )

        # Some model-specific tensors are not represented by the generic
        # attention/FFN formulas above. Keep their already-byte-sized estimate
        # separate so non-quantized tables (for example qwen4 PLE BF16) are not
        # accidentally scaled by the model's main weight bit width.
        non_expert_size += self._extra_weight_bytes
        return non_expert_size, expert_size

    def eval_model_weight_size_per_rank(self, tp_size: int, ep_size: int) -> float:
        """Estimate the resident device weight bytes for one loader rank.

        Generic weights retain the existing ``max(EP, TP)`` approximation.
        Replicated model-specific tensors are charged in full on every rank.
        """
        if tp_size <= 0 or ep_size <= 0:
            raise ValueError(
                f"tp_size and ep_size must be positive, got {tp_size}, {ep_size}"
            )
        checkpoint_extra = self._extra_weight_bytes
        replicated_extra = self._replicated_extra_weight_bytes
        generic_size = self.eval_model_weight_size() - checkpoint_extra
        return generic_size / max(ep_size, tp_size) + replicated_extra

    def eval_model_size(self) -> float:
        model_size = self.eval_model_weight_size()
        kv_cache_mem_size = self._eval_kv_cache_mem_size()
        runtime_buffer = self._eval_runtime_buffer_mem_size()
        total_size = model_size + kv_cache_mem_size + runtime_buffer
        logging.info(
            f"total_size: {total_size/1000**3:.2f}GB, model_size:{model_size/1000**3:.2f}GB, kv_cache_mem_size:{kv_cache_mem_size/1000**3:.2f}GB, runtime_buffer:{runtime_buffer/1000**3:.2f}GB"
        )
        return total_size

    def _eval_kv_cache_mem_size(self) -> float:
        """Evaluate KV cache memory size."""
        if self.task_type != TaskType.LANGUAGE_MODEL:
            return 0
        # Get kv_cache_dtype from attn_config
        kv_cache_dtype_enum = self.attn_config.kv_cache_dtype
        kv_cache_bytes = 1 if kv_cache_dtype_enum == KvCacheDataType.FP8 else 2
        kv_tokens = self.num_layers * self.max_seq_len
        checkpoint_layers = getattr(self, "_glm5_checkpoint_num_layers", None)
        if checkpoint_layers is not None:
            from rtp_llm.utils.glm5_layer_repeat import GLM5_LOOP_SWA_WINDOW

            # Estimate retained logical tokens. The cache planner accounts for
            # page rounding and temporary prefill and speculative reservations.
            kv_tokens = checkpoint_layers * self.max_seq_len + (
                self.num_layers - checkpoint_layers
            ) * min(self.max_seq_len, GLM5_LOOP_SWA_WINDOW)
        kv_cache_size = (
            2
            * self.attn_config.kv_head_num
            * self.attn_config.size_per_head
            * kv_cache_bytes
            * kv_tokens
        )
        return kv_cache_size

    def _eval_runtime_buffer_mem_size(self) -> float:
        """Evaluate runtime buffer memory size."""
        input_buffer = self.max_seq_len * self.hidden_size
        qkv_gemm_buffer_size = (
            self.max_seq_len
            * (self.attn_config.kv_head_num * 2 + self.attn_config.kv_head_num)
            * self.attn_config.size_per_head
        )
        attn_buffer_size = self.max_seq_len * self.hidden_size
        ffn_expert_num = self.expert_num if self.moe_k else 1
        # Use isGatedActivation() to determine if we need 2 weights (gated) or 1 weight (non-gated like GELU)
        ffn_w_count = 2 if self.isGatedActivation() else 1

        # Calculate FFN buffer size based on MOE configuration
        if self.moe_style == 1:
            # Pure MOE: all layers use routed experts with moe_inter_size
            ffn_buffer = (
                self.max_seq_len * self.hidden_size
                + ffn_w_count * self.max_seq_len * self.moe_inter_size
            ) * ffn_expert_num
        elif self.moe_style == 2:
            # Hybrid MOE: shared experts (inter_size) + routed experts (moe_inter_size)
            # Need buffer for both shared and routed experts
            shared_buffer = (
                self.max_seq_len * self.hidden_size
                + ffn_w_count * self.max_seq_len * self.inter_size
            )
            routed_buffer = (
                self.max_seq_len * self.hidden_size
                + ffn_w_count * self.max_seq_len * self.moe_inter_size
            ) * ffn_expert_num
            # Total buffer is sum of shared and routed (they run in sequence)
            ffn_buffer = shared_buffer + routed_buffer
        else:
            # No MOE: all layers use regular FFN with inter_size
            ffn_buffer = (
                self.max_seq_len * self.hidden_size
                + ffn_w_count * self.max_seq_len * self.inter_size
            )

        return input_buffer + qkv_gemm_buffer_size + attn_buffer_size + ffn_buffer

    def model_param_count(self) -> int:
        """
        Calculate total model parameter count.
        vocab_size is obtained from self.vocab_size.

        Returns:
            Total parameter count
        """
        vocab_size = self.vocab_size
        weight_layers = getattr(self, "_glm5_checkpoint_num_layers", self.num_layers)
        weight_moe_layers = getattr(
            self, "_glm5_checkpoint_moe_layers", self.moe_layer_index
        )
        param_count = (
            self.word_emb_param_count(vocab_size) * 2
            + self.layer_weight_param_count(weight_layers, len(weight_moe_layers))
            + self.hidden_size
        )

        if (
            self.mm_model_config.is_multimodal
            and not getattr(self, "is_mtp", False)
            and self.vit_separation != VitSeparation.VIT_SEPARATION_REMOTE
        ):
            param_count += get_model_multimodal_mixin_cls(
                self
            ).eval_mm_model_param_count(
                self.mm_related_params, self.extra_data_path, self.local_extra_data_path
            )
        param_count += self._extra_weight_param_count
        return param_count

    def word_emb_param_count(self, vocab_size: int) -> int:
        """
        Calculate word embedding parameter count.

        Args:
            vocab_size: Vocabulary size

        Returns:
            Word embedding parameter count
        """
        return vocab_size * self.hidden_size

    def layer_weight_param_count(
        self,
        layer_count: int,
        moe_layer_count: int,
    ) -> int:
        """
        Calculate layer weight parameter count for all layers or a pipeline stage.

        Returns:
            Layer weight parameter count
        """
        hidden_size = self.hidden_size

        layer_weight_param_count = 0

        # qkv
        layer_weight_param_count = (
            layer_weight_param_count
            + layer_count * hidden_size * hidden_size
            + layer_count
            * hidden_size
            * (self.attn_config.kv_head_num * self.attn_config.size_per_head)
            * 2
        )

        # attn_o_w
        layer_weight_param_count = (
            layer_weight_param_count + layer_count * hidden_size * hidden_size
        )

        # ffn w1, w2, w3
        ffn_expert_num = self.expert_num if self.expert_num > 0 else 1
        # Use isGatedActivation() to determine if we need 3 weights (gated) or 2 weights (non-gated like GELU)
        ffn_w_count = 3 if self.isGatedActivation() else 2
        if self.moe_style == 1:
            # Routed-only MoE models may still have dense layers before (or
            # between) their routed layers.  Count each set with its own
            # intermediate width instead of treating every layer as MoE.
            dense_layer_count = layer_count - moe_layer_count
            dense_inter_size = self.dense_inter_size or self.inter_size
            layer_weight_param_count = (
                layer_weight_param_count
                + moe_layer_count
                * self.moe_inter_size
                * hidden_size
                * ffn_w_count
                * ffn_expert_num
                + dense_layer_count * dense_inter_size * hidden_size * ffn_w_count
            )
            # Gate weights for MOE layers
            layer_weight_param_count = (
                layer_weight_param_count
                + moe_layer_count * hidden_size * ffn_expert_num
            )
        elif self.moe_style == 2:
            # Hybrid MOE: shared experts + routed experts
            # Shared experts use inter_size
            layer_weight_param_count = (
                layer_weight_param_count
                + moe_layer_count * self.inter_size * hidden_size * ffn_w_count
            )
            # Routed experts use moe_inter_size
            layer_weight_param_count = (
                layer_weight_param_count
                + moe_layer_count
                * self.moe_inter_size
                * hidden_size
                * ffn_w_count
                * ffn_expert_num
            )
        else:
            # No MOE: all layers use regular FFN with inter_size
            layer_weight_param_count = (
                layer_weight_param_count
                + layer_count * self.inter_size * hidden_size * ffn_w_count
            )

        # other small tensor
        layer_weight_param_count = (
            layer_weight_param_count + layer_count * hidden_size * 11
        )
        return layer_weight_param_count

    def moe_weight_param_count(self, moe_layer_count: int) -> int:
        """Calculate parameter count for MoE expert weights only (routed experts).

        Returns:
            Parameter count for MoE expert weights. Returns 0 if no MoE is configured.
        """
        if self.expert_num <= 0:
            return 0

        hidden_size = self.hidden_size
        ffn_expert_num = self.expert_num
        ffn_w_count = 3 if self.isGatedActivation() else 2

        if self.moe_style == 1:
            # Routed-only models can retain dense layers outside
            # ``moe_layer_index``; only count routed expert weights here.
            return (
                moe_layer_count
                * self.moe_inter_size
                * hidden_size
                * ffn_w_count
                * ffn_expert_num
            )
        elif self.moe_style == 2:
            # Hybrid MOE: only routed expert weights (not shared experts)
            return (
                moe_layer_count
                * self.moe_inter_size
                * hidden_size
                * ffn_w_count
                * ffn_expert_num
            )
        return 0

    def apply_rope_scaling_override(self, model_override_args: Dict[str, Any]) -> None:
        """
        Apply rope_scaling configuration from model_override_args.

        Args:
            model_override_args: Dictionary containing model override arguments
        """
        if not model_override_args or "rope_scaling" not in model_override_args:
            return

        # be consistent with RopeStyle
        rope_type = {
            "no": 0,
            "base": 1,
            "glm2": 2,
            "dynamicntk": 3,
            "qwendynamicntk": 4,
            "yarn": 5,
            "llama3": 6,
            "mrope": 7,
        }
        rope_override_args = model_override_args["rope_scaling"]
        assert (
            "type" in rope_override_args and rope_override_args["type"] in rope_type
        ), f"Invalid rope_scaling type: {rope_override_args.get('type')}"

        self.attn_config.rope_config.style = rope_type[rope_override_args["type"]]

        if rope_override_args["type"] == "yarn":
            assert (
                "factor" in rope_override_args
                and "original_max_position_embeddings" in rope_override_args
            ), "yarn rope_scaling requires 'factor' and 'original_max_position_embeddings'"

            self.attn_config.rope_config.scale = rope_override_args["factor"]
            self.attn_config.rope_config.max_pos = rope_override_args[
                "original_max_position_embeddings"
            ]
            self.attn_config.rope_config.factor1 = rope_override_args.get(
                "beta_slow", 1.0
            )
            self.attn_config.rope_config.factor2 = rope_override_args.get(
                "beta_fast", 1.0
            )
            mscale = rope_override_args.get("mscale", 1.0)
            self.attn_config.rope_config.mscale = float(
                (
                    1.0
                    if self.attn_config.rope_config.scale <= 1
                    else 0.1 * math.log(self.attn_config.rope_config.scale) + 1.0
                )
                * mscale
            )
            self.attn_config.rope_config.extrapolation_factor = rope_override_args.get(
                "extrapolation_factor", 1.0
            )

            logging.info(
                f"Applied rope_scaling (yarn): "
                f"style: {self.attn_config.rope_config.style}, "
                f"scale: {self.attn_config.rope_config.scale}, "
                f"max_pos: {self.attn_config.rope_config.max_pos}, "
                f"factor1: {self.attn_config.rope_config.factor1}, "
                f"factor2: {self.attn_config.rope_config.factor2}, "
                f"mscale: {self.attn_config.rope_config.mscale}, "
                f"extrapolation_factor: {self.attn_config.rope_config.extrapolation_factor}"
            )
        else:
            logging.info(
                f"Applied rope_scaling: style: {self.attn_config.rope_config.style}"
            )

    def __init__(self, *args, **kwargs):
        """Initialize ModelConfig with quant_algo member and default values."""
        super().__init__(*args, **kwargs)
        # Additional Python-only fields
        self.indexer_types: Optional[list[str]] = None
        self.is_mtp: bool = False
        self.is_deepseek_v41: bool = False
        self.deepseek_v41_config = None
        # DSpARK draft checkpoint metadata. Runtime proposal width comes only
        # from sp_config.gen_num_per_cycle.
        self.dspark_noise_token_id: Optional[int] = None
        self.dspark_target_layer_ids: Optional[list[int]] = None
        self.dspark_markov_rank: Optional[int] = None
        self.dspark_sample_from_anchor: bool = True
        self.dspark_share_target_lm_head: bool = False
        # DFlash V1 checkpoint metadata.  Its runtime proposal width remains
        # the engine's ``gen_num_per_cycle``; the native checkpoint block size
        # is retained only for contract validation and provenance.
        self.dflash_mask_token_id: Optional[int] = None
        self.dflash_target_layer_ids: Optional[list[int]] = None
        self.dflash_layer_types: Optional[list[str]] = None
        self.dflash_sliding_window: Optional[int] = None
        self.dflash_native_block_size: Optional[int] = None
        # Target-side decoder layer outputs exported to the DSpARK draft.
        self.capture_aux_hidden_layer_ids: Optional[list[int]] = None
        self.mtp_layer_offset: int = 0
        self.normalize_lm_head_weight: bool = False
        self.enable_fp32_lm_head: bool = True
        self.enable_output_vocab_pruning: bool = False
        self.has_lm_head_bias: bool = False
        self.tie_word_embeddings: bool = False
        # Model loading related fields
        # ptuning_path is now in C++ ModelConfig (as std::string, default "")
        self.quantization: str = (
            ""  # Quantization method string (e.g., "INT8", "FP8", etc.)
        )
        self.w8a8_quant_chunk_rows: int = 1024
        self.src_quantization_bit: int = 0
        self.config_dtype: Optional[str] = None
        # Storage dtype of the routed MoE experts when the checkpoint keeps
        # them at a different width than the model-wide quant_algo (e.g.
        # DeepSeek-V4 declares ``expert_dtype: fp4`` next to an FP8
        # ``quantization_config``).  None keeps experts at the model-wide
        # quant width; see eval_model_weight_size for the pricing effect.
        self.expert_weight_dtype: Optional[str] = None
        # Storage dtype of the dense slice (attention/dense FFN/shared
        # experts/norms) when the quantization scope is expert-only and the
        # dense weights stay unquantized (e.g. Kimi-K2.5 int4 experts, quark
        # MXFP4, mixed-attention NVFP4).  None keeps the dense slice at the
        # model-wide quant width; see eval_model_weight_size.
        self.dense_weight_dtype: Optional[str] = None

        # Model metadata fields (merged from function parameters)
        self.template_type: Optional[Any] = None  # TemplateType enum
        self.model_name: str = (
            ""  # Model name (also set to engine_config.runtime_config.model_name)
        )
        self.lora_infos: Dict[str, str] = {}  # Python-only (C++ lora code removed)

        # Model architecture fields
        self.inter_size: int = 0  # FFN intermediate size (for regular FFN layers)
        self.dense_inter_size: int = 0  # Dense FFN width in mixed dense/MoE models
        self.moe_inter_size: int = (
            0  # MOE intermediate size (for MOE expert FFN layers)
        )
        # Canonical W.moe_w1 producers stack up_proj before gate_proj.
        self.moe_w1_layout: str = "up_gate"
        self.n_shared_experts: int = 0
        # None uses max_seq_len until ModelFactory finalizes the scheduler bound.
        self.moe_prefill_max_tokens_per_rank: Optional[int] = None
        # Decode-only Loop workers can run startup prefill independently of the scheduler.
        self.glm5_loop_aux_prefill_max_tokens_per_rank: int = 0

        # Renderer configuration fields
        self.generate_env_config: Optional[Any] = (
            None  # GenerateEnvConfig for renderer factory
        )
        self.render_config: Optional[Any] = None  # RenderConfig for renderer factory
        self.mm_related_params = VitParameters()
        self.vit_separation: VitSeparation = VitSeparation.VIT_SEPARATION_LOCAL
        self.quant_config = None

    def apply_override_args(self, json_model_override_args: str) -> None:
        """Apply model override arguments to ModelConfig.

        Args:
            json_model_override_args: JSON string with model override arguments
        """
        model_override_args = json.loads(json_model_override_args)
        if not model_override_args:
            return

        layer_ids = None
        if "hidden_state_capture_layer_ids" in model_override_args:
            layer_ids = model_override_args["hidden_state_capture_layer_ids"]
            if not isinstance(layer_ids, list) or any(
                isinstance(layer_id, bool) or not isinstance(layer_id, int)
                for layer_id in layer_ids
            ):
                raise ValueError(
                    "hidden_state_capture_layer_ids must be a list of integers"
                )
            if len(set(layer_ids)) != len(layer_ids):
                raise ValueError("hidden_state_capture_layer_ids must be unique")
            invalid_layer_ids = [
                layer_id
                for layer_id in layer_ids
                if layer_id < 0 or layer_id >= self.num_layers
            ]
            if invalid_layer_ids:
                raise ValueError(
                    "hidden_state_capture_layer_ids contains out-of-range values "
                    f"{invalid_layer_ids}; expected 0 <= layer_id < {self.num_layers}"
                )

        capture_dtype = None
        if "hidden_state_capture_dtype" in model_override_args:
            capture_dtype_name = model_override_args["hidden_state_capture_dtype"]
            capture_dtype_by_name = {
                name.lower(): dtype
                for name, dtype in HiddenStateCaptureDtype.__members__.items()
            }
            if (
                not isinstance(capture_dtype_name, str)
                or capture_dtype_name not in capture_dtype_by_name
            ):
                raise ValueError(
                    "hidden_state_capture_dtype must be 'bf16' or 'fp8_e4m3'"
                )
            capture_dtype = capture_dtype_by_name[capture_dtype_name]

        # Apply only after all capture overrides have been validated so an
        # invalid later field cannot leave an earlier field partially updated.
        self.apply_rope_scaling_override(model_override_args)
        if layer_ids is not None:
            self.hidden_state_capture_layer_ids = layer_ids
        if capture_dtype is not None:
            self.hidden_state_capture_dtype = capture_dtype

    def init_precision_config(
        self, kv_cache_config: Optional[Any], act_type: Optional[str]
    ):
        """Initialize precision configuration from checkpoint and quantization settings.

        This method:
        1. Loads quant_config from checkpoint or quantization string
        2. Sets quant_algo if quant_config exists
        3. Initializes data_type from act_type (or config_dtype if act_type is empty)
        4. Sets attn_config.kv_cache_dtype based on kv_cache_config (if provided)
        5. Applies quantization-specific overrides (e.g., fp8 quant_config sets kv_cache_dtype to FP8)
        6. Validates configuration with quant_config using kv_cache_dtype_to_torch_dtype
        7. Sets final data_type

        Args:
            kv_cache_config: Optional KVCacheConfig to set attn_config.kv_cache_dtype
        """
        # Both the alias and the JSON dict spelling of an explicit W8A8
        # request must pass the qwen35_moe gate; the JSON form used to skip
        # it because the alias comparison below never matched.
        explicit_w8a8_method = _resolve_explicit_w8a8_method(self.quantization)
        if explicit_w8a8_method is not None and self.model_type != "qwen35_moe":
            raise ValueError(
                f"QUANTIZATION={explicit_w8a8_method} online quantization "
                "is supported only for the qwen35_moe model family; "
                f"got model_type={self.model_type!r}"
            )
        explicit_online_w8a8 = (
            self.quantization or ""
        ).upper() == "W8A8_INT8_PER_CHANNEL"

        # Load quant_config. An explicit online W8A8 request is intentionally
        # handled before the legacy checkpoint-first path: it may reuse a W8A8
        # checkpoint, but it must never silently turn into another scheme.
        quant_config = QuantizationConfig.load_from_ckpt(self.ckpt_path)
        if explicit_online_w8a8:
            if quant_config is None:
                # Qwen3.5 and Qwen3.6 share RTP-LLM's qwen35_moe model
                # implementation. Check that resolved runtime model identity
                # rather than checkpoint model_type/version metadata.
                if self.model_type != "qwen35_moe":
                    raise ValueError(
                        "QUANTIZATION=W8A8_INT8_PER_CHANNEL online quantization "
                        "is supported only for the qwen35_moe model family; "
                        f"got model_type={self.model_type!r}"
                    )
                quant_config = CompressedW8A8Int8PerChannelQuantConfig(
                    is_quanted=False,
                    load_chunk_rows=self.w8a8_quant_chunk_rows,
                )
                logging.info("need online W8A8 quantization")
            elif isinstance(quant_config, CompressedW8A8Int8PerChannelQuantConfig):
                # Retain pre-quantized weights but apply the requested loading
                # chunking policy to the configuration passed to the loader.
                quant_config.load_chunk_rows = self.w8a8_quant_chunk_rows
                logging.info("using checkpoint W8A8 quantization")
            else:
                raise ValueError(
                    "QUANTIZATION=W8A8_INT8_PER_CHANNEL requests W8A8, but "
                    f"checkpoint quantization is {quant_config.get_method()}; "
                    "use a non-quantized or W8A8 checkpoint"
                )
        else:
            requested = None
            if self.quantization:
                try:
                    requested = init_quant_config(self.quantization)
                except ValueError:
                    if not quant_config:
                        raise
            supported_models = getattr(requested, "supported_model_types", None)
            if supported_models and self.model_type not in supported_models:
                raise ValueError(
                    f"Requested quantization is only valid for {', '.join(supported_models)}"
                )
            if not quant_config and requested is not None:
                quant_config = requested
                logging.info(f"need_load_quant by {quant_config.get_method()}")

        # Set quant_algo if quant_config exists
        if quant_config:
            self.quant_algo.setQuantAlgo(
                quant_config.get_algo().lower(),
                quant_config.bits,
                quant_config.group_size(),
            )
            apply_quant_scope_to_pricing(self, quant_config)

        # Initialize data_type: first try act_type, then config_dtype, finally default to FP16
        data_type: Optional[WEIGHT_TYPE] = None
        if act_type:
            data_type = WEIGHT_TYPE.from_str(act_type)
            logging.info(f"Initializing data_type from act_type: {data_type}")
        else:
            # Parse config_dtype if available
            config_dtype_parsed = None
            if self.config_dtype:
                config_dtype_parsed = WEIGHT_TYPE.from_str(self.config_dtype)
                logging.info(
                    f"act_type is empty, using config_dtype: {config_dtype_parsed}"
                )

            if config_dtype_parsed:
                data_type = config_dtype_parsed
                if data_type == WEIGHT_TYPE.FP32:
                    data_type = WEIGHT_TYPE.FP16
                    logging.info("auto convert embedding model to fp16")
            else:
                data_type = WEIGHT_TYPE.FP16
                logging.info(
                    f"act_type and config_dtype are both empty, using default: {data_type}"
                )

        # Apply quantization-specific overrides
        if quant_config and isinstance(quant_config, Fp8BlockWiseQuantConfig):
            original_data_type = data_type
            data_type = WEIGHT_TYPE.BF16
            logging.info(
                f"Overriding data_type from {original_data_type} to {data_type} "
                f"because fp8_block_wise quantization only supports BF16"
            )
        elif (
            quant_config
            and isinstance(quant_config, ModelOptFp4Config)
            and getattr(quant_config, "hybrid_attn_quant_method", None)
            == "FP8_PER_BLOCK"
        ):
            original_data_type = data_type
            data_type = WEIGHT_TYPE.BF16
            logging.info(
                f"Overriding data_type from {original_data_type} to {data_type} "
                f"because MODELOPT_FP4 hybrid mode with FP8_PER_BLOCK only supports BF16"
            )
        elif quant_config and quant_config.get_method().lower() in [
            "smooth_quant",
            "omni_quant",
        ]:
            original_data_type = data_type
            data_type = WEIGHT_TYPE.FP16
            logging.info(
                f"Overriding data_type from {original_data_type} to {data_type} "
                f"because {quant_config.get_method()} quantization requires FP16"
            )
        elif quant_config and isinstance(quant_config, W4a8Int4PerChannelQuantConfig):
            if data_type not in [WEIGHT_TYPE.BF16, WEIGHT_TYPE.FP16]:
                original_data_type = data_type
                data_type = WEIGHT_TYPE.BF16
                logging.info(
                    f"Overriding data_type from {original_data_type} to {data_type} "
                    f"because w4a8_int4_per_channel quantization only supports BF16/FP16, "
                    "ACT_TYPE can be configured manually."
                )

        # Set attn_config.kv_cache_dtype based on kv_cache_config
        if kv_cache_config is not None:
            if kv_cache_config.fp8_kv_cache:
                self.attn_config.kv_cache_dtype = KvCacheDataType.FP8
                logging.info(
                    "Setting attn_config.kv_cache_dtype to FP8 based on kv_cache_config.fp8_kv_cache"
                )
            else:
                self.attn_config.kv_cache_dtype = KvCacheDataType.BASE
                logging.info(
                    "Setting attn_config.kv_cache_dtype to BASE (default, no fp8 kv_cache specified)"
                )

        if quant_config and quant_config.get_method().lower() == "fp8":
            self.attn_config.kv_cache_dtype = KvCacheDataType.FP8
            logging.info(
                "Setting attn_config.kv_cache_dtype to FP8 based on quant_config.get_method().lower() == 'fp8'"
            )

        # Validate configuration with quant_config
        if quant_config:
            kv_cache_torch_dtype = kv_cache_dtype_to_torch_dtype(
                self.attn_config.kv_cache_dtype, data_type
            )
            logging.info(
                f"Validating precision configuration with quant_config: "
                f"data_type={data_type}, kv_cache_dtype={self.attn_config.kv_cache_dtype}"
            )
            quant_config.verify_compute_dtype_and_kv_cache_dtype(
                data_type.to_torch_dtype(), kv_cache_torch_dtype
            )
            logging.info("Precision configuration validation passed")

        # Set final data_type
        # This uses ModelConfig's __setattr__ which handles string-to-enum conversion
        self.data_type = data_type.to_str()
        # Store quant_config as instance attribute for later use
        self.quant_config = quant_config

        # Print final type results
        logging.info(
            f"Final precision configuration - "
            f"quant_config: {quant_config}, "
            f"data_type: {self.data_type}, "
            f"attn_config.kv_cache_dtype: {self.attn_config.kv_cache_dtype}"
        )


def get_task_type_from_ckpt_path(
    task_type: Optional[TaskType],
    ckpt_path: str,
    embedding_config: Optional[Any] = None,
) -> TaskType:
    """
    Get task_type from checkpoint path or use provided task_type.

    Args:
        ckpt_path: Checkpoint path
        embedding_config: Optional EmbeddingConfig for embedding task detection

    Returns:
        TaskType enum value
    """
    if task_type is not None:
        logging.info(f"use {task_type} from args")
        return task_type

    def _is_dense_embedding_task(ckpt_path: str) -> bool:
        def _check_is_sentence_transformer_repo() -> bool:
            if os.path.exists(
                os.path.join(ckpt_path, "config_sentence_transformers.json")
            ):
                return True
            module_file_path = os.path.join(ckpt_path, "modules.json")
            if os.path.exists(module_file_path):
                with open(module_file_path, "r") as reader:
                    content = reader.read()
                if "sentence_transformers" in content:
                    return True
            return False

        return (
            embedding_config and embedding_config.embedding_model == 1
        ) or _check_is_sentence_transformer_repo()

    def _is_classifier_task(ckpt_path: str) -> bool:
        config_json = get_config_from_path(ckpt_path)
        if not config_json:
            return False
        if "architectures" in config_json and len(config_json["architectures"]) > 0:
            model_type = config_json["architectures"][0]
            if "SequenceClassification" in model_type:
                return True
        return False

    if _is_dense_embedding_task(ckpt_path):
        return TaskType.DENSE_EMBEDDING
    elif _is_classifier_task(ckpt_path):
        return TaskType.SEQ_CLASSIFICATION
    else:
        return TaskType.LANGUAGE_MODEL


def update_stop_words_from_env(special_tokens, generate_env_config) -> None:
    """
    Update stop_words_str and stop_words_id from environment variables.

    Args:
        special_tokens: SpecialTokens object to update
        generate_env_config: GenerateEnvConfig object containing stop_words configuration
    """
    env_stop_words_str = generate_env_config.stop_words_str
    env_stop_words_id = generate_env_config.stop_words_list
    env_stop_words_str_list = (
        json.loads(env_stop_words_str) if env_stop_words_str else []
    )
    env_stop_words_id_list = json.loads(env_stop_words_id) if env_stop_words_id else []
    env_force_stop = generate_env_config.force_stop_words
    if env_force_stop:
        special_tokens.stop_words_str_list = env_stop_words_str_list
        special_tokens.stop_words_id_list = env_stop_words_id_list
    else:
        special_tokens.stop_words_str_list = (
            special_tokens.stop_words_str_list + env_stop_words_str_list
        )
        special_tokens.stop_words_id_list = (
            special_tokens.stop_words_id_list + env_stop_words_id_list
        )

    logging.info(
        f"use stop_words_str_list [{special_tokens.stop_words_str_list }],"
        f" stop_words_id_list [{special_tokens.stop_words_id_list}]"
    )


def update_tokenizer_special_tokens(special_tokens, tokenizer: Any) -> None:
    """Update special tokens from tokenizer to ModelConfig.

    Args:
        special_tokens: SpecialTokens object to update
        tokenizer: Tokenizer instance with stop_words_id_list, stop_words_str_list, and eos_token_id
    """
    special_tokens.stop_words_id_list += tokenizer.stop_words_id_list
    special_tokens.stop_words_str_list += tokenizer.stop_words_str_list
    special_tokens.eos_token_id = tokenizer.eos_token_id


# ============================================================================
# ModelConfig setup and initialization functions
# ============================================================================


def apply_layer_num_override(model_config: ModelConfig, num_layers: int) -> None:
    """Apply a debug layer-count reduction while preserving per-layer metadata."""
    old_num_layers = model_config.num_layers
    if num_layers <= 0 or num_layers > old_num_layers:
        raise ValueError(
            f"layer override must be in [1, {old_num_layers}], got {num_layers}"
        )

    hybrid_config = model_config.hybrid_attention_config
    if hybrid_config.enable_hybrid_attention:
        hybrid_attention_types = hybrid_config.hybrid_attention_types
        if len(hybrid_attention_types) != old_num_layers:
            raise ValueError(
                "hybrid_attention_types size "
                f"{len(hybrid_attention_types)} != num_layers {old_num_layers}"
            )
        hybrid_config.hybrid_attention_types = hybrid_attention_types[:num_layers]

    model_config.moe_layer_index = [
        layer_id for layer_id in model_config.moe_layer_index if layer_id < num_layers
    ]
    model_config.kv_cache_spec_descs = []
    model_config.num_layers = num_layers


def _apply_model_override_args(model_config: ModelConfig, model_args: Any) -> None:
    if model_args.json_model_override_args:
        model_config.apply_override_args(model_args.json_model_override_args)


def build_model_config(
    model_config: ModelConfig,  # ModelConfig instance to build
    model_args: Any,  # ModelArgs from py_env_configs
    kv_cache_config,
    profiling_debug_logging_config: Any,  # ProfilingDebugLoggingConfig
    embedding_config: Optional[
        Any
    ] = None,  # EmbeddingConfig (optional, for check_task_type)
    quantization_config: Optional[
        Any
    ] = None,  # QuantizationConfig (optional, for quantization)
    vit_config: Optional[VitConfig] = None,
) -> None:
    """Build and initialize ModelConfig from model_args.

    This function initializes ModelConfig after EngineConfig is initialized.
    It copies values from model_args to model_config, then sets up model-specific fields.

        Args:
        model_config: ModelConfig instance to build
        model_args: ModelArgs instance from py_env_configs (contains user-provided arguments)
        kv_cache_config: KVCacheConfig for task_type and use_kvcache
        profiling_debug_logging_config: ProfilingDebugLoggingConfig for hack_layer_num
        embedding_config: Optional EmbeddingConfig (for check_task_type)
        quantization_config: Optional QuantizationConfig (for quantization settings)
    """
    model_config.ckpt_path = model_args.ckpt_path
    model_config.tokenizer_path = model_args.tokenizer_path
    model_config.model_type = model_args.model_type
    if vit_config:
        model_config.extra_data_path = vit_config.extra_data_path
        model_config.local_extra_data_path = vit_config.local_extra_data_path
        # Remote ViT weights must not be instantiated or counted on the LLM worker.
        model_config.vit_separation = vit_config.vit_separation
    model_config.phy2log_path = model_args.phy2log_path

    if model_args.max_seq_len:
        model_config.max_seq_len = model_args.max_seq_len
    if not model_config.max_seq_len:
        model_config.max_seq_len = 8192
    logging.info(f"max_seq_len: {model_config.max_seq_len}")

    model_config.task_type = get_task_type_from_ckpt_path(
        model_args.task_type,
        model_config.ckpt_path,
        embedding_config,
    )

    # Set quantization from quantization_config
    if quantization_config is not None:
        model_config.quantization = quantization_config.get_quantization()
        model_config.w8a8_quant_chunk_rows = quantization_config.w8a8_quant_chunk_rows

    # Initialize precision configuration (uses self.ckpt_path and self.quantization)
    # This will initialize data_type from act_type (or config_dtype), set attn_config.kv_cache_dtype
    # from kv_cache_config, and validate with quant_config
    model_config.init_precision_config(
        kv_cache_config=kv_cache_config, act_type=model_args.act_type
    )
    attn_config = model_config.attn_config
    # This identifies the V3.2 FP8 writer contract even on Frontend where
    # no language KV is allocated and the configured dtype can be BASE.
    sparse_mla_v32 = (
        attn_config.use_mla
        and attn_config.is_sparse
        and not attn_config.use_sparse_gqa_fmha
        and attn_config.kv_lora_rank == 512
        and attn_config.rope_head_dim == 64
    )
    # This setting is shared by the frontend, Prefill and Decode processes.
    # Choose the cache format independently of worker hardware or CUDA availability.
    glm54_sparse_mla = sparse_mla_v32 and getattr(
        model_config, "_glm_loop_checkpoint", False
    )
    # Keep frontend cache keys and target/NextN worker arithmetic in agreement.
    attn_config.glm54_indexer_source_semantics = glm54_sparse_mla
    glm54_packed_sparse = (
        glm54_sparse_mla and os.environ.get("GLM54_MLA_PACKED_SPARSE") == "1"
    )
    glm54_unit_scales = glm54_sparse_mla and os.environ.get("GLM54_MLA_UNIT_FP8") == "1"
    glm54_v32_scales = glm54_sparse_mla and (
        glm54_unit_scales or os.environ.get("GLM54_MLA_V32_CACHE") == "1"
    )
    if glm54_packed_sparse and glm54_v32_scales:
        raise ValueError(
            "GLM54_MLA_PACKED_SPARSE cannot be combined with "
            "GLM54_MLA_V32_CACHE or GLM54_MLA_UNIT_FP8"
        )
    glm54_source_fp32_linear = (
        glm54_sparse_mla and os.environ.get("GLM54_SOURCE_FP32_LINEAR") == "1"
    )
    if glm54_source_fp32_linear:
        quant = model_config.quant_config
        if not (
            type(quant) is Fp8BlockWiseQuantConfig
            and quant.is_quanted()
            and quant.group_size() == 128
            and quant.scale_fmt in (None, "float32")
        ):
            raise ValueError(
                "GLM54_SOURCE_FP32_LINEAR requires an offline 128x128 FP8 "
                "checkpoint with FP32 block scales"
            )
        # Configs may share the child quantization object during model setup.
        model_config.quant_config = copy(quant)
        model_config.quant_config.glm54_source_fp32_linear = True
    attn_config.glm54_source_fp32_linear = glm54_source_fp32_linear
    attn_config.mla_fp8_glm54_packed_sparse = glm54_packed_sparse
    attn_config.mla_fp8_glm54_unit_scales = glm54_unit_scales
    attn_config.mla_fp8_glm54_v32_scales = glm54_v32_scales
    attn_config.mla_fp8_power_of_two_scales = sparse_mla_v32 and not (
        glm54_packed_sparse or glm54_v32_scales
    )
    model_config.attn_config.tokens_per_block = kv_cache_config.seq_size_per_block
    model_config.attn_config.kernel_tokens_per_block = (
        kv_cache_config.kernel_seq_size_per_block
        if kv_cache_config.kernel_seq_size_per_block > 0
        else kv_cache_config.seq_size_per_block
    )
    model_config.linear_attention_config.ssm_state_dtype = resolve_ssm_state_dtype(
        kv_cache_config.ssm_state_dtype,
        model_config.linear_attention_config.ssm_state_dtype,
        kv_cache_config.enable_remote_cache,
    )
    model_config.linear_attention_config.conv_state_dtype = model_config.data_type

    model_config.use_kvcache = model_config.task_type == TaskType.LANGUAGE_MODEL
    logging.info(
        f"model task type: {model_config.task_type}, use_kvcache: {model_config.use_kvcache}"
    )

    if not model_config.hidden_size:
        model_config.hidden_size = (
            model_config.attn_config.size_per_head * model_config.attn_config.head_num
        )

    # Apply hack_layer_num if needed
    hack_layer_num = profiling_debug_logging_config.hack_layer_num
    if hack_layer_num:
        logging.info(f"hack layernum to {hack_layer_num}")
        apply_layer_num_override(model_config, hack_layer_num)

    if model_args.enable_fp32_lm_head is not None:
        model_config.enable_fp32_lm_head = model_args.enable_fp32_lm_head

    model_config.output_vocab_ids = []
    model_config.output_vocab_padded_size = 0
    model_config.enable_output_vocab_pruning = model_args.enable_output_vocab_pruning

    if getattr(model_config, "_glm5_loop_layer_range", None) is not None:
        from rtp_llm.utils.glm5_layer_repeat import configure_glm5_layer_repeat

        # Hidden-state capture overrides address the logical execution stack.
        configure_glm5_layer_repeat(model_config)

    # JSON model overrides are applied first; the dedicated operational switch
    # is the final override when it was explicitly supplied by CLI or env.
    _apply_model_override_args(model_config, model_args)
