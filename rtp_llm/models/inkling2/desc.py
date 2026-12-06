"""Inkling-2 & Inkling-2-Loop model descriptors (config parsing & registration).

Supports both:
  * ``inkling2`` (``Inkling2ForConditionalGeneration``): 48 physical layers ->
    48 logical layers (40 local SWA-1024 + 8 global FULL at
    ``[5, 11, 17, 23, 29, 35, 41, 47]``), NVFP4 MoE layers 0..39, MXFP8 MoE
    layers 40..47.
  * ``inkling2_loop`` (``Inkling2LoopForConditionalGeneration``): 24 physical
    layers -> 48 logical layers via ``loop_config`` (``core_start=6``,
    ``core_end=18``, ``num_passes=3``, ``gate_rank=64``, ``is_varloop=False``),
    NVFP4 MoE layers 0..19, MXFP8 MoE layers 20..23.

``model_config.num_layers`` is always set to the **logical** layer count (48)
so the C++ KV cache allocates 48 logical KV + sconv slots; physical layer count
and schedule metadata are stored in ``inkling2_config`` (retrieved via
:func:`get_inkling2_config`).
"""

import importlib
import json
import logging
import os
from typing import Any, Dict, List, Optional, cast

from pydantic import BaseModel as PydanticBaseModel
from pydantic import ConfigDict

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.config.quant_config import Inkling2QuantConfig, QuantizationConfig
from rtp_llm.model_factory_register import register_model
from rtp_llm.models.base_model import BaseModel
from rtp_llm.models.inkling2.kv_cache import (
    DEFAULT_N_LAYERS_PER_ATTN_RES_BLOCK,
    DEFAULT_SCONV_KERNEL_SIZE,
    DEFAULT_SLIDING_WINDOW_SIZE,
    Inkling2LayerStep,
    build_inkling2_logical_schedule,
    configure_inkling2_kv_cache,
)
from rtp_llm.models.inkling2.weight import Inkling2WeightInfo
from rtp_llm.ops import RopeStyle

SCORING_FUNC_SIGMOID = 1

DEFAULT_D_REL = 16
DEFAULT_REL_EXTENT = 1024
DEFAULT_LOG_SCALING_N_FLOOR = 8192
DEFAULT_LOG_SCALING_ALPHA = 0.1
DEFAULT_QK_L2_CLIP_THRESHOLD = 22.627416997969522
DEFAULT_REL_L2_CLIP_THRESHOLD = 8.0
DEFAULT_MLP_GATE_SOFTCAP = 4.0
DEFAULT_MLP_UP_SOFTCAP = 25.0
DEFAULT_ROUTE_SCALE = 8.0
DEFAULT_UNPADDED_VOCAB_SIZE = 200058
DEFAULT_FINAL_LOGIT_SOFTCAPPING = 30.0
DEFAULT_EOS_TOKEN_ID = 200006
DEFAULT_IMAGE_TOKEN_ID = 200054


class _Inkling2RawHFConfig(PydanticBaseModel):
    """Schema for nested top-level HF config sections."""

    model_config = ConfigDict(extra="allow")
    text_config: Optional[Dict[str, Any]] = None
    vision_config: Optional[Dict[str, Any]] = None
    mtp_config: Optional[Dict[str, Any]] = None


class _Inkling2TextLoopSchema(PydanticBaseModel):
    """Schema for extracting optional loop_config from text config."""

    model_config = ConfigDict(extra="allow")
    loop_config: Optional[Dict[str, Any]] = None


def get_inkling2_config(model_config: ModelConfig) -> Dict[str, Any]:
    """Retrieve the structured Inkling-2 config dict from a ``ModelConfig``."""
    cfg = model_config.inkling2_config
    if cfg:
        return cfg
    mm_cfg = model_config.mm_related_params.config
    return (mm_cfg["inkling2_config"] if "inkling2_config" in mm_cfg else None) or {}


def get_inkling2_logical_schedule(model_config: Any) -> List[Inkling2LayerStep]:
    """Build or reconstruct the ``Inkling2LayerStep`` schedule from ``ModelConfig``."""
    cfg = get_inkling2_config(model_config)
    return build_inkling2_logical_schedule(
        num_physical_layers=int(
            cfg["num_physical_layers"]
            if "num_physical_layers" in cfg
            else model_config.num_layers
        ),
        local_layer_ids=cfg["local_layer_ids"] if "local_layer_ids" in cfg else [],
        loop_config=cfg["loop_config"] if "loop_config" in cfg else None,
        n_layers_per_attn_res_block=int(
            cfg["n_layers_per_attn_res_block"]
            if "n_layers_per_attn_res_block" in cfg
            else DEFAULT_N_LAYERS_PER_ATTN_RES_BLOCK
        ),
    )


def _has_inkling2_multimodal_mixin(model_type: str) -> bool:
    """Return True iff the Inkling-2 multimodal mixin is available and registered.

    Lazily imports ``rtp_llm.multimodal.multimodal_mixins.inkling2`` so text-only
    config/weight paths work cleanly before or without the vision mixin package.
    """
    try:
        importlib.import_module("rtp_llm.multimodal.multimodal_mixins.inkling2")
    except ModuleNotFoundError:
        return False
    try:
        from rtp_llm.multimodal.multimodal_mixin_register import (
            _multimodal_mixin_factory,
        )
    except Exception:
        return False
    return model_type in _multimodal_mixin_factory


class Inkling2(BaseModel):
    """Inkling-2 model descriptor (non-loop 48-layer Small and base for Loop)."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        attn_tp_size = (
            max(1, int(self.parallelism_config.get_attn_tp_size()))
            if self.parallelism_config is not None
            else 1
        )
        configure_inkling2_kv_cache(
            self.model_config,
            self.kv_cache_config,
            tp_size=attn_tp_size,
        )

    @classmethod
    def _apply_kv_cache_config(cls, model_config, kv_cache_config):
        configure_inkling2_kv_cache(model_config, kv_cache_config, tp_size=1)

    @classmethod
    def _post_build_model_config(cls, model_config: ModelConfig) -> None:
        configure_inkling2_kv_cache(model_config, kv_cache_config=None, tp_size=1)

    @classmethod
    def _create_config(cls, ckpt_path: str) -> ModelConfig:
        config_path = os.path.join(ckpt_path, "config.json")
        with open(config_path, "r", encoding="utf-8") as reader:
            raw = json.load(reader)

        parsed_raw = _Inkling2RawHFConfig.model_validate(raw)
        raw_extra = parsed_raw.model_extra or {}
        if parsed_raw.text_config is not None:
            text = {**raw_extra, **parsed_raw.text_config}
        else:
            text = dict(raw_extra)
        text.pop("text_config", None)
        text.pop("vision_config", None)
        text.pop("mtp_config", None)

        vision_config = (
            dict(parsed_raw.vision_config)
            if parsed_raw.vision_config is not None
            else None
        )
        mtp_config = (
            dict(parsed_raw.mtp_config) if parsed_raw.mtp_config is not None else None
        )

        config = ModelConfig()
        config.ckpt_path = ckpt_path
        config.norm_type = "rmsnorm"
        config.has_post_decoder_layernorm = True
        config.activation_type = "SiGLU"

        cls._from_hf(
            config,
            ckpt_path=ckpt_path,
            raw_json=raw,
            text_json=text,
            vision_config=vision_config,
            mtp_config=mtp_config,
        )
        return config

    @staticmethod
    def _from_hf(
        config: ModelConfig,
        ckpt_path: str,
        raw_json: Dict[str, Any],
        text_json: Dict[str, Any],
        vision_config: Optional[Dict[str, Any]] = None,
        mtp_config: Optional[Dict[str, Any]] = None,
    ) -> None:
        def _t_opt(key: str, default=None):
            return text_json[key] if key in text_json else default

        def _tr_opt(key: str, default=None):
            if key in text_json:
                return text_json[key]
            return raw_json[key] if key in raw_json else default

        model_type = str(_tr_opt("model_type") or "inkling2")
        num_physical_layers = int(text_json["num_hidden_layers"])
        local_layer_ids = sorted(int(i) for i in _t_opt("local_layer_ids", []))
        global_layer_ids = sorted(
            set(range(num_physical_layers)) - set(local_layer_ids)
        )
        parsed_loop = _Inkling2TextLoopSchema.model_validate(text_json)
        loop_config = (
            dict(parsed_loop.loop_config)
            if parsed_loop.loop_config is not None
            else None
        )
        n_layers_per_attn_res_block = int(
            _t_opt("n_layers_per_attn_res_block", DEFAULT_N_LAYERS_PER_ATTN_RES_BLOCK)
        )

        schedule = build_inkling2_logical_schedule(
            num_physical_layers=num_physical_layers,
            local_layer_ids=local_layer_ids,
            loop_config=loop_config,
            n_layers_per_attn_res_block=n_layers_per_attn_res_block,
        )
        num_logical_layers = len(schedule)

        # ---- Quantization scheme from hf_quant_config.json (via Inkling2QuantConfig) ----
        nvfp4_layers: List[int] = []
        mxfp8_layers: List[int] = []
        quant_cfg = QuantizationConfig.load_from_ckpt(ckpt_path)
        if (
            quant_cfg is not None
            and quant_cfg.get_method() == Inkling2QuantConfig.get_method()
        ):
            inkling2_quant = cast(Inkling2QuantConfig, quant_cfg)
            config.quant_config = inkling2_quant
            nvfp4_layers = sorted(int(i) for i in inkling2_quant.nvfp4_layers)
            mxfp8_layers = sorted(int(i) for i in inkling2_quant.mxfp8_layers)
        else:
            hf_quant_path = os.path.join(ckpt_path, "hf_quant_config.json")
            if os.path.exists(hf_quant_path):
                with open(hf_quant_path, "r", encoding="utf-8") as reader:
                    hf_quant_json = json.load(reader)
                nvfp4_layers, mxfp8_layers = Inkling2QuantConfig.parse_layer_schemes(
                    hf_quant_json
                )

        # ---- Core ModelConfig geometry ----
        # num_layers tracks LOGICAL layers (48 for both Small and Mini) so C++
        # KV+sconv cache allocates all 48 logical slots.
        config.num_layers = num_logical_layers
        config.hidden_size = int(text_json["hidden_size"])
        config.vocab_size = int(text_json["vocab_size"])
        config.layernorm_eps = float(_t_opt("rms_norm_eps", 1e-6))
        config.tie_word_embeddings = bool(_t_opt("tie_word_embeddings", False))
        config.max_seq_len = int(
            _t_opt("model_max_length", _t_opt("max_position_embeddings", 1048576))
        )

        # ---- Attention geometry (NoPE + relative position bias; SWA-1024 + FULL) ----
        head_num = int(text_json["num_attention_heads"])
        head_num_kv = int(_t_opt("num_key_value_heads", head_num))
        head_dim = int(_t_opt("head_dim", 128))
        sliding_window_size = int(
            _t_opt("sliding_window_size", DEFAULT_SLIDING_WINDOW_SIZE)
        )
        config.attn_config.head_num = head_num
        config.attn_config.kv_head_num = head_num_kv
        config.attn_config.size_per_head = head_dim
        config.attn_config.sliding_window = sliding_window_size
        config.attn_config.use_mla = False
        config.attn_config.q_scaling = 1.0
        config.attn_config.is_causal = True
        config.attn_config.rope_config.style = RopeStyle.No

        # ---- MoE geometry (physical layers only for pricing / EPLB) ----
        config.expert_num = int(text_json["n_routed_experts"])
        config.moe_k = int(text_json["num_experts_per_tok"])
        n_shared_experts = int(_t_opt("n_shared_experts", 0))
        config.n_shared_experts = n_shared_experts
        config.moe_style = 2 if n_shared_experts > 0 else 1
        raw_moe_inter = _t_opt("moe_intermediate_size", None)
        moe_inter_size = int(
            raw_moe_inter
            if raw_moe_inter is not None
            else text_json["intermediate_size"]
        )
        config.moe_inter_size = moe_inter_size
        config.inter_size = n_shared_experts * moe_inter_size
        config.scoring_func = SCORING_FUNC_SIGMOID
        config.has_moe_norm = True
        route_scale = float(_t_opt("route_scale", DEFAULT_ROUTE_SCALE))
        config.routed_scaling_factor = route_scale
        config.moe_n_group = 0
        config.moe_topk_group = 0
        config.moe_layer_index = list(range(num_physical_layers))

        # Keep BF16 unembed.weight verbatim (avoid fp32 upcast).
        config.enable_fp32_lm_head = False

        config.special_tokens.eos_token_id = int(
            _tr_opt("eos_token_id", DEFAULT_EOS_TOKEN_ID)
        )
        config.special_tokens.bos_token_id = int(_tr_opt("bos_token_id", -1))
        config.special_tokens.pad_token_id = int(_tr_opt("pad_token_id", -1))
        raw_dtype = raw_json["dtype"] if "dtype" in raw_json else None
        config.config_dtype = str(
            _t_opt("torch_dtype") or _t_opt("dtype") or raw_dtype or "bfloat16"
        )

        image_token_id = int(_tr_opt("image_token_id", DEFAULT_IMAGE_TOKEN_ID))
        inkling2_config: Dict[str, Any] = {
            "model_type": model_type,
            "num_physical_layers": num_physical_layers,
            "num_logical_layers": num_logical_layers,
            "local_layer_ids": local_layer_ids,
            "global_layer_ids": global_layer_ids,
            "logical_to_physical_schedule": [
                {
                    "logical_idx": step.logical_idx,
                    "physical_idx": step.physical_idx,
                    "pass_idx": step.pass_idx,
                    "loop_layer_idx": step.loop_layer_idx,
                    "is_local": step.is_local,
                    "is_block_boundary": step.is_block_boundary,
                }
                for step in schedule
            ],
            "loop_config": loop_config,
            "d_rel": int(_t_opt("d_rel", DEFAULT_D_REL)),
            "rel_extent": int(_t_opt("rel_extent", DEFAULT_REL_EXTENT)),
            "sliding_window_size": sliding_window_size,
            "swa_head_dim": int(_t_opt("swa_head_dim", head_dim)),
            "swa_num_attention_heads": int(_t_opt("swa_num_attention_heads", head_num)),
            "swa_num_key_value_heads": int(
                _t_opt("swa_num_key_value_heads", head_num_kv)
            ),
            "sconv_kernel_size": int(
                _t_opt("sconv_kernel_size", DEFAULT_SCONV_KERNEL_SIZE)
            ),
            "log_scaling_n_floor": int(
                _t_opt("log_scaling_n_floor", DEFAULT_LOG_SCALING_N_FLOOR)
            ),
            "log_scaling_alpha": float(
                _t_opt("log_scaling_alpha", DEFAULT_LOG_SCALING_ALPHA)
            ),
            "qk_l2_clip_threshold": float(
                _t_opt("qk_l2_clip_threshold", DEFAULT_QK_L2_CLIP_THRESHOLD)
            ),
            "rel_l2_clip_threshold": float(
                _t_opt("rel_l2_clip_threshold", DEFAULT_REL_L2_CLIP_THRESHOLD)
            ),
            "use_value_norm_no_gamma": bool(_t_opt("use_value_norm_no_gamma", True)),
            "n_layers_per_attn_res_block": n_layers_per_attn_res_block,
            "attn_res_normalize_values": bool(
                _t_opt("attn_res_normalize_values", True)
            ),
            "mlp_gate_softcap": float(
                _t_opt("mlp_gate_softcap", DEFAULT_MLP_GATE_SOFTCAP)
            ),
            "mlp_up_softcap": float(_t_opt("mlp_up_softcap", DEFAULT_MLP_UP_SOFTCAP)),
            "moe_intermediate_size": moe_inter_size,
            "route_scale": route_scale,
            "use_gate_bias": bool(_t_opt("use_gate_bias", True)),
            "unpadded_vocab_size": int(
                _t_opt("unpadded_vocab_size", DEFAULT_UNPADDED_VOCAB_SIZE)
            ),
            "final_logit_softcapping": float(
                _t_opt("final_logit_softcapping", DEFAULT_FINAL_LOGIT_SOFTCAPPING)
            ),
            "q_bias": bool(_t_opt("q_bias", False)),
            "o_bias": bool(_t_opt("o_bias", False)),
            "nvfp4_layers": nvfp4_layers,
            "mxfp8_layers": mxfp8_layers,
            "vision_config": vision_config,
            "mtp_config": mtp_config,
            "image_token_id": image_token_id,
        }

        config.inkling2_config = inkling2_config
        config.mm_related_params.config["inkling2_config"] = inkling2_config
        if vision_config is not None:
            config.mm_related_params.config["vision_config"] = vision_config
        if mtp_config is not None:
            config.mm_related_params.config["mtp_config"] = mtp_config

        config.mm_model_config.mm_sep_tokens = [[image_token_id]]
        config.mm_model_config.is_multimodal = bool(
            vision_config
        ) and _has_inkling2_multimodal_mixin(model_type)

        logging.info(
            "Inkling-2 config loaded: type=%s phys_layers=%d logical_layers=%d "
            "hidden=%d heads=%d/%d head_dim=%d experts=%d topk=%d inter=%d "
            "log_floor=%d nvfp4=%d mxfp8=%d multimodal=%s",
            model_type,
            num_physical_layers,
            num_logical_layers,
            config.hidden_size,
            head_num,
            head_num_kv,
            head_dim,
            config.expert_num,
            config.moe_k,
            config.moe_inter_size,
            inkling2_config["log_scaling_n_floor"],
            len(nvfp4_layers),
            len(mxfp8_layers),
            config.mm_model_config.is_multimodal,
        )

    def support_cuda_graph(self) -> bool:
        return True

    def _create_python_model(self):
        from rtp_llm.models_py.model_desc.inkling2.model import Inkling2Model

        self.py_model = Inkling2Model(
            self.model_config,
            self.parallelism_config,
            self.weight,
            max_generate_batch_size=self.max_generate_batch_size,
            fmha_config=self.fmha_config,
            py_hw_kernel_config=self.hw_kernel_config,
            moe_config=self.moe_config,
        )

    @staticmethod
    def get_weight_cls():
        return Inkling2WeightInfo


class Inkling2Loop(Inkling2):
    """Inkling-2-Loop (Mini: 24 physical layers unrolled to 48 logical layers)."""

    @classmethod
    def _create_config(cls, ckpt_path: str) -> ModelConfig:
        config = super()._create_config(ckpt_path)
        inkling_cfg = get_inkling2_config(config)
        if "loop_config" not in inkling_cfg or not inkling_cfg["loop_config"]:
            raise ValueError(
                f"Inkling2Loop config at {ckpt_path} requires a non-empty loop_config"
            )
        return config


register_model("inkling2", Inkling2, ["Inkling2ForConditionalGeneration"])
register_model("inkling2_loop", Inkling2Loop, ["Inkling2LoopForConditionalGeneration"])
