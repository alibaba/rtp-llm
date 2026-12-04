"""Inkling-2 / Inkling-2-Loop MTP (DFlash + RNN-Markov DSpark) model & weights."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
from pydantic import BaseModel as PydanticBaseModel
from pydantic import ConfigDict

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.model_factory_register import register_model
from rtp_llm.model_loader.loader import ModelLoader, get_model_loader
from rtp_llm.model_loader.model_weight_info import (
    ModelDeployWeightInfo,
    ModelWeightInfo,
)
from rtp_llm.model_loader.weight_module import AtomicWeight, WeightModule
from rtp_llm.models.base_model import BaseModel
from rtp_llm.models.inkling2.desc import (
    DEFAULT_FINAL_LOGIT_SOFTCAPPING,
    DEFAULT_N_LAYERS_PER_ATTN_RES_BLOCK,
    DEFAULT_UNPADDED_VOCAB_SIZE,
)
from rtp_llm.models.inkling2.kv_cache import (
    DEFAULT_SLIDING_WINDOW_SIZE,
    build_inkling2_logical_schedule,
    configure_inkling2_mtp_kv_cache,
)
from rtp_llm.models.inkling2.weight import INKLING2_W, Inkling2AtomicWeight, sp_kv_0
from rtp_llm.ops import RopeStyle
from rtp_llm.utils.ckpt_file_info import CkptFileInfo
from rtp_llm.utils.database import CkptDatabase
from rtp_llm.utils.model_weight import CkptWeightInfo, W, identity, sp_0, sp_id, sp_neg1
from rtp_llm.utils.util import get_config_from_path


class INKLING2_MTP_W:
    """Canonical ``ModelWeights`` key names for Inkling-2 MTP drafts."""

    fuse_weight = "inkling2.mtp.fuse_weight"
    mask_embed = "inkling2.mtp.mask_embed"
    markov_dflare_norm = "inkling2.mtp.markov_dflare_norm.weight"

    dflare_norm = "mtp_dflare_norm_weight"
    q_proj = "mtp_q_proj_weight"
    k_proj = "mtp_k_proj_weight"
    v_proj = "mtp_v_proj_weight"
    o_proj = "mtp_o_proj_weight"
    q_norm = "mtp_q_norm_weight"
    k_norm = "mtp_k_norm_weight"
    k_proj_ctx = "mtp_k_proj_ctx_weight"
    v_proj_ctx = "mtp_v_proj_ctx_weight"
    k_norm_ctx = "mtp_k_norm_ctx_weight"
    gate_proj = "mtp_gate_proj_weight"
    up_proj = "mtp_up_proj_weight"
    down_proj = "mtp_down_proj_weight"


class _Inkling2MtpRawHFConfig(PydanticBaseModel):
    """Schema for nested top-level HF config sections for MTP."""

    model_config = ConfigDict(extra="allow")
    text_config: Optional[Dict[str, Any]] = None
    mtp_config: Optional[Dict[str, Any]] = None


class _Inkling2MtpTextLoopSchema(PydanticBaseModel):
    """Schema for extracting optional loop_config in MTP text config."""

    model_config = ConfigDict(extra="allow")
    loop_config: Optional[Dict[str, Any]] = None


def get_inkling2_mtp_config(model_config: ModelConfig) -> Dict[str, Any]:
    mm_cfg = model_config.mm_related_params.config
    cfg = model_config.inkling2_mtp_config or (
        mm_cfg["inkling2_mtp_config"] if "inkling2_mtp_config" in mm_cfg else None
    )
    if cfg:
        return cfg
    raise ValueError(
        "ModelConfig does not carry Inkling-2 MTP metadata (`inkling2_mtp_config`)"
    )


def _clamp_target_layer_ids_for_validation(
    raw_ids: List[int],
    num_target_layers: int,
) -> List[int]:
    """Clamp target sentinel IDs (e.g. ``48`` -> ``47``) for engine bounds checks.

    ``Inkling2Model`` restores the true un-clamped list (including sentinel
    ``48 = final_norm output``) directly from ``mtp_config["target_layer_ids"]``.
    """
    if num_target_layers <= 0:
        raise ValueError(f"num_target_layers must be positive, got {num_target_layers}")
    clamped: List[int] = []
    for raw_id in raw_ids:
        lid = min(int(raw_id), num_target_layers - 1)
        if clamped and lid <= clamped[-1]:
            # Preserve strict monotonicity if sentinel clamping hits the last layer.
            candidate = num_target_layers - 1
            if candidate > clamped[-1]:
                lid = candidate
            else:
                raise ValueError(
                    f"target_layer_ids {raw_ids} cannot stay unique after clamping "
                    f"to < {num_target_layers}"
                )
        clamped.append(lid)
    return clamped


class _Inkling2SoftcapDynamicWeight(Inkling2AtomicWeight):
    """Synthesize host/device [softcap, valid_vocab_size] metadata tensor."""

    def __init__(self, softcap: float, valid_vocab_size: int) -> None:
        self._softcap = float(softcap)
        self._valid_vocab_size = int(valid_vocab_size)
        super().__init__(
            name=W.dspark_logit_softcap,
            weights=[],
            process_fun=lambda _: torch.tensor(
                [self._softcap, float(self._valid_vocab_size)], dtype=torch.float64
            ),
            data_type=torch.float64,
            split_func=sp_id,
        )


class Inkling2MtpWeightInfo(ModelDeployWeightInfo):
    """Weight descriptors reading ``mtp.safetensors`` directly for Inkling-2 MTP."""

    def __init__(self, model_config: ModelConfig, *args: Any, **kwargs: Any) -> None:
        super().__init__(model_config, *args, **kwargs)
        self._mtp_cfg = get_inkling2_mtp_config(model_config)
        self._softcap = float(
            self._mtp_cfg["final_logit_softcapping"]
            if "final_logit_softcapping" in self._mtp_cfg
            else 0.0
        )
        raw_vocab = (
            self._mtp_cfg["unpadded_vocab_size"]
            if "unpadded_vocab_size" in self._mtp_cfg
            else None
        )
        self._unpadded_vocab_size = int(raw_vocab or model_config.vocab_size)

    @staticmethod
    def _atomic(
        name: str,
        ckpt_name: str,
        data_type: torch.dtype,
        split_func: Callable[..., torch.Tensor] = sp_id,
    ) -> Inkling2AtomicWeight:
        return Inkling2AtomicWeight(
            name=name,
            weights=[CkptWeightInfo(ckpt_name, identity)],
            process_fun=identity,
            data_type=data_type,
            split_func=split_func,
        )

    def create_dynamic_weights(self):
        dynamic_weights = list(super().create_dynamic_weights() or [])
        dynamic_weights.append(
            _Inkling2SoftcapDynamicWeight(
                softcap=self._softcap,
                valid_vocab_size=self._unpadded_vocab_size,
            )
        )
        return dynamic_weights

    def _get_weight_info(self) -> ModelWeightInfo:
        # embedding / embed_norm / lm_head arrive via speculative_weight_alias_names
        # in serving; declared here so standalone loaders also resolve cleanly.
        global_weights: List[WeightModule] = [
            AtomicWeight(
                W.embedding,
                [CkptWeightInfo("model.llm.embed.weight", identity)],
                identity,
                data_type=torch.bfloat16,
                split_func=sp_neg1,
            ),
            self._atomic(
                INKLING2_W.embed_norm_weight,
                "model.llm.embed_norm.weight",
                torch.bfloat16,
                sp_id,
            ),
            AtomicWeight(
                W.lm_head,
                [CkptWeightInfo("model.llm.unembed.weight", identity)],
                identity,
                data_type=torch.bfloat16,
                split_func=sp_0,
            ),
            self._atomic(
                INKLING2_MTP_W.fuse_weight,
                "fuse_weight",
                torch.bfloat16,
                sp_id,
            ),
            self._atomic(
                INKLING2_MTP_W.mask_embed,
                "mask_embed",
                torch.bfloat16,
                sp_id,
            ),
            self._atomic(
                W.final_ln_gamma,
                "norm.weight",
                torch.bfloat16,
                sp_id,
            ),
            self._atomic(
                INKLING2_MTP_W.markov_dflare_norm,
                "markov_head.dflare_norm.weight",
                torch.bfloat16,
                sp_id,
            ),
            self._atomic(
                W.dspark_markov_w1,
                "markov_head.markov_w1.weight",
                torch.bfloat16,
                sp_id,
            ),
            self._atomic(
                W.dspark_rnn_proj_w,
                "markov_head.rnn_proj.weight",
                torch.bfloat16,
                sp_id,
            ),
            self._atomic(
                W.dspark_rnn_proj_b,
                "markov_head.rnn_proj.bias",
                torch.bfloat16,
                sp_id,
            ),
            self._atomic(
                W.dspark_hidden_out_w,
                "markov_head.hidden_out.weight",
                torch.bfloat16,
                sp_id,
            ),
            self._atomic(
                W.dspark_hidden_out_b,
                "markov_head.hidden_out.bias",
                torch.bfloat16,
                sp_id,
            ),
        ]

        layer_weights: List[List[WeightModule]] = []
        for layer_id in range(self._num_layers):
            prefix = f"layers.{layer_id}"
            attn = f"{prefix}.self_attn"
            mlp = f"{prefix}.mlp"
            layer_weights.append(
                [
                    self._atomic(
                        INKLING2_MTP_W.dflare_norm,
                        f"{prefix}.dflare_norm.weight",
                        torch.bfloat16,
                        sp_id,
                    ),
                    self._atomic(
                        W.pre_ln_gamma,
                        f"{prefix}.input_layernorm.weight",
                        torch.bfloat16,
                        sp_id,
                    ),
                    self._atomic(
                        W.post_ln_gamma,
                        f"{prefix}.post_attention_layernorm.weight",
                        torch.bfloat16,
                        sp_id,
                    ),
                    self._atomic(
                        INKLING2_MTP_W.q_proj,
                        f"{attn}.q_proj.weight",
                        torch.bfloat16,
                        sp_0,
                    ),
                    self._atomic(
                        INKLING2_MTP_W.k_proj,
                        f"{attn}.k_proj.weight",
                        torch.bfloat16,
                        sp_kv_0,
                    ),
                    self._atomic(
                        INKLING2_MTP_W.v_proj,
                        f"{attn}.v_proj.weight",
                        torch.bfloat16,
                        sp_kv_0,
                    ),
                    self._atomic(
                        INKLING2_MTP_W.o_proj,
                        f"{attn}.o_proj.weight",
                        torch.bfloat16,
                        sp_neg1,
                    ),
                    self._atomic(
                        INKLING2_MTP_W.q_norm,
                        f"{attn}.q_norm.weight",
                        torch.bfloat16,
                        sp_id,
                    ),
                    self._atomic(
                        INKLING2_MTP_W.k_norm,
                        f"{attn}.k_norm.weight",
                        torch.bfloat16,
                        sp_id,
                    ),
                    self._atomic(
                        INKLING2_MTP_W.k_proj_ctx,
                        f"{attn}.k_proj_ctx.weight",
                        torch.bfloat16,
                        sp_kv_0,
                    ),
                    self._atomic(
                        INKLING2_MTP_W.v_proj_ctx,
                        f"{attn}.v_proj_ctx.weight",
                        torch.bfloat16,
                        sp_kv_0,
                    ),
                    self._atomic(
                        INKLING2_MTP_W.k_norm_ctx,
                        f"{attn}.k_norm_ctx.weight",
                        torch.bfloat16,
                        sp_id,
                    ),
                    self._atomic(
                        INKLING2_MTP_W.gate_proj,
                        f"{mlp}.gate_proj.weight",
                        torch.bfloat16,
                        sp_0,
                    ),
                    self._atomic(
                        INKLING2_MTP_W.up_proj,
                        f"{mlp}.up_proj.weight",
                        torch.bfloat16,
                        sp_0,
                    ),
                    self._atomic(
                        INKLING2_MTP_W.down_proj,
                        f"{mlp}.down_proj.weight",
                        torch.bfloat16,
                        sp_neg1,
                    ),
                ]
            )
        return ModelWeightInfo(layer_weights=layer_weights, weights=global_weights)


class Inkling2Mtp(BaseModel):
    """Inkling-2 DFlash + RNN-Markov DSpark speculative draft model."""

    _MODEL_TYPE_NAME = "inkling2_mtp"
    _REQUIRE_LOOP = False

    def support_pp(self) -> bool:
        return False

    def support_cuda_graph(self) -> bool:
        return True

    @classmethod
    def _create_config(cls, ckpt_path: str) -> ModelConfig:
        raw = get_config_from_path(ckpt_path)
        if not raw:
            raise ValueError(f"Inkling-2 config.json not found under {ckpt_path}")

        parsed_raw = _Inkling2MtpRawHFConfig.model_validate(raw)
        raw_extra = parsed_raw.model_extra or {}
        if parsed_raw.text_config is not None:
            text = {**raw_extra, **parsed_raw.text_config}
        else:
            text = dict(raw_extra)

        mtp_cfg = parsed_raw.mtp_config
        if not mtp_cfg:
            raise ValueError(
                f"Inkling-2 MTP requires a non-empty `mtp_config` in {ckpt_path}/config.json"
            )

        def _m_opt(key: str, default=None):
            return mtp_cfg[key] if key in mtp_cfg else default

        def _t_opt(key: str, default=None):
            return text[key] if key in text else default

        def _mt_opt(key: str, default=None):
            if key in mtp_cfg:
                return mtp_cfg[key]
            return text[key] if key in text else default

        if str(_m_opt("markov_head_type", "rnn_hidden")) != "rnn_hidden":
            raise ValueError(
                f"Inkling2Mtp requires markov_head_type='rnn_hidden', got {_m_opt('markov_head_type')!r}"
            )
        if bool(_m_opt("q_bias", False)) or bool(_m_opt("o_bias", False)):
            raise ValueError("Inkling2Mtp does not support q_bias or o_bias")

        parsed_loop = _Inkling2MtpTextLoopSchema.model_validate(text)
        loop_cfg = (
            dict(parsed_loop.loop_config)
            if parsed_loop.loop_config is not None
            else None
        )
        if cls._REQUIRE_LOOP and not loop_cfg:
            raise ValueError(
                f"Inkling2LoopMtp config at {ckpt_path} requires a non-empty loop_config"
            )

        target_phys_layers = int(text["num_hidden_layers"])
        target_schedule = build_inkling2_logical_schedule(
            num_physical_layers=int(text["num_hidden_layers"]),
            local_layer_ids=[int(i) for i in _t_opt("local_layer_ids", [])],
            loop_config=loop_cfg,
            n_layers_per_attn_res_block=int(
                _t_opt(
                    "n_layers_per_attn_res_block", DEFAULT_N_LAYERS_PER_ATTN_RES_BLOCK
                )
            ),
        )
        num_target_logical_layers = len(target_schedule)

        raw_target_layer_ids = [int(x) for x in mtp_cfg["target_layer_ids"]]
        if not raw_target_layer_ids:
            raise ValueError("Inkling-2 mtp_config.target_layer_ids must be non-empty")

        vocab_size = int(text["vocab_size"])
        unpadded_vocab_size = int(
            _t_opt("unpadded_vocab_size", DEFAULT_UNPADDED_VOCAB_SIZE or vocab_size)
        )
        final_logit_softcapping = float(
            _t_opt("final_logit_softcapping", DEFAULT_FINAL_LOGIT_SOFTCAPPING)
        )

        config = ModelConfig()
        config.ckpt_path = ckpt_path
        config.model_type = cls._MODEL_TYPE_NAME
        config.is_mtp = True
        config.norm_type = "rmsnorm"
        config.has_post_decoder_layernorm = True
        config.activation_type = "SiGLU"

        num_draft_layers = int(mtp_cfg["num_hidden_layers"])
        hidden_size = int(mtp_cfg["hidden_size"])
        head_num = int(mtp_cfg["num_attention_heads"])
        kv_head_num = int(_m_opt("num_key_value_heads", head_num))
        head_dim = int(_m_opt("head_dim", hidden_size // head_num))
        inter_size = int(mtp_cfg["intermediate_size"])
        sliding_window_size = int(
            _m_opt("sliding_window_size", DEFAULT_SLIDING_WINDOW_SIZE)
        )
        rope_theta = float(_m_opt("rope_theta", 1000000.0))
        block_size = int(_m_opt("block_size", 8))
        markov_rank = int(_m_opt("markov_rank", 256))
        draft_local_ids = sorted(int(i) for i in _m_opt("local_layer_ids", []))

        config.num_layers = num_draft_layers
        config.hidden_size = hidden_size
        config.vocab_size = vocab_size
        config.input_vocab_size = vocab_size
        config.inter_size = inter_size
        config.layernorm_eps = float(_mt_opt("rms_norm_eps", 1e-6))
        max_pos_default = _t_opt("model_max_length", 1048576)
        config.max_seq_len = int(_m_opt("max_position_embeddings", max_pos_default))
        config.tie_word_embeddings = False
        config.enable_fp32_lm_head = False
        config.config_dtype = str(
            _m_opt("torch_dtype") or _t_opt("torch_dtype") or "bfloat16"
        )
        config.moe_style = 0
        config.expert_num = 0
        config.moe_k = 0
        config.moe_layer_index = []

        config.attn_config.head_num = head_num
        config.attn_config.kv_head_num = kv_head_num
        config.attn_config.size_per_head = head_dim
        config.attn_config.sliding_window = sliding_window_size
        config.attn_config.is_causal = False
        config.attn_config.use_mla = False
        config.attn_config.q_scaling = 1.0
        config.attn_config.rope_config.style = RopeStyle.Base
        config.attn_config.rope_config.base = int(rope_theta)
        config.attn_config.rope_config.dim = head_dim

        # DSpark engine metadata. Inkling-2 uses mask_embed (noise token id 0)
        # and samples from gamma query rows excluding slot 0.
        config.dspark_sample_from_anchor = False
        config.dspark_noise_token_id = int(
            mtp_cfg["mask_token_id"] if "mask_token_id" in mtp_cfg else 0
        )
        config.dspark_markov_rank = markov_rank
        config.dspark_target_layer_ids = _clamp_target_layer_ids_for_validation(
            raw_target_layer_ids, num_target_logical_layers
        )

        # Inkling-2 MTP checkpoints store weights in pure BF16 without quantization.
        config.quant_config = None
        config.quantization = ""

        mtp_meta: Dict[str, Any] = {
            "num_layers": num_draft_layers,
            "hidden_size": hidden_size,
            "num_attention_heads": head_num,
            "num_key_value_heads": kv_head_num,
            "head_dim": head_dim,
            "intermediate_size": inter_size,
            "local_layer_ids": draft_local_ids,
            "sliding_window_size": sliding_window_size,
            "rope_theta": rope_theta,
            "block_size": block_size,
            "markov_rank": markov_rank,
            "raw_target_layer_ids": raw_target_layer_ids,
            "num_context_features": len(raw_target_layer_ids),
            "unpadded_vocab_size": unpadded_vocab_size,
            "final_logit_softcapping": final_logit_softcapping,
            "rms_norm_eps": config.layernorm_eps,
        }
        config.inkling2_mtp_config = mtp_meta
        config.mm_related_params.config["inkling2_mtp_config"] = mtp_meta

        logging.info(
            "Inkling-2 MTP config loaded: type=%s layers=%d hidden=%d heads=%d/%d "
            "block_size=%d rank=%d local_layers=%s raw_targets=%s clamped_targets=%s",
            cls._MODEL_TYPE_NAME,
            num_draft_layers,
            hidden_size,
            head_num,
            kv_head_num,
            block_size,
            markov_rank,
            draft_local_ids,
            raw_target_layer_ids,
            config.dspark_target_layer_ids,
        )
        return config

    @staticmethod
    def _apply_kv_cache_config(model_config: ModelConfig, kv_cache_config: Any) -> None:
        configure_inkling2_mtp_kv_cache(model_config, kv_cache_config)

    @classmethod
    def speculative_weight_alias_names(
        cls, target_model: BaseModel, draft_model_config: ModelConfig
    ) -> Tuple[str, ...]:
        """Borrow shared vocab & post-embed norm weights from the target owner."""
        try:
            target_config = target_model.model_config
        except AttributeError as exc:
            raise TypeError(
                "Inkling2Mtp requires an Inkling2/Inkling2Loop target owner, got "
                f"{type(target_model).__name__}"
            ) from exc
        if not target_config.inkling2_config and target_config.model_type not in (
            "inkling2",
            "inkling2_loop",
        ):
            raise TypeError(
                "Inkling2Mtp requires an Inkling2/Inkling2Loop target owner, got "
                f"{type(target_model).__name__}"
            )
        compatible_checks = (
            ("vocab_size", target_config.vocab_size != draft_model_config.vocab_size),
            (
                "hidden_size",
                target_config.hidden_size != draft_model_config.hidden_size,
            ),
            ("data_type", target_config.data_type != draft_model_config.data_type),
            (
                "enable_fp32_lm_head",
                target_config.enable_fp32_lm_head
                != draft_model_config.enable_fp32_lm_head,
            ),
        )
        mismatches = [name for name, differs in compatible_checks if differs]
        if mismatches:
            raise ValueError(
                "Inkling2Mtp cannot alias incompatible target weights: "
                + ", ".join(mismatches)
            )
        return (W.embedding, INKLING2_W.embed_norm_weight, W.lm_head)

    @staticmethod
    def get_weight_cls():
        return Inkling2MtpWeightInfo

    def create_model_loader(self) -> ModelLoader:
        database = CkptDatabase(
            self.model_config.ckpt_path,
            self.model_config.ptuning_path,
            recycle_handles=self.loader_recycle_handles,
        )
        ckpt_path = self.model_config.ckpt_path
        if ckpt_path:
            mtp_path = os.path.join(ckpt_path, "mtp.safetensors")
            if os.path.isfile(mtp_path) and not database._contains(Path(mtp_path)):
                mtp_ckpt = CkptFileInfo(file_name=mtp_path)
                database.pretrain_file_list.append(mtp_ckpt)
                for tname in mtp_ckpt.get_tensor_names():
                    database._tensor_index[tname] = mtp_ckpt

        weights_info: ModelDeployWeightInfo = self.get_weight_cls()(
            moe_strategy=self.moe_config.moe_strategy,
            model_config=self.model_config,
            parallelism_config=self.parallelism_config,
            hw_kernel_config=self.hw_kernel_config,
            kv_cache_config=self.kv_cache_config,
            merge_lora=self.merge_lora,
            load_method=self.load_method,
        )
        misc_weights_info = (
            self.custom_module.get_custom_weight_info() if self.custom_module else []
        )
        return get_model_loader(
            self.model_config,
            weights_info,
            misc_weights_info,
            database,
            load_method=self.load_method,
            force_cpu_load_weights=self.force_cpu_load_weights,
            moe_pure_tp_preshard=self.moe_pure_tp_preshard,
            repeat_layer_weights=self.repeat_layer_weights,
        )

    def _create_python_model(self):
        from rtp_llm.models_py.model_desc.inkling2.mtp_model import Inkling2MtpModel

        self.py_model = Inkling2MtpModel(
            self.model_config,
            self.parallelism_config,
            self.weight,
            max_generate_batch_size=self.max_generate_batch_size,
            fmha_config=self.fmha_config,
            py_hw_kernel_config=self.hw_kernel_config,
        )


class Inkling2LoopMtp(Inkling2Mtp):
    """Inkling-2-Loop (Mini) MTP speculative draft model."""

    _MODEL_TYPE_NAME = "inkling2_loop_mtp"
    _REQUIRE_LOOP = True


register_model("inkling2_mtp", Inkling2Mtp)
register_model("inkling2_loop_mtp", Inkling2LoopMtp)
