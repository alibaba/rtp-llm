"""Qwen3 DSpark draft-model registration."""

import copy
import logging
from typing import Any, List

import torch

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.device.device_type import is_hip
from rtp_llm.model_factory_register import register_model
from rtp_llm.model_loader.weight_module import AtomicWeight
from rtp_llm.models.qwen_v3 import QwenV3, QWenV3Weight
from rtp_llm.ops import SpeculativeType
from rtp_llm.utils.model_weight import CkptWeightInfo, W, identity, transpose
from rtp_llm.utils.util import get_config_from_path


def dspark_offset_d2t_to_absolute(ts: List[torch.Tensor]) -> torch.Tensor:
    """Normalize Speculators' offset d2t table to absolute target token ids."""
    offsets = identity(ts).to(torch.int64)
    return offsets + torch.arange(
        offsets.numel(), dtype=offsets.dtype, device=offsets.device
    )


class Qwen3DSparkWeight(QWenV3Weight):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._d2t_path = None
        self._hidden_norm_path = "model.hidden_norm.weight"

    def _process_meta(self, meta_dicts: Any, weight_keys: List[str]):
        super()._process_meta(meta_dicts, weight_keys)
        if "hidden_norm.weight" in weight_keys:
            self._hidden_norm_path = "hidden_norm.weight"
        if "d2t" in weight_keys:
            self._d2t_path = "d2t"
        elif "model.d2t" in weight_keys:
            self._d2t_path = "model.d2t"

    def _get_weight_info(self):
        info = super()._get_weight_info()
        extras = (
            (W.dspark_fc_w, "fc.weight", transpose),
            (W.dspark_hidden_norm_gamma, self._hidden_norm_path, identity),
            (W.dspark_markov_w1, "markov_head.markov_w1.weight", identity),
            (W.dspark_markov_w2, "markov_head.markov_w2.weight", identity),
        )
        info.weights.extend(
            AtomicWeight(name, [CkptWeightInfo(path, identity)], transform)
            for name, path, transform in extras
        )
        if self._d2t_path is not None:
            transform = (
                dspark_offset_d2t_to_absolute if self._d2t_path == "d2t" else identity
            )
            info.weights.append(
                AtomicWeight(
                    W.multi_tokens_predict_d2t_map,
                    [CkptWeightInfo(self._d2t_path, identity)],
                    transform,
                    data_type=torch.int64,
                )
            )
        return info


class Qwen3DSpark(QwenV3):
    _handles_speculative_runtime_config = True

    def support_pp(self) -> bool:
        return False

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
    def configure_speculative_runtime(
        cls,
        sp_config: Any,
        target_model_config: ModelConfig,
        draft_model_config: ModelConfig,
    ) -> None:
        from rtp_llm.model_factory import ModelFactory

        try:
            sp_type = sp_config.type
        except AttributeError:
            sp_type = SpeculativeType.DSPARK
        if sp_type == SpeculativeType.DSPARK:
            try:
                draft_model_config.eplb_config = target_model_config.eplb_config
            except AttributeError:
                pass
            ModelFactory._setup_dspark_configs(
                sp_config, target_model_config, draft_model_config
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
            sp_type = SpeculativeType.DSPARK
        try:
            use_swizzle = hw_kernel_config.use_swizzleA
        except AttributeError:
            use_swizzle = False
        if sp_type == SpeculativeType.DSPARK and is_hip() and use_swizzle:
            # The target's FP8 PTPC path benefits from ROCm swizzle, but the
            # Qwen3 DSpark checkpoint is BF16. hipBLASLt on MI308X has no
            # preshuffled BF16 solution for the draft's 5120x5120 GEMMs.
            adjusted = copy.deepcopy(hw_kernel_config)
            adjusted.use_swizzleA = False
            logging.info(
                "disable ROCm swizzleA for BF16 Qwen3 block-draft propose model"
            )
            return adjusted
        return hw_kernel_config

    @classmethod
    def _create_config(cls, ckpt_path: str) -> ModelConfig:
        dspark = get_config_from_path(ckpt_path)
        assert dspark is not None, f"config.json missing under {ckpt_path}"
        backbone = dspark.get("transformer_layer_config", dspark)
        if not isinstance(backbone, dict):
            raise TypeError("transformer_layer_config must be an object")
        config = cls._create_config_from_json(ckpt_path, backbone)
        config.attn_config.is_causal = False
        config.input_vocab_size = int(backbone["vocab_size"])
        config.vocab_size = int(dspark.get("draft_vocab_size", backbone["vocab_size"]))
        config.dspark_noise_token_id = int(dspark["mask_token_id"])
        target_layer_ids = [int(x) for x in dspark["aux_hidden_state_layer_ids"]]
        if dspark.get("speculators_model_type") == "dspark":
            target_layer_ids = [x - 1 for x in target_layer_ids]
            if any(x < 0 for x in target_layer_ids):
                raise ValueError(
                    "Speculators DSpark aux_hidden_state_layer_ids must be positive"
                )
        config.dspark_target_layer_ids = target_layer_ids
        config.dspark_markov_rank = int(dspark.get("markov_rank", 0) or 0)
        if config.dspark_markov_rank <= 0:
            raise ValueError("Qwen3 DSpark requires markov_rank > 0")
        config.dspark_sample_from_anchor = bool(dspark.get("sample_from_anchor", False))
        lm_head_source = dspark.get("lm_head_source", "checkpoint")
        if lm_head_source not in ("checkpoint", "target"):
            raise ValueError("DSpark lm_head_source must be 'checkpoint' or 'target'")
        config.dspark_share_target_lm_head = lm_head_source == "target"
        return config

    @staticmethod
    def get_weight_cls():
        return Qwen3DSparkWeight

    @classmethod
    def speculative_weight_alias_names(cls, target_model, draft_model_config):
        # TorchSpec trains against the external target head. Other DSpark
        # formats keep their checkpoint head, including reduced-vocab drafts.
        if not draft_model_config.dspark_share_target_lm_head:
            return ()
        target_config = target_model.model_config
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
                "DSpark cannot share incompatible target lm-head: " + details
            )
        # The draft's embedding and final norm are trained checkpoint tensors.
        return (W.lm_head,)

    def _create_python_model(self):
        from rtp_llm.models_py.model_desc.qwen3_dspark_model import Qwen3DSparkModel

        self.py_model = Qwen3DSparkModel(
            self.model_config,
            self.parallelism_config,
            self.weight,
            max_generate_batch_size=self.max_generate_batch_size,
            quant_config=self.model_config.quant_config,
            fmha_config=self.fmha_config,
            py_hw_kernel_config=self.hw_kernel_config,
        )
        return self.py_model


register_model("qwen_3_dspark", Qwen3DSpark, ["Qwen3DSparkForCausalLM"])
