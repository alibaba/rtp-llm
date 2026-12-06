"""Hy4-flash (hy_v4_flash) multimodal mixin: registration and weight loading.

Mirrors the DeepSeek V4.1 mixin (deepseek_v41/deepseek_v41_mixin.py) against
the Hy4-flash checkpoint layout (transformers PR #50903 @ c2ec850,
modeling_hy_v4_vl.py / modeling_hy_v4_flash.py):

- The checkpoint stores the vision tower under TOP-LEVEL ``vit.*`` keys (a
  sibling of ``model.*`` and ``lm_head.*``, 441 BF16 tensors across 20
  shards), so ``Hy4FlashVitWeights`` sets ``_ckpt_prefix = "vit."`` and the
  module tree under ``self.mm_part`` names its submodules exactly as the
  sub-keys under ``vit.`` (embeddings / layers.N / perceive) — checkpoint
  key == "vit." + state_dict key, with no rename hook.
- All 441 tensors are BF16 even in the FP8 checkpoint; tensors load through
  the fp32-safe ``Hy4MixinLoader`` (data_type torch.float32, the
  V41MixinLoader pattern) and are cast back per-parameter in
  ``load_mm_weight`` so the merger RMSNorm weight keeps its float32 module
  dtype while everything else lands in the module (compute) dtype.

Discovery is import-driven: ``get_multimodal_mixin_cls`` imports
``rtp_llm.multimodal.multimodal_mixins`` once on a lookup miss, so the
one-line import wiring must be added to that package's ``__init__.py``
(outside this module's write set — see the package ``__init__.py`` note).
"""

import torch

from rtp_llm.model_loader.multimodal_mixin_loader import MultimodalMixinLoader
from rtp_llm.multimodal.multimodal_mixin_register import register_multimodal_mixin
from rtp_llm.multimodal.multimodal_mixins.base_multimodal_mixin import (
    BaseMultiModalMixin,
    BaseVitWeights,
)

from .hy4flash_processor import Hy4ProcessorConfig
from .hy4flash_vision import Hy4FlashVisionEmbedding


class Hy4FlashVitWeights(BaseVitWeights):
    """Checkpoint prefix ``vit.`` + raw state-dict keys of ``self.mm_part``."""

    def _set_weight_prefix(self):
        self._ckpt_prefix = "vit."
        self._ft_prefix = "self.mm_part."


class Hy4MixinLoader(MultimodalMixinLoader):
    def load_weights(self, device="cpu", data_type=torch.float32):
        # The merger RMSNorm weight must not round through FP16/BF16; load
        # everything at FP32 and cast per-parameter in load_mm_weight.
        return super().load_weights(device=device, data_type=data_type)


class Hy4FlashMixin(BaseMultiModalMixin):
    """Hy4-flash vision integration with the common mixin and scheduler.

    ``mm_related_params.config["hy4_config"]`` (stashed by
    rtp_llm/models/hy4flash/desc.py) carries ``vision_config``,
    ``text_config`` and ``dfly``; the vision tower geometry comes from
    ``vision_config`` and the multimodal token ids from ``text_config`` (the
    merged top-level config.json dict). Served preprocessing numbers are
    overlaid from the checkpoint's processor_config.json.
    """

    @classmethod
    def _get_mm_module(cls, mm_related_params, vit_config):
        hy4_config = mm_related_params.config["hy4_config"]
        return Hy4FlashVisionEmbedding(
            hy4_config["vision_config"], hy4_config["text_config"]
        )

    def _init_multimodal(self):
        hy4_config = self.mm_related_params.config["hy4_config"]
        processor_config = Hy4ProcessorConfig.from_checkpoint(
            self.ckpt_path,
            hy4_config["vision_config"],
            hy4_config["text_config"],
        )
        self.mm_part = Hy4FlashVisionEmbedding(
            hy4_config["vision_config"],
            hy4_config["text_config"],
            processor_config,
        )
        # Single-entry vit_part dict: weight_names are the raw state_dict
        # keys, so checkpoint key == "vit." + weight name.
        self.mm_related_params.vit_weights = Hy4FlashVitWeights(
            {"vision_model": self.mm_part}
        )

    def create_mm_mixin_loader(self):
        loader = super().create_mm_mixin_loader()
        return Hy4MixinLoader(loader.weights_info, loader.database, loader.load_method)

    def load_mm_weight(self, ctype, device):
        if not self.weights:
            raise RuntimeError(
                f"No Hy4-flash vision weights loaded from {self.ckpt_path!r}"
            )
        state = self.mm_part.state_dict()
        state = {
            name: self.weights[name]
            .reshape(tensor.shape)
            .to(device=device, dtype=tensor.dtype)
            for name, tensor in state.items()
        }
        self.mm_part.load_state_dict(state, strict=True, assign=True)
        self.mm_part.eval().requires_grad_(False)
        self.weights.clear()


# Register under the exact register_model / model_config.model_type strings
# (rtp_llm/models/hy4flash/desc.py); NOT the HF architecture names.
register_multimodal_mixin(["hy_v4_flash", "hy_v4_vl", "hy_v4"], Hy4FlashMixin)
