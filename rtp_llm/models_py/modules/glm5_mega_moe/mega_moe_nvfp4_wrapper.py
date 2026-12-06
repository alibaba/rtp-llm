"""FusedMoe wrappers for native NVFP4 MegaMoE and MegaMoE+SE."""

from __future__ import annotations

from typing import Dict

import torch

from rtp_llm.utils.model_weight import W

from .mega_moe_nvfp4 import GLM5MegaMoENVFP4, GLM5MegaMoENVFP4SE
from .mega_moe_se_wrapper import MegaMoeSEWrapper
from .mega_moe_wrapper import MegaMoeWrapper


def _setup_nvfp4_routed_weights(
    mega_moe: GLM5MegaMoENVFP4, weights: Dict[str, torch.Tensor]
) -> None:
    w1 = weights.pop(W.moe_w1)
    s1 = weights.pop(W.moe_s1)
    g1 = weights.pop(W.moe_w1_s2)
    w2 = weights.pop(W.moe_w2)
    s2 = weights.pop(W.moe_s2)
    g2 = weights.pop(W.moe_w2_s2)
    mega_moe.setup_weights_from_nvfp4(w1, s1, g1, w2, s2, g2)
    del w1, s1, g1, w2, s2, g2


class MegaMoeNvfp4Wrapper(MegaMoeWrapper):
    """FusedMoe wrapper around GLM5MegaMoENVFP4."""

    supports_fp8_prepack = False

    def _get_mega_moe_cls(self):
        return GLM5MegaMoENVFP4

    def _setup_routed_weights(self, weights: Dict[str, torch.Tensor]) -> None:
        _setup_nvfp4_routed_weights(self.mega_moe, weights)


class MegaMoeNvfp4SEWrapper(MegaMoeSEWrapper):
    """Consume routed NVFP4 and shared FP8 checkpoint weights independently."""

    supports_fp8_prepack = False

    def _get_mega_moe_cls(self):
        return GLM5MegaMoENVFP4SE

    def _setup_routed_weights(self, weights: Dict[str, torch.Tensor]) -> None:
        _setup_nvfp4_routed_weights(self.mega_moe, weights)


__all__ = ["MegaMoeNvfp4Wrapper", "MegaMoeNvfp4SEWrapper"]
