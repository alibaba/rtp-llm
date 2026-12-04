"""Hy4-flash (hy_v4_flash) multimodal mixin: registration and weight loading."""
import torch
from rtp_llm.model_loader.multimodal_mixin_loader import MultimodalMixinLoader
from rtp_llm.multimodal.multimodal_mixin_register import register_multimodal_mixin
from rtp_llm.multimodal.multimodal_mixins.base_multimodal_mixin import (BaseMultiModalMixin, BaseVitWeights,)
from .hy4flash_processor import Hy4ProcessorConfig
from .hy4flash_vision import Hy4FlashVisionEmbedding
class Hy4FlashVitWeights(BaseVitWeights):
    """Checkpoint prefix ``vit.`` + raw state-dict keys of ``self.mm_part``."""
    def _set_weight_prefix(self):
        self._ckpt_prefix = "vit."
        self._ft_prefix = "self.mm_part."
class Hy4MixinLoader(MultimodalMixinLoader):
    def load_weights(self, device="cpu", data_type=torch.float32):
        return super().load_weights(device=device, data_type=data_type)
class Hy4FlashMixin(BaseMultiModalMixin):
    'Hy4-flash vision integration with the common mixin and scheduler.'
    @classmethod
    def _get_mm_module(cls, mm_related_params, vit_config):
        hy4_config = mm_related_params.config["hy4_config"]
        return Hy4FlashVisionEmbedding(hy4_config["vision_config"], hy4_config["text_config"])
    def _init_multimodal(self):
        hy4_config = self.mm_related_params.config["hy4_config"]
        processor_config = Hy4ProcessorConfig.from_checkpoint(self.ckpt_path, hy4_config["vision_config"],
            hy4_config["text_config"],)
        self.mm_part = Hy4FlashVisionEmbedding(hy4_config["vision_config"], hy4_config["text_config"],
            processor_config,)
        self.mm_related_params.vit_weights = Hy4FlashVitWeights({"vision_model": self.mm_part})
    def create_mm_mixin_loader(self):
        loader = super().create_mm_mixin_loader()
        return Hy4MixinLoader(loader.weights_info, loader.database, loader.load_method)
    def load_mm_weight(self, ctype, device):
        if not self.weights:
            raise RuntimeError(f"No Hy4-flash vision weights loaded from {self.ckpt_path!r}")
        state = self.mm_part.state_dict()
        state = {name: self.weights[name].reshape(tensor.shape).to(device=device, dtype=tensor.dtype)
            for name, tensor in state.items()}
        self.mm_part.load_state_dict(state, strict=True, assign=True)
        self.mm_part.eval().requires_grad_(False)
        self.weights.clear()
register_multimodal_mixin(["hy_v4_flash", "hy_v4_vl", "hy_v4"], Hy4FlashMixin)
