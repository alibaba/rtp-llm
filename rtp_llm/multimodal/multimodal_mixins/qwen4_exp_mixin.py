"""Thin Qwen4 adapter over the existing Qwen3.5 vision tower."""

import json
import os
import torch

from rtp_llm.multimodal.multimodal_mixin_register import register_multimodal_mixin
from rtp_llm.multimodal.multimodal_mixins.base_multimodal_mixin import BaseVitWeights
from rtp_llm.multimodal.multimodal_mixins.qwen3_5_moe.qwen3_5_moe_mixin import (
    Qwen3_5MoeImageEmbedding,
    Qwen3_5MoeMixin,
    Qwen3_5MoeVitWeight,
)
from rtp_llm.multimodal.multimodal_mixins.qwen4_exp_processor import (
    assemble_visual_embedding,
    preprocess_qwen4,
)


class Qwen4ExpImageEmbedding(Qwen3_5MoeImageEmbedding):
    # Keep the checkpoint's official fast processor; the shared tower and
    # weight loader are the same as Qwen3.5.
    image_processor_class = None
    _tpu_vit_client = None

    def __init__(self, mm_related_params, *, tpu_vit_client=None):
        self._tpu_vit_client = tpu_vit_client
        if tpu_vit_client is not None:
            from transformers import AutoProcessor

            ckpt_path = mm_related_params.config["ckpt_path"]
            self.mm_processor = AutoProcessor.from_pretrained(ckpt_path)
            cfg_file = os.path.join(ckpt_path, "config.json")
            if os.path.isfile(cfg_file):
                with open(cfg_file, "r", encoding="utf-8") as fh:
                    raw_cfg = json.load(fh)
                vc = raw_cfg.get("vision_config") or {}
                if vc.get("deepstack_visual_indexes"):
                    raise ValueError(
                        "Qwen4 adapter requires the released non-DeepStack vision tower"
                    )
            self.visual = None
            return
        super().__init__(mm_related_params)
        if self.visual.config.to_dict().get("deepstack_visual_indexes"):
            raise ValueError(
                "Qwen4 adapter requires the released non-DeepStack vision tower"
            )

    preprocess_input = staticmethod(preprocess_qwen4)

    @property
    def _data_type(self):
        if self.visual is None:
            return torch.bfloat16
        return self.visual.dtype

    @property
    def _device(self):
        if self.visual is None:
            return torch.device("cpu")
        return self.visual.device

    def close(self) -> None:
        if self._tpu_vit_client is not None:
            self._tpu_vit_client.close()

    def get_preprocess_params(self):
        return {"processor": self.mm_processor}

    def _batched_vision_embedding(self, data_list, **kwargs):
        if self._tpu_vit_client is not None:
            return self._tpu_vit_client.embed_batch(data_list)
        return super()._batched_vision_embedding(data_list, **kwargs)

    @torch.inference_mode()
    def embedding(self, data, **kwargs):
        return self.batched_embedding([data], [None], **kwargs)[0]

    @torch.inference_mode()
    def batched_embedding(self, data_list, mm_types, **kwargs):
        results = self._batched_vision_embedding(
            [(data.pixels, data.grid) for data in data_list], **kwargs
        )
        return [
            assemble_visual_embedding(
                data, features, positions, self.mm_processor, self.text_embedding
            )
            for data, (features, positions) in zip(data_list, results)
        ]


class Qwen4ExpMixin(Qwen3_5MoeMixin):
    def _init_multimodal(self):
        tpu_vit_client = None
        try:
            from rtp_llm.tpu.engine.proxy.vit_tpu_bridge import try_create_vit_client

            ckpt_path = self.ckpt_path or self.mm_related_params.config.get(
                "ckpt_path", ""
            )
            tpu_vit_client = try_create_vit_client(ckpt_path, self.vit_config)
        except ImportError:
            tpu_vit_client = None
        try:
            self.mm_part = Qwen4ExpImageEmbedding(
                self.mm_related_params, tpu_vit_client=tpu_vit_client
            )
        except Exception:
            if tpu_vit_client is not None:
                tpu_vit_client.close()
            raise
        if tpu_vit_client is None:
            self.mm_related_params.vit_weights = Qwen3_5MoeVitWeight(
                {"vit": self.mm_part.visual}
            )
        else:
            # Keep vit_weights non-None with zero vision weights so
            # BaseMultiModalMixin.__init__ still creates mm_mixin_loader and
            # invokes load_mm_weight() to populate text_embedding without
            # loading vision tower tensors onto CPU PyTorch.
            self.mm_related_params.vit_weights = BaseVitWeights({})

    def load_mm_weight(self, ctype, device):
        if self.mm_part._tpu_vit_client is None:
            super().load_mm_weight(ctype, device)
        database = self.mm_mixin_loader.database
        for name in (
            "model.language_model.embed_tokens.weight",
            "model.embed_tokens.weight",
        ):
            if database.has_tensor(name):
                self.mm_part.text_embedding = database.load_tensor(
                    name, data_type=self.compute_dtype
                )[0].cpu()
                break
        else:
            raise ValueError("Qwen4 checkpoint is missing its text embedding weight")

    def close(self) -> None:
        self.mm_part.close()

    @classmethod
    def _get_mm_module(cls, mm_related_params, vit_config):
        return Qwen4ExpImageEmbedding(mm_related_params).visual


register_multimodal_mixin(["qwen4_exp"], Qwen4ExpMixin)
