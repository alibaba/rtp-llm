from enum import Enum
from typing import List

import torch

from rtp_llm.config.py_config_modules import VitConfig
from rtp_llm.models.vision_bert.configuration_mbert import MBertRelConfig
from rtp_llm.multimodal.multimodal_mixin_register import register_multimodal_mixin
from rtp_llm.multimodal.multimodal_mixins.base_multimodal_mixin import (
    BaseMultiModalMixin,
)
from rtp_llm.multimodal.multimodal_mixins.multimodal_common import (
    ImageEmbeddingInterface,
)
from rtp_llm.ops import MultimodalInput
from rtp_llm.utils.base_model_datatypes import VitParameters
from rtp_llm.utils.util import get_config_from_path


class VisionBertEmbedding(ImageEmbeddingInterface):
    # Inputs are ready-to-project feature tensors, so preprocessing only
    # unpacks them before the projection and normalization.
    supports_inline_embedding = True

    def __init__(self, mm_related_params: VitParameters):
        config_json = get_config_from_path(mm_related_params.config["ckpt_path"])
        if config_json is None:
            raise Exception(
                "failed to get config json from path: "
                + mm_related_params.config["ckpt_path"]
            )
        # config
        config: MBertRelConfig = MBertRelConfig.from_dict(config_json)
        self.hidden_size: int = config.hidden_size
        self.vision_seq_len: int = config.vision_seq_len
        if self.vision_seq_len < 2:
            raise Exception("vision seq len not support less than 2 currently")
        self.vision_hidden_size: int = config.vision_hidden_size
        self.vision_embedding_opt = config.vision_embedding_opt
        # network
        self.vision_embedding = torch.nn.Linear(
            self.vision_hidden_size, self.hidden_size
        )
        if not self.vision_embedding_opt:
            raise Exception("not support vision_embedding_opt = false")
        self.LayerNorm = torch.nn.LayerNorm(
            config.hidden_size, eps=config.layer_norm_eps
        )

    @property
    def _data_type(self):
        return self.vision_embedding.weight.dtype

    @property
    def _device(self):
        return self.vision_embedding.weight.device

    @staticmethod
    def preprocess_input(mm_inputs: List[MultimodalInput], vit_config, **kwargs):
        return [mm_input.tensor for mm_input in mm_inputs]

    @torch.inference_mode()
    def embedding(self, data, **kwargs):
        return self._project_images(data, pack_equal_rows=False)

    @torch.inference_mode()
    def batched_embedding(self, data_list, mm_types, **kwargs):
        if (
            getattr(self.embedding, "__func__", None)
            is not VisionBertEmbedding.embedding
        ):
            return super().batched_embedding(data_list, mm_types, **kwargs)
        return [
            self._project_images(data, pack_equal_rows=True)
            for data, _ in zip(data_list, mm_types)
        ]

    def _project_images(self, data, *, pack_equal_rows: bool):
        single = len(data) == 1 and data[0].ndim == 2 and data[0].is_contiguous()
        vision_input = data[0] if single else torch.cat(data, dim=0)
        weight = self.vision_embedding.weight
        vision_input = vision_input.to(
            dtype=weight.dtype, device=weight.device, non_blocking=True
        )
        vision_embedding = self.vision_embedding(vision_input)
        vision_embedding = self.LayerNorm(vision_embedding)
        if single:
            return [vision_embedding], None
        lengths = [tensor.size(0) for tensor in data]
        # The scheduler can retain one tensor for a uniform multi-image request.
        if (
            pack_equal_rows
            and len(lengths) > 1
            and lengths[0] > 0
            and lengths.count(lengths[0]) == len(lengths)
            and vision_embedding.ndim == 2
        ):
            return vision_embedding.unflatten(0, (len(lengths), lengths[0])), None
        return list(vision_embedding.split(lengths)), None


def _load_vision_bert_projector(
    embed: VisionBertEmbedding,
    ckpt_path: str,
    compute_dtype: torch.dtype,
    device: str,
    load_method,
):
    from rtp_llm.models_py.model_loader import NewLoaderConfig, NewModelLoader
    from rtp_llm.models_py.module_base import RtpModelMixin, RtpModule
    from rtp_llm.models_py.read_spec import unwrap_checkpoint_tensor
    from rtp_llm.models_py.registry import is_model_registered, register_model

    if not is_model_registered("vision_bert_vision"):

        class _VisionBertProjectorOwner(RtpModelMixin, RtpModule):
            fastsafetensors_load_isolated = True

            def __init__(self, model_config, load_config):
                super().__init__()
                self.vision_embedding = model_config["vision_embedding"]
                self.LayerNorm = model_config["layer_norm"]
                with torch.no_grad():
                    for module in (self.vision_embedding, self.LayerNorm):
                        for param in module.parameters(recurse=False):
                            if (
                                param.is_floating_point()
                                and param.dtype != load_config.compute_dtype
                            ):
                                param.data = param.data.to(load_config.compute_dtype)

            def checkpoint_weight_name_filter(self):
                return lambda name: name.startswith("vision_embedding.")

            def load_weights(self, weights):
                stream = weights.items() if issubclass(type(weights), dict) else weights

                def mapped():
                    for key, value in stream:
                        name = key.removeprefix("vision_embedding.")
                        if name == "LayerNorm.gamma":
                            name = "LayerNorm.weight"
                        elif name == "LayerNorm.beta":
                            name = "LayerNorm.bias"
                        tensor, _ = unwrap_checkpoint_tensor(value)
                        yield name, tensor

                return super().load_weights(mapped())

        register_model("vision_bert_vision")(_VisionBertProjectorOwner)

    loader = NewModelLoader(
        model_config={
            "model_type": "vision_bert_vision",
            "vision_embedding": embed.vision_embedding,
            "layer_norm": embed.LayerNorm,
        },
        load_config=NewLoaderConfig(
            compute_dtype=compute_dtype,
            device=device,
            load_method=(
                load_method.value
                if issubclass(type(load_method), Enum)
                else load_method
            ),
        ),
        model_path=ckpt_path,
    )
    loader.load()
    return loader


class VisionBertMixin(BaseMultiModalMixin):
    @classmethod
    def from_new_loader(
        cls,
        compute_dtype,
        device,
        mm_related_params,
        load_method,
        vit_config,
        ckpt_path,
    ):
        result = cls.__new__(cls)
        result.compute_dtype = compute_dtype
        result.mm_related_params = mm_related_params
        result.load_method = load_method
        result.vit_config = vit_config
        result.ckpt_path = ckpt_path
        previous = torch.get_default_dtype()
        try:
            torch.set_default_dtype(compute_dtype)
            with torch.device("cpu"):
                embed = VisionBertEmbedding(mm_related_params)
        finally:
            torch.set_default_dtype(previous)
        result.model_weights_loader = _load_vision_bert_projector(
            embed, ckpt_path, compute_dtype, device, load_method
        )
        result.mm_part = embed
        result.mm_related_params.vit_weights = None
        return result

    @classmethod
    def _get_mm_module(cls, mm_related_params: VitParameters, vit_config: VitConfig):
        embed = VisionBertEmbedding(mm_related_params)
        return torch.nn.ModuleList([embed.vision_embedding, embed.LayerNorm])


register_multimodal_mixin("vision_bert", VisionBertMixin)
