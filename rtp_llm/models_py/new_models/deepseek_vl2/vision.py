"""Stream the service's SigLIP, projector and image delimiters as one replica."""

from enum import Enum

from rtp_llm.models_py.model_loader import NewLoaderConfig, NewModelLoader
from rtp_llm.models_py.module_base import RtpModelMixin, RtpModule
from rtp_llm.models_py.read_spec import unwrap_checkpoint_tensor
from rtp_llm.models_py.registry import register_model


@register_model("deepseek_vl2_vision")
class DeepSeekVLV2VisionOwner(RtpModelMixin, RtpModule):
    fastsafetensors_load_isolated = True

    def __init__(self, model_config, load_config):
        super().__init__()
        embedding = model_config["embedding"]
        self.vision = embedding.vision
        self.projector = embedding.projector
        if embedding.tile_tag == "2D":
            self.image_newline = embedding.image_newline
            self.view_seperator = embedding.view_seperator
        elif embedding.tile_tag == "1D":
            self.tile_indicators = embedding.tile_indicators
        else:
            raise ValueError(
                f"Unsupported DeepSeek-VL2 tile_tag: {embedding.tile_tag!r}"
            )
        self.to(dtype=load_config.compute_dtype)

    def checkpoint_weight_name_filter(self):
        return lambda name: name.startswith(("vision.", "projector.")) or name in (
            "image_newline",
            "view_seperator",
            "tile_indicators",
        )

    def load_weights(self, weights):
        items = weights.items() if issubclass(type(weights), dict) else weights

        def staged():
            for name, value in items:
                tensor, _ = unwrap_checkpoint_tensor(value)
                # The legacy ViT reader staged floating-point weights through fp16.
                yield name, tensor.half() if tensor.is_floating_point() else tensor

        super().load_weights(staged())


def load_vision(embedding, ckpt_path, compute_dtype, device, load_method):
    resolved_method = (
        load_method.value if issubclass(type(load_method), Enum) else load_method
    )
    model = NewModelLoader(
        model_config={"model_type": "deepseek_vl2_vision", "embedding": embedding},
        model_path=ckpt_path,
        load_config=NewLoaderConfig(
            compute_dtype=compute_dtype,
            device=device,
            load_method=resolved_method,
        ),
    ).load()
    # Module.to may replace standalone parameters on a device transition; the
    # serving interface must use the final copies, including the delimiters.
    embedding.vision = model.vision
    embedding.projector = model.projector
    if "image_newline" in model._parameters:
        embedding.image_newline = model._parameters["image_newline"]
    if "view_seperator" in model._parameters:
        embedding.view_seperator = model._parameters["view_seperator"]
    if "tile_indicators" in model._parameters:
        embedding.tile_indicators = model._parameters["tile_indicators"]
    return embedding
