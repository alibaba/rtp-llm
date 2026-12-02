from typing import Any, Dict, List, Type, Union

_multimodal_mixin_factory: Dict[str, Type[Any]] = {}


def register_multimodal_mixin(name: Union[str, List[str]], multimodal_mixin: Any):
    global _multimodal_mixin_factory
    if isinstance(name, List):
        for n in name:
            register_multimodal_mixin(n, multimodal_mixin)
    else:
        if (
            name in _multimodal_mixin_factory
            and _multimodal_mixin_factory[name] != multimodal_mixin
        ):
            raise Exception(
                f"try register model {name} with type {_multimodal_mixin_factory[name]} and {multimodal_mixin}, confict!"
            )
        _multimodal_mixin_factory[name] = multimodal_mixin


def get_multimodal_mixin_cls(name: str) -> Type[Any]:
    if name not in _multimodal_mixin_factory:
        # Mixins self-register on package import; with lazy model imports the
        # package may not have been pulled in yet, so load it on first miss.
        import rtp_llm.multimodal.multimodal_mixins  # noqa: F401

    if name not in _multimodal_mixin_factory:
        raise ValueError(f"Multimodal mixin {name} not found")
    return _multimodal_mixin_factory[name]


def get_model_multimodal_mixin_cls(model_config) -> Type[Any]:
    if (
        model_config.model_type == "glm_5"
        and getattr(model_config, "_glm_loop_checkpoint", False)
        and "vision_config" in model_config.mm_related_params.config
    ):
        from rtp_llm.multimodal.multimodal_mixins.glm5_3_flash.glm54_vit import (
            Glm54VitMixin,
        )

        return Glm54VitMixin
    return get_multimodal_mixin_cls(model_config.model_type)
