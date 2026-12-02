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
    try:
        from rtp_llm.model_factory_register import resolve_model_family

        canonical = resolve_model_family(name) or name
    except ModuleNotFoundError as exc:
        if exc.name not in ("rtp_llm.model_factory_register", "rtp_llm"):
            raise
        canonical = name
    lookup_name = name if name in _multimodal_mixin_factory else canonical
    if lookup_name not in _multimodal_mixin_factory:
        # Mixins self-register on package import; with lazy model imports the
        # package may not have been pulled in yet, so load it on first miss.
        import rtp_llm.multimodal.multimodal_mixins  # noqa: F401
        lookup_name = name if name in _multimodal_mixin_factory else canonical

    if lookup_name not in _multimodal_mixin_factory:
        raise ValueError(f"Multimodal mixin {name} not found")
    return _multimodal_mixin_factory[lookup_name]
