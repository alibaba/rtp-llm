import threading
from typing import Any, Dict, Iterable, Optional, Type

from rtp_llm.utils.import_util import (
    LazyModuleRegistry,
    import_optional_internal_source_entrypoint,
)

_renderer_factory: Dict[str, Type[Any]] = {}
_renderer_registry_lock = threading.RLock()
_lazy_renderer_registry = LazyModuleRegistry("renderer")
_renderer_type_to_module = _lazy_renderer_registry.name_to_module
_lazy_renderer_modules = _lazy_renderer_registry.module_paths
_loaded_renderer_modules = _lazy_renderer_registry.loaded_modules
_internal_lazy_renderers_registered = False
_internal_legacy_renderers_loaded = False


def register_renderer(name: str, renderer_type: Any):
    global _renderer_factory
    with _renderer_registry_lock:
        if name in _renderer_factory and _renderer_factory[name] != renderer_type:
            raise Exception(
                f"try register renderer {name} with type {_renderer_factory[name]} and {renderer_type}, confict!"
            )
        _renderer_factory[name] = renderer_type


def register_lazy_renderer(names: Iterable[str], module_path: str) -> None:
    _lazy_renderer_registry.register(names, module_path)


def _import_renderer_module(module_path: str) -> None:
    _lazy_renderer_registry.import_module(module_path)


def _load_internal_lazy_renderers() -> None:
    global _internal_lazy_renderers_registered
    with _renderer_registry_lock:
        if _internal_lazy_renderers_registered:
            return
        import_optional_internal_source_entrypoint("openai_renderers.lazy_register")
        _internal_lazy_renderers_registered = True


def _load_internal_legacy_renderers() -> None:
    global _internal_legacy_renderers_loaded
    with _renderer_registry_lock:
        if _internal_legacy_renderers_loaded:
            return
        import_optional_internal_source_entrypoint("openai_renderers.internal_init")
        _internal_legacy_renderers_loaded = True


def _resolve_model_family(model_type: Optional[str]) -> Optional[str]:
    if not model_type:
        return model_type
    try:
        from rtp_llm.model_factory_register import resolve_model_family
    except ModuleNotFoundError as exc:
        if exc.name in ("rtp_llm.model_factory_register", "rtp_llm"):
            return model_type
        raise
    return resolve_model_family(model_type)


def _should_try_internal_legacy_renderer(renderer_type: str) -> bool:
    try:
        from rtp_llm.model_factory_register import get_lazy_model_module_path
    except ModuleNotFoundError as exc:
        if exc.name in ("rtp_llm.model_factory_register", "rtp_llm"):
            return True
        raise

    model_module_path = get_lazy_model_module_path(renderer_type)
    return model_module_path is None or model_module_path.startswith("internal_source.")


def ensure_renderer_registered(renderer_type: Optional[str]) -> bool:
    if not renderer_type:
        return False

    _load_internal_lazy_renderers()
    candidates = [renderer_type]
    canonical = _resolve_model_family(renderer_type)
    if canonical and canonical != renderer_type:
        candidates.append(canonical)
    with _renderer_registry_lock:
        if any(candidate in _renderer_factory for candidate in candidates):
            return True
    for candidate in candidates:
        module_path = _lazy_renderer_registry.get_module_path(candidate)
        if not module_path and _should_try_internal_legacy_renderer(candidate):
            _load_internal_legacy_renderers()
            with _renderer_registry_lock:
                if any(c in _renderer_factory for c in candidates):
                    return True
            module_path = _lazy_renderer_registry.get_module_path(candidate)
        if module_path:
            _import_renderer_module(module_path)
            with _renderer_registry_lock:
                if any(c in _renderer_factory for c in candidates):
                    return True
    return False


def get_renderer_cls(renderer_type: Optional[str]) -> Optional[Type[Any]]:
    if not renderer_type:
        return None
    ensure_renderer_registered(renderer_type)
    canonical = _resolve_model_family(renderer_type)
    with _renderer_registry_lock:
        cls = _renderer_factory.get(renderer_type)
        if cls is None and canonical:
            cls = _renderer_factory.get(canonical)
        return cls


def ensure_all_renderers_registered() -> None:
    _load_internal_lazy_renderers()
    _lazy_renderer_registry.import_all_modules()
    _load_internal_legacy_renderers()


def _register_builtin_lazy_renderers() -> None:
    register_lazy_renderer(
        ["deepseek_v41", "deepseek_v41_dspark"],
        "rtp_llm.openai.renderers.deepseekv41_renderer",
    )
    register_lazy_renderer(
        ["chatglm4", "chatglm4v"], "rtp_llm.openai.renderers.chatglm4_renderer"
    )
    register_lazy_renderer(
        ["glm4_moe", "glm_5"],
        "rtp_llm.openai.renderers.chatglm45_renderer",
    )
    register_lazy_renderer(
        ["glm47_moe", "glm4_moe_lite"], "rtp_llm.openai.renderers.chatglm47_renderer"
    )
    register_lazy_renderer(
        ["deepseek_vl_v2"], "rtp_llm.openai.renderers.deepseek_vl2_renderer"
    )
    register_lazy_renderer(
        ["deepseek_v31"], "rtp_llm.openai.renderers.deepseekv31_renderer"
    )
    register_lazy_renderer(
        ["deepseek_v32"],
        "rtp_llm.openai.renderers.deepseekv32_renderer",
    )
    register_lazy_renderer(
        ["deepseek_v4"], "rtp_llm.openai.renderers.deepseekv4_renderer"
    )
    register_lazy_renderer(
        ["kimi_k2", "kimi_linear"], "rtp_llm.openai.renderers.kimik2_renderer"
    )
    register_lazy_renderer(["kimi_k25"], "rtp_llm.openai.renderers.kimi_k25_renderer")
    register_lazy_renderer(["llava"], "rtp_llm.openai.renderers.llava_renderer")
    register_lazy_renderer(
        ["qwen3_coder_moe"],
        "rtp_llm.openai.renderers.qwen3_code_renderer",
    )
    register_lazy_renderer(
        [
            "qwen35_moe",
            "qwen35_dense",
            "qwen35_dense_mtp",
            "qwen35_moe_mtp",
            "qwen4_exp",
            "qwen4_exp_mtp",
        ],
        "rtp_llm.openai.renderers.qwen35_renderer",
    )
    register_lazy_renderer(
        ["qwen_agent"], "rtp_llm.openai.renderers.qwen_agent_renderer"
    )
    register_lazy_renderer(
        ["qwen_agent_tool"], "rtp_llm.openai.renderers.qwen_agent_tool_renderer"
    )
    register_lazy_renderer(
        ["qwen", "qwen_7b", "qwen_13b", "qwen_1b8", "qwen_2", "qwen_2_moe"],
        "rtp_llm.openai.renderers.qwen_renderer",
    )
    register_lazy_renderer(
        ["qwen_tool", "qwen_3_tool", "qwen_3", "qwen_3_moe", "qwen3_next"],
        "rtp_llm.openai.renderers.qwen_reasoning_tool_renderer",
    )
    register_lazy_renderer(
        ["qwen_v2_audio"], "rtp_llm.openai.renderers.qwen_v2_audio_renderer"
    )
    register_lazy_renderer(
        [
            "qwen_vl",
            "qwen_vl_1b8",
            "qwen2_vl",
            "qwen2_5_vl",
            "qwen3_vl",
            "qwen3_vl_moe",
        ],
        "rtp_llm.openai.renderers.qwen_vl_renderer",
    )


_register_builtin_lazy_renderers()
_load_internal_lazy_renderers()
