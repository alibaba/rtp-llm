import threading
from enum import Enum
from typing import Any, Callable


class CudaGraphSelectionMode(str, Enum):
    EAGER = "eager"
    DECODE_GRAPH = "decode_graph"
    GENERATION_PREFILL_GRAPH = "generation_prefill_graph"


class GenerationPrefillCudaGraphUnsupportedBackend(RuntimeError):
    """The semantic attention backend cannot run in a generation-prefill CUDA Graph."""


_PRE_CAPTURE_HOOKS_LOCK = threading.Lock()
_PRE_CAPTURE_HOOKS: list[Callable[[], Any]] = []


def register_pre_capture_hook(hook: Callable[[], Any]) -> None:
    """Register a zero-arg callback to run on the capture stream before CUDA graph capture."""
    with _PRE_CAPTURE_HOOKS_LOCK:
        if hook not in _PRE_CAPTURE_HOOKS:
            _PRE_CAPTURE_HOOKS.append(hook)


def run_pre_capture_hooks() -> None:
    """Invoke registered pre-capture hooks in registration order."""
    with _PRE_CAPTURE_HOOKS_LOCK:
        hooks = tuple(_PRE_CAPTURE_HOOKS)
    for hook in hooks:
        hook()
