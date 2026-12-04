import threading
import weakref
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


def _to_hook_ref(hook: Callable[[], Any]) -> Callable[[], Any]:
    if not callable(hook):
        raise TypeError(f"pre-capture hook must be callable, got {type(hook)!r}")
    try:
        return weakref.WeakMethod(hook)
    except TypeError:
        try:
            return weakref.ref(hook)
        except TypeError:
            return lambda h=hook: h


def register_pre_capture_hook(hook: Callable[[], Any]) -> None:
    """Register a zero-arg callback to run on the capture stream before CUDA graph capture."""
    ref = _to_hook_ref(hook)
    with _PRE_CAPTURE_HOOKS_LOCK:
        alive: list[Callable[[], Any]] = []
        present = False
        for existing in _PRE_CAPTURE_HOOKS:
            target = existing()
            if target is not None:
                alive.append(existing)
                if existing == ref or target is hook:
                    present = True
        if not present:
            alive.append(ref)
        _PRE_CAPTURE_HOOKS[:] = alive


def clear_pre_capture_hooks() -> None:
    """Remove all registered pre-capture hooks."""
    with _PRE_CAPTURE_HOOKS_LOCK:
        _PRE_CAPTURE_HOOKS.clear()


def run_pre_capture_hooks() -> None:
    """Invoke registered pre-capture hooks in registration order."""
    with _PRE_CAPTURE_HOOKS_LOCK:
        alive: list[Callable[[], Any]] = []
        hooks: list[Callable[[], Any]] = []
        for ref in _PRE_CAPTURE_HOOKS:
            target = ref()
            if target is not None:
                alive.append(ref)
                hooks.append(target)
        _PRE_CAPTURE_HOOKS[:] = alive
    for hook in hooks:
        hook()
