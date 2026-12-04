"""Model-owned thread-safe workspace holder for FP8/FP4 execution."""

from __future__ import annotations

import threading
from typing import Any, Callable, Optional, TypeVar

import torch

_T = TypeVar("_T")


class MoeWorkspace:
    """Thread-safe lazy workspace holder owned by a model instance."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._impls: dict[Any, Any] = {}
        self._caches: dict[tuple[str, str, Optional[int]], dict[Any, Any]] = {}
        self._graph_buffer_ids: set[int] = set()
        self._retired_graph_buffers: list[Any] = []

    def get_or_create(self, factory: Callable[[], _T], key: Any = None) -> _T:
        """Return or initialize a keyed sub-workspace owned by this model holder."""
        cache_key = factory if key is None else key
        impl = self._impls[cache_key] if cache_key in self._impls else None
        if impl is None:
            with self._lock:
                impl = self._impls[cache_key] if cache_key in self._impls else None
                if impl is None:
                    impl = factory()
                    self._impls[cache_key] = impl
        return impl

    @staticmethod
    def is_graph_context(device: torch.device) -> bool:
        """Return whether ``device`` is capturing or warming up a CUDA graph."""
        from rtp_llm.models_py.utils.cuda_graph_warmup import (
            cuda_graph_warmup_forward_enabled,
            stream_is_capturing,
        )

        if device.type != "cuda" or not torch.cuda.is_available():
            return False
        return bool(stream_is_capturing(device) or cuda_graph_warmup_forward_enabled())

    def _bucket_key(
        self, namespace: str, device: torch.device
    ) -> tuple[tuple[str, str, Optional[int]], bool, bool]:
        from rtp_llm.models_py.utils.cuda_graph_warmup import stream_is_capturing

        capturing = stream_is_capturing(device)
        graph = bool(capturing or self.is_graph_context(device))
        if device.type == "cuda" and torch.cuda.is_available():
            dev_idx = (
                torch.cuda.current_device() if device.index is None else device.index
            )
        else:
            dev_idx = device.index
        return (namespace, device.type, dev_idx), capturing, graph

    def get_or_update(
        self,
        namespace: str,
        device: torch.device,
        key: Any,
        *,
        is_usable: Callable[[Any], bool],
        build: Callable[[Any, bool, bool], Any],
    ) -> Any:
        """Atomically look up, validate, or rebuild a device-shared cache entry."""
        bucket_key, capturing, graph = self._bucket_key(namespace, device)
        with self._lock:
            bucket = self._caches.setdefault(bucket_key, {})
            cached = bucket[key] if key in bucket else None
            if cached is not None and is_usable(cached):
                if graph:
                    self._graph_buffer_ids.add(id(cached))
                return cached
            value = build(cached, capturing, graph)
            if (
                cached is not None
                and cached is not value
                and id(cached) in self._graph_buffer_ids
            ):
                self._graph_buffer_ids.discard(id(cached))
                self._retired_graph_buffers.append(cached)
            if graph:
                self._graph_buffer_ids.add(id(value))
            bucket[key] = value
            return value


_WORKSPACE_INIT_LOCK = threading.Lock()


def workspace_for(config: Any) -> MoeWorkspace:
    """Return or initialize the model-owned ``MoeWorkspace`` attached to ``config``."""
    try:
        holder = config.moe_workspace
    except AttributeError:
        holder = None
    if MoeWorkspace in type(holder).__mro__:
        return holder
    with _WORKSPACE_INIT_LOCK:
        try:
            holder = config.moe_workspace
        except AttributeError:
            holder = None
        if MoeWorkspace in type(holder).__mro__:
            return holder
        workspace = MoeWorkspace()
        config.moe_workspace = workspace
        return workspace
