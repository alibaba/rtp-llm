"""rtp_llm.tpu.worker —— TPU Worker 进程骨架（RPC 服务）。"""

from typing import Any

__all__ = [
    "WorkerServer",
    "RunnerBase",
]


def __getattr__(name: str) -> Any:
    """Lazy-import server exports so engine-side imports stay JAX-free."""
    if name == "WorkerServer":
        from .server import WorkerServer

        return WorkerServer
    if name == "RunnerBase":
        from .server import RunnerBase

        return RunnerBase
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
