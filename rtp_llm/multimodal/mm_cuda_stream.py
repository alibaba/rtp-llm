"""Private CUDA stream and pinned transfer helpers for multimodal work.

The engine forwards on the legacy default stream (Stream 0). In libcuda, any
legacy-stream submission acquires a context-wide rwlock (wrlock), whereas a
blocking pageable D2H/H2D copy holds that rwlock while spinning on GPU
completion — even when issued on a non-blocking stream. Running multimodal work
on a private non-blocking stream, never attaching it to Stream 0, and staging
cross-device copies through true pinned host memory keeps request threads from
stalling or deadlocking the coordinated engine.
"""

import threading
from contextlib import contextmanager
from typing import Any, Callable, Optional

import torch

_lock = threading.Lock()
_streams = {}


def mm_cuda_stream(device: Optional[Any] = None) -> Optional["torch.cuda.Stream"]:
    if not torch.cuda.is_available():
        return None
    if device is None:
        index = torch.cuda.current_device()
    else:
        index = torch.device(device).index
        if index is None:
            index = torch.cuda.current_device()
    with _lock:
        stream = _streams.get(index)
        if stream is None:
            # torch.cuda.Stream allocates a non-blocking pool stream, so its work
            # never takes part in legacy-stream implicit synchronization.
            stream = torch.cuda.Stream(device=index)
            _streams[index] = stream
        return stream


@contextmanager
def mm_cuda_scope(device: Optional[Any] = None):
    """Make the private stream current without chaining onto legacy Stream 0.

    Yields the private stream, or None when no CUDA runtime is available. If the
    caller already selected a distinct non-default stream, orders the private
    stream after it; never waits on the legacy default stream (which owns the
    engine's in-flight LLM step).
    """
    stream = mm_cuda_stream(device)
    if stream is None:
        yield None
        return
    default = torch.cuda.default_stream(stream.device)
    consumer = torch.cuda.current_stream(stream.device)
    if not isinstance(consumer, torch.cuda.Stream):
        # Tests replace torch.cuda.current_stream with a stand-in; torch.cuda.stream
        # would then restore it on exit and fail. Fall back to the device default.
        consumer = default
    torch.cuda.set_stream(stream)
    try:
        if (
            consumer.cuda_stream != default.cuda_stream
            and consumer.cuda_stream != stream.cuda_stream
        ):
            stream.wait_stream(consumer)
        yield stream
    finally:
        torch.cuda.set_stream(consumer)


def run_on_mm_stream(
    fn: Callable[[], Any], device: Optional[Any] = None, sync: bool = True
) -> Any:
    """Run fn on the private stream, optionally draining it before returning.

    Draining keeps tensors produced here stable for consumers that read them on
    the default stream (CPU copies, feature hashing, model forward).
    """
    with mm_cuda_scope(device) as stream:
        result = fn()
    if stream is not None and sync:
        stream.synchronize()
    return result


def copy_tensor_to_cpu_pinned(
    source: torch.Tensor, device: Optional[Any] = None
) -> torch.Tensor:
    """Copy a CUDA tensor to plain CPU memory via a true pinned staging buffer.

    True pinned memory allows cuMemcpyDtoHAsync_v2 to release libcuda's rwlock
    immediately before waiting in cudaStreamSynchronize, so the copy never blocks
    Stream 0 submissions on the engine thread.
    """
    if source.device.type == "cpu":
        return source
    if source.device.type != "cuda" or not torch.cuda.is_available():
        return source.cpu()
    target_device = source.device if device is None else device

    def _copy() -> torch.Tensor:
        src = source.detach().contiguous()
        pinned = torch.empty(src.shape, dtype=src.dtype, device="cpu", pin_memory=True)
        pinned.copy_(src, non_blocking=False)
        out = torch.empty(src.shape, dtype=src.dtype, device="cpu")
        out.copy_(pinned)
        return out

    return run_on_mm_stream(_copy, device=target_device, sync=True)
