"""Reuse the capture decision for an eager prefill on the CUDA default stream."""

from contextlib import contextmanager
from threading import local

import torch

# torch.cuda.current_stream uses the same binding, then constructs a Stream.
# -1 selects the calling thread's actual current device. The tuple identifies
# both the device and its stream, even when multiple GPUs use a null handle.
try:
    from torch._C import _cuda_getCurrentStream as _current_stream
except ImportError:
    _current_stream = None


class _PrefillStreamState(local):
    stream = None


_state = _PrefillStreamState()


@contextmanager
def default_eager_prefill(enabled: bool):
    previous = _state.stream
    stream = _current_stream(-1) if enabled and _current_stream is not None else None
    # A nondefault stream can start capturing again inside this forward.
    _state.stream = stream if stream is not None and stream[0] == 0 else None
    try:
        yield
    finally:
        _state.stream = previous


def prefill_stream_is_capturing() -> bool:
    stream = _state.stream
    if stream is not None and _current_stream(-1) == stream:
        return False
    return torch.cuda.is_current_stream_capturing()


def is_default_eager_prefill(device: torch.device) -> bool:
    """Whether the scoped eager stream is still current on this device."""
    stream = _state.stream
    return (
        stream is not None
        and device.type == "cuda"
        and device.index == stream[1]
        and _current_stream(-1) == stream
    )
