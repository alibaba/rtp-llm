from contextlib import contextmanager
from contextvars import ContextVar

import torch


def dispose_tensor(x: torch.Tensor):
    """Dispose a tensor by setting it to an empty tensor."""
    x.set_(torch.empty((0,), device=x.device, dtype=x.dtype))


class _PrefillWorkspace:
    """Scratch for sequential kernels on one forward's compute stream."""

    def __init__(self, device, rows):
        self.stream = torch.cuda.current_stream(device)
        self.rows = rows
        self.buffer = None

    def bytes(self, size):
        if self.buffer is None or self.buffer.numel() < size:
            self.buffer = None
            self.buffer = torch.empty(
                size, dtype=torch.uint8, device=self.stream.device
            )
        return self.buffer[:size]


_prefill_workspace = ContextVar("rtp_prefill_workspace", default=None)


@contextmanager
def prefill_workspace_scope(device, rows):
    token = _prefill_workspace.set(_PrefillWorkspace(device, rows))
    try:
        yield
    finally:
        _prefill_workspace.reset(token)


def current_prefill_workspace(device, rows):
    workspace = _prefill_workspace.get()
    if (
        workspace is not None
        and rows == workspace.rows
        and device == workspace.stream.device
        and torch.cuda.current_stream(device) == workspace.stream
        and not torch.cuda.is_current_stream_capturing()
    ):
        return workspace
    return None
