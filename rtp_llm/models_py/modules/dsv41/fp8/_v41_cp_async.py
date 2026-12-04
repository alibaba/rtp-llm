"""CUDA stream ordering and storage ownership for eager CP prefill work.

Callbacks must enqueue all their work on the current stream. In particular,
an asynchronous NCCL Work must be waited on that stream before returning (or
raising), so the completion event also covers NCCL's internal stream. This
helper never synchronizes a CUDA event or stream with the CPU.
"""

from dataclasses import dataclass, field
from typing import Callable, Generic, Iterable, TypeVar

import torch


T = TypeVar("T")


def _record_stream(tensors: Iterable[torch.Tensor], stream: torch.cuda.Stream):
    recorded = set()
    for tensor in tensors:
        if not tensor.is_cuda:
            continue
        # Inference-mode views can share storage without keeping a _base.
        while tensor._base is not None:
            tensor = tensor._base
        allocation = (tensor.device, tensor.untyped_storage().data_ptr())
        if allocation not in recorded:
            tensor.record_stream(stream)
            recorded.add(allocation)


def _communication_stream(device):
    # Keep importing the helper independent of attention's backend imports.
    from .attention import _get_cp_comm_stream

    return _get_cp_comm_stream(device)


@dataclass
class Pending(Generic[T]):
    value: T
    event: torch.cuda.Event | None
    device: torch.device | None = None
    output_storage: tuple[torch.Tensor, ...] = ()
    _consumers: set = field(default_factory=set, init=False, repr=False)

    def wait(self) -> T:
        """Make this value usable on the calling stream without blocking CPU."""
        if self.event is not None:
            stream = torch.cuda.current_stream(self.device)
            if stream not in self._consumers:
                stream.wait_event(self.event)
                _record_stream(self.output_storage, stream)
                self._consumers.add(stream)
        return self.value


def launch(
    device,
    fn: Callable[[], T],
    *,
    inputs: Iterable[torch.Tensor] = (),
    outputs: Callable[[T], Iterable[torch.Tensor]],
) -> Pending[T]:
    """Enqueue ``fn`` after current work, retaining its explicit input storage.

    The caller lists existing tensor allocations in inputs and identifies
    returned allocations through outputs. Inputs are recorded before enqueue,
    so a failing callback can release them safely. The callback must join any
    already-enqueued NCCL Work to this stream on its exceptional paths.
    """
    device = torch.device(device)
    if device.type != "cuda":
        return Pending(fn(), None)
    current = torch.cuda.current_stream(device)
    stream = _communication_stream(device)
    stream.wait_stream(current)
    _record_stream(inputs, stream)
    try:
        with torch.cuda.stream(stream):
            value = fn()
            storage = tuple(outputs(value))
            completed = torch.cuda.Event()
            completed.record(stream)
    except BaseException:
        # No Pending can reach forward's cleanup. Order in-place pool/table
        # reuse after the work already submitted, without a CPU wait.
        current.wait_stream(stream)
        raise
    return Pending(value, completed, device, storage)


def launch_tensor(device, fn: Callable[[], torch.Tensor | None], *, inputs=()):
    """Handoff for a single result tensor or an in-place collective."""
    return launch(
        device,
        fn,
        inputs=inputs,
        outputs=lambda tensor: () if tensor is None else (tensor,),
    )
