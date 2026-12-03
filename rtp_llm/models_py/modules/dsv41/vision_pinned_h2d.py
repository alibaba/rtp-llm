"""Optional pinned staging for asynchronous CPU RGB uploads.

V41_VISION_PINNED_H2D=1 enables up to eight slots per device. Each slot's
completion event fences its next host write. Concurrent callers that find
all slots held fall back to the normal tensor transfer.
"""

import os
import threading

import torch

_LOCK = threading.Lock()
_POOLS = {}
_MAX_SLOTS = 8
_MIN_CAP = 32 * 1024 * 1024


def pinned_h2d_enabled():
    return os.environ.get("V41_VISION_PINNED_H2D", "0") == "1"


def _free_slot(slots, nbytes):
    """Return a slot marked busy (caller must release it with the copy event)."""
    for slot in slots:
        if (
            not slot["busy"]
            and slot["cap"] >= nbytes
            and (slot["ev"] is None or slot["ev"].query())
        ):
            slot["busy"] = True
            return slot
    if len(slots) < _MAX_SLOTS:
        cap = max(nbytes, _MIN_CAP)
        slot = {
            "buf": torch.empty(cap, dtype=torch.uint8, pin_memory=True),
            "cap": cap,
            "ev": None,
            "busy": True,
        }
        slots.append(slot)
        return slot
    # Pool exhausted: reclaim the oldest idle slot (its DMA is waited out,
    # never overwritten while pending).
    for i, slot in enumerate(slots):
        if not slot["busy"]:
            slots.pop(i)
            if slot["ev"] is not None:
                slot["ev"].synchronize()
            if slot["cap"] < nbytes:
                cap = max(nbytes, _MIN_CAP)
                slot = {
                    "buf": torch.empty(cap, dtype=torch.uint8, pin_memory=True),
                    "cap": cap,
                    "ev": None,
                    "busy": True,
                }
            else:
                slot["busy"] = True
            slots.append(slot)
            return slot
    return None


def pinned_rgb_to_device(rgb, device):
    """Return the GPU copy of a CPU uint8 RGB tensor via pinned async H2D.

    Falls back to the shipped ``rgb.to(device)`` for anything that does not
    match the contiguous-uint8-CPU contract (never silently changes bytes).
    """
    if not (
        pinned_h2d_enabled()
        and isinstance(rgb, torch.Tensor)
        and rgb.device.type == "cpu"
        and rgb.dtype == torch.uint8
        and rgb.is_contiguous()
        and rgb.numel() > 0
    ):
        return rgb.to(device=device)
    device = torch.device(device)
    if device.type != "cuda":
        return rgb.to(device=device)
    nbytes = rgb.numel()
    idx = device.index if device.index is not None else torch.cuda.current_device()
    with _LOCK:
        slots = _POOLS.setdefault(idx, [])
        slot = _free_slot(slots, nbytes)
    if slot is None:
        return rgb.to(device=device)
    try:
        event = torch.cuda.Event()
        view = slot["buf"][:nbytes].view(rgb.shape)
        view.copy_(rgb)
        out = view.to(device=device, non_blocking=True)
        event.record(torch.cuda.current_stream(device))
    except BaseException:
        # Retire the slot if its event cannot fence a submitted H2D. PyTorch's
        # pinned allocator tracks the stream of the non-blocking copy.
        with _LOCK:
            slots[:] = [candidate for candidate in slots if candidate is not slot]
        raise
    with _LOCK:
        slot["ev"] = event
        slot["busy"] = False
    return out
