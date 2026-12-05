"""Worker-owned TRTLLM communicator for the qualified small MoE branch only.

Reuse RTP's FlashInfer integration, including completion-at-end for PDL.
Initialize before capture; keep it alive until the worker and its graphs exit.
Attention, other FFNs and serial diagnostic references retain their backend.
"""

import logging
import os

import torch
import torch.distributed as dist

_COMMUNICATORS = {}


def destroy_moe_communicators() -> None:
    for entry in list(_COMMUNICATORS.values()):
        comm = entry[1] if type(entry) is tuple else entry
        if comm is not None:
            comm.destroy()
    _COMMUNICATORS.clear()


def prepare_moe_communicator(device: torch.device, max_decode_rows: int = 128):
    from rtp_llm.models_py.distributed import collective_torch
    from rtp_llm.models_py.distributed.flashinfer_all_reduce import FlashInferAllReduce

    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("MoE communicator must be prepared before graph capture")
    if max_decode_rows not in (64, 128, 256, 512):
        raise ValueError("MoE decode row capacity must be 64, 128, 256, or 512")
    if not collective_torch.custom_all_reduce_enabled():
        logging.getLogger(__name__).info(
            "MoE private custom AR disabled by custom AR switch "
            "(FT_DISABLE_CUSTOM_AR=%r, cli_override=%s)",
            os.getenv("FT_DISABLE_CUSTOM_AR"),
            collective_torch._disable_custom_all_reduce_override,
        )
        return None
    if not dist.is_initialized() or not collective_torch._initialized:
        return None
    try:
        group = collective_torch._get_group(collective_torch.Group.TP)
    except (RuntimeError, ValueError):
        return None
    world_size = dist.get_world_size(group)
    if world_size not in (2, 4, 8):
        return None
    key = (id(group), device.index, max_decode_rows)
    cached = _COMMUNICATORS[key] if key in _COMMUNICATORS else None
    if cached is not None:
        cached_group, cached_comm = cached
        if cached_group is group:
            return cached_comm
        if cached_comm is not None:
            cached_comm.destroy()
        _COMMUNICATORS.pop(key, None)
    comm = FlashInferAllReduce(
        group,
        device,
        single_node=True,
        disable_custom_all_reduce=False,
        h20_max_num_tokens=2 * max_decode_rows,
    )
    if comm.disabled:
        _COMMUNICATORS[key] = (group, None)
        return None
    probe_rows = 2 * max_decode_rows if world_size == 2 else 1
    with torch.cuda.device(device):
        probe = torch.zeros(
            (probe_rows, 2560), device=device, dtype=torch.bfloat16
        )
        if not comm.should_use(probe):
            comm.destroy()
            _COMMUNICATORS[key] = (group, None)
            return None
        comm.all_reduce(probe)  # Initialize/JIT on both ranks before capture.
    _COMMUNICATORS[key] = (group, comm)
    collective_torch.register_destroy_hook(destroy_moe_communicators)
    logging.getLogger(__name__).info(
        "MoE private custom AR ready: backend=FlashInfer/TRTLLM device=%s "
        "tp=%s max_tokens=%s hidden=2560",
        device,
        world_size,
        comm._max_num_tokens,
    )
    return comm
