"""Startup-only PCCL workspace preparation for the validated TP4 prefill path."""

import logging
import os

import torch

from rtp_llm.device.device_type import DeviceType, get_device_type
from rtp_llm.models_py.distributed.collective_torch import Group, all_reduce
from rtp_llm.ops import RoleType


def maybe_warmup_ppu_tp_communication(parallelism_config, *, options=None) -> bool:
    """Opt-in before model/KV allocation; exercises the 256KiB BF16 all-reduce path."""
    opts, pc = os.environ if options is None else options, parallelism_config
    val = opts["DSV4_PPU_TP_COMM_WARMUP"] if "DSV4_PPU_TP_COMM_WARMUP" in opts else "0"
    if val != "1":
        return False
    if (
        pc.role_type not in (RoleType.PREFILL, RoleType.PDFUSION)
        or pc.tp_size != 4
        or pc.world_size != 4
        or pc.prefill_cp_config.prefill_cp_size != 1
        or get_device_type() != DeviceType.Ppu
    ):
        return False
    dev = torch.device("cuda", pc.local_rank)
    with torch.cuda.device(dev):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("PPU TP communication warmup must run before capture")
        all_reduce(torch.zeros(128 * 1024, dtype=torch.bfloat16, device=dev), Group.TP)
        torch.cuda.current_stream(dev).synchronize()
    logging.info("[DSV4_PPU_TP_COMM_WARMUP] prepared BF16 workspace on %s", dev)
    return True
