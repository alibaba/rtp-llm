import os
from enum import IntEnum

import torch


class DeviceType(IntEnum):
    Cpu = 0
    Cuda = 1
    Yitian = 2
    ArmCpu = 3
    ROCm = 4
    Ppu = 5


def get_device_type() -> DeviceType:
    if torch.cuda.is_available():
        if hasattr(torch.version, "hip") and torch.version.hip is not None:
            return DeviceType.ROCm
        if (
            os.environ.get("PPU_HOME")
            or "ppu" in getattr(torch, "__version__", "").lower()
        ):
            return DeviceType.Ppu
        return DeviceType.Cuda
    return DeviceType.Cpu


def is_cuda() -> bool:
    return get_device_type() == DeviceType.Cuda


def is_hip() -> bool:
    return get_device_type() == DeviceType.ROCm


def is_ppu() -> bool:
    return get_device_type() == DeviceType.Ppu


def default_torch_device(local_rank: int = 0) -> str:
    """Return default PyTorch device string for the active accelerator or CPU."""
    if torch.cuda.is_available():
        return f"cuda:{local_rank}"
    return "cpu"


def normalize_torch_device(device: str) -> str:
    """Downgrade requested CUDA devices to CPU when CUDA runtime is unavailable."""
    if (
        type(device) is str
        and device.startswith("cuda")
        and not torch.cuda.is_available()
    ):
        return "cpu"
    return device


def default_collective_backend() -> str:
    """Select default torch.distributed collective backend for the current host."""
    return "nccl" if torch.cuda.is_available() else "gloo"
