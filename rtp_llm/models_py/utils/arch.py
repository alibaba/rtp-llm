import functools
from typing import Optional, Tuple, Union

import torch

from rtp_llm.device.device_type import (
    DeviceType,
    get_device_type,
    is_cuda,
    is_hip,
    is_ppu,
)


def _canonical_cuda_device(device_id: Optional[Union[int, torch.device]]) -> int:
    if device_id is None:
        return torch.cuda.current_device()
    if isinstance(device_id, torch.device):
        if device_id.type != "cuda":
            raise ValueError(f"expected a CUDA device, got {device_id}")
        if device_id.index is None:
            return torch.cuda.current_device()
        return device_id.index
    return int(device_id)


@functools.cache
def _get_sm_for_device(device_id: int, get_capability_fn) -> Tuple[int, int]:
    major, minor = get_capability_fn(device_id)
    return major, minor


def is_sm90(device_id: Optional[Union[int, torch.device]] = None) -> bool:
    """SM 9.x Hopper (H100 / H200 / H800 / H20)."""
    if not is_cuda() or _is_explicit_non_cuda_device(device_id):
        return False
    return get_sm(device_id)[0] == 9


def is_sm10x(device_id: Optional[Union[int, torch.device]] = None) -> bool:
    """SM 10.x datacenter Blackwell (B200 / GB200)."""
    if not is_cuda() or _is_explicit_non_cuda_device(device_id):
        return False
    return get_sm(device_id)[0] == 10


def get_num_device_sms() -> int:
    if is_cuda():
        assert torch.cuda.is_available()
        device = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(device)
        return props.multi_processor_count
    else:
        raise NotImplementedError("Only cuda is supported get_num_device_sms yet")


def get_sm(device_id: Optional[Union[int, torch.device]] = None) -> Tuple[int, int]:
    device_id = _canonical_cuda_device(device_id)
    return _get_sm_for_device(device_id, torch.cuda.get_device_capability)


def _is_explicit_non_cuda_device(
    device_id: Optional[Union[int, torch.device]],
) -> bool:
    return isinstance(device_id, torch.device) and device_id.type != "cuda"


def is_sm12x(device_id: Optional[Union[int, torch.device]] = None) -> bool:
    """SM 12.x consumer Blackwell (RTX PRO 5000 / 6000, RTX 5090)."""
    if not is_cuda() or _is_explicit_non_cuda_device(device_id):
        return False
    return get_sm(device_id)[0] == 12


def is_sm120(device_id: Optional[Union[int, torch.device]] = None) -> bool:
    """SM 12.0 consumer Blackwell devices."""
    if not is_cuda() or _is_explicit_non_cuda_device(device_id):
        return False
    return get_sm(device_id) == (12, 0)


def is_blackwell(device_id: Optional[Union[int, torch.device]] = None) -> bool:
    """Blackwell-class: SM 10.x datacenter (B200/GB200) or SM 12.x consumer."""
    if not is_cuda() or _is_explicit_non_cuda_device(device_id):
        return False
    return get_sm(device_id)[0] in (10, 12)


def supports_pdl(device_id: Optional[Union[int, torch.device]] = None) -> bool:
    """Programmatic Dependent Launch (PDL): NVIDIA CUDA SM 9.0+ (Hopper / Blackwell)."""
    if (
        not is_cuda()
        or torch.version.hip is not None
        or _is_explicit_non_cuda_device(device_id)
    ):
        return False
    return get_sm(device_id)[0] >= 9
