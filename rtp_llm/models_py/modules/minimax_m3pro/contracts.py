"""Shape and tensor contracts shared by MiniMax-M3Pro sparse operators."""

import torch

INDEX_HEAD_DIM = 128
INDEX_Q_HEADS = 16
MAIN_Q_HEADS = 128
MAIN_QK_DIM = 256
MAIN_V_DIM = 192
Q_HEADS_PER_INDEX_HEAD = MAIN_Q_HEADS // INDEX_Q_HEADS
SPARSE_BLOCK_SIZE = 16
SPARSE_TOPK = 128


def require_cuda_contiguous_on_device(
    tensor: torch.Tensor, name: str, device: torch.device
) -> None:
    if not tensor.is_cuda or not tensor.is_contiguous() or tensor.device != device:
        raise ValueError(f"{name} must be contiguous CUDA on {device}")


def require_cuda_contiguous_last_dim(tensor: torch.Tensor, name: str) -> None:
    if not tensor.is_cuda or tensor.stride(-1) != 1:
        raise ValueError(f"{name} must be CUDA and contiguous in its last dimension")


def require_e4m3(tensor: torch.Tensor, name: str) -> None:
    if tensor.dtype != torch.float8_e4m3fn:
        raise TypeError(f"{name} must use torch.float8_e4m3fn")
