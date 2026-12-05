"""Opt-in TP2 Head gather and draft argmax using P2P CUDA IPC.

The native gather kernel preserves BF16 bits while expanding to FP32. The native
argmax kernel reduces each rank's BF16 shard locally and exchanges only 8 bytes
per row across NVLink in a 2-slot ping-pong buffer (eager and CUDA-graph safe).
"""

import ctypes
import os
import socket
import threading
from pathlib import Path

import torch
import torch.distributed as dist

from rtp_llm.models_py.utils.device_capability import cached_device_capability


def _tp2_peers_can_access(group, device: torch.device) -> bool:
    if dist.get_world_size(group) != 2:
        return False
    boot_path = Path("/proc/sys/kernel/random/boot_id")
    boot_id = boot_path.read_text().strip() if boot_path.is_file() else ""
    info = (socket.gethostname(), boot_id, os.getuid(), int(device.index))
    peers = [None, None]
    dist.all_gather_object(peers, info, group=group)
    (h0, b0, u0, d0), (h1, b1, u1, d1) = peers
    return (
        (h0, b0, u0) == (h1, b1, u1)
        and d0 != d1
        and 0 <= d0 < torch.cuda.device_count()
        and 0 <= d1 < torch.cuda.device_count()
        and torch.cuda.can_device_access_peer(d0, d1)
        and torch.cuda.can_device_access_peer(d1, d0)
    )


class Qwen4HeadIpcGather:
    max_rows = 32
    buffers = None
    signals = None
    argmax_buffers = None
    argmax_signals = None
    _last_stream = None
    _argmax_last_stream = None

    def __init__(self, group, device, *, max_rows: int = 32):
        from flashinfer.comm import cuda_ipc

        from rtp_llm.ops.compute_ops import rtp_llm_ops

        self.group = group
        self.device = torch.device(device)
        self.rank = dist.get_rank(group)
        self.ops = rtp_llm_ops
        self.max_rows = int(max_rows)
        self._last_stream = None
        self._argmax_last_stream = None
        self._lock = threading.Lock()
        self.closed = False
        assert dist.get_world_size(group) == 2
        with torch.cuda.device(self.device):
            self.signals = cuda_ipc.create_shared_buffer(
                self.ops.head_ipc_meta_size(), group
            )
            self.buffers = cuda_ipc.create_shared_buffer(
                self.max_rows * 124160 * 2, group
            )
            self.argmax_signals = cuda_ipc.create_shared_buffer(
                self.ops.head_ipc_argmax_meta_size(), group
            )
            self.argmax_buffers = cuda_ipc.create_shared_buffer(
                self.ops.head_ipc_argmax_buffer_size(), group
            )
            cuda_ipc.cudart.cudaMemset(
                ctypes.c_void_p(self.signals[self.rank]),
                0,
                self.ops.head_ipc_meta_size(),
            )
            cuda_ipc.cudart.cudaMemset(
                ctypes.c_void_p(self.argmax_signals[self.rank]),
                0,
                self.ops.head_ipc_argmax_meta_size(),
            )
            torch.cuda.synchronize(self.device)
            dist.barrier(group=group)

    def try_gather(self, local):
        if not (
            not self.closed
            and torch.is_tensor(local)
            and local.is_cuda
            and local.device == self.device
            and local.dtype == torch.bfloat16
            and local.ndim == 2
            and 1 <= local.shape[0] <= self.max_rows
            and local.shape[1] == 124160
            and local.is_contiguous()
            and local.data_ptr() % 16 == 0
            and not torch.cuda.is_current_stream_capturing()
        ):
            return None
        stream = torch.cuda.current_stream(self.device)
        with self._lock:
            if self._last_stream is not None and self._last_stream != stream:
                stream.wait_stream(self._last_stream)
            output = self.ops.head_ipc_gather(
                local, self.buffers, self.signals, self.rank
            )
            self._last_stream = stream
        return output

    def try_argmax(self, local, valid_vocab_size: int = 0):
        argmax_buffers = self.argmax_buffers
        argmax_signals = self.argmax_signals
        if not (
            not self.closed
            and argmax_buffers
            and argmax_signals
            and torch.is_tensor(local)
            and local.is_cuda
            and local.device == self.device
            and local.dtype == torch.bfloat16
            and local.ndim == 2
            and 1 <= local.shape[0] <= self.max_rows
            and local.shape[1] == 124160
            and local.is_contiguous()
            and local.data_ptr() % 16 == 0
        ):
            return None
        capturing = torch.cuda.is_current_stream_capturing()
        stream = torch.cuda.current_stream(self.device)
        with self._lock:
            if not capturing:
                last = self._argmax_last_stream
                if last is not None and last != stream:
                    stream.wait_stream(last)
            output = self.ops.head_ipc_argmax(
                local,
                argmax_buffers,
                argmax_signals,
                self.rank,
                int(valid_vocab_size),
            )
            if not capturing:
                self._argmax_last_stream = stream
        return output

    def close(self):
        if self.closed:
            return
        with torch.cuda.device(self.device):
            torch.cuda.synchronize(self.device)
            if dist.is_initialized():
                dist.barrier(group=self.group)
            # Close imported mappings as well as each locally owned allocation.
            if self.buffers:
                self.ops.head_ipc_close(self.buffers, self.rank)
            if self.signals:
                self.ops.head_ipc_close(self.signals, self.rank)
            if self.argmax_buffers:
                self.ops.head_ipc_close(self.argmax_buffers, self.rank)
            if self.argmax_signals:
                self.ops.head_ipc_close(self.argmax_signals, self.rank)
        self.buffers = self.signals = []
        self.argmax_buffers = self.argmax_signals = []
        self.closed = True


def prepare_head_ipc_gather(config, parallelism, head):
    try:
        role_type = parallelism.role_type
    except AttributeError:
        role_type = ""
    role = str(role_type).rsplit(".", 1)[-1]
    try:
        full_fp8 = bool(config._qwen4_full_fp8)
    except AttributeError:
        full_fp8 = False
    if not full_fp8:
        try:
            full_fp8 = bool(config._qwen4_full_fp8_nvfp4)
        except AttributeError:
            full_fp8 = False
    if not (
        role in ("DECODE", "PDFUSION")
        and full_fp8
        and parallelism.tp_size == 2
        and parallelism.dp_size == 1
        and parallelism.local_world_size == 2
        and head is not None
        and tuple(head.weight.shape) == (124160, 2560)
        and head.weight.dtype == torch.float8_e4m3fn
        and head.weight.is_cuda
        and torch.version.hip is None
        and cached_device_capability(head.weight.device) in ((9, 0), (12, 0))
        and torch.cuda.device_count() >= 2
    ):
        return None
    from rtp_llm.models_py.distributed.collective_torch import Group, _get_group

    group = _get_group(Group.TP)
    if not _tp2_peers_can_access(group, head.weight.device):
        return None
    # Unsupported layouts return before any collective. An allocation/IPC error
    # is a startup failure; do not let one rank silently switch implementations.
    return Qwen4HeadIpcGather(group, head.weight.device, max_rows=256)
