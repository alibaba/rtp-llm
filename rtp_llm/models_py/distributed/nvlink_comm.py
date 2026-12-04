# SPDX-License-Identifier: Apache-2.0
"""Pure-IPC CUDA-Graph-safe NVLink AllReduce and Packed Push-AllGather.

Implements single-node world_size in {2, 4, 8} collectives directly over
static cudaMalloc + cudaIpcMemHandle peer slabs:
  - 1-shot & 2-shot triple-buffered Lamport push AllReduce (bf16/fp16/fp32)
  - Fused 1-shot Lamport push AllReduce [+ Residual Add] + RMSNorm
  - Bit-exact multi-dtype double-buffered Push-AllGather (uniform & variable)
  - Fused single-launch multi-tensor Packed Push-AllGather (up to 8 tensors)

All epoch counters and cross-GPU semaphores reside on device, requiring zero
host synchronization and zero CUDA Graph pointer registration.
"""

from __future__ import annotations

import base64
import ctypes
import logging
import os
import socket
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple, Union

import torch
import torch.distributed as dist

_SUPPORTED_WORLD_SIZES = (2, 4, 8)
_AR_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_AR_NUM_BUFFERS = 3  # Triple-buffered Lamport slots
_AG_NUM_BUFFERS = 2  # Double-buffered AG slots
_TAGGED_AG_RESERVE_BYTES = (
    512 * 1024
)  # Dedicated zero-barrier self-tagged small-AG zone
_MAX_AG_BLOCKS = 128
_SEMAPHORE_BYTES = 128
_MAX_PACKED_TENSORS = 8
_SLAB_ALIGN = 256
_CUDA_IPC_MEM_LAZY_ENABLE_PEER_ACCESS = 1
_CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED = 704

_cached_ops_module: Any = None


class NvlinkCommInitError(RuntimeError):
    """Raised when NVLink pure-IPC communicator setup fails cleanly on any rank."""


class _CudaIpcMemHandle(ctypes.Structure):
    _fields_ = [("reserved", ctypes.c_ubyte * 64)]


def _find_loaded_cudart_paths() -> List[str]:
    """Return resolved paths of libcudart DSOs already mapped in the process."""
    seen: List[str] = []
    try:
        maps_text = Path("/proc/self/maps").read_text()
    except OSError:
        return seen
    for line in maps_text.splitlines():
        if "/libcudart.so" not in line:
            continue
        raw_path = line.rsplit(maxsplit=1)[-1]
        if not raw_path.startswith("/"):
            continue
        try:
            resolved = str(Path(raw_path).resolve())
        except OSError:
            resolved = raw_path
        if resolved not in seen:
            seen.append(resolved)
    return seen


class _CudaRuntime:
    """Minimal ctypes wrapper around libcudart for pure CUDA IPC slab management."""

    def __init__(self) -> None:
        lib = None
        torch_parent = os.path.dirname(os.path.dirname(torch.__file__))
        candidates = (
            *_find_loaded_cudart_paths(),
            os.path.join(
                torch_parent, "nvidia", "cuda_runtime", "lib", "libcudart.so.13"
            ),
            os.path.join(
                torch_parent, "nvidia", "cuda_runtime", "lib", "libcudart.so.12"
            ),
            "libcudart.so.13",
            "libcudart.so.12",
            "libcudart.so",
            "/usr/local/cuda/lib64/libcudart.so",
        )
        last_err: Optional[Exception] = None
        for name in candidates:
            try:
                lib = ctypes.CDLL(name)
                break
            except OSError as exc:
                last_err = exc
        if lib is None:
            raise NvlinkCommInitError(f"Failed to load libcudart: {last_err}")

        self.lib = lib

        self._cudaGetErrorString = lib.cudaGetErrorString
        self._cudaGetErrorString.argtypes = [ctypes.c_int]
        self._cudaGetErrorString.restype = ctypes.c_char_p

        self._cudaGetLastError = lib.cudaGetLastError
        self._cudaGetLastError.argtypes = []
        self._cudaGetLastError.restype = ctypes.c_int

        self._cudaSetDevice = lib.cudaSetDevice
        self._cudaSetDevice.argtypes = [ctypes.c_int]
        self._cudaSetDevice.restype = ctypes.c_int

        self._cudaDeviceCanAccessPeer = lib.cudaDeviceCanAccessPeer
        self._cudaDeviceCanAccessPeer.argtypes = [
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int,
            ctypes.c_int,
        ]
        self._cudaDeviceCanAccessPeer.restype = ctypes.c_int

        self._cudaDeviceEnablePeerAccess = lib.cudaDeviceEnablePeerAccess
        self._cudaDeviceEnablePeerAccess.argtypes = [ctypes.c_int, ctypes.c_uint]
        self._cudaDeviceEnablePeerAccess.restype = ctypes.c_int

        self._cudaMalloc = lib.cudaMalloc
        self._cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
        self._cudaMalloc.restype = ctypes.c_int

        self._cudaFree = lib.cudaFree
        self._cudaFree.argtypes = [ctypes.c_void_p]
        self._cudaFree.restype = ctypes.c_int

        self._cudaMemset = lib.cudaMemset
        self._cudaMemset.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
        self._cudaMemset.restype = ctypes.c_int

        self._cudaIpcGetMemHandle = lib.cudaIpcGetMemHandle
        self._cudaIpcGetMemHandle.argtypes = [
            ctypes.POINTER(_CudaIpcMemHandle),
            ctypes.c_void_p,
        ]
        self._cudaIpcGetMemHandle.restype = ctypes.c_int

        self._cudaIpcOpenMemHandle = lib.cudaIpcOpenMemHandle
        self._cudaIpcOpenMemHandle.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            _CudaIpcMemHandle,
            ctypes.c_uint,
        ]
        self._cudaIpcOpenMemHandle.restype = ctypes.c_int

        self._cudaIpcCloseMemHandle = lib.cudaIpcCloseMemHandle
        self._cudaIpcCloseMemHandle.argtypes = [ctypes.c_void_p]
        self._cudaIpcCloseMemHandle.restype = ctypes.c_int

    def _check(self, status: int, op: str) -> None:
        if status != 0:
            msg = self._cudaGetErrorString(status)
            err_str = msg.decode("utf-8", errors="replace") if msg else f"code {status}"
            raise RuntimeError(f"{op} failed: {err_str} (code={status})")

    def set_device(self, device_index: int) -> None:
        self._check(self._cudaSetDevice(int(device_index)), "cudaSetDevice")

    def can_access_peer(self, device: int, peer: int) -> bool:
        can = ctypes.c_int(0)
        self._check(
            self._cudaDeviceCanAccessPeer(ctypes.byref(can), int(device), int(peer)),
            "cudaDeviceCanAccessPeer",
        )
        return bool(can.value)

    def enable_peer_access(self, peer: int) -> None:
        status = self._cudaDeviceEnablePeerAccess(int(peer), 0)
        if status == _CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED:
            # Clear the thread-local CUDA runtime error so subsequent PyTorch CUDA calls stay clean.
            self._cudaGetLastError()
        elif status != 0:
            self._check(status, f"cudaDeviceEnablePeerAccess({peer})")

    def malloc(self, nbytes: int) -> ctypes.c_void_p:
        ptr = ctypes.c_void_p(0)
        self._check(self._cudaMalloc(ctypes.byref(ptr), int(nbytes)), "cudaMalloc")
        return ptr

    def free(self, ptr: ctypes.c_void_p) -> None:
        self._check(self._cudaFree(ptr), "cudaFree")

    def memset(self, ptr: ctypes.c_void_p, value: int, nbytes: int) -> None:
        self._check(
            self._cudaMemset(ptr, int(value), int(nbytes)),
            "cudaMemset",
        )

    def ipc_get_mem_handle(self, ptr: ctypes.c_void_p) -> bytes:
        handle = _CudaIpcMemHandle()
        self._check(
            self._cudaIpcGetMemHandle(ctypes.byref(handle), ptr),
            "cudaIpcGetMemHandle",
        )
        return bytes(handle.reserved)

    def ipc_open_mem_handle(self, raw_handle: bytes) -> ctypes.c_void_p:
        if len(raw_handle) != 64:
            raise ValueError(f"Expected 64-byte IPC handle, got {len(raw_handle)}")
        handle = _CudaIpcMemHandle()
        ctypes.memmove(ctypes.byref(handle), raw_handle, 64)
        ptr = ctypes.c_void_p(0)
        self._check(
            self._cudaIpcOpenMemHandle(
                ctypes.byref(ptr),
                handle,
                _CUDA_IPC_MEM_LAZY_ENABLE_PEER_ACCESS,
            ),
            "cudaIpcOpenMemHandle",
        )
        return ptr

    def ipc_close_mem_handle(self, ptr: ctypes.c_void_p) -> None:
        self._check(self._cudaIpcCloseMemHandle(ptr), "cudaIpcCloseMemHandle")


def _align_up(value: int, align: int) -> int:
    return ((value + align - 1) // align) * align


def _exchange_state(group: Any, state: Any, tag: str) -> List[Any]:
    """Exchange JSON-serializable host state across all ranks in group."""
    try:
        from rtp_llm.models_py.distributed.collective_utils import exchange_group_state

        return exchange_group_state(group, state, tag)
    except Exception:
        world_size = dist.get_world_size(group)
        gathered: List[Any] = [None] * world_size
        dist.all_gather_object(gathered, state, group=group)
        return gathered


def _load_aot_ops() -> Any:
    """Load nvlink_comm kernels registered in AOT librtp_compute_ops.so."""
    global _cached_ops_module
    if _cached_ops_module is not None:
        return _cached_ops_module

    try:
        from rtp_llm.ops import compute_ops

        _ = (
            compute_ops.nvlink_allreduce_1shot_push,
            compute_ops.nvlink_allreduce_2shot_push,
            compute_ops.nvlink_push_allgather_bytes,
            compute_ops.nvlink_push_allgather_packed,
            compute_ops.nvlink_allreduce_residual_rmsnorm,
        )
    except Exception as exc:
        raise NvlinkCommInitError(
            f"Failed to load AOT nvlink_comm ops from rtp_llm.ops.compute_ops: {exc}"
        ) from exc

    _cached_ops_module = compute_ops
    return compute_ops


class NvlinkCommunicator:
    """Single-node Pure-IPC NVLink communicator for world_size in {2, 4, 8}.

    Manages one static cudaMalloc IPC slab per rank containing:
      1. Triple-buffered Lamport push AllReduce plane (3 * W * ar_slot_bytes)
      2. Double-buffered barrier Push-AllGather plane (2 * ag_slot_bytes)
      3. Cache-line-padded per-CTA cross-GPU Semaphores (128 * 128 B)
    """

    def __init__(
        self,
        group: Any,
        device: Optional[Union[torch.device, int]] = None,
        *,
        ar_max_bytes: int = 8 * 1024 * 1024,
        ag_slot_bytes: int = 8 * 1024 * 1024,
        one_shot_threshold_bytes: int = 256 * 1024,
    ) -> None:
        self._destroyed: bool = True
        if not torch.cuda.is_available() or torch.version.hip is not None:
            raise NvlinkCommInitError("NvlinkCommunicator requires NVIDIA CUDA")

        self.group = group
        self.world_size = dist.get_world_size(group)
        self.rank = dist.get_rank(group)
        if self.world_size not in _SUPPORTED_WORLD_SIZES:
            raise NvlinkCommInitError(
                f"NvlinkCommunicator supports world_size in {_SUPPORTED_WORLD_SIZES}, "
                f"got {self.world_size}"
            )

        if device is None:
            dev_idx = torch.cuda.current_device()
        else:
            try:
                dev_idx = int(device)
            except TypeError:
                dev_idx = (
                    device.index
                    if device.index is not None
                    else torch.cuda.current_device()
                )
        self.device = torch.device("cuda", dev_idx)
        self.device_index = dev_idx

        # Compute aligned slab layout identical across all ranks.
        if self.world_size == 2:
            ar_slot_bytes = _align_up(max(ar_max_bytes, 256 * 1024), _SLAB_ALIGN)
        else:
            # 2-shot push requires 2 * ceil(nbytes / (16 * W)) * 16 <= ar_slot_bytes.
            min_two_shot_slot = 2 * (
                (ar_max_bytes + self.world_size - 1) // self.world_size
            )
            ar_slot_bytes = _align_up(
                max(min_two_shot_slot, one_shot_threshold_bytes, 256 * 1024),
                _SLAB_ALIGN,
            )

        self.ar_slot_bytes = ar_slot_bytes
        self.ar_max_bytes = (
            ar_slot_bytes
            if self.world_size == 2
            else (ar_slot_bytes // 2) * self.world_size
        )
        self.ag_max_bytes = _align_up(max(ag_slot_bytes, 64 * 1024), _SLAB_ALIGN)
        self.ag_slot_bytes = _align_up(
            self.ag_max_bytes + _TAGGED_AG_RESERVE_BYTES, _SLAB_ALIGN
        )
        self.one_shot_threshold_bytes = min(
            one_shot_threshold_bytes, self.ar_slot_bytes
        )

        self._ar_region_bytes = _align_up(
            _AR_NUM_BUFFERS * self.world_size * self.ar_slot_bytes, _SLAB_ALIGN
        )
        self._ag_offset = self._ar_region_bytes
        self._ag_region_bytes = _align_up(
            _AG_NUM_BUFFERS * self.ag_slot_bytes, _SLAB_ALIGN
        )
        self._sem_offset = self._ag_offset + self._ag_region_bytes
        self._sem_region_bytes = _align_up(
            _MAX_AG_BLOCKS * _SEMAPHORE_BYTES, _SLAB_ALIGN
        )
        self._total_slab_bytes = self._sem_offset + self._sem_region_bytes

        self._cudart: Optional[_CudaRuntime] = None
        self._local_slab: Optional[ctypes.c_void_p] = None
        self._opened_slabs: List[ctypes.c_void_p] = []
        self._peer_ar_ptrs: List[int] = []
        self._peer_ag_ptrs: List[int] = []
        self._peer_sem_ptrs: List[int] = []
        self._destroyed = True

        # Load AOT compiled kernels from librtp_compute_ops.so.
        self._ops = _load_aot_ops()

        # Phase 1: Local capability check, slab allocation, zero-fill, IPC export.
        local_error: Optional[str] = None
        handle_b64: Optional[str] = None
        hostname = socket.gethostname()
        try:
            self._cudart = _CudaRuntime()
            self._cudart.set_device(self.device_index)
            self._local_slab = self._cudart.malloc(self._total_slab_bytes)
            self._cudart.memset(self._local_slab, 0, self._total_slab_bytes)
            torch.cuda.synchronize(self.device)
            raw_handle = self._cudart.ipc_get_mem_handle(self._local_slab)
            handle_b64 = base64.b64encode(raw_handle).decode("ascii")
        except Exception as exc:
            local_error = f"{type(exc).__name__}: {exc}"
            self._free_local_slab()

        peers_phase1 = _exchange_state(
            self.group,
            [local_error is None, hostname, self.device_index, handle_b64],
            "nvlink_comm_ipc_export",
        )
        hostnames = {p[1] for p in peers_phase1}
        dev_indices = [p[2] for p in peers_phase1]
        if (
            not all(p[0] for p in peers_phase1)
            or len(hostnames) != 1
            or len(set(dev_indices)) != self.world_size
        ):
            self._free_local_slab()
            raise NvlinkCommInitError(
                "NVLink IPC precheck/export failed across group: "
                f"ok={[p[0] for p in peers_phase1]}, hosts={sorted(hostnames)}, "
                f"devices={dev_indices}"
            )

        # Phase 2: Verify full all-to-all P2P access and open peer IPC handles.
        open_error: Optional[str] = None
        try:
            assert self._cudart is not None and self._local_slab is not None
            for peer_rank, peer_dev in enumerate(dev_indices):
                if peer_rank == self.rank:
                    continue
                if not self._cudart.can_access_peer(self.device_index, peer_dev):
                    raise RuntimeError(
                        f"GPU {self.device_index} cannot P2P-access peer GPU {peer_dev}"
                    )
                self._cudart.enable_peer_access(peer_dev)

            peer_bases: List[int] = []
            for peer_rank, (_, _, _, peer_h_b64) in enumerate(peers_phase1):
                if peer_rank == self.rank:
                    base_ptr = int(self._local_slab.value)
                else:
                    opened_ptr = self._cudart.ipc_open_mem_handle(
                        base64.b64decode(peer_h_b64)
                    )
                    self._opened_slabs.append(opened_ptr)
                    base_ptr = int(opened_ptr.value)
                peer_bases.append(base_ptr)

            self._peer_ar_ptrs = peer_bases
            self._peer_ag_ptrs = [b + self._ag_offset for b in peer_bases]
            self._peer_sem_ptrs = [b + self._sem_offset for b in peer_bases]

            # On-device monotonic epoch counters (independent planes for AR and AG).
            self._ar_epoch = torch.zeros(1, dtype=torch.int64, device=self.device)
            self._ag_epoch = torch.zeros(1, dtype=torch.int64, device=self.device)
            torch.cuda.synchronize(self.device)
        except Exception as exc:
            open_error = f"{type(exc).__name__}: {exc}"

        peers_phase2 = _exchange_state(
            self.group,
            open_error is None,
            "nvlink_comm_ipc_open",
        )
        if not all(peers_phase2):
            self._release_shared()
            raise NvlinkCommInitError(
                f"NVLink IPC peer open failed on at least one rank (local_error={open_error})"
            )

        self._destroyed = False

    def can_all_reduce(self, tensor: torch.Tensor) -> bool:
        if (
            self._destroyed
            or not tensor.is_cuda
            or tensor.device != self.device
            or not tensor.is_contiguous()
            or tensor.dtype not in _AR_DTYPES
        ):
            return False
        nbytes = tensor.numel() * tensor.element_size()
        return 0 < nbytes <= self.ar_max_bytes and (nbytes % 16 == 0)

    def can_all_gather(self, total_bytes: int) -> bool:
        return (not self._destroyed) and 0 < total_bytes <= self.ag_max_bytes

    def all_reduce(
        self,
        tensor: torch.Tensor,
        out: Optional[torch.Tensor] = None,
        algo: str = "auto",
    ) -> torch.Tensor:
        """CUDA-graph-safe NVLink push AllReduce (bf16, fp16, fp32)."""
        if self._destroyed:
            raise RuntimeError("NvlinkCommunicator has been destroyed")
        if tensor.dtype not in _AR_DTYPES:
            raise TypeError(f"all_reduce supports {_AR_DTYPES}, got {tensor.dtype}")
        if out is None:
            out = torch.empty_like(tensor)

        nbytes = tensor.numel() * tensor.element_size()
        if nbytes == 0:
            return out
        if nbytes % 16 != 0:
            raise ValueError(f"all_reduce requires 16B-multiple nbytes, got {nbytes}")
        if nbytes > self.ar_max_bytes:
            raise ValueError(
                f"all_reduce nbytes ({nbytes}) exceeds communicator capacity ({self.ar_max_bytes})"
            )

        src = (
            tensor
            if (tensor.is_contiguous() and tensor.data_ptr() % 16 == 0)
            else tensor.contiguous().clone()
        )
        dst = (
            out
            if (out.is_contiguous() and out.data_ptr() % 16 == 0)
            else torch.empty_like(src)
        )

        if algo == "auto":
            use_two_shot = (
                self.world_size > 2 and nbytes > self.one_shot_threshold_bytes
            ) or (nbytes > self.ar_slot_bytes)
        elif algo == "1shot":
            use_two_shot = False
        elif algo == "2shot":
            use_two_shot = True
        else:
            raise ValueError(
                f"Unknown algo={algo!r}; expected 'auto', '1shot', or '2shot'"
            )

        if use_two_shot:
            self._ops.nvlink_allreduce_2shot_push(
                src,
                dst,
                self._peer_ar_ptrs,
                self._ar_epoch,
                self.rank,
                self.world_size,
                self.ar_slot_bytes,
            )
        else:
            self._ops.nvlink_allreduce_1shot_push(
                src,
                dst,
                self._peer_ar_ptrs,
                self._ar_epoch,
                self.rank,
                self.world_size,
                self.ar_slot_bytes,
            )

        if dst is not out:
            out.copy_(dst)
        return out

    def all_reduce_residual_rmsnorm(
        self,
        tensor: torch.Tensor,
        residual: Optional[torch.Tensor],
        weight: torch.Tensor,
        eps: float = 1e-6,
        *,
        out: Optional[torch.Tensor] = None,
        residual_out: Optional[torch.Tensor] = None,
        weight_offset: float = 0.0,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Fused 1-shot NVLink AllReduce [+ Residual Add] + RMSNorm in ONE kernel."""
        if self._destroyed:
            raise RuntimeError("NvlinkCommunicator has been destroyed")
        if tensor.ndim != 2:
            raise ValueError(
                f"all_reduce_residual_rmsnorm expects 2D [num_tokens, hidden_size], got {tuple(tensor.shape)}"
            )
        if out is None:
            out = torch.empty_like(tensor)
        if residual is not None and residual_out is None:
            residual_out = torch.empty_like(residual)

        src = (
            tensor
            if (tensor.is_contiguous() and tensor.data_ptr() % 16 == 0)
            else tensor.contiguous().clone()
        )
        dst = (
            out
            if (out.is_contiguous() and out.data_ptr() % 16 == 0)
            else torch.empty_like(src)
        )
        w = (
            weight
            if (weight.is_contiguous() and weight.data_ptr() % 16 == 0)
            else weight.contiguous().clone()
        )

        res_in: Optional[torch.Tensor] = None
        res_dst: Optional[torch.Tensor] = None
        if residual is not None:
            res_in = (
                residual
                if (residual.is_contiguous() and residual.data_ptr() % 16 == 0)
                else residual.contiguous().clone()
            )
            assert residual_out is not None
            res_dst = (
                residual_out
                if (residual_out.is_contiguous() and residual_out.data_ptr() % 16 == 0)
                else torch.empty_like(res_in)
            )

        self._ops.nvlink_allreduce_residual_rmsnorm(
            src,
            res_in,
            w,
            dst,
            res_dst,
            float(eps),
            float(weight_offset),
            self._peer_ar_ptrs,
            self._ar_epoch,
            self.rank,
            self.world_size,
            self.ar_slot_bytes,
        )

        if dst is not out:
            out.copy_(dst)
        if residual is not None:
            assert residual_out is not None and res_dst is not None
            if res_dst is not residual_out:
                residual_out.copy_(res_dst)
            return out, residual_out
        return out

    def all_gather(
        self,
        tensor: torch.Tensor,
        out: Optional[torch.Tensor] = None,
        dst_byte_offsets: Optional[Sequence[int]] = None,
    ) -> torch.Tensor:
        """Bit-exact multi-dtype NVLink Push-AllGather (uniform or variable byte offsets)."""
        if self._destroyed:
            raise RuntimeError("NvlinkCommunicator has been destroyed")

        src = tensor if tensor.is_contiguous() else tensor.contiguous()
        offsets_list: List[int] = (
            list(dst_byte_offsets) if dst_byte_offsets is not None else []
        )

        if out is None:
            if offsets_list:
                out = torch.empty(
                    offsets_list[-1], dtype=torch.uint8, device=self.device
                )
            elif src.ndim == 0:
                out = torch.empty(
                    (self.world_size,), dtype=src.dtype, device=self.device
                )
            else:
                out_shape = (self.world_size * src.shape[0], *src.shape[1:])
                out = torch.empty(out_shape, dtype=src.dtype, device=self.device)

        dst = out if out.is_contiguous() else torch.empty_like(out).contiguous()
        self._ops.nvlink_push_allgather_bytes(
            src,
            dst,
            self._peer_ag_ptrs,
            self._peer_sem_ptrs,
            self._ag_epoch,
            offsets_list,
            self.rank,
            self.world_size,
            self.ag_slot_bytes,
        )
        if dst is not out:
            out.copy_(dst)
        return out

    def all_gather_packed(
        self,
        tensors: Sequence[torch.Tensor],
        outs: Optional[Sequence[torch.Tensor]] = None,
    ) -> List[torch.Tensor]:
        """Fused single-launch multi-dtype Push-AllGather for heterogeneous tensor lists."""
        if self._destroyed:
            raise RuntimeError("NvlinkCommunicator has been destroyed")
        if not tensors:
            return []

        if outs is not None and len(outs) != len(tensors):
            raise ValueError(
                f"outs length ({len(outs)}) must match tensors length ({len(tensors)})"
            )

        src_list = [t if t.is_contiguous() else t.contiguous() for t in tensors]
        out_list: List[torch.Tensor] = []
        dst_list: List[torch.Tensor] = []
        for idx, src in enumerate(src_list):
            if outs is not None:
                o = outs[idx]
            elif src.ndim == 0:
                o = torch.empty((self.world_size,), dtype=src.dtype, device=self.device)
            else:
                out_shape = (self.world_size * src.shape[0], *src.shape[1:])
                o = torch.empty(out_shape, dtype=src.dtype, device=self.device)
            out_list.append(o)
            dst_list.append(
                o if o.is_contiguous() else torch.empty_like(o).contiguous()
            )

        # Chunk into batches of at most _MAX_PACKED_TENSORS (8).
        for start in range(0, len(src_list), _MAX_PACKED_TENSORS):
            end = min(start + _MAX_PACKED_TENSORS, len(src_list))
            self._ops.nvlink_push_allgather_packed(
                src_list[start:end],
                dst_list[start:end],
                self._peer_ag_ptrs,
                self._peer_sem_ptrs,
                self._ag_epoch,
                self.rank,
                self.world_size,
                self.ag_slot_bytes,
            )

        for dst, o in zip(dst_list, out_list):
            if dst is not o:
                o.copy_(dst)
        return out_list

    def _close_remote_mappings(self) -> bool:
        closed = True
        pending: List[ctypes.c_void_p] = []
        if self._cudart is not None:
            for ptr in self._opened_slabs:
                try:
                    self._cudart.ipc_close_mem_handle(ptr)
                except Exception:
                    closed = False
                    pending.append(ptr)
                    logging.exception("Failed to close remote NVLink IPC mapping")
        self._opened_slabs = pending
        return closed

    def _free_local_slab(self) -> None:
        if self._local_slab is not None and self._cudart is not None:
            try:
                self._cudart.free(self._local_slab)
                self._local_slab = None
            except Exception:
                logging.exception("Failed to free local NVLink IPC slab")

    def _release_shared(self) -> None:
        """Two-phase CUDA IPC teardown: every importer closes before any exporter frees."""
        closed = self._close_remote_mappings()
        peers_closed = _exchange_state(self.group, closed, "nvlink_comm_ipc_close")
        if all(peers_closed):
            self._free_local_slab()
        else:
            logging.error(
                "Retaining local NVLink IPC slab: a peer rank failed to close mappings"
            )

    def destroy(self) -> None:
        if self._destroyed:
            return
        self._destroyed = True
        try:
            torch.cuda.synchronize(self.device)
            if dist.is_initialized():
                dist.barrier(group=self.group)
                self._release_shared()
                dist.barrier(group=self.group)
            else:
                if self._close_remote_mappings():
                    self._free_local_slab()
        finally:
            self._peer_ar_ptrs = []
            self._peer_ag_ptrs = []
            self._peer_sem_ptrs = []

    def __del__(self) -> None:
        if not self._destroyed:
            try:
                if self._close_remote_mappings():
                    self._free_local_slab()
            except Exception:
                pass
            self._destroyed = True


__all__ = [
    "NvlinkCommInitError",
    "NvlinkCommunicator",
]
