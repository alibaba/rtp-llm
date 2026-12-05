"""PCCL communicator ownership for sparse cross-host RDMA."""

import ctypes
from pathlib import Path

import torch
import torch.distributed as dist


class _UniqueId(ctypes.Structure):
    _fields_ = [("data", ctypes.c_ubyte * 128)]


class PpuMegaCommunicator:
    """Owned by serial model resources, which must outlive captured graphs."""

    def __init__(self, group):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("MegaMoE communicator requires eager initialization")
        paths = list(Path("/usr/local/PPU_SDK/pccl").glob("lib*/libpccl.so"))
        if len(paths) != 1:
            raise RuntimeError(f"Expected one installed PCCL library: {paths}")
        lib = self._lib = ctypes.CDLL(str(paths[0]))
        vp, ci, cp, uid_p = (
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.POINTER(_UniqueId),
        )
        for fn, args, res in (
            (lib.pcclGetUniqueId, [uid_p], ci),
            (lib.pcclCommInitRank, [ctypes.POINTER(vp), ci, _UniqueId, ci], ci),
            (lib.pcclGetErrorString, [ci], cp),
            (lib.pcclCommDestroy, [vp], ci),
        ):
            fn.argtypes, fn.restype = args, res
        self.rank, self.size = dist.get_rank(group), dist.get_world_size(group)
        self.device = torch.cuda.current_device()
        uid = _UniqueId()
        if self.rank == 0:
            self._check(lib.pcclGetUniqueId(ctypes.byref(uid)))
        objs = [bytes(uid)]
        dist.broadcast_object_list(
            objs, src=dist.get_global_rank(group, 0), group=group
        )
        self._comm = vp()
        self._check(
            lib.pcclCommInitRank(
                ctypes.byref(self._comm),
                self.size,
                _UniqueId.from_buffer_copy(objs[0]),
                self.rank,
            )
        )

    def _check(self, result):
        if result:
            raise RuntimeError(self._lib.pcclGetErrorString(result).decode())

    def close(self):
        """Call only after all graphs using this communicator have been destroyed."""
        if self._comm.value is not None:
            torch.cuda.synchronize(self.device)
            self._check(self._lib.pcclCommDestroy(self._comm))
            self._comm = ctypes.c_void_p()
