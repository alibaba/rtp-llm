"""Opt-in sparse GPU-initiated RDMA transport for TP1 EP32 MegaMoE."""

import ctypes as C
import os
from importlib.util import find_spec
from pathlib import Path

import torch
import triton

from rtp_llm.models_py.kernels.ppu.moe.ppu_mega_sparse_kernels import (
    pack_return,
    pack_sparse,
    unpack_return,
    unpack_sparse,
)
from rtp_llm.models_py.modules.dsv4.ppu.moe.ppu_mega_collective import (
    PpuMegaCommunicator,
)


def _transport_library(name):
    pkg = find_spec("deep_gemm_mega")
    if pkg is None or pkg.origin is None:
        raise RuntimeError("Sparse LargeEP requires the deep-gemm-mega wheel")
    lib = Path(pkg.origin).parent / "lib" / name
    if not lib.is_file():
        raise RuntimeError(f"Missing {lib}; rebuild the LargeEP deep-gemm-mega wheel")
    return C.CDLL(str(lib))


class Allocation:
    def __init__(self, lib, words):
        self.lib, self.pointer = lib, C.c_void_p()
        lib.pcclMemAlloc.argtypes = [C.POINTER(C.c_void_p), C.c_size_t]
        lib.pcclMemFree.argtypes = [C.c_void_p]
        rc = lib.pcclMemAlloc(C.byref(self.pointer), words * 4)
        if rc:
            raise RuntimeError(f"pcclMemAlloc failed: {rc}")
        self.__cuda_array_interface__ = {
            "shape": (words,),
            "strides": None,
            "typestr": "<i4",
            "data": (self.pointer.value, False),
            "version": 3,
            "stream": torch.cuda.current_stream().cuda_stream or 1,
        }
        self.tensor = torch.as_tensor(self, device="cuda")
        self.tensor.zero_()


class _BaseExchange:
    LIB = ""

    def __init__(self, comm, capacity, row_bytes):
        self.comm, self.stride = comm, 16 + capacity * row_bytes
        words = self.stride // 4 * comm.size
        self.tx, self.rx = Allocation(comm._lib, words), Allocation(comm._lib, words)
        self.native, self.handle = _transport_library(self.LIB), C.c_void_p()
        create_fn, self._begin_fn, self._finish_fn, destroy_fn = self._fns()
        vp, sz, ci = C.c_void_p, C.c_size_t, C.c_int
        create_fn.argtypes = [vp, vp, vp, sz, sz, ci, ci, C.POINTER(vp)]
        for fn in (self._begin_fn, self._finish_fn):
            if fn is not None:
                fn.argtypes = [vp, vp]
        destroy_fn.argtypes, self._destroy_fn = [vp], destroy_fn
        self.check(
            create_fn(
                comm._comm,
                self.tx.tensor.data_ptr(),
                self.rx.tensor.data_ptr(),
                self.stride,
                row_bytes,
                comm.rank,
                comm.size,
                C.byref(self.handle),
            )
        )

    @staticmethod
    def check(result):
        if result:
            raise RuntimeError(f"Sparse GIN failure: {result}")

    def begin(self):
        self.check(self._begin_fn(self.handle, torch.cuda.current_stream().cuda_stream))

    def finish(self):
        if self._finish_fn is not None:
            self.check(
                self._finish_fn(self.handle, torch.cuda.current_stream().cuda_stream)
            )

    def close(self):
        if not self.handle.value:
            return
        self.check(self._destroy_fn(self.handle))
        self.handle = C.c_void_p()
        del self.tx.tensor, self.rx.tensor
        self.comm._check(self.comm._lib.pcclMemFree(self.tx.pointer))
        self.comm._check(self.comm._lib.pcclMemFree(self.rx.pointer))


class Exchange(_BaseExchange):
    LIB = "libsparse_gin.so"

    def _fns(self):
        n = self.native
        return (
            n.sparse_gin_create,
            n.sparse_gin_begin,
            n.sparse_gin_finish,
            n.sparse_gin_destroy,
        )


class SignalExchange(_BaseExchange):
    """Only for serial, paired dispatch/return; close is collective across peers."""

    LIB = "libsignal_gin.so"

    def _fns(self):
        n = self.native
        return n.signal_gin_create, n.signal_gin_exchange, None, n.signal_gin_destroy


class SparseHierarchy:
    def __init__(self, base, capacity):
        self.base, self.capacity = base, capacity
        self.nodes, self.node, self.dim, self.experts = (
            base.nodes,
            base.node,
            base.dim,
            base.experts,
        )
        self.words = base.dim // 2 + 12
        self.comm = PpuMegaCommunicator(base.cross_group)
        sig = (
            self.nodes == 4
            and os.environ.get("DSV4_PPU_MEGAMOE_SIGNAL_ONLY", "0") == "1"
        )
        ex_cls = SignalExchange if sig else Exchange
        self.dispatch_exchange = ex_cls(self.comm, capacity, self.words * 4)
        self.return_exchange = ex_cls(self.comm, capacity, self.dim * 2)
        rows = self.nodes * capacity
        alloc = lambda shape, dt=torch.bfloat16: torch.empty(
            shape, device="cuda", dtype=dt
        )
        self.inverse = alloc((self.nodes, capacity), torch.int32)
        self.x, self.output = alloc((rows, self.dim)), alloc((capacity, self.dim))
        self.ids = alloc((rows, 8), torch.int64)
        self.weights = torch.empty_like(self.ids, dtype=torch.float32)

    def start(self, x, weights, ids, active=None):
        if x.size(0) > self.capacity:
            raise ValueError("Sparse transport capacity exceeded")
        e, c, d, w = self.dispatch_exchange, self.capacity, self.dim, self.words
        pack_sparse[(self.nodes, c)](
            x,
            ids,
            weights,
            active,
            e.tx.tensor,
            self.inverse,
            x.size(0),
            c,
            d,
            w,
            e.stride // 4,
            self.experts,
            active is not None,
            triton.next_power_of_2(c),
            triton.next_power_of_2(d),
            num_warps=4,
        )
        e.begin()

    def unpack(self):
        e, c, d, w = self.dispatch_exchange, self.capacity, self.dim, self.words
        unpack_sparse[(self.nodes, c)](
            e.rx.tensor,
            self.x,
            self.ids,
            self.weights,
            c,
            d,
            w,
            e.stride // 4,
            self.node,
            self.experts,
            triton.next_power_of_2(d),
            num_warps=4,
        )
        return self.x, self.ids, self.weights

    def finish(self, y, count):
        d, e, c, dim = (
            self.dispatch_exchange,
            self.return_exchange,
            self.capacity,
            self.dim,
        )
        pack_return[(self.nodes, c)](
            y,
            d.rx.tensor,
            e.tx.tensor,
            c,
            dim,
            d.stride // 4,
            e.stride // 4,
            triton.next_power_of_2(dim),
            num_warps=4,
        )
        e.begin()
        e.finish()
        unpack_return[(c, triton.cdiv(dim, 256))](
            e.rx.tensor,
            self.inverse,
            self.output,
            c,
            dim,
            e.stride // 4,
            self.nodes,
            256,
            num_warps=4,
        )
        return self.output[:count]

    def forward(self, x, weights, ids, kernel, active=None):
        self.start(x, weights, ids, active)
        self.dispatch_exchange.finish()
        return self.finish(kernel(*self.unpack()), x.size(0))

    def close(self):
        self.dispatch_exchange.close()
        self.return_exchange.close()
        self.comm.close()
