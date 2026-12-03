"""CUDA VMM allocations wrapped as torch storages, for resident weights and RL sleep/wake."""

import functools
import sys
import threading
from typing import List, Optional, Tuple

import torch


def _driver():
    # cuda.bindings is absent from ROCm and CPU builds, where this module must still import.
    from cuda.bindings import driver

    return driver


def is_available(device: int, *, require_fd_export: bool = True) -> bool:
    """Whether this runtime/device supports CUDA VMM (and POSIX FD export when requested)."""
    if torch.version.hip is not None or not torch.cuda.is_available():
        return False
    try:
        cu = _driver()
    except ImportError:
        return False
    attrs = [
        cu.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_VIRTUAL_ADDRESS_MANAGEMENT_SUPPORTED,
    ]
    if require_fd_export:
        attrs.append(
            cu.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR_SUPPORTED
        )
    for attr in attrs:
        error, supported = cu.cuDeviceGetAttribute(attr, device)
        if error != cu.CUresult.CUDA_SUCCESS or not supported:
            return False
    return True


class VmmDriverError(RuntimeError):
    """A ``cuda.bindings`` driver call failed, carrying the raw ``CUresult``.

    Callers that recover from a specific failure (e.g. retrying an allocation after
    reclaiming cached blocks) must branch on ``error`` rather than parse the message.
    """

    def __init__(self, what: str, error) -> None:
        super().__init__(f"{what} failed: {error!r}")
        self.error = error


def is_out_of_memory(exc: BaseException) -> bool:
    """Whether ``exc`` is a driver out-of-memory failure."""
    return (
        isinstance(exc, VmmDriverError)
        and exc.error == _driver().CUresult.CUDA_ERROR_OUT_OF_MEMORY
    )


def _check(result, what: str):
    """Return the output of a cuda.bindings driver call, raising on a CUresult error."""
    error, *outputs = result
    if error != _driver().CUresult.CUDA_SUCCESS:
        raise VmmDriverError(what, error)
    return outputs[0] if outputs else None


def _posix_fd():
    return _driver().CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR


def _prop(device: int, *, shareable: bool = True):
    cu = _driver()
    prop = cu.CUmemAllocationProp()
    prop.type = cu.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
    prop.requestedHandleTypes = (
        _posix_fd()
        if shareable
        else cu.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_NONE
    )
    prop.location.type = cu.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
    prop.location.id = device
    return prop


@functools.lru_cache(maxsize=None)
def allocation_granularity(device: int, *, shareable: bool = True) -> int:
    """The hardware's recommended VMM allocation granularity (2 MiB on B300/H20/L20).

    Constant per (device, shareable) for the life of the process, so each device asks the
    driver once: a cold start rounds up several hundred allocations and the query is not free.
    """
    cu = _driver()
    return _check(
        cu.cuMemGetAllocationGranularity(
            _prop(device, shareable=shareable),
            cu.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_RECOMMENDED,
        ),
        "cuMemGetAllocationGranularity",
    )


def round_up_to_granularity(nbytes: int, device: int, *, shareable: bool = True) -> int:
    """``nbytes`` rounded up to a whole number of VMM allocation granules."""
    step = allocation_granularity(device, shareable=shareable)
    return (nbytes + step - 1) // step * step


# Releases requested while a CUDA graph is being captured; synchronizing then is illegal.
_deferred_releases: List["VmmAllocation"] = []


class VmmAllocation:
    """One cuMemCreate allocation mapped read-write or read-only at a private address range.

    - ``shareable=True`` (resident weights): exportable as a POSIX FD so a detached store can
      keep the physical memory alive across engine restarts.
    - ``shareable=False`` (RL sleep/wake): process-local writable allocation whose physical
      backing can be released via :meth:`unmap_for_sleep` while keeping ``self.ptr`` reserved,
      then backed with fresh physical pages at the exact same VA via :meth:`remap`.
    """

    def __init__(
        self,
        handle,
        size_bytes: int,
        device: int,
        writable: bool,
        *,
        shareable: bool = True,
    ):
        self.handle = handle
        self.size_bytes = size_bytes
        self.device = device
        self._shareable = bool(shareable)
        self._writable_alias_ptr: Optional[int] = None
        self._writable_alias_mapped: bool = False
        self._writable_alias_access_ready: bool = False
        self._mapped: bool = False
        self._access_ready: bool = False
        self._closed: bool = False
        self._lock = threading.Lock()
        # Populated step-by-step as each driver call succeeds so failed rollback
        # never drops ownership of a live reservation, mapping, or handle.
        self.ptr: Optional[int] = None
        try:
            self._map_primary(writable)
        except BaseException:
            # Release every resource acquired so far; if any driver rollback fails,
            # the remaining live state stays tracked on self for retry/close.
            self._release()
            raise

    @classmethod
    def create(
        cls, size_bytes: int, device: int, *, shareable: bool = True
    ) -> "VmmAllocation":
        handle = _check(
            _driver().cuMemCreate(size_bytes, _prop(device, shareable=shareable), 0),
            f"cuMemCreate({size_bytes})",
        )
        return cls(handle, size_bytes, device, writable=True, shareable=shareable)

    @classmethod
    def from_fd(
        cls, fd: int, size_bytes: int, device: int, writable: bool
    ) -> "VmmAllocation":
        handle = _check(
            _driver().cuMemImportFromShareableHandle(fd, _posix_fd()),
            "cuMemImportFromShareableHandle",
        )
        return cls(handle, size_bytes, device, writable, shareable=True)

    @property
    def mapped(self) -> bool:
        return self._mapped and self._access_ready

    @property
    def shareable(self) -> bool:
        return self._shareable

    def _map_primary(self, writable: bool) -> None:
        cu = _driver()
        ptr = _check(
            cu.cuMemAddressReserve(self.size_bytes, 0, 0, 0), "cuMemAddressReserve"
        )
        self.ptr = int(ptr)
        _check(cu.cuMemMap(self.ptr, self.size_bytes, 0, self.handle, 0), "cuMemMap")
        self._mapped = True
        self._set_access(self.ptr, writable)
        self._access_ready = True

    def _release_alias_locked(self) -> None:
        if self._writable_alias_ptr is None:
            return
        cu = _driver()
        alias = self._writable_alias_ptr
        if self._writable_alias_mapped:
            _check(cu.cuMemUnmap(alias, self.size_bytes), "cuMemUnmap alias")
            self._writable_alias_mapped = False
            self._writable_alias_access_ready = False
        _check(
            cu.cuMemAddressFree(alias, self.size_bytes),
            "cuMemAddressFree alias",
        )
        self._writable_alias_ptr = None

    def _set_access(self, ptr: int, writable: bool) -> None:
        cu = _driver()
        flags = cu.CUmemAccess_flags
        desc = cu.CUmemAccessDesc()
        desc.location.type = cu.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
        desc.location.id = self.device
        desc.flags = (
            flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
            if writable
            else flags.CU_MEM_ACCESS_FLAGS_PROT_READ
        )
        _check(cu.cuMemSetAccess(ptr, self.size_bytes, [desc], 1), "cuMemSetAccess")

    def set_writable(self, writable: bool) -> None:
        """Re-protect the primary mapping; relocation writes, then publishes read-only.

        The caller must have no accesses to this mapping in flight: re-protecting pages a
        running kernel is reading faults the context with an illegal access.
        """
        if not self._mapped or self.ptr is None:
            raise RuntimeError("cannot change protection of an unmapped VMM allocation")
        self._set_access(self.ptr, writable)
        self._access_ready = True

    def writable_alias_ptr(self) -> int:
        """Address of a second, read-write mapping of the same physical memory (mapped once)."""
        with self._lock:
            if not self._mapped or not self._access_ready or self.handle is None:
                raise RuntimeError("cannot alias an unmapped VMM allocation")
            if (
                self._writable_alias_ptr is not None
                and self._writable_alias_mapped
                and self._writable_alias_access_ready
            ):
                return self._writable_alias_ptr
            if self._writable_alias_ptr is not None:
                self._release_alias_locked()
            cu = _driver()
            try:
                alias = _check(
                    cu.cuMemAddressReserve(self.size_bytes, 0, 0, 0),
                    "cuMemAddressReserve alias",
                )
                self._writable_alias_ptr = int(alias)
                _check(
                    cu.cuMemMap(
                        self._writable_alias_ptr, self.size_bytes, 0, self.handle, 0
                    ),
                    "cuMemMap alias",
                )
                self._writable_alias_mapped = True
                self._set_access(self._writable_alias_ptr, writable=True)
                self._writable_alias_access_ready = True
            except BaseException:
                self._release_alias_locked()
                raise
            return self._writable_alias_ptr

    def export_fd(self) -> int:
        if not self._shareable:
            raise RuntimeError("non-shareable local VMM allocation cannot export an FD")
        if self.handle is None:
            raise RuntimeError(
                "cannot export FD from a sleeping or closed VMM allocation"
            )
        return _check(
            _driver().cuMemExportToShareableHandle(self.handle, _posix_fd(), 0),
            "cuMemExportToShareableHandle",
        )

    def unmap_for_sleep(self) -> int:
        """Release physical backing while keeping the primary virtual address reserved.

        Advances state immediately after each successful driver call so a partial failure
        (unmap succeeded, release failed) never double-unmaps or leaks the physical handle.
        """
        if self._shareable:
            raise RuntimeError(
                "shareable resident VMM allocations cannot unmap_for_sleep"
            )
        if self._writable_alias_ptr is not None:
            raise RuntimeError("aliased VMM allocations cannot unmap_for_sleep")
        with self._lock:
            if self._closed:
                raise RuntimeError("cannot sleep a closed VMM allocation")
            if not self._mapped and self.handle is None:
                return 0
            cu = _driver()
            if self._mapped:
                _check(cu.cuMemUnmap(self.ptr, self.size_bytes), "cuMemUnmap sleep")
                self._mapped = False
                self._access_ready = False
            if self.handle is not None:
                _check(cu.cuMemRelease(self.handle), "cuMemRelease sleep")
                self.handle = None
            return self.size_bytes

    def remap(self) -> bool:
        """Allocate fresh physical pages and map them back onto the reserved primary VA."""
        if self._shareable:
            raise RuntimeError("shareable resident VMM allocations cannot remap")
        if self._writable_alias_ptr is not None:
            raise RuntimeError("aliased VMM allocations cannot remap")
        with self._lock:
            if self._closed or self.ptr is None:
                raise RuntimeError("cannot remap a closed VMM allocation")
            if self._mapped and self._access_ready:
                return False
            if self._mapped:
                raise RuntimeError(
                    "cannot remap VMM allocation while a previous primary mapping is still active"
                )
            if self.handle is not None:
                raise RuntimeError(
                    "cannot remap VMM allocation while a previous physical handle is still held"
                )
            cu = _driver()
            handle = _check(
                cu.cuMemCreate(self.size_bytes, _prop(self.device, shareable=False), 0),
                f"cuMemCreate wake({self.size_bytes})",
            )
            self.handle = handle
            try:
                _check(
                    cu.cuMemMap(self.ptr, self.size_bytes, 0, self.handle, 0),
                    "cuMemMap wake",
                )
                self._mapped = True
                self._set_access(self.ptr, writable=True)
                self._access_ready = True
            except BaseException:
                if self._mapped:
                    _check(
                        cu.cuMemUnmap(self.ptr, self.size_bytes),
                        "cuMemUnmap wake rollback",
                    )
                    self._mapped = False
                    self._access_ready = False
                if not self._mapped and self.handle is not None:
                    h = self.handle
                    _check(cu.cuMemRelease(h), "cuMemRelease wake rollback")
                    self.handle = None
                raise
            return True

    def as_torch_storage(
        self, offset_bytes: int, nbytes: int, base_ptr: Optional[int] = None
    ) -> Tuple[torch.UntypedStorage, "_CudaArrayBridge"]:
        """A torch storage over [offset_bytes, offset_bytes + nbytes) of the mapping at
        ``base_ptr`` (default: the primary one). The returned bridge lives exactly as long as
        the storage and keeps this allocation mapped."""
        if offset_bytes < 0 or nbytes <= 0 or offset_bytes + nbytes > self.size_bytes:
            raise ValueError(
                f"storage slice [{offset_bytes}, {offset_bytes + nbytes}) exceeds {self.size_bytes}"
            )
        if base_ptr is None and self.ptr is None:
            raise RuntimeError("cannot create storage over a closed VMM allocation")
        bridge = _CudaArrayBridge(
            self, (self.ptr if base_ptr is None else base_ptr) + offset_bytes, nbytes
        )
        data = torch.as_tensor(bridge, device=torch.device("cuda", self.device))
        return data.untyped_storage(), bridge

    def close(self) -> None:
        """Idempotently unmap any live ranges, release any physical handle, and free VAs."""
        self._release()

    def _release(self) -> None:
        with self._lock:
            if self._closed:
                return
            cu = _driver()
            self._release_alias_locked()
            if self._mapped and self.ptr is not None:
                _check(cu.cuMemUnmap(self.ptr, self.size_bytes), "cuMemUnmap")
                self._mapped = False
                self._access_ready = False
            if self.handle is not None:
                _check(cu.cuMemRelease(self.handle), "cuMemRelease")
                self.handle = None
            if self.ptr is not None:
                _check(
                    cu.cuMemAddressFree(self.ptr, self.size_bytes),
                    "cuMemAddressFree",
                )
                self.ptr = None
            self._closed = True

    def __del__(self):
        if (
            sys.is_finalizing()
            or self._closed
            or (self.ptr is None and self.handle is None)
        ):
            return  # teardown frees every mapping and handle; a failed __init__ released already
        if torch.cuda.is_current_stream_capturing():
            _deferred_releases.append(self)
            return
        # Kernels already queued may still read this memory; unmapping does not wait for them.
        torch.cuda.synchronize(self.device)
        self._release()
        while _deferred_releases:
            _deferred_releases.pop()._release()


class _CudaArrayBridge:
    """Keeps a VMM allocation mapped for exactly as long as one torch UntypedStorage.

    torch holds this object for the lifetime of the storage it exports through
    ``__cuda_array_interface__``; the strong reference to the allocation is what guarantees
    the physical memory and its address range outlive every tensor viewing them.
    """

    def __init__(self, allocation: VmmAllocation, ptr: int, nbytes: int):
        self.allocation = allocation
        self.__cuda_array_interface__ = {
            "shape": (nbytes,),
            "typestr": "|u1",
            "data": (ptr, False),
            "version": 3,
        }
