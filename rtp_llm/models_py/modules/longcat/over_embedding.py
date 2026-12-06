"""LongCat-2.5 Over-Embedding module with Triton N-gram hashing & paged KV history."""

from __future__ import annotations

import concurrent.futures
import ctypes
import errno
import fcntl
import functools
import hashlib
import json
import logging
import mmap
import os
import shutil
import time as _time
import weakref
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.models_py.distributed.collective_torch import (
    Group,
    all_gather,
    all_reduce,
    get_nvlink_comm,
    reduce_scatter,
)
from rtp_llm.models_py.modules import Embedding
from rtp_llm.models_py.modules.factory.attention import common
from rtp_llm.models_py.modules.longcat._over_embedding_triton import (
    build_oe_hash_tables,
    compute_oe_ngram_ids_ragged,
    fused_oe_17way_mean,
    fused_oe_partial_mean,
    gather_oe_host_uva,
    lookup_merged_sharded_oe,
    lookup_quantized_oe,
    lookup_quantized_oe_token_major,
    quantize_oe_table,
    quantize_oe_table_host,
    resolve_oe_gpu_shard,
    resolve_oe_quant_mode,
    write_and_compute_oe_ngram_ids_paged,
)
from rtp_llm.ops import ParallelismConfig
from rtp_llm.ops.compute_ops import LayerKVCache, PyAttentionInputs
from rtp_llm.utils.model_weight import W

logger = logging.getLogger(__name__)

_CUDA_HOST_REGISTER_PORTABLE = 0x01
_CUDA_HOST_REGISTER_MAPPED = 0x02
_CUDA_ERROR_HOST_MEMORY_ALREADY_REGISTERED = 712
_CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS = 88
_CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES = 100
_AUTO_UVA_MAX_UNPINNED_BYTES = 256 * 1024 * 1024
_OE_PREFETCH_MIN_TOKENS = 512
_OE_SHM_DEFAULT_DIR = "/dev/shm"
_OE_SHM_DIR_PREFIX = "longcat_oe_"
_OE_SHM_WAIT_S = 900.0
_OE_SHM_LEGACY_ORPHAN_AGE_S = 60.0
_PAGEABLE_ACCESS_CACHE: Optional[bool] = None

_SHM_DTYPES = {
    "int8": torch.int8,
    "uint8": torch.uint8,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
    "float8_e4m3fn": torch.float8_e4m3fn,
}


def _opt(mapping: Any, key: Any, default: Any = None) -> Any:
    return mapping[key] if key in mapping else default


def _dtype_to_str(dtype: torch.dtype) -> str:
    for name, cand in _SHM_DTYPES.items():
        if cand is not None and cand == dtype:
            return name
    raise ValueError(f"OE shm does not support dtype {dtype}")


def _dtype_from_str(name: str) -> Optional[torch.dtype]:
    cand = _opt(_SHM_DTYPES, name)
    return cand if cand is not None else None


def _tensor_to_file_atomic(t: torch.Tensor, path: str) -> None:
    """Persist a CPU tensor's raw bytes atomically via ``.tmp.<pid>`` -> ``os.replace``."""
    if t.device.type != "cpu":
        raise ValueError(f"OE shm write expects a CPU tensor, got {t.device}")
    if t.dtype in (torch.uint8, torch.int8, torch.float32, torch.int64):
        arr = t.detach().numpy()
    else:
        arr = t.detach().view(torch.uint8).numpy()
    tmp_path = f"{path}.tmp.{os.getpid()}"
    try:
        arr.tofile(tmp_path)
        os.replace(tmp_path, path)
    except Exception:
        try:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
        except OSError:
            pass
        raise


def _ckpt_oe_fingerprint(ckpt_path: str, n_grams: int) -> str:
    """Return a deterministic ``(st_mtime_ns, st_size)`` fingerprint for OE checkpoint files."""
    parts: List[str] = []
    index_path = os.path.join(ckpt_path, "model.safetensors.index.json")
    shard_names: List[str] = []
    if os.path.isfile(index_path):
        try:
            st = os.stat(index_path)
            parts.append(f"index:{st.st_mtime_ns}:{st.st_size}")
            with open(index_path) as f:
                wmap = _opt(json.load(f), "weight_map", {})
            seen = set()
            for j in range(n_grams):
                fname = _opt(wmap, f"model.oe_embed_tokens{j}.weight")
                if fname and fname not in seen:
                    seen.add(fname)
                    shard_names.append(fname)
        except (OSError, ValueError):
            pass

    for fname in sorted(shard_names):
        fpath = os.path.join(ckpt_path, fname)
        try:
            st = os.stat(fpath)
            parts.append(f"{fname}:{st.st_mtime_ns}:{st.st_size}")
        except OSError:
            pass

    if not parts:
        for fallback_name in ("model.safetensors", "config.json"):
            fpath = os.path.join(ckpt_path, fallback_name)
            try:
                st = os.stat(fpath)
                parts.append(f"{fallback_name}:{st.st_mtime_ns}:{st.st_size}")
            except OSError:
                pass
    return ";".join(parts)


def _acquire_shm_live_lock(root: str) -> Optional[int]:
    """Acquire a shared ``LOCK_SH`` on ``<root>/live.lock`` with inode verification."""
    live_path = os.path.join(root, "live.lock")
    for _ in range(3):
        try:
            os.makedirs(root, exist_ok=True)
            fd = os.open(live_path, os.O_RDWR | os.O_CREAT, 0o644)
        except OSError:
            return None
        try:
            fcntl.flock(fd, fcntl.LOCK_SH)
            st_fd = os.fstat(fd)
            st_path = os.stat(live_path)
            if st_fd.st_ino == st_path.st_ino and st_fd.st_dev == st_path.st_dev:
                return fd
        except OSError:
            pass
        try:
            os.close(fd)
        except OSError:
            pass
    return None


def _release_shm_live_lock(live_fd: Optional[int], root: Optional[str]) -> None:
    """Release ``live.lock`` and remove ``root`` if we are the last live process."""
    if live_fd is None:
        return
    try:
        if root and os.path.isdir(root):
            live_path = os.path.join(root, "live.lock")
            try:
                fcntl.flock(live_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                is_last = True
            except OSError as exc:
                if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK):
                    logger.debug("LongCat OE shm live.lock upgrade failed: %s", exc)
                is_last = False
            if is_last:
                try:
                    st_fd = os.fstat(live_fd)
                    st_path = os.stat(live_path)
                    if (
                        st_fd.st_ino == st_path.st_ino
                        and st_fd.st_dev == st_path.st_dev
                    ):
                        shutil.rmtree(root, ignore_errors=True)
                except OSError:
                    pass
    finally:
        try:
            os.close(live_fd)
        except OSError:
            pass


def _sweep_orphan_shm_dirs(base_dir: str) -> int:
    """Remove unreferenced ``longcat_oe_*`` shm directories left by crashed processes."""
    removed = 0
    try:
        entries = list(os.scandir(base_dir))
    except OSError:
        return 0
    now = _time.time()
    for entry in entries:
        if not entry.name.startswith(_OE_SHM_DIR_PREFIX) or not entry.is_dir(
            follow_symlinks=False
        ):
            continue
        cand = entry.path
        live_path = os.path.join(cand, "live.lock")
        if os.path.exists(live_path):
            fd: Optional[int] = None
            wfd: Optional[int] = None
            try:
                fd = os.open(live_path, os.O_RDWR)
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                writer_path = os.path.join(cand, "writer.lock")
                if os.path.exists(writer_path):
                    wfd = os.open(writer_path, os.O_RDWR)
                    fcntl.flock(wfd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                st_fd = os.fstat(fd)
                st_path = os.stat(live_path)
                if st_fd.st_ino == st_path.st_ino and st_fd.st_dev == st_path.st_dev:
                    shutil.rmtree(cand, ignore_errors=True)
                    removed += 1
            except OSError:
                pass
            finally:
                if wfd is not None:
                    try:
                        os.close(wfd)
                    except OSError:
                        pass
                if fd is not None:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
        else:
            # Legacy or interrupted directory without live.lock: sweep only if old & uncontested.
            try:
                st_dir = os.stat(cand)
                if now - st_dir.st_mtime < _OE_SHM_LEGACY_ORPHAN_AGE_S:
                    continue
                wfd = None
                writer_path = os.path.join(cand, "writer.lock")
                try:
                    if os.path.exists(writer_path):
                        wfd = os.open(writer_path, os.O_RDWR)
                        fcntl.flock(wfd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    shutil.rmtree(cand, ignore_errors=True)
                    removed += 1
                finally:
                    if wfd is not None:
                        try:
                            os.close(wfd)
                        except OSError:
                            pass
            except OSError:
                pass
    return removed


def _cleanup_oe_resources(state: Dict[str, Any]) -> None:
    """Finalizer / atexit callback releasing UVA registrations, mmaps, and shm locks."""
    addrs = _opt(state, "uva_addrs")
    if addrs:
        _unregister_uva_addrs(_get_cudart(), list(addrs))
        addrs.clear()

    writer_fd = _opt(state, "writer_fd")
    if writer_fd is not None:
        state["writer_fd"] = None
        try:
            os.close(writer_fd)
        except OSError:
            pass

    mappings = _opt(state, "mappings")
    if mappings:
        for mm in mappings:
            try:
                inner = mm._mmap
                if inner is not None:
                    inner.close()
            except Exception:
                pass
        mappings.clear()

    live_fd = _opt(state, "live_fd")
    root = _opt(state, "root")
    state["live_fd"] = None
    _release_shm_live_lock(live_fd, root)


_CUDART_LIB: Optional[ctypes.CDLL] = None
_CUDART_LOAD_TRIED = False


def _get_cudart() -> Optional[ctypes.CDLL]:
    """Load libcudart dynamically for UVA host-mapped registration."""
    global _CUDART_LIB, _CUDART_LOAD_TRIED
    if _CUDART_LOAD_TRIED:
        return _CUDART_LIB
    _CUDART_LOAD_TRIED = True

    torch_parent = os.path.dirname(os.path.dirname(torch.__file__))
    candidates = [
        "libcudart.so",
        "libcudart.so.13",
        "libcudart.so.12",
        os.path.join(torch_parent, "nvidia", "cuda_runtime", "lib", "libcudart.so.13"),
        os.path.join(torch_parent, "nvidia", "cuda_runtime", "lib", "libcudart.so.12"),
    ]
    for path in candidates:
        try:
            lib = ctypes.CDLL(path)
            lib.cudaHostRegister.argtypes = [
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_uint,
            ]
            lib.cudaHostRegister.restype = ctypes.c_int
            lib.cudaHostUnregister.argtypes = [ctypes.c_void_p]
            lib.cudaHostUnregister.restype = ctypes.c_int
            lib.cudaHostGetDevicePointer.argtypes = [
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.c_void_p,
                ctypes.c_uint,
            ]
            lib.cudaHostGetDevicePointer.restype = ctypes.c_int
            lib.cudaGetLastError.argtypes = []
            lib.cudaGetLastError.restype = ctypes.c_int
            lib.cudaGetDevice.argtypes = [ctypes.POINTER(ctypes.c_int)]
            lib.cudaGetDevice.restype = ctypes.c_int
            _CUDART_LIB = lib
            return lib
        except OSError:
            continue
    return None


def _clear_cuda_error(cudart: Optional[ctypes.CDLL], device: torch.device) -> None:
    if cudart is not None:
        try:
            cudart.cudaGetLastError()
        except Exception:
            pass
    if device.type == "cuda":
        try:
            torch.cuda.synchronize(device)
        except Exception:
            pass


def _unregister_uva_addrs(cudart: Optional[ctypes.CDLL], addrs: List[int]) -> None:
    if cudart is None or not addrs:
        return
    for addr in addrs:
        try:
            rc = cudart.cudaHostUnregister(ctypes.c_void_p(addr))
            if rc != 0:
                cudart.cudaGetLastError()
        except Exception:
            pass


def _get_uva_dev_ptr(cudart: ctypes.CDLL, host_ptr: int) -> Optional[int]:
    dev_ptr = ctypes.c_void_p()
    rc = cudart.cudaHostGetDevicePointer(
        ctypes.byref(dev_ptr), ctypes.c_void_p(host_ptr), 0
    )
    if rc == 0 and dev_ptr.value:
        return int(dev_ptr.value)
    cudart.cudaGetLastError()
    return None


def _device_pageable_memory_access() -> bool:
    """True when the GPU can directly dereference unregistered host virtual addresses.

    Verifies BOTH ``CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS`` (attr 88) and
    ``CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES`` (attr 100),
    guaranteeing HMM coherent host-page-table access so kernels can dereference
    unregistered host pointers (such as ``/dev/shm`` mmaps) directly.
    """
    global _PAGEABLE_ACCESS_CACHE
    if _PAGEABLE_ACCESS_CACHE is not None:
        return _PAGEABLE_ACCESS_CACHE
    result = False
    try:
        cu = ctypes.CDLL("libcuda.so.1")
        if cu.cuInit(0) == 0:
            cudart = _get_cudart()
            if cudart is not None:
                ordv = ctypes.c_int(-1)
                if cudart.cudaGetDevice(ctypes.byref(ordv)) == 0 and ordv.value >= 0:
                    val_pma = ctypes.c_int(0)
                    val_hpt = ctypes.c_int(0)
                    rc1 = cu.cuDeviceGetAttribute(
                        ctypes.byref(val_pma),
                        ctypes.c_int(_CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS),
                        ordv,
                    )
                    rc2 = cu.cuDeviceGetAttribute(
                        ctypes.byref(val_hpt),
                        ctypes.c_int(
                            _CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES
                        ),
                        ordv,
                    )
                    result = bool(
                        rc1 == 0
                        and val_pma.value != 0
                        and rc2 == 0
                        and val_hpt.value != 0
                    )
    except Exception:
        result = False
    _PAGEABLE_ACCESS_CACHE = result
    return result


def _register_host_table_uva(
    cudart: ctypes.CDLL,
    tensor: torch.Tensor,
    allow_register: bool,
    device: torch.device,
    allow_unregistered: bool = False,
) -> Tuple[int, bool]:
    """Return ``(uva_device_ptr, registered_by_caller)`` or ``(0, False)``.

    ``allow_unregistered`` permits the HMM coherent-access path (used for
    ``/dev/shm`` mappings that ``cudaHostRegister`` rejects): when the device
    supports pageable memory access via host page tables (attr 88 + attr 100),
    ``(host_ptr, False)`` is returned directly without calling
    ``cudaHostGetDevicePointer``.
    """
    if tensor.device.type != "cpu" or not tensor.is_contiguous() or tensor.numel() == 0:
        return 0, False

    host_ptr = int(tensor.data_ptr())
    nbytes = int(tensor.numel()) * int(tensor.element_size())
    try:
        if tensor.is_pinned():
            dev_ptr = _get_uva_dev_ptr(cudart, host_ptr)
            if dev_ptr is not None:
                return dev_ptr, False
            if not allow_register:
                return 0, False

        if allow_unregistered and _device_pageable_memory_access():
            # HMM with host page tables (attr 88 + attr 100): GPU kernels can
            # dereference the host virtual address directly without
            # cudaHostRegister / cudaHostGetDevicePointer.
            return host_ptr, False

        if not allow_register:
            return 0, False

        for flags in (
            _CUDA_HOST_REGISTER_PORTABLE | _CUDA_HOST_REGISTER_MAPPED,
            _CUDA_HOST_REGISTER_MAPPED,
        ):
            rc = cudart.cudaHostRegister(ctypes.c_void_p(host_ptr), nbytes, flags)
            if rc == 0:
                dev_ptr = _get_uva_dev_ptr(cudart, host_ptr)
                if dev_ptr is not None:
                    return dev_ptr, True
                cudart.cudaHostUnregister(ctypes.c_void_p(host_ptr))
                _clear_cuda_error(cudart, device)
                return 0, False
            if rc == _CUDA_ERROR_HOST_MEMORY_ALREADY_REGISTERED:
                cudart.cudaGetLastError()
                dev_ptr = _get_uva_dev_ptr(cudart, host_ptr)
                if dev_ptr is not None:
                    return dev_ptr, False
                _clear_cuda_error(cudart, device)
                return 0, False
            cudart.cudaGetLastError()

        _clear_cuda_error(cudart, device)
        return 0, False
    except Exception:
        _clear_cuda_error(cudart, device)
        return 0, False


@functools.singledispatch
def _parse_ignore_bounds(oe_ignore: Any) -> Tuple[int, int]:
    """Return contiguous ``(min_inc, max_exc)`` bounds for ``oe_ignore_tokens``."""
    return 0, 0


@_parse_ignore_bounds.register(range)
def _parse_ignore_bounds_range(oe_ignore: range) -> Tuple[int, int]:
    return (
        (oe_ignore.start, oe_ignore.stop)
        if oe_ignore.stop > oe_ignore.start
        else (0, 0)
    )


@_parse_ignore_bounds.register(dict)
def _parse_ignore_bounds_dict(oe_ignore: dict) -> Tuple[int, int]:
    if not oe_ignore:
        return 0, 0
    if "start" in oe_ignore and "end" in oe_ignore:
        s, e = int(oe_ignore["start"]), int(oe_ignore["end"])
        return (s, e) if e > s else (0, 0)
    return 0, 0


def _try_drop_oe_page_cache(fpath: str) -> None:
    """Release clean page-cache pages for a consumed OE safetensors shard."""
    try:
        from rtp_llm.utils import ckpt_file_info

        if not ckpt_file_info._DROP_PAGE_CACHE:
            return
    except Exception:
        pass
    try:
        fd = os.open(fpath, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    except (AttributeError, OSError):
        pass


@_parse_ignore_bounds.register(tuple)
@_parse_ignore_bounds.register(list)
def _parse_ignore_bounds_seq(oe_ignore: Any) -> Tuple[int, int]:
    if not oe_ignore:
        return 0, 0
    if (
        type(oe_ignore) is tuple
        and len(oe_ignore) == 2
        and int(oe_ignore[1]) > int(oe_ignore[0]) + 1
    ):
        return int(oe_ignore[0]), int(oe_ignore[1])
    vals = sorted({int(v) for v in oe_ignore})
    if not vals:
        return 0, 0
    if vals[-1] - vals[0] + 1 == len(vals):
        return vals[0], vals[-1] + 1
    raise ValueError(f"oe_ignore_tokens must resolve to a contiguous range; got {vals}")


class FusedOverEmbedding(nn.Module):
    """Fused word + 16-head N-gram Over-Embedding module for LongCat-2.5.

    Supports:
      - GPU-resident ``W.lc_oe_embed_merged`` (for mini checkpoints / CUDA Graph)
      - GPU table-sharded INT8/BF16 mode across ranks (auto-selected on
        multi-GPU high-HBM nodes where per-rank INT8 OE fits in <=15% of HBM)
      - Zero-copy UVA host gather via ``gather_oe_host_uva`` when tables are pinned/mapped
      - CPU mmap-offloaded per-head tables with zero-leak ``/dev/shm`` sharing
        and automatic INT8 quantization for large or FP8-quantized models
    """

    def __init__(
        self,
        model_config: ModelConfig,
        parallelism_config: ParallelismConfig,
        global_weights: Dict[str, torch.Tensor],
        sharded_oe_tables: Optional[Dict[int, torch.Tensor]] = None,
        shard_rank: Optional[int] = None,
        shard_world_size: Optional[int] = None,
        shard_group: Optional[Group] = Group.TP,
        all_reduce_fn: Optional[
            Callable[[torch.Tensor], Optional[torch.Tensor]]
        ] = None,
        cpu_oe_tables: Optional[Sequence[torch.Tensor]] = None,
        oe_quant_mode: Optional[str] = None,
        oe_gpu_shard: Optional[bool] = None,
        uva_mode: str = "auto",
        uva_auto_max_bytes: int = _AUTO_UVA_MAX_UNPINNED_BYTES,
        shm_dir: Optional[str] = None,
        device_total_mem_bytes: Optional[int] = None,
    ):
        super().__init__()
        self.model_config = model_config
        self.parallelism_config = parallelism_config
        self.embed_tokens = Embedding(
            model_config, parallelism_config, global_weights[W.embedding]
        )

        extra = model_config.longcat_extra_config or {}
        self.oe_n = int(extra["oe_neighbor_num"] if "oe_neighbor_num" in extra else 5)
        self.oe_k = int(extra["oe_split_num"] if "oe_split_num" in extra else 4)
        self.oe_ratio = float(
            extra["oe_vocab_size_ratio"] if "oe_vocab_size_ratio" in extra else 0.0
        )
        self.n_grams = (self.oe_n - 1) * self.oe_k
        eos_val = extra["eos_token_id"] if "eos_token_id" in extra else 2
        self.eos_token_id: Optional[int] = int(eos_val) if eos_val is not None else None
        vision_cfg = _opt(extra, "vision_config") or {}
        try:
            raw_pad = _opt(vision_cfg, "image_pad_token_id", 221)
        except Exception:
            raw_pad = 221
        self.mm_pad_token_id = int(221 if raw_pad is None else raw_pad)

        self.ignore_min, self.ignore_max = _parse_ignore_bounds(
            extra["oe_ignore_tokens"] if "oe_ignore_tokens" in extra else (199, 224)
        )
        self._ignore_ids_tensor: Optional[torch.Tensor] = None
        self.is_fused_over_embedding: bool = True
        self._dp_capture_pad_tokens: int = 0

        self.oe_proj_stacked = global_weights[W.lc_oe_proj_stacked].contiguous()
        self.oe_embed_merged: Optional[torch.Tensor] = (
            global_weights[W.lc_oe_embed_merged]
            if W.lc_oe_embed_merged in global_weights
            else None
        )
        self.oe_embed_merged_scales: Optional[torch.Tensor] = None
        try:
            self.ckpt_path = str(model_config.ckpt_path or "")
        except AttributeError:
            self.ckpt_path = ""
        target_device = self.oe_proj_stacked.device

        est_rows = int(int(model_config.vocab_size) * self.oe_ratio)
        oe_dim = int(self.oe_proj_stacked.shape[1])
        est_table_bytes = est_rows * oe_dim * 2 * self.n_grams
        self.oe_quant_mode = resolve_oe_quant_mode(
            model_config, est_table_bytes, quant_mode=oe_quant_mode
        )
        self._uva_mode = str(uva_mode).strip().lower()
        self._uva_auto_max_bytes = int(uva_auto_max_bytes)
        self._shm_dir = shm_dir

        self.shard_group = shard_group
        self._all_reduce_fn = all_reduce_fn
        default_rank, default_world = self._infer_shard_rank_world(
            parallelism_config, shard_group
        )
        self.shard_rank = default_rank if shard_rank is None else int(shard_rank)
        self.shard_world_size = (
            default_world if shard_world_size is None else int(shard_world_size)
        )
        if self.shard_world_size < 1:
            raise ValueError(
                f"shard_world_size must be >= 1, got {self.shard_world_size}"
            )
        if not (0 <= self.shard_rank < self.shard_world_size):
            raise ValueError(
                f"shard_rank must be in [0, {self.shard_world_size}), got {self.shard_rank}"
            )

        self._cpu_oe_tables: Optional[List[torch.Tensor]] = None
        if cpu_oe_tables is not None:
            if len(cpu_oe_tables) != self.n_grams:
                raise ValueError(
                    f"cpu_oe_tables length {len(cpu_oe_tables)} != n_grams {self.n_grams}"
                )
            self._cpu_oe_tables = list(cpu_oe_tables)

        self._uva_probed = False
        self._prefetch_stream: Optional[torch.cuda.Stream] = None
        self._prefetch_state: Optional[Dict[str, Any]] = None
        self._shm_writer = False
        self._shm_written = False
        self._shm_root: Optional[str] = None
        self._tables_from_shm = False
        self._uva_host_ptrs: Optional[torch.Tensor] = None
        self._uva_oe_dim = 0
        self._uva_dtype: Optional[torch.dtype] = None
        self._uva_partial_indices: List[int] = []
        self._uva_cpu_indices: List[int] = []
        self._uva_partial_idx_tensor: Optional[torch.Tensor] = None
        self._uva_cpu_idx_tensor: Optional[torch.Tensor] = None
        self._cpu_oe_scales: Optional[torch.Tensor] = None
        self._cpu_oe_scale_offsets: Optional[torch.Tensor] = None
        self._cpu_oe_scale_offsets_list: List[int] = []

        # Mutable resource holder owned by weakref.finalize (also runs at atexit).
        self._resource_state: Dict[str, Any] = {
            "uva_addrs": [],
            "live_fd": None,
            "writer_fd": None,
            "root": None,
            "mappings": [],
        }
        self._finalizer = weakref.finalize(
            self, _cleanup_oe_resources, self._resource_state
        )

        oe_cpu_offload_active = self.oe_embed_merged is None
        should_gpu_shard = (
            resolve_oe_gpu_shard(
                oe_cpu_offload=oe_cpu_offload_active,
                world_size=self.shard_world_size,
                oe_num=self.n_grams,
                est_table_bytes=est_table_bytes,
                gpu_shard=oe_gpu_shard,
                device_total_mem_bytes=device_total_mem_bytes,
            )
            or self._is_presliced_oe_merged()
        )
        self.sharded_oe_tables: Dict[int, torch.Tensor] = {}
        self.sharded_oe_scales: Dict[int, torch.Tensor] = {}
        self._sharded_indices: Tuple[int, ...] = ()
        self._sharded_idx_tensor: Optional[torch.Tensor] = None
        self._sharded_proj_stacked: Optional[torch.Tensor] = None
        self._sharded_proj_2d: Optional[torch.Tensor] = None
        self._sharded_merged_table: Optional[torch.Tensor] = None
        self._sharded_merged_scales: Optional[torch.Tensor] = None
        self._sharded_table_offsets: Optional[torch.Tensor] = None

        pending_tables: Optional[Dict[int, torch.Tensor]] = (
            dict(sharded_oe_tables) if sharded_oe_tables is not None else None
        )
        streamed_keys: Optional[List[int]] = None
        if (
            pending_tables is None
            and should_gpu_shard
            and self.oe_embed_merged is None
            and self._cpu_oe_tables is None
        ):
            streamed_keys = self._stream_sharded_tables_from_ckpt(
                target_device=target_device
            )
        if pending_tables is None and streamed_keys is None and should_gpu_shard:
            pending_tables = self._build_sharded_tables_from_source(
                target_device=target_device
            )

        self._sharded_mode = (pending_tables is not None) or (streamed_keys is not None)
        if self._sharded_mode and (
            pending_tables is not None or streamed_keys is not None
        ):
            if pending_tables is not None:
                sorted_keys = sorted(int(k) for k in pending_tables.keys())
                for j in sorted_keys:
                    if not (0 <= j < self.n_grams):
                        raise ValueError(
                            f"sharded_oe_tables key {j} out of range [0, {self.n_grams})"
                        )
                    tbl = pending_tables[j]
                    if tbl.dim() != 2:
                        raise ValueError(
                            f"sharded_oe_tables[{j}] must be 2D, got {tbl.shape}"
                        )

                supported_q_dtypes = (torch.int8, torch.float8_e4m3fn)
                dims = {int(pending_tables[j].shape[1]) for j in sorted_keys}
                uniform_dim = len(dims) == 1 and next(iter(dims)) == int(
                    self.oe_proj_stacked.shape[1]
                )
                all_will_quant = (
                    bool(sorted_keys)
                    and self.oe_quant_mode in ("int8", "fp8")
                    and all(
                        pending_tables[j].dtype not in supported_q_dtypes
                        for j in sorted_keys
                    )
                )
                all_same_unquant = (
                    bool(sorted_keys)
                    and len({pending_tables[j].dtype for j in sorted_keys}) == 1
                    and not any(
                        self.oe_quant_mode in ("int8", "fp8")
                        and pending_tables[j].dtype not in supported_q_dtypes
                        for j in sorted_keys
                    )
                )
                can_merge = uniform_dim and (all_will_quant or all_same_unquant)

                if can_merge:
                    merged_oe_dim = next(iter(dims))
                    total_rows = sum(
                        int(pending_tables[j].shape[0]) for j in sorted_keys
                    )
                    if all_will_quant:
                        storage_dtype = (
                            torch.int8
                            if self.oe_quant_mode == "int8"
                            else torch.float8_e4m3fn
                        )
                    else:
                        storage_dtype = pending_tables[sorted_keys[0]].dtype
                    merged_tbl = torch.empty(
                        (total_rows, merged_oe_dim),
                        device=target_device,
                        dtype=storage_dtype,
                    )
                    merged_scales = (
                        torch.empty(
                            (total_rows,), device=target_device, dtype=torch.float32
                        )
                        if all_will_quant
                        else None
                    )
                    offsets: List[int] = []
                    row_off = 0
                    for j in sorted_keys:
                        tbl = pending_tables.pop(j)
                        n_rows = int(tbl.shape[0])
                        stored_tbl, stored_scales = self._maybe_quantize_table(
                            tbl, target_device
                        )
                        del tbl
                        merged_tbl.narrow(0, row_off, n_rows).copy_(stored_tbl)
                        del stored_tbl
                        self.sharded_oe_tables[j] = merged_tbl.narrow(
                            0, row_off, n_rows
                        )
                        if merged_scales is not None and stored_scales is not None:
                            merged_scales.narrow(0, row_off, n_rows).copy_(
                                stored_scales
                            )
                            del stored_scales
                            self.sharded_oe_scales[j] = merged_scales.narrow(
                                0, row_off, n_rows
                            )
                        offsets.append(row_off)
                        row_off += n_rows
                    self._sharded_merged_table = merged_tbl
                    self._sharded_merged_scales = merged_scales
                    self._sharded_table_offsets = torch.tensor(
                        offsets, device=target_device, dtype=torch.int64
                    )
                else:
                    for j in sorted_keys:
                        tbl = pending_tables.pop(j)
                        stored_tbl, stored_scales = self._maybe_quantize_table(
                            tbl, target_device
                        )
                        del tbl
                        self.sharded_oe_tables[j] = stored_tbl
                        if stored_scales is not None:
                            self.sharded_oe_scales[j] = stored_scales
            else:
                assert streamed_keys is not None
                sorted_keys = sorted(streamed_keys)

            self._sharded_indices = tuple(sorted_keys)
            if sorted_keys:
                idx_tensor = torch.tensor(
                    sorted_keys, device=target_device, dtype=torch.int64
                )
                self._sharded_idx_tensor = idx_tensor
                self._sharded_proj_stacked = self.oe_proj_stacked.index_select(
                    0, idx_tensor
                ).contiguous()
                if self._sharded_merged_table is not None:
                    self._sharded_proj_2d = self._sharded_proj_stacked.reshape(
                        len(sorted_keys) * int(self._sharded_proj_stacked.shape[1]),
                        int(self._sharded_proj_stacked.shape[2]),
                    ).contiguous()
        elif self.oe_embed_merged is not None:
            self.oe_embed_merged, self.oe_embed_merged_scales = (
                self._maybe_quantize_table(self.oe_embed_merged, target_device)
            )

        use_merged_offsets = (self.oe_embed_merged is not None) and (
            not self._sharded_mode
        )
        self.mods, self.hash_weights, self.table_offsets = build_oe_hash_tables(
            vocab_size=int(model_config.vocab_size),
            oe_vocab_size_ratio=self.oe_ratio,
            oe_n=self.oe_n,
            oe_k=self.oe_k,
            merged_offsets=use_merged_offsets,
            device=target_device,
        )
        self._decode_cu_cache: Optional[torch.Tensor] = None
        self._decode_cu_history: List[torch.Tensor] = []
        self._oe_proj_2d_src: Optional[torch.Tensor] = None
        self._oe_proj_2d_hidden: int = -1
        self._oe_proj_2d_cache: Optional[torch.Tensor] = None
        self._merged_zero_offsets: Optional[torch.Tensor] = (
            torch.zeros((self.n_grams,), device=target_device, dtype=torch.int64)
            if (self.oe_embed_merged is not None and not self._sharded_mode)
            else None
        )

        if (
            not self._sharded_mode
            and self.oe_embed_merged is None
            and self._cpu_oe_tables is not None
        ):
            self._cpu_oe_tables = self._maybe_quantize_host_tables(
                self._cpu_oe_tables, target_device
            )
            self._ensure_uva_setup(self._cpu_oe_tables, target_device)

    @property
    def _registered_uva_addrs(self) -> List[int]:
        return self._resource_state["uva_addrs"]

    @property
    def _shm_mappings(self) -> List[Any]:
        return self._resource_state["mappings"]

    def close(self) -> None:
        """Deterministically release UVA registrations, shm mmaps, and live.lock."""
        self._prefetch_state = None
        self._cpu_oe_tables = None
        if self._finalizer.alive:
            self._finalizer()

    def _prefetch_enabled(self) -> bool:
        if self._sharded_mode or self.oe_embed_merged is not None:
            return False
        if self._cpu_oe_tables is None:
            return False
        return self.uva_enabled

    def start_oe_prefetch(
        self,
        input_ids: torch.Tensor,
        oe_kv_cache: Optional[LayerKVCache] = None,
        oe_attn_inputs: Optional[PyAttentionInputs] = None,
        text_tokens_mask: Optional[torch.Tensor] = None,
    ) -> Optional[Dict[str, Any]]:
        """Launch the host-table OE gather on a side stream."""
        if not input_ids.is_cuda or int(input_ids.shape[0]) < _OE_PREFETCH_MIN_TOKENS:
            return None
        if not self._prefetch_enabled():
            return None
        if torch.cuda.is_current_stream_capturing():
            return None
        if self._prefetch_state is not None:
            self._prefetch_state = None

        try:
            cur = torch.cuda.current_stream()
            if self._prefetch_stream is None:
                self._prefetch_stream = torch.cuda.Stream(device=input_ids.device)
            stream = self._prefetch_stream
            if stream.device != input_ids.device:
                return None

            oe_input_ids = input_ids
            if (
                text_tokens_mask is not None
                and text_tokens_mask.numel() == input_ids.numel()
            ):
                oe_input_ids = torch.where(
                    text_tokens_mask.bool(),
                    input_ids,
                    input_ids.new_full((), self.mm_pad_token_id),
                )
            ngram_ids = self._compute_ngram_ids(
                oe_input_ids, oe_kv_cache, oe_attn_inputs, None
            )
            stream.wait_stream(cur)
            with torch.cuda.stream(stream):
                oe_emb = self._lookup_oe(
                    ngram_ids, input_ids.device, self.oe_proj_stacked.dtype
                )
            ngram_ids.record_stream(stream)
            event = torch.cuda.Event()
            event.record(stream)
            self._prefetch_state = {
                "input_ids": input_ids,
                "oe_kv_cache": oe_kv_cache,
                "oe_attn_inputs": oe_attn_inputs,
                "text_tokens_mask": text_tokens_mask,
                "cp_params": None,
                "oe_emb": oe_emb,
                "event": event,
            }
            return self._prefetch_state
        except Exception:
            self._prefetch_state = None
            logger.debug(
                "LongCat OE prefetch launch failed; falling back inline.", exc_info=True
            )
            return None

    def _consume_prefetch(
        self,
        state: Optional[Dict[str, Any]],
        input_ids: torch.Tensor,
        oe_kv_cache: Optional[LayerKVCache],
        oe_attn_inputs: Optional[PyAttentionInputs],
        text_tokens_mask: Optional[torch.Tensor],
        cp_params: Optional[Any],
    ) -> Optional[torch.Tensor]:
        self._prefetch_state = None
        if state is None:
            return None
        if (
            _opt(state, "input_ids") is not input_ids
            or _opt(state, "oe_kv_cache") is not oe_kv_cache
            or _opt(state, "oe_attn_inputs") is not oe_attn_inputs
            or _opt(state, "text_tokens_mask") is not text_tokens_mask
            or _opt(state, "cp_params") is not cp_params
        ):
            return None
        cur = torch.cuda.current_stream()
        cur.wait_event(state["event"])
        return state["oe_emb"]

    def _shm_base_dir(self) -> Optional[str]:
        base = _OE_SHM_DEFAULT_DIR if self._shm_dir is None else self._shm_dir
        if not base or self.ckpt_path == "" or self._sharded_mode:
            return None
        if not os.path.isdir(base):
            logger.warning(
                "LongCat OE shm dir %s does not exist; sharing disabled.", base
            )
            return None
        return base

    def _oe_shm_root(self) -> Optional[str]:
        """Resolve the fingerprinted node-shared table directory, or None."""
        if self._shm_root is not None:
            return self._shm_root or None
        base = self._shm_base_dir()
        if base is None:
            self._shm_root = ""
            return None
        ckpt_fp = _ckpt_oe_fingerprint(self.ckpt_path, self.n_grams)
        key = "|".join(
            [
                os.path.realpath(self.ckpt_path),
                ckpt_fp,
                self.oe_quant_mode,
                str(int(self.model_config.vocab_size)),
                f"{self.oe_ratio!r}",
                str(self.oe_n),
                str(self.oe_k),
                str(self.mm_pad_token_id),
            ]
        )
        tag = hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
        self._shm_root = os.path.join(base, f"{_OE_SHM_DIR_PREFIX}{tag}")
        return self._shm_root

    def _shm_meta_ok(self, root: str) -> Optional[Dict[str, Any]]:
        try:
            if not os.path.exists(os.path.join(root, "READY")):
                return None
            with open(os.path.join(root, "meta.json")) as f:
                meta = json.load(f)
            if (
                int(_opt(meta, "n_grams", -1)) != self.n_grams
                or int(_opt(meta, "oe_n", -1)) != self.oe_n
                or int(_opt(meta, "oe_k", -1)) != self.oe_k
                or str(_opt(meta, "quant", "")) != self.oe_quant_mode
            ):
                return None
            return meta
        except (OSError, ValueError):
            return None

    def _map_shm_tensor(
        self,
        path: str,
        dtype: torch.dtype,
        shape,
        *,
        writable: bool = False,
    ) -> torch.Tensor:
        mode = "r+" if (writable and os.access(path, os.W_OK)) else "r"
        try:
            mm = np.memmap(path, dtype=np.uint8, mode=mode)
        except (OSError, ValueError):
            mm = np.memmap(path, dtype=np.uint8, mode="r")
        self._shm_mappings.append(mm)
        flat = torch.from_numpy(mm)
        return flat.view(dtype).reshape(shape)

    def _try_map_shm_tables(
        self, root: str, meta: Dict[str, Any]
    ) -> Optional[List[torch.Tensor]]:
        """Map shared tables + scales; returns the mapped table list or None."""
        try:
            dtype = _dtype_from_str(_opt(meta, "dtype", ""))
            if dtype is None:
                return None
            rows = _opt(meta, "rows", [])
            oe_dim = int(_opt(meta, "oe_dim", 0))
            if len(rows) != self.n_grams or oe_dim <= 0:
                return None
            # When hardware host-page-table HMM is unavailable (e.g. x86 PCIe),
            # cudaHostRegister requires writable PROT_READ|PROT_WRITE mappings
            # so host UVA gather stays usable under CUDA Graph capture.
            want_rw = not _device_pageable_memory_access()
            tables: List[torch.Tensor] = []
            scales_parts: List[torch.Tensor] = []
            offsets: List[int] = []
            total_rows = 0
            need_scales = self.oe_quant_mode != "none" and self._cpu_oe_scales is None
            for j in range(self.n_grams):
                tbl = self._map_shm_tensor(
                    os.path.join(root, f"table{j}.bin"),
                    dtype,
                    (int(rows[j]), oe_dim),
                    writable=want_rw,
                )
                tables.append(tbl)
                offsets.append(total_rows)
                total_rows += int(rows[j])
                if need_scales:
                    scales_parts.append(
                        self._map_shm_tensor(
                            os.path.join(root, f"scales{j}.bin"),
                            torch.float32,
                            (int(rows[j]),),
                        ).clone()
                    )
            self._cpu_oe_tables = tables
            self._tables_from_shm = True
            if scales_parts:
                device = self.oe_proj_stacked.device
                self._cpu_oe_scales = torch.cat(scales_parts).to(
                    device=device, dtype=torch.float32
                )
                self._cpu_oe_scale_offsets = torch.tensor(
                    offsets, device=device, dtype=torch.int64
                )
                self._cpu_oe_scale_offsets_list = offsets
            return tables
        except (OSError, ValueError):
            logger.debug("LongCat OE shm mapping failed; falling back.", exc_info=True)
            return None

    def _shm_prepare(self) -> str:
        """Elect writer/reader for node-shared tables: 'mapped' | 'writer' | 'off'."""
        base = self._shm_base_dir()
        if base is None:
            return "off"
        _sweep_orphan_shm_dirs(base)
        root = self._oe_shm_root()
        if root is None:
            return "off"

        live_fd = _acquire_shm_live_lock(root)
        if live_fd is None:
            logger.warning("LongCat OE shm dir %s unusable; sharing disabled.", root)
            return "off"
        self._resource_state["live_fd"] = live_fd
        self._resource_state["root"] = root

        meta = self._shm_meta_ok(root)
        if meta is not None:
            if self._try_map_shm_tables(root, meta) is not None:
                logger.info("LongCat OE shared tables mapped from %s.", root)
                return "mapped"
            self._release_live_lock_now()
            return "off"

        try:
            wfd = os.open(
                os.path.join(root, "writer.lock"), os.O_RDWR | os.O_CREAT, 0o644
            )
        except OSError:
            self._release_live_lock_now()
            return "off"
        try:
            fcntl.flock(wfd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            wait_s = _OE_SHM_WAIT_S
            deadline = _time.time() + max(0.0, wait_s)
            writer_aborted = False
            try:
                while _time.time() < deadline:
                    meta = self._shm_meta_ok(root)
                    if meta is not None:
                        if self._try_map_shm_tables(root, meta) is not None:
                            logger.info(
                                "LongCat OE shared tables mapped from %s.", root
                            )
                            return "mapped"
                        self._release_live_lock_now()
                        return "off"
                    try:
                        fcntl.flock(wfd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except OSError:
                        _time.sleep(0.2)
                        continue
                    # Writer released writer.lock: re-check READY once before bailing out.
                    meta = self._shm_meta_ok(root)
                    if (
                        meta is not None
                        and self._try_map_shm_tables(root, meta) is not None
                    ):
                        logger.info("LongCat OE shared tables mapped from %s.", root)
                        return "mapped"
                    writer_aborted = True
                    break
            finally:
                try:
                    os.close(wfd)
                except OSError:
                    pass
            if writer_aborted:
                logger.warning(
                    "LongCat OE shm writer exited without publishing; loading privately."
                )
            else:
                logger.warning(
                    "LongCat OE shm writer did not finish within %.0fs; loading privately.",
                    wait_s,
                )
            self._release_live_lock_now()
            return "off"

        meta = self._shm_meta_ok(root)
        if meta is not None and self._try_map_shm_tables(root, meta) is not None:
            os.close(wfd)
            return "mapped"
        self._resource_state["writer_fd"] = wfd
        self._shm_writer = True
        return "writer"

    def _release_live_lock_now(self) -> None:
        live_fd = _opt(self._resource_state, "live_fd")
        root = _opt(self._resource_state, "root")
        self._resource_state["live_fd"] = None
        _release_shm_live_lock(live_fd, root)

    def _shm_write_tables(self, tables: List[torch.Tensor]) -> List[torch.Tensor]:
        """Publish host tables atomically and switch writer onto the shared mapping."""
        if not self._shm_writer or self._shm_written:
            return tables
        root = self._oe_shm_root()
        if root is None:
            return tables
        published = False
        mapped_tables: Optional[List[torch.Tensor]] = None
        try:
            dtype = tables[0].dtype if tables else torch.uint8
            rows = [int(t.shape[0]) for t in tables]
            oe_dim = int(tables[0].shape[1]) if tables else 0

            table_bytes = sum(int(t.numel()) * int(t.element_size()) for t in tables)
            scale_bytes = (
                sum(r * 4 for r in rows) if self.oe_quant_mode != "none" else 0
            )
            required_bytes = table_bytes + scale_bytes
            headroom = min(64 * 1024**2, max(4096, required_bytes // 10))
            vfs = os.statvfs(root)
            avail_bytes = int(vfs.f_bavail) * int(vfs.f_frsize)
            if avail_bytes < required_bytes + headroom:
                logger.warning(
                    "LongCat OE shm dir %s has %d free bytes, need %d; skipping shm publish.",
                    root,
                    avail_bytes,
                    required_bytes + headroom,
                )
                self._shm_written = True
                return tables

            meta = {
                "n_grams": self.n_grams,
                "oe_dim": oe_dim,
                "rows": rows,
                "dtype": _dtype_to_str(dtype),
                "quant": self.oe_quant_mode,
                "oe_n": self.oe_n,
                "oe_k": self.oe_k,
            }
            for j, t in enumerate(tables):
                _tensor_to_file_atomic(t, os.path.join(root, f"table{j}.bin"))
                if self.oe_quant_mode != "none":
                    assert self._cpu_oe_scales is not None
                    _tensor_to_file_atomic(
                        self._cpu_oe_scales.narrow(
                            0, int(self._cpu_oe_scale_offsets_list[j]), rows[j]
                        ).cpu(),
                        os.path.join(root, f"scales{j}.bin"),
                    )
            meta_tmp = os.path.join(root, f"meta.json.tmp.{os.getpid()}")
            with open(meta_tmp, "w") as f:
                json.dump(meta, f)
            os.replace(meta_tmp, os.path.join(root, "meta.json"))

            ready_tmp = os.path.join(root, f"READY.tmp.{os.getpid()}")
            with open(ready_tmp, "w") as f:
                f.write("ready\n")
            os.replace(ready_tmp, os.path.join(root, "READY"))
            published = True
            self._shm_written = True
            logger.info(
                "LongCat OE shared tables published to %s (%d tables, %s).",
                root,
                len(tables),
                meta["dtype"],
            )
            # For large tables exceeding the auto-register cap, re-bind the writer
            # onto the shared /dev/shm mapping so the duplicate private heap copy
            # is freed and UVA registration works identically across all ranks.
            if required_bytes > self._uva_auto_max_bytes:
                mapped_tables = self._try_map_shm_tables(root, meta)
        except Exception:
            logger.warning(
                "LongCat OE shm publish failed; private copy only.", exc_info=True
            )
            self._shm_written = True
        finally:
            wfd = _opt(self._resource_state, "writer_fd")
            if wfd is not None:
                self._resource_state["writer_fd"] = None
                try:
                    os.close(wfd)
                except OSError:
                    pass
            self._shm_writer = False
            if not published:
                self._release_live_lock_now()
        return mapped_tables if mapped_tables is not None else tables

    @property
    def uva_enabled(self) -> bool:
        """Return True when all OE host tables use CUDA-Graph-safe UVA gather."""
        return self._uva_host_ptrs is not None and not self._uva_cpu_indices

    @staticmethod
    def _infer_shard_rank_world(
        parallelism_config: ParallelismConfig, shard_group: Optional[Group]
    ) -> Tuple[int, int]:
        if shard_group == Group.STAGE:
            dp_size = int(parallelism_config.dp_size or 1)
            tp_size = int(parallelism_config.tp_size or 1)
            stage_size = dp_size * tp_size
            if stage_size > 1:
                dp_rank = int(parallelism_config.dp_rank or 0)
                tp_rank = int(parallelism_config.tp_rank or 0)
                return dp_rank * tp_size + tp_rank, stage_size
            return (
                int(parallelism_config.world_rank),
                int(parallelism_config.world_size),
            )
        if shard_group == Group.DP:
            return (
                int(parallelism_config.dp_rank),
                int(parallelism_config.dp_size),
            )
        return (
            int(parallelism_config.tp_rank),
            int(parallelism_config.tp_size),
        )

    def _prefill_cp_enabled(self) -> bool:
        return bool(self.parallelism_config.prefill_cp_config.is_enabled())

    def _load_cpu_oe_tables(self, indices: Sequence[int]) -> Dict[int, torch.Tensor]:
        from safetensors import safe_open

        index_path = os.path.join(self.ckpt_path, "model.safetensors.index.json")
        weight_map: Dict[str, str] = {}
        if os.path.exists(index_path):
            with open(index_path) as f:
                weight_map = _opt(json.load(f), "weight_map", {})

        open_files: Dict[str, Any] = {}
        loaded: Dict[int, torch.Tensor] = {}
        try:
            for j in indices:
                key = f"model.oe_embed_tokens{j}.weight"
                fname = _opt(weight_map, key)
                if fname is None:
                    raise KeyError(f"Missing {key} for CPU OE offload in {index_path}")
                fpath = os.path.join(self.ckpt_path, fname)
                if fpath not in open_files:
                    open_files[fpath] = safe_open(fpath, framework="pt", device="cpu")
                loaded[j] = open_files[fpath].get_tensor(key)
        finally:
            open_files.clear()
        return loaded

    def _owned_sharded_indices(self) -> List[int]:
        return [
            j
            for j in range(self.n_grams)
            if j % self.shard_world_size == self.shard_rank
        ]

    def _is_presliced_oe_merged(self) -> bool:
        if self.oe_embed_merged is None or self.shard_world_size <= 1:
            return False
        owned = self._owned_sharded_indices()
        mods_cpu, _, offs_cpu = build_oe_hash_tables(
            vocab_size=int(self.model_config.vocab_size),
            oe_vocab_size_ratio=self.oe_ratio,
            oe_n=self.oe_n,
            oe_k=self.oe_k,
            merged_offsets=True,
            device="cpu",
        )
        full_rows = int(offs_cpu[-1] + mods_cpu[-1]) if self.n_grams > 0 else 0
        owned_rows = sum(int(mods_cpu[j]) for j in owned)
        merged_rows = int(self.oe_embed_merged.shape[0])
        return owned_rows != full_rows and merged_rows == owned_rows

    def _maybe_quantize_table(
        self, tbl: torch.Tensor, target_device: torch.device
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        supported_q_dtypes = (torch.int8, torch.float8_e4m3fn)
        if (
            self.oe_quant_mode in ("int8", "fp8")
            and tbl.dtype not in supported_q_dtypes
        ):
            if tbl.device.type == "cpu" and target_device.type == "cuda":
                q_dtype = (
                    torch.int8 if self.oe_quant_mode == "int8" else torch.float8_e4m3fn
                )
                rows, oe_dim = tbl.shape
                q_tbl = torch.empty((rows, oe_dim), device=target_device, dtype=q_dtype)
                q_sc = torch.empty((rows,), device=target_device, dtype=torch.float32)
                chunk_rows = 131072
                for start in range(0, rows, chunk_rows):
                    end = min(start + chunk_rows, rows)
                    q_c, sc_c = quantize_oe_table(
                        tbl[start:end].to(device=target_device), self.oe_quant_mode
                    )
                    q_tbl.narrow(0, start, end - start).copy_(q_c)
                    q_sc.narrow(0, start, end - start).copy_(sc_c)
                return q_tbl, q_sc
            q_tbl, q_sc = quantize_oe_table(tbl, self.oe_quant_mode)
            if q_tbl.device != target_device:
                q_tbl = q_tbl.to(device=target_device)
            if q_sc.device != target_device:
                q_sc = q_sc.to(device=target_device)
            return q_tbl, q_sc
        return (
            tbl if tbl.device == target_device else tbl.to(device=target_device)
        ), None

    def _stream_sharded_tables_from_ckpt(
        self, target_device: torch.device
    ) -> Optional[List[int]]:
        """Stream and quantize owned OE shards via double-buffered O_DIRECT H2D."""
        owned = self._owned_sharded_indices()
        if not owned:
            return []
        if not self.ckpt_path:
            return None
        index_path = os.path.join(self.ckpt_path, "model.safetensors.index.json")
        if not os.path.isfile(index_path):
            return None

        from rtp_llm.utils.ckpt_file_info import (
            SAFETENSORS_DTYPES,
            get_safetensors_header,
            open_direct_or_buffered,
            pread_aligned_span_parallel,
        )

        try:
            with open(index_path) as f:
                idx_data = json.load(f)
                weight_map = idx_data["weight_map"] if "weight_map" in idx_data else {}
        except Exception:
            return None

        shard_specs: List[
            Tuple[int, str, str, Tuple[int, int], str, torch.dtype, int]
        ] = []
        for j in owned:
            key = f"model.oe_embed_tokens{j}.weight"
            fname = weight_map[key] if key in weight_map else None
            if not fname:
                return None
            fpath = os.path.join(self.ckpt_path, fname)
            if not os.path.isfile(fpath) or not fpath.endswith(".safetensors"):
                return None
            header, data_base = get_safetensors_header(fpath)
            meta = _opt(header, key)
            if meta is None:
                return None
            dt = str(_opt(meta, "dtype", ""))
            src_dtype = _opt(SAFETENSORS_DTYPES, dt)
            shape = tuple(int(d) for d in _opt(meta, "shape", ()))
            offsets = _opt(meta, "data_offsets")
            if (
                src_dtype is None
                or len(shape) != 2
                or offsets is None
                or len(offsets) != 2
            ):
                return None
            raw_begin, raw_end = int(offsets[0]), int(offsets[1])
            if raw_end - raw_begin != shape[0] * shape[1] * src_dtype.itemsize:
                return None
            shard_specs.append(
                (
                    j,
                    key,
                    fpath,
                    (shape[0], shape[1]),
                    dt,
                    src_dtype,
                    data_base + raw_begin,
                )
            )

        oe_dim = shard_specs[0][3][1]
        if any(spec[3][1] != oe_dim for spec in shard_specs) or oe_dim != int(
            self.oe_proj_stacked.shape[1]
        ):
            return None
        if len({spec[5] for spec in shard_specs}) != 1:
            return None
        src_dtype = shard_specs[0][5]

        prequant_flags = {spec[4] in ("I8", "F8_E4M3") for spec in shard_specs}
        if len(prequant_flags) != 1:
            return None
        all_prequant = next(iter(prequant_flags))
        will_quant = (self.oe_quant_mode in ("int8", "fp8")) and (not all_prequant)
        if will_quant:
            storage_dtype = (
                torch.int8 if self.oe_quant_mode == "int8" else torch.float8_e4m3fn
            )
        elif all_prequant:
            dt_set = {spec[4] for spec in shard_specs}
            if len(dt_set) != 1:
                return None
            dt0 = next(iter(dt_set))
            storage_dtype = torch.int8 if dt0 == "I8" else torch.float8_e4m3fn
        else:
            storage_dtype = self.oe_proj_stacked.dtype

        total_rows = sum(spec[3][0] for spec in shard_specs)
        merged_tbl = torch.empty(
            (total_rows, oe_dim), device=target_device, dtype=storage_dtype
        )
        merged_scales = (
            torch.empty((total_rows,), device=target_device, dtype=torch.float32)
            if will_quant
            else None
        )

        chunk_rows = 131072
        row_bytes = oe_dim * src_dtype.itemsize
        offsets: List[int] = []
        chunk_tasks: List[Tuple[int, int, int, int]] = []
        row_off = 0
        for shard_idx, (_, _, _, (n_rows, _), _, _, raw_file_off) in enumerate(
            shard_specs
        ):
            offsets.append(row_off)
            for start in range(0, n_rows, chunk_rows):
                rows = min(chunk_rows, n_rows - start)
                chunk_tasks.append(
                    (shard_idx, raw_file_off + start * row_bytes, row_off + start, rows)
                )
            row_off += n_rows

        if chunk_tasks:
            align = 4096
            max_chunk_bytes = max(task[3] for task in chunk_tasks) * row_bytes
            slot_bytes = ((max_chunk_bytes + align + align - 1) // align) * align
            slot_stride = slot_bytes + align
            total_buf = slot_stride * 2
            mm = mmap.mmap(-1, total_buf)
            arr = (ctypes.c_char * total_buf).from_buffer(mm)
            base_ptr = ctypes.addressof(arr)
            slot_ptrs = [
                (base_ptr + idx * slot_stride + align - 1) & ~(align - 1)
                for idx in (0, 1)
            ]
            slot_bufs = [
                (ctypes.c_uint8 * slot_bytes).from_buffer(mm, slot_ptrs[idx] - base_ptr)
                for idx in (0, 1)
            ]
            slot_u8 = [torch.frombuffer(buf, dtype=torch.uint8) for buf in slot_bufs]

            cudart: Optional[ctypes.CDLL] = None
            registered = False
            if target_device.type == "cuda":
                torch.cuda.set_device(target_device)
                cudart = _get_cudart()
                if cudart is not None:
                    rc = cudart.cudaHostRegister(
                        ctypes.c_void_p(base_ptr), total_buf, 1
                    )
                    if rc != 0:
                        _clear_cuda_error(cudart, target_device)
                        rc = cudart.cudaHostRegister(
                            ctypes.c_void_p(base_ptr), total_buf, 0
                        )
                    if rc == 0:
                        registered = True
                    else:
                        _clear_cuda_error(cudart, target_device)

            shard_fds: List[Tuple[int, bool]] = []
            io_pool = concurrent.futures.ThreadPoolExecutor(max_workers=8)
            prefetch_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
            cur_fut: Optional[concurrent.futures.Future[Tuple[int, int, int, int]]] = (
                None
            )
            try:
                for _, _, fpath, _, _, _, _ in shard_specs:
                    shard_fds.append(open_direct_or_buffered(fpath))

                def _fetch_chunk(
                    slot_id: int, task_idx: int
                ) -> Tuple[int, int, int, int]:
                    shard_idx, file_off, dst_row, rows = chunk_tasks[task_idx]
                    fd, direct_fd = shard_fds[shard_idx]
                    nbytes = rows * row_bytes
                    lead, _ = pread_aligned_span_parallel(
                        io_pool,
                        fd,
                        direct_fd,
                        shard_specs[shard_idx][2],
                        slot_ptrs[slot_id],
                        file_off,
                        nbytes,
                        num_chunks=8,
                        align=align,
                    )
                    if lead % src_dtype.itemsize != 0:
                        ctypes.memmove(
                            slot_ptrs[slot_id], slot_ptrs[slot_id] + lead, nbytes
                        )
                        lead = 0
                    return slot_id, dst_row, rows, lead

                cur_fut = prefetch_pool.submit(_fetch_chunk, 0, 0)
                for task_idx in range(len(chunk_tasks)):
                    assert cur_fut is not None
                    slot_id, dst_row, rows, lead = cur_fut.result()
                    cur_fut = None
                    if task_idx + 1 < len(chunk_tasks):
                        cur_fut = prefetch_pool.submit(
                            _fetch_chunk, 1 - slot_id, task_idx + 1
                        )
                    nbytes = rows * row_bytes
                    cpu_view = (
                        slot_u8[slot_id][lead : lead + nbytes]
                        .view(src_dtype)
                        .reshape(rows, oe_dim)
                    )
                    chunk = cpu_view.to(device=target_device)
                    if will_quant:
                        q_chunk, q_sc = quantize_oe_table(chunk, self.oe_quant_mode)
                        merged_tbl.narrow(0, dst_row, rows).copy_(q_chunk)
                        assert merged_scales is not None
                        merged_scales.narrow(0, dst_row, rows).copy_(q_sc)
                        del q_chunk, q_sc
                    else:
                        merged_tbl.narrow(0, dst_row, rows).copy_(
                            chunk.to(dtype=storage_dtype)
                        )
                    del chunk, cpu_view
            finally:
                if cur_fut is not None:
                    cur_fut.cancel()
                    try:
                        cur_fut.result()
                    except BaseException:
                        pass
                prefetch_pool.shutdown(wait=True)
                io_pool.shutdown(wait=True)
                for shard_idx, (fd, direct_fd) in enumerate(shard_fds):
                    try:
                        os.close(fd)
                    except OSError:
                        pass
                    fpath = shard_specs[shard_idx][2]
                    if not direct_fd and not any(
                        spec[2] == fpath for spec in shard_specs[shard_idx + 1 :]
                    ):
                        _try_drop_oe_page_cache(fpath)
                del slot_u8
                del slot_bufs
                if registered and cudart is not None:
                    torch.cuda.set_device(target_device)
                    cudart.cudaHostUnregister(ctypes.c_void_p(base_ptr))
                del arr
                mm.close()

        for idx_pos, (j, _, _, (n_rows, _), _, _, _) in enumerate(shard_specs):
            start_row = offsets[idx_pos]
            self.sharded_oe_tables[j] = merged_tbl.narrow(0, start_row, n_rows)
            if merged_scales is not None:
                self.sharded_oe_scales[j] = merged_scales.narrow(0, start_row, n_rows)

        self._sharded_merged_table = merged_tbl
        self._sharded_merged_scales = merged_scales
        self._sharded_table_offsets = torch.tensor(
            offsets, device=target_device, dtype=torch.int64
        )
        self.oe_embed_merged = None
        self._cpu_oe_tables = None
        return owned

    def _build_sharded_tables_from_source(
        self, target_device: torch.device
    ) -> Dict[int, torch.Tensor]:
        owned = self._owned_sharded_indices()
        if not owned:
            self.oe_embed_merged = None
            self._cpu_oe_tables = None
            return {}

        proj_dtype = self.oe_proj_stacked.dtype
        if self.oe_embed_merged is not None:
            mods_cpu, _, offs_cpu = build_oe_hash_tables(
                vocab_size=int(self.model_config.vocab_size),
                oe_vocab_size_ratio=self.oe_ratio,
                oe_n=self.oe_n,
                oe_k=self.oe_k,
                merged_offsets=True,
                device="cpu",
            )
            full_rows = int(offs_cpu[-1] + mods_cpu[-1])
            owned_rows = sum(int(mods_cpu[j]) for j in owned)
            merged_rows = int(self.oe_embed_merged.shape[0])
            sharded: Dict[int, torch.Tensor] = {}

            if merged_rows == owned_rows and owned_rows != full_rows:
                acc = 0
                for j in owned:
                    n_rows = int(mods_cpu[j])
                    tbl_slice = self.oe_embed_merged[acc : acc + n_rows]
                    acc += n_rows
                    if self.oe_quant_mode != "none":
                        sharded[j] = tbl_slice
                    else:
                        sharded[j] = tbl_slice.to(
                            device=target_device, dtype=proj_dtype
                        )
            elif merged_rows == full_rows:
                for j in owned:
                    start = int(offs_cpu[j])
                    end = start + int(mods_cpu[j])
                    tbl_slice = self.oe_embed_merged[start:end]
                    if self.oe_quant_mode != "none":
                        sharded[j] = tbl_slice
                    else:
                        sharded[j] = tbl_slice.to(
                            device=target_device, dtype=proj_dtype
                        ).clone()
            else:
                raise ValueError(
                    f"Unexpected lc_oe_embed_merged row count {merged_rows}: "
                    f"expected full={full_rows} or owned={owned_rows}"
                )
            self.oe_embed_merged = None
            return sharded

        if self._cpu_oe_tables is not None:
            sharded = {
                j: (
                    self._cpu_oe_tables[j]
                    if self.oe_quant_mode != "none"
                    else self._cpu_oe_tables[j].to(
                        device=target_device, dtype=proj_dtype
                    )
                )
                for j in owned
            }
            self._cpu_oe_tables = None
            return sharded

        loaded = self._load_cpu_oe_tables(owned)
        return {
            j: (
                tbl
                if self.oe_quant_mode != "none"
                else tbl.to(device=target_device, dtype=proj_dtype)
            )
            for j, tbl in loaded.items()
        }

    def _ensure_cpu_oe_tables(self) -> List[torch.Tensor]:
        if self._cpu_oe_tables is not None:
            return self._cpu_oe_tables
        if self._shm_prepare() == "mapped":
            assert self._cpu_oe_tables is not None
            return self._cpu_oe_tables
        loaded = self._load_cpu_oe_tables(range(self.n_grams))
        self._cpu_oe_tables = [loaded[j] for j in range(self.n_grams)]
        return self._cpu_oe_tables

    def _maybe_quantize_host_tables(
        self, tables: List[torch.Tensor], target_device: torch.device
    ) -> List[torch.Tensor]:
        """Quantize CPU-offload OE tables to INT8/FP8 in place."""
        if self.oe_quant_mode not in ("int8", "fp8"):
            return tables
        quant_dtypes = (torch.int8, torch.float8_e4m3fn)
        if self._cpu_oe_scales is not None or all(
            t.dtype in quant_dtypes for t in tables
        ):
            return tables

        scales_parts: List[torch.Tensor] = []
        offsets: List[int] = []
        total_rows = 0
        for j, tbl in enumerate(tables):
            if tbl.device.type == "cpu" and target_device.type == "cuda":
                q_tbl, q_sc = quantize_oe_table_host(
                    tbl, self.oe_quant_mode, target_device
                )
            else:
                q_tbl, q_sc = quantize_oe_table(tbl, self.oe_quant_mode)
            tables[j] = q_tbl
            scales_parts.append(
                q_sc.reshape(-1).to(device=target_device, dtype=torch.float32)
            )
            offsets.append(total_rows)
            total_rows += int(q_sc.numel())
        self._cpu_oe_scales = (
            torch.cat(scales_parts)
            if scales_parts
            else torch.empty((0,), device=target_device, dtype=torch.float32)
        )
        self._cpu_oe_scale_offsets = torch.tensor(
            offsets, device=target_device, dtype=torch.int64
        )
        self._cpu_oe_scale_offsets_list = offsets
        return tables

    def _gather_cpu_table_rows(
        self,
        tbl: torch.Tensor,
        ids_cpu: torch.Tensor,
        table_row_offset: int,
        target_device: torch.device,
        target_dtype: torch.dtype,
    ) -> torch.Tensor:
        rows = tbl[ids_cpu].to(device=target_device, non_blocking=True)
        if self._cpu_oe_scales is None:
            return rows.to(target_dtype)
        ids_gpu = ids_cpu.to(device=target_device, non_blocking=True)
        scales = self._cpu_oe_scales.narrow(
            0, table_row_offset, int(tbl.shape[0])
        ).index_select(0, ids_gpu)
        return (rows.float() * scales.unsqueeze(-1)).to(target_dtype)

    def _ensure_uva_setup(
        self, tables: List[torch.Tensor], target_device: torch.device
    ) -> None:
        if self._uva_probed:
            return
        self._uva_probed = True

        mode = self._uva_mode
        if mode in ("0", "false", "off", "no"):
            return
        if target_device.type != "cuda" or not tables:
            return

        first_dtype = tables[0].dtype
        first_dim = tables[0].shape[1] if tables[0].dim() == 2 else 0
        if first_dim <= 0 or any(
            t.dim() != 2
            or t.shape[1] != first_dim
            or t.dtype != first_dtype
            or not t.is_contiguous()
            for t in tables
        ):
            logger.debug(
                "LongCat OE UVA skipped: tables must be contiguous 2D with uniform shape/dtype."
            )
            return

        cudart = _get_cudart()
        if cudart is None:
            logger.debug("LongCat OE UVA skipped: libcudart unavailable.")
            return

        is_force = mode in ("1", "true", "on", "yes")
        total_bytes = sum(t.numel() * t.element_size() for t in tables)
        allow_register = (
            is_force
            or self._tables_from_shm
            or (total_bytes <= self._uva_auto_max_bytes)
        )

        dev_ptrs: List[int] = []
        newly_registered: List[int] = []
        for j, tbl in enumerate(tables):
            dev_ptr, registered = _register_host_table_uva(
                cudart,
                tbl,
                allow_register=allow_register,
                device=target_device,
                allow_unregistered=self._tables_from_shm,
            )
            if dev_ptr == 0 and allow_register:
                logger.warning(
                    "LongCat OE UVA host registration failed for table %d (nbytes=%d); "
                    "clearing CUDA error state.",
                    j,
                    tbl.numel() * tbl.element_size(),
                )
            if registered:
                newly_registered.append(int(tbl.data_ptr()))
            dev_ptrs.append(dev_ptr)

        if all(p != 0 for p in dev_ptrs):
            self._registered_uva_addrs.extend(newly_registered)
            self._uva_host_ptrs = torch.tensor(
                dev_ptrs, device=target_device, dtype=torch.int64
            )
            self._uva_oe_dim = int(first_dim)
            self._uva_dtype = first_dtype
            self._uva_partial_indices = list(range(len(tables)))
            self._uva_cpu_indices = []
            return

        if is_force and any(p != 0 for p in dev_ptrs):
            self._registered_uva_addrs.extend(newly_registered)
            self._uva_partial_indices = [j for j, p in enumerate(dev_ptrs) if p != 0]
            self._uva_cpu_indices = [j for j, p in enumerate(dev_ptrs) if p == 0]
            self._uva_host_ptrs = torch.tensor(
                [dev_ptrs[j] for j in self._uva_partial_indices],
                device=target_device,
                dtype=torch.int64,
            )
            self._uva_partial_idx_tensor = torch.tensor(
                self._uva_partial_indices, device=target_device, dtype=torch.int64
            )
            self._uva_cpu_idx_tensor = torch.tensor(
                self._uva_cpu_indices, device=target_device, dtype=torch.int64
            )
            self._uva_oe_dim = int(first_dim)
            self._uva_dtype = first_dtype
            return

        _unregister_uva_addrs(cudart, newly_registered)

    def _compute_ngram_ids(
        self,
        input_ids: torch.Tensor,
        oe_kv_cache: Optional[LayerKVCache],
        oe_attn_inputs: Optional[PyAttentionInputs],
        cp_params: Optional[Any],
    ) -> torch.Tensor:
        if oe_kv_cache is None or oe_attn_inputs is None:
            return compute_oe_ngram_ids_ragged(
                input_ids,
                cu_seqlens=None,
                mods=self.mods,
                weights=self.hash_weights,
                table_offsets=self.table_offsets,
                eos_token_id=self.eos_token_id,
                ignore_min=self.ignore_min,
                ignore_max=self.ignore_max,
            )

        oe_kv_view = oe_kv_cache.kv_cache_base.view(torch.int32).view(
            -1, oe_kv_cache.seq_size_per_block
        )

        if (
            bool(oe_attn_inputs.is_prefill)
            and self._prefill_cp_enabled()
            and cp_params is not None
        ):
            gathered_ids = all_gather(input_ids.contiguous(), group=Group.TP).reshape(
                -1
            )
            full_ids = gathered_ids[cp_params.kv_restore_unpad_indices]
            cu_kv_full = cp_params.cu_kv_seqlens_global
            if oe_attn_inputs.prefix_lengths.numel() > 0:
                pref = oe_attn_inputs.prefix_lengths_device
            else:
                pref = torch.zeros(
                    (max(cu_kv_full.numel() - 1, 1),),
                    device=input_ids.device,
                    dtype=torch.int32,
                )
            new_lens = (cu_kv_full[1:] - cu_kv_full[:-1] - pref).clamp(min=0)
            cu_q_full = torch.cat(
                [pref.new_zeros((1,)), torch.cumsum(new_lens, dim=0).to(torch.int32)]
            )
            full_ngrams = write_and_compute_oe_ngram_ids_paged(
                full_ids,
                cu_q_full,
                pref,
                oe_kv_view,
                oe_attn_inputs.kv_cache_kernel_block_id_device,
                self.mods,
                self.hash_weights,
                self.table_offsets,
                eos_token_id=self.eos_token_id,
                ignore_min=self.ignore_min,
                ignore_max=self.ignore_max,
            )
            self._maybe_write_cache_store(oe_attn_inputs, oe_kv_cache)
            out = full_ngrams.new_zeros((self.n_grams, input_ids.shape[0]))
            if cp_params.total_local_ids.numel() > 0:
                out[:, cp_params.total_local_ids] = full_ngrams[
                    :, cp_params.total_global_ids
                ]
            return out

        if bool(oe_attn_inputs.is_prefill) or bool(oe_attn_inputs.is_target_verify):
            pref_dev = oe_attn_inputs.prefix_lengths_device
            if pref_dev is None:
                pref_cpu = oe_attn_inputs.prefix_lengths
                pref_dev = (
                    pref_cpu.to(device=input_ids.device, non_blocking=True)
                    if pref_cpu is not None and pref_cpu.numel() > 0
                    else torch.zeros(
                        (
                            max(
                                1,
                                int(oe_attn_inputs.cu_seqlens_device.numel()) - 1,
                            ),
                        ),
                        dtype=torch.int32,
                        device=input_ids.device,
                    )
                )
        if bool(oe_attn_inputs.is_prefill):
            ngram_ids = write_and_compute_oe_ngram_ids_paged(
                input_ids,
                oe_attn_inputs.cu_seqlens_device,
                pref_dev,
                oe_kv_view,
                oe_attn_inputs.kv_cache_kernel_block_id_device,
                self.mods,
                self.hash_weights,
                self.table_offsets,
                eos_token_id=self.eos_token_id,
                ignore_min=self.ignore_min,
                ignore_max=self.ignore_max,
            )
            self._maybe_write_cache_store(oe_attn_inputs, oe_kv_cache)
            return ngram_ids

        if bool(oe_attn_inputs.is_target_verify):
            cu_verify = oe_attn_inputs.decode_cu_seqlens_device
            if cu_verify is None:
                cu_verify = oe_attn_inputs.cu_seqlens_device
            return write_and_compute_oe_ngram_ids_paged(
                input_ids,
                cu_verify,
                pref_dev,
                oe_kv_view,
                oe_attn_inputs.kv_cache_kernel_block_id_device,
                self.mods,
                self.hash_weights,
                self.table_offsets,
                eos_token_id=self.eos_token_id,
                ignore_min=self.ignore_min,
                ignore_max=self.ignore_max,
            )

        return write_and_compute_oe_ngram_ids_paged(
            input_ids,
            None,
            oe_attn_inputs.sequence_lengths_plus_1_device,
            oe_kv_view,
            oe_attn_inputs.kv_cache_kernel_block_id_device,
            self.mods,
            self.hash_weights,
            self.table_offsets,
            eos_token_id=self.eos_token_id,
            ignore_min=self.ignore_min,
            ignore_max=self.ignore_max,
            decode_single_token=True,
            is_seq_len_plus_1=True,
        )

    @staticmethod
    def _maybe_write_cache_store(
        oe_attn_inputs: PyAttentionInputs,
        oe_kv_cache: LayerKVCache,
    ) -> None:
        if not oe_attn_inputs.is_prefill:
            return
        write_impl = common.create_write_cache_store_impl(oe_attn_inputs)
        if write_impl is not None:
            common.apply_write_cache_store(write_impl, oe_attn_inputs, oe_kv_cache)
        elif (
            oe_attn_inputs.cache_store_inputs is not None
            and oe_attn_inputs.cache_store_writer is not None
        ):
            oe_attn_inputs.cache_store_writer.write(
                oe_attn_inputs.cache_store_inputs, oe_kv_cache
            )

    def _use_token_major_lookup(self) -> bool:
        return (
            not self._sharded_mode
            and self.oe_proj_stacked.dim() == 3
            and self.oe_proj_stacked.is_contiguous()
            and not self._uva_cpu_indices
        )

    def _get_oe_proj_2d(self, hidden_size: int) -> torch.Tensor:
        if (
            self._oe_proj_2d_cache is None
            or self._oe_proj_2d_src is not self.oe_proj_stacked
            or self._oe_proj_2d_cache.data_ptr() != self.oe_proj_stacked.data_ptr()
            or self._oe_proj_2d_hidden != hidden_size
        ):
            self._oe_proj_2d_src = self.oe_proj_stacked
            self._oe_proj_2d_hidden = hidden_size
            self._oe_proj_2d_cache = self.oe_proj_stacked.view(-1, hidden_size)
        return self._oe_proj_2d_cache

    def _lookup_oe(
        self,
        ngram_ids: torch.Tensor,
        target_device: torch.device,
        target_dtype: torch.dtype,
    ) -> torch.Tensor:
        token_major = self._use_token_major_lookup()
        if self.oe_embed_merged is not None:
            if self.oe_embed_merged_scales is not None:
                if token_major:
                    return lookup_quantized_oe_token_major(
                        ngram_ids,
                        self.oe_embed_merged,
                        self.oe_embed_merged_scales,
                        out_dtype=target_dtype,
                    )
                return lookup_quantized_oe(
                    ngram_ids,
                    self.oe_embed_merged,
                    self.oe_embed_merged_scales,
                    out_dtype=target_dtype,
                )
            if token_major and ngram_ids.is_cuda and self.oe_embed_merged.is_cuda:
                if (
                    self._merged_zero_offsets is None
                    or self._merged_zero_offsets.device != self.oe_embed_merged.device
                ):
                    self._merged_zero_offsets = torch.zeros(
                        (self.n_grams,),
                        device=self.oe_embed_merged.device,
                        dtype=torch.int64,
                    )
                return lookup_merged_sharded_oe(
                    ngram_ids,
                    self._merged_zero_offsets,
                    self.oe_embed_merged,
                    out_dtype=target_dtype,
                )
            return F.embedding(ngram_ids, self.oe_embed_merged).to(target_dtype)

        tables = self._ensure_cpu_oe_tables()
        tables = self._maybe_quantize_host_tables(tables, target_device)
        self._cpu_oe_tables = tables
        tables = self._shm_write_tables(tables)
        self._ensure_uva_setup(tables, target_device)

        if self._uva_host_ptrs is not None and self._uva_dtype is not None:
            dequant = self._cpu_oe_scales is not None
            offsets = self._cpu_oe_scale_offsets if dequant else None
            if not self._uva_cpu_indices:
                oe_emb = gather_oe_host_uva(
                    ngram_ids,
                    self._uva_host_ptrs,
                    self._uva_oe_dim,
                    self._uva_dtype,
                    scales=self._cpu_oe_scales,
                    scale_offsets=offsets,
                    out_dtype=target_dtype if dequant else None,
                    token_major=token_major,
                )
                return (
                    oe_emb if oe_emb.dtype == target_dtype else oe_emb.to(target_dtype)
                )

            out = torch.empty(
                (self.n_grams, ngram_ids.shape[1], self._uva_oe_dim),
                device=target_device,
                dtype=target_dtype,
            )
            assert self._uva_partial_idx_tensor is not None
            assert self._uva_cpu_idx_tensor is not None
            uva_ids = ngram_ids.index_select(0, self._uva_partial_idx_tensor)
            partial_offsets = (
                offsets.index_select(0, self._uva_partial_idx_tensor)
                if offsets is not None
                else None
            )
            uva_emb = gather_oe_host_uva(
                uva_ids,
                self._uva_host_ptrs,
                self._uva_oe_dim,
                self._uva_dtype,
                scales=self._cpu_oe_scales,
                scale_offsets=partial_offsets,
                out_dtype=target_dtype if dequant else None,
            )
            if uva_emb.dtype != target_dtype:
                uva_emb = uva_emb.to(target_dtype)
            out.index_copy_(0, self._uva_partial_idx_tensor, uva_emb)

            cpu_ids = ngram_ids[self._uva_cpu_indices].detach().cpu()
            cpu_chunks = [
                self._gather_cpu_table_rows(
                    tables[j],
                    cpu_ids[idx],
                    (
                        self._cpu_oe_scale_offsets_list[j]
                        if self._cpu_oe_scale_offsets_list
                        else 0
                    ),
                    target_device,
                    target_dtype,
                )
                for idx, j in enumerate(self._uva_cpu_indices)
            ]
            out.index_copy_(0, self._uva_cpu_idx_tensor, torch.stack(cpu_chunks, dim=0))
            return out

        ids_cpu = ngram_ids.detach().cpu()
        chunks = [
            self._gather_cpu_table_rows(
                tables[j],
                ids_cpu[j],
                (
                    self._cpu_oe_scale_offsets_list[j]
                    if self._cpu_oe_scale_offsets_list
                    else 0
                ),
                target_device,
                target_dtype,
            )
            for j in range(self.n_grams)
        ]
        if token_major:
            return torch.cat(chunks, dim=-1)
        return torch.stack(chunks, dim=0)

    def _needs_gather_scatter_sharded(self) -> bool:
        dp_size = int(self.parallelism_config.dp_size or 1)
        is_dp = dp_size > 1 and self.shard_group in (Group.STAGE, Group.DP)
        return (
            self._sharded_mode
            and self._all_reduce_fn is None
            and self.shard_world_size > 1
            and self.shard_group is not None
            and (is_dp or self._prefill_cp_enabled())
        )

    def _lookup_sharded_table(self, j: int, ids: torch.Tensor) -> torch.Tensor:
        tbl = self.sharded_oe_tables[j]
        proj_dtype = self.oe_proj_stacked.dtype
        if j in self.sharded_oe_scales:
            return lookup_quantized_oe(
                ids, tbl, self.sharded_oe_scales[j], out_dtype=proj_dtype
            )
        emb = F.embedding(ids, tbl)
        return emb if emb.dtype == proj_dtype else emb.to(proj_dtype)

    def _compute_local_sharded_sum(
        self,
        ids_per_owned: Sequence[torch.Tensor],
        t_tokens: int,
        target_device: torch.device,
        hidden_size: int,
    ) -> torch.Tensor:
        comm_dtype = self.oe_proj_stacked.dtype
        if not self._sharded_indices or t_tokens == 0:
            return torch.zeros(
                (t_tokens, hidden_size),
                device=target_device,
                dtype=comm_dtype,
            )
        assert self._sharded_proj_stacked is not None
        local_emb = torch.stack(
            [
                self._lookup_sharded_table(j, ids_j)
                for j, ids_j in zip(self._sharded_indices, ids_per_owned)
            ],
            dim=0,
        )
        local_proj = torch.bmm(local_emb, self._sharded_proj_stacked)
        if local_proj.shape[0] == 1:
            return local_proj[0].to(comm_dtype)
        return local_proj.sum(dim=0, dtype=torch.float32).to(comm_dtype)

    def _compute_local_sharded_sum_merged(
        self,
        ids_2d: torch.Tensor,
        t_tokens: int,
        target_device: torch.device,
        hidden_size: int,
        *,
        use_owned_idx: bool = True,
    ) -> torch.Tensor:
        comm_dtype = self.oe_proj_stacked.dtype
        if not self._sharded_indices or t_tokens == 0:
            return torch.zeros(
                (t_tokens, hidden_size),
                device=target_device,
                dtype=comm_dtype,
            )
        if (
            self._sharded_merged_table is not None
            and self._sharded_table_offsets is not None
            and self._sharded_proj_2d is not None
        ):
            local_emb_2d = lookup_merged_sharded_oe(
                ids_2d,
                self._sharded_table_offsets,
                self._sharded_merged_table,
                out_dtype=comm_dtype,
                scales=self._sharded_merged_scales,
                owned_indices=self._sharded_idx_tensor if use_owned_idx else None,
            )
            return torch.mm(local_emb_2d, self._sharded_proj_2d)
        if use_owned_idx:
            ids_seq = [ids_2d[j] for j in self._sharded_indices]
        else:
            ids_seq = [ids_2d[k] for k in range(len(self._sharded_indices))]
        return self._compute_local_sharded_sum(
            ids_seq, t_tokens, target_device, hidden_size
        )

    def _compute_sharded_partial(
        self,
        ngram_ids: torch.Tensor,
        target_device: torch.device,
        hidden_size: int,
        synced_max_tokens: Optional[int] = None,
    ) -> torch.Tensor:
        comm_dtype = self.oe_proj_stacked.dtype
        if self._needs_gather_scatter_sharded():
            assert self.shard_group is not None
            t_r = int(ngram_ids.shape[1])
            local_ngrams_t = ngram_ids.transpose(0, 1).contiguous()
            capturing_or_warmup = torch.cuda.is_current_stream_capturing() or (
                "RTP_LLM_CUDA_GRAPH_WARMUP_FORWARD" in os.environ
                and os.environ["RTP_LLM_CUDA_GRAPH_WARMUP_FORWARD"] == "1"
            )
            if capturing_or_warmup:
                t_max = max(t_r, int(self._dp_capture_pad_tokens))
                if t_max == 0:
                    return torch.zeros(
                        (0, hidden_size), device=target_device, dtype=comm_dtype
                    )
                send_ngrams = (
                    F.pad(local_ngrams_t, (0, 0, 0, t_max - t_r), value=0)
                    if t_r < t_max
                    else local_ngrams_t
                )
            else:
                if (
                    synced_max_tokens is not None
                    and self.shard_group == Group.STAGE
                ):
                    t_max = max(t_r, int(synced_max_tokens))
                else:
                    t_tensor = torch.tensor(
                        [t_r], device=target_device, dtype=torch.int64
                    )
                    t_lens = all_gather(t_tensor, group=self.shard_group)
                    t_max = int(t_lens.max().item())
                if t_max == 0:
                    return torch.zeros(
                        (0, hidden_size), device=target_device, dtype=comm_dtype
                    )
                send_ngrams = (
                    F.pad(local_ngrams_t, (0, 0, 0, t_max - t_r), value=0)
                    if t_r < t_max
                    else local_ngrams_t
                )

            all_ids = all_gather(send_ngrams, group=self.shard_group)
            total_t = int(all_ids.shape[0])
            if self._sharded_indices:
                partial_all = self._compute_local_sharded_sum_merged(
                    all_ids.transpose(0, 1),
                    total_t,
                    target_device,
                    hidden_size,
                    use_owned_idx=True,
                ).contiguous()
            else:
                partial_all = torch.zeros(
                    (total_t, hidden_size),
                    device=target_device,
                    dtype=comm_dtype,
                )
            # For small decode batches where 1-shot NVLink Push AR applies,
            # inplace all_reduce + local slice avoids NCCL reduce_scatter launch
            # latency while remaining bit-compatible and CUDA-Graph safe. Large
            # prefills use BF16 reduce_scatter (2x less traffic than FP32).
            nvlink_comm = get_nvlink_comm(self.shard_group)
            if (
                nvlink_comm is not None
                and nvlink_comm.can_all_reduce(partial_all)
                and partial_all.numel() * partial_all.element_size()
                <= nvlink_comm.one_shot_threshold_bytes
            ):
                reduced = all_reduce(partial_all, group=self.shard_group, inplace=True)
                start = int(nvlink_comm.rank) * t_max
                return reduced[start : start + t_r]
            partial = reduce_scatter(partial_all, group=self.shard_group)
            return partial[:t_r]

        partial = self._compute_local_sharded_sum_merged(
            ngram_ids,
            int(ngram_ids.shape[1]),
            target_device,
            hidden_size,
            use_owned_idx=True,
        )

        if self._all_reduce_fn is not None:
            reduced = self._all_reduce_fn(partial)
            if reduced is not None:
                partial = reduced
        elif self.shard_world_size > 1:
            if self.shard_group is None:
                raise ValueError(
                    "shard_group must be set when shard_world_size > 1 without all_reduce_fn"
                )
            partial = all_reduce(partial, group=self.shard_group, inplace=True)
        return partial

    def _project_and_merge_non_sharded(
        self,
        word_emb: torch.Tensor,
        oe_emb: torch.Tensor,
        oe_input_ids: torch.Tensor,
        ignore_mask: Optional[torch.Tensor],
        prefetched_emb: Optional[torch.Tensor],
    ) -> torch.Tensor:
        t_tokens = int(word_emb.shape[0])
        hidden_size = int(word_emb.shape[1])
        if oe_emb.dim() == 2 and self.oe_proj_stacked.is_contiguous():
            oe_proj_2d = self._get_oe_proj_2d(hidden_size)
            oe_sum = torch.mm(oe_emb, oe_proj_2d)
            if prefetched_emb is not None:
                prefetched_emb.record_stream(torch.cuda.current_stream())
            return fused_oe_partial_mean(
                word_emb,
                oe_sum,
                oe_input_ids,
                n_grams=self.n_grams,
                ignore_min=self.ignore_min,
                ignore_max=self.ignore_max,
                ignore_mask=ignore_mask,
            )
        if self.oe_proj_stacked.is_contiguous() and (t_tokens == 1 or t_tokens >= 64):
            oe_emb_2d = (
                oe_emb.reshape(1, -1)
                if t_tokens == 1
                else oe_emb.transpose(0, 1).contiguous().reshape(t_tokens, -1)
            )
            oe_proj_2d = self._get_oe_proj_2d(hidden_size)
            oe_sum = torch.mm(oe_emb_2d, oe_proj_2d)
            if prefetched_emb is not None:
                prefetched_emb.record_stream(torch.cuda.current_stream())
            return fused_oe_partial_mean(
                word_emb,
                oe_sum,
                oe_input_ids,
                n_grams=self.n_grams,
                ignore_min=self.ignore_min,
                ignore_max=self.ignore_max,
                ignore_mask=ignore_mask,
            )

        oe_proj_out = torch.bmm(oe_emb, self.oe_proj_stacked)
        if prefetched_emb is not None:
            prefetched_emb.record_stream(torch.cuda.current_stream())
        return fused_oe_17way_mean(
            word_emb,
            oe_proj_out,
            oe_input_ids,
            ignore_min=self.ignore_min,
            ignore_max=self.ignore_max,
            ignore_mask=ignore_mask,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        oe_kv_cache: Optional[LayerKVCache] = None,
        oe_attn_inputs: Optional[PyAttentionInputs] = None,
        cp_params: Optional[Any] = None,
        position_ids: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.Tensor] = None,
        text_tokens_mask: Optional[torch.Tensor] = None,
        oe_prefetch: Optional[Dict[str, Any]] = None,
        synced_max_tokens: Optional[int] = None,
    ) -> torch.Tensor:
        if input_ids.shape[0] == 0:
            tp_size = max(1, int(self.embed_tokens.tp_size))
            hidden_dim = int(self.embed_tokens.weight.size(-1)) * tp_size
            empty_emb = torch.empty(
                (0, hidden_dim),
                dtype=self.embed_tokens.weight.dtype,
                device=input_ids.device,
            )
            if self._sharded_mode and self._needs_gather_scatter_sharded():
                empty_ngrams = input_ids.new_empty((self.n_grams, 0), dtype=torch.int64)
                self._compute_sharded_partial(
                    empty_ngrams,
                    empty_emb.device,
                    hidden_dim,
                    synced_max_tokens=synced_max_tokens,
                )
            self._prefetch_state = None
            return empty_emb

        emb_input_ids = (
            input_ids if input_ids.dtype == torch.int32 else input_ids.to(torch.int32)
        )
        word_emb = self.embed_tokens(
            emb_input_ids, position_ids, token_type_ids, text_tokens_mask
        )

        oe_input_ids = input_ids
        if (
            text_tokens_mask is not None
            and text_tokens_mask.numel() == input_ids.numel()
        ):
            oe_input_ids = torch.where(
                text_tokens_mask.bool(),
                input_ids,
                input_ids.new_full((), self.mm_pad_token_id),
            )

        prefetched_emb: Optional[torch.Tensor] = None
        if cp_params is None:
            state = oe_prefetch if oe_prefetch is not None else self._prefetch_state
            prefetched_emb = self._consume_prefetch(
                state,
                input_ids,
                oe_kv_cache,
                oe_attn_inputs,
                text_tokens_mask,
                cp_params,
            )
        else:
            self._prefetch_state = None

        if prefetched_emb is not None:
            ngram_ids = None
        else:
            ngram_ids = self._compute_ngram_ids(
                oe_input_ids, oe_kv_cache, oe_attn_inputs, cp_params
            )

        ignore_mask = None
        if self._ignore_ids_tensor is not None:
            if self._ignore_ids_tensor.device != oe_input_ids.device:
                self._ignore_ids_tensor = self._ignore_ids_tensor.to(
                    oe_input_ids.device
                )
            ignore_mask = torch.isin(oe_input_ids, self._ignore_ids_tensor)

        if self._sharded_mode:
            assert ngram_ids is not None
            partial = self._compute_sharded_partial(
                ngram_ids,
                word_emb.device,
                word_emb.shape[1],
                synced_max_tokens=synced_max_tokens,
            )
            return fused_oe_partial_mean(
                word_emb,
                partial,
                oe_input_ids,
                n_grams=self.n_grams,
                ignore_min=self.ignore_min,
                ignore_max=self.ignore_max,
                ignore_mask=ignore_mask,
            )

        if prefetched_emb is not None:
            oe_emb = prefetched_emb
        else:
            assert ngram_ids is not None
            oe_emb = self._lookup_oe(
                ngram_ids, word_emb.device, self.oe_proj_stacked.dtype
            )
        return self._project_and_merge_non_sharded(
            word_emb, oe_emb, oe_input_ids, ignore_mask, prefetched_emb
        )
