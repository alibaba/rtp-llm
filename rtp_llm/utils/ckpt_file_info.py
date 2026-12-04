import concurrent.futures
import ctypes
import enum
import errno
import json
import logging
import math
import mmap
import os
import queue
import struct
import threading
from pathlib import PosixPath
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import torch
from safetensors import safe_open

import rtp_llm.utils.meta_pickler as meta_pickler
from rtp_llm.utils.time_util import Timer

# ROCm DMA pinning COWs MAP_PRIVATE pages; copying out keeps them file-backed.
ROCM_COPY_OUT = torch.version.hip is not None

# Scratch-mode loads mmap every shard and fault the checkpoint into page
# cache, which stays charged to the pod/job memcg until reclaim; under
# shared-worker memory pressure that OOM-kills ranks mid-load (v4_pro smoke
# case, ~865GB checkpoint, 2026-10). Shed clean file pages once a shard has
# supplied this many bytes of reads. POSIX_FADV_DONTNEED is advisory and only
# evicts clean pages, so a co-located rank that still needs a page simply
# re-faults it from backing store; correctness is unaffected. The switches
# are configured through LoadConfig (--loader_drop_page_cache /
# --loader_drop_page_cache_threshold_mb, env_name wire: LOADER_DROP_PAGE_CACHE*)
# and published here by configure_loader_page_cache() at setup_args time;
# the env read below is the direct-import fallback for paths that never parse
# server args.
_FADVISE_AVAILABLE = (
    getattr(os, "posix_fadvise", None) is not None
    and getattr(os, "POSIX_FADV_DONTNEED", None) is not None
)


def _default_drop_page_cache() -> bool:
    return os.environ.get("LOADER_DROP_PAGE_CACHE", "1") == "1" and _FADVISE_AVAILABLE


def _default_drop_page_cache_threshold() -> int:
    try:
        value = int(os.environ.get("LOADER_DROP_PAGE_CACHE_THRESHOLD_MB", "2048"))
        return max(0, value) * 1024 * 1024
    except ValueError:
        return 2048 * 1024 * 1024


_DROP_PAGE_CACHE: bool = _default_drop_page_cache()
_DROP_PAGE_CACHE_THRESHOLD: int = _default_drop_page_cache_threshold()


def configure_loader_page_cache(enabled: bool, threshold_mb: int) -> None:
    """Publish parsed loader switches (setup_args-time; env write-back keeps
    child processes consistent, mirroring rtp_llm.utils.warmup.configure_warmup)."""
    global _DROP_PAGE_CACHE, _DROP_PAGE_CACHE_THRESHOLD
    _DROP_PAGE_CACHE = bool(enabled) and _FADVISE_AVAILABLE
    _DROP_PAGE_CACHE_THRESHOLD = max(0, int(threshold_mb)) * 1024 * 1024
    os.environ["LOADER_DROP_PAGE_CACHE"] = "1" if bool(enabled) else "0"
    os.environ["LOADER_DROP_PAGE_CACHE_THRESHOLD_MB"] = str(max(0, int(threshold_mb)))


class CkptMetaCache:
    """Process-wide checkpoint metadata cache keyed by file path.

    Caches the parsed header metadata (and other small path-scoped parses
    such as index.json) so repeated ``CkptDatabase(path)`` constructions on
    the same directory skip re-opening every shard: target + eplb + draft
    loaders each used to cold-scan all shards of a shared checkpoint dir
    (4 full scans measured on the dspark smoke, ~91s per role).

    Interface contract:
      * ``get``/``put``/``get_or_load`` take the internal lock; callers
        never lock manually.
      * entries are validated against ``(st_mtime_ns, st_size)`` on every
        ``get``; a rewritten file re-parses on the next miss.
      * values are treated as immutable shared objects (read-only by
        convention). ``CkptDatabase.cleanup_database`` rebinds
        ``CkptFileInfo.metadata = None`` per instance, which never touches
        the cached dict, so a cleaned target database does not poison a
        draft database built afterwards.
      * ``get_or_load`` does NOT hold the lock while calling ``loader``
        (NAS header parses take seconds). Concurrent misses may duplicate
        the parse and both store the same result; benign.

    Values must not be ``None``; ``put`` silently skips ``None`` so a
    miss stays a miss instead of caching a poisoned entry.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: Dict[str, Tuple[int, int, Any]] = {}
        self._hits = 0
        self._misses = 0

    def get(self, path: str) -> Optional[Any]:
        """Return the cached value when the entry exists and (mtime, size)
        still matches; ``None`` on miss, path failure, or stat change."""
        try:
            st = os.stat(path)
        except OSError:
            return None
        key = os.path.abspath(path)
        with self._lock:
            entry = self._entries.get(key)
            if (
                entry is not None
                and entry[0] == st.st_mtime_ns
                and entry[1] == st.st_size
            ):
                self._hits += 1
                return entry[2]
        return None

    def put(self, path: str, value: Any, st: Optional[os.stat_result] = None) -> None:
        """Cache ``value`` under ``st`` (defaults to the current stat of
        ``path``). Unstatable paths and ``None`` values are skipped silently.

        Passing the stat captured BEFORE the value was parsed makes the entry
        store the pre-parse identity: a rewrite landing inside the parse
        window then fails the next ``get`` validation and re-parses, instead
        of pinning old content under the new file's stat forever.
        """
        if value is None:
            return
        if st is None:
            try:
                st = os.stat(path)
            except OSError:
                return
        key = os.path.abspath(path)
        with self._lock:
            self._entries[key] = (st.st_mtime_ns, st.st_size, value)
            self._misses += 1

    def get_or_load(self, path: str, loader: Callable[[str], Any]) -> Any:
        """Cache-first load: return the hit, else parse via ``loader(path)``,
        store, and return. The lock is released while ``loader`` runs.

        The entry is keyed by the stat taken BEFORE the parse: a file
        rewritten during the parse window is recorded under its old stat, so
        the next ``get`` fails validation and re-parses — stale content can
        never stick to the new file's identity.
        """
        value = self.get(path)
        if value is not None:
            return value
        try:
            st = os.stat(path)
        except OSError:
            st = None
        value = loader(path)
        self.put(path, value, st)
        return value

    def stats(self) -> Tuple[int, int]:
        """Return ``(hits, misses)`` for observability logs."""
        with self._lock:
            return (self._hits, self._misses)

    def clear(self) -> None:
        """Drop all entries and reset counters (test isolation)."""
        with self._lock:
            self._entries.clear()
            self._hits = 0
            self._misses = 0


# Per-file header metadata cache shared by every CkptFileInfo construction.
_FILE_META_CACHE = CkptMetaCache()


def _parse_file_meta(file: str) -> Dict[str, Any]:
    """Uncached header parse for one checkpoint file.

    https://huggingface.co/docs/safetensors/metadata_parsing
    """
    if file.endswith(".safetensors"):
        meta = {}
        with safe_open(file, framework="pt") as f_:
            with open(file, "rb") as f:
                length_of_header = struct.unpack("<Q", f.read(8))[0]
                header = f.read(length_of_header)
                metadata = json.loads(header)
            for key in f_.keys():
                meta[key] = metadata[key]["data_offsets"][0]
        return meta
    return torch.load(file, pickle_module=meta_pickler)


class CkptType(enum.Enum):
    torch = "torch"
    safetensors = "safetensors"


class FinetuneType(enum.Enum):
    pretrain = "pretrain"
    lora = "lora"
    ptuning = "ptuning"


class CkptFileInfo:
    """The abstract file for any type checkpoint file."""

    file_name: str
    metadata: Dict[str, Any]

    ckpt_type: CkptType
    finetune_type: FinetuneType

    def __init__(
        self,
        file_name: str,
        finetune_type: FinetuneType = FinetuneType.pretrain,
        tensor_names: Optional[Sequence[str]] = None,
    ) -> None:

        if file_name.endswith((".safetensors")):
            self.ckpt_type = CkptType.safetensors
        elif file_name.endswith((".pth", ".bin", ".pt")):
            self.ckpt_type = CkptType.torch
        else:
            raise Exception(f"unsupport file type : {file_name}")

        self.file_name = file_name
        self.finetune_type = finetune_type
        self._unadvised_read_bytes = 0
        self._fadvise_broken = False
        self._metadata_loaded = False
        if tensor_names is not None and self.is_safetensor():
            # A HuggingFace index already provides every tensor name. Keep a
            # lightweight key-only mapping and defer the remote shard header
            # read until physical read order is explicitly requested.
            self.metadata = dict.fromkeys(tensor_names)
        else:
            self._load_meta(self.file_name)

    def get_tensor_names(self) -> List[str]:
        return [name for name in self.metadata.keys()]

    @property
    def tensor_num(self) -> int:
        return len(self.metadata.keys())

    @property
    def file_size(self) -> int:
        return os.path.getsize(self.file_name)

    def is_safetensor(self) -> bool:
        if self.ckpt_type == CkptType.safetensors:
            return True
        return False

    def get_metadata(self) -> Dict[str, Any]:
        return self.metadata

    def get_tensor_read_order(self, name: str) -> List[str]:
        """
        获取推荐的张量读取顺序，基于物理存储位置优化I/O效率

        返回:
            List[str]: 按实际存储位置排序的张量名称列表

        抛出:
            RuntimeError: 如果文件元数据未正确加载
        """
        if self.is_safetensor() and not self._metadata_loaded:
            self._load_meta(self.file_name)
        if not hasattr(self, "_sorted_tensor_cache"):
            # 延迟初始化排序缓存
            self._sorted_tensor_cache = self._build_sorted_tensor_list()

        return self._sorted_tensor_cache.index(name)

    def _build_sorted_tensor_list(self) -> List[str]:
        """构建按物理存储位置排序的张量列表"""
        if not self.metadata:
            raise RuntimeError("元数据未加载，请先调用 _load_meta")

        if self.is_safetensor():
            # 对safetensors按文件偏移量排序
            return self._safetensors_read_order()
        else:
            # 对其他格式使用文件中的自然顺序
            return self.get_tensor_names()

    def _safetensors_read_order(self) -> List[str]:
        """处理safetensors的物理存储顺序"""
        # 提取带偏移量的元组列表 (tensor_name, offset)
        tensor_offsets = [
            (name, self.metadata[name])
            for name in self.metadata
            if isinstance(self.metadata[name], int)
        ]

        # 按偏移量升序排列
        sorted_tensors = sorted(tensor_offsets, key=lambda x: x[1])

        return [name for name, _ in sorted_tensors]

    def _load_meta(self, file: str) -> None:
        # Header parse goes through the process-wide cache: repeated
        # CkptDatabase constructions on the same directory (target + eplb +
        # draft loaders) reuse the parsed metadata instead of cold-reading
        # every shard header again.
        self.metadata = _FILE_META_CACHE.get_or_load(file, _parse_file_meta)
        self._metadata_loaded = True
        if hasattr(self, "_sorted_tensor_cache"):
            del self._sorted_tensor_cache

    def get_tensor_type(self, tensor_name: str) -> torch.dtype:
        file: str = self.file_name
        if self.is_safetensor():
            with safe_open(file, framework="pt") as f:
                if tensor_name not in f.keys():
                    raise KeyError(f"Tensor '{tensor_name}' not found in the file")
                tensor = f.get_tensor(tensor_name)
                return tensor.dtype
        else:
            data = torch.load(file, map_location="meta")
            if tensor_name not in data:
                raise KeyError(f"Tensor '{tensor_name}' not found in the file")
            return data[tensor_name].dtype

    def _get_safetensor_handle(self):
        if not hasattr(self, "_st_handle") or self._st_handle is None:
            self._st_handle = safe_open(self.file_name, framework="pt")
        return self._st_handle

    def _drop_page_cache(self) -> None:
        # fadvise acts on the file's page cache; a throwaway read-only fd is
        # enough (safetensors does not expose its internal fd).
        try:
            fd = os.open(self.file_name, os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)
        except OSError as e:
            # e.g. a filesystem that rejects fadvise; disable rather than spam.
            self._fadvise_broken = True
            logging.warning(
                f"drop page cache failed for {self.file_name}: {e}; disabled for this shard"
            )

    def _note_bytes_read(self, nbytes: int) -> None:
        if not _DROP_PAGE_CACHE or self._fadvise_broken or nbytes <= 0:
            return
        self._unadvised_read_bytes += nbytes
        if self._unadvised_read_bytes >= _DROP_PAGE_CACHE_THRESHOLD:
            self._unadvised_read_bytes = 0
            self._drop_page_cache()

    def close_safetensor_handle(self):
        if hasattr(self, "_st_handle") and self._st_handle is not None:
            self._st_handle.__exit__(None, None, None)
            self._st_handle = None
            if _DROP_PAGE_CACHE and not self._fadvise_broken:
                # Final shed: this shard's pages are no longer needed by us.
                self._unadvised_read_bytes = 0
                self._drop_page_cache()

    def get_tensor_shape(self, name: str) -> torch.Size:
        return torch.Size(self._get_safetensor_handle().get_slice(name).get_shape())

    def load_tensor_slice(
        self,
        name: str,
        tensor_slice: Tuple[Union[int, slice], ...],
        datatype: torch.dtype,
    ) -> torch.Tensor:
        tensor = self._get_safetensor_handle().get_slice(name)[tensor_slice]
        self._note_bytes_read(tensor.numel() * tensor.element_size())
        return tensor.to(datatype, copy=ROCM_COPY_OUT)

    def load_tensor(self, name: str, datatype: str = torch.float16) -> torch.Tensor:
        """Load a single tensor by name.

        Note: this method is NOT thread-safe — the cached safetensor handle
        is shared across calls and has no internal locking.
        """
        path: str = self.file_name
        if self.is_safetensor():
            f = self._get_safetensor_handle()
            # Count the as-read tensor, before dtype conversion: its bytes are
            # what the mmap faulted into page cache.
            tensor = f.get_tensor(name)
            self._note_bytes_read(tensor.numel() * tensor.element_size())
            return tensor.to(datatype, copy=ROCM_COPY_OUT)
        else:
            meta = self.metadata[name]

            def __preload_tensor_content(file, tensor, meta, storage_offset):
                tensor_offset = meta[1] * torch._utils._element_size(dtype)
                tensor_bytes = tensor.numel() * torch._utils._element_size(dtype)
                with Timer():
                    with open(file, "rb") as f:
                        f.seek(storage_offset + tensor_offset)
                        f.read(tensor_bytes)

            with open(path, "rb") as f:
                size = os.path.getsize(path)
                if isinstance(path, PosixPath):
                    path = path.as_posix()
                overall_storage = torch.UntypedStorage.from_file(path, False, size)
                with torch.serialization._open_zipfile_reader(f) as zip_file_reader:
                    storage_args = meta[0]
                    dtype = storage_args[1].dtype
                    name = "data/" + storage_args[2]
                    n_elements = storage_args[4]
                    n_bytes = n_elements * torch._utils._element_size(dtype)
                    storage_offset = zip_file_reader.get_record_offset(name)
                    storage = overall_storage[storage_offset : storage_offset + n_bytes]
                    typed_storage = torch.storage.TypedStorage(
                        wrap_storage=storage, dtype=dtype, _internal=True
                    )
                    tensor = torch._utils._rebuild_tensor_v2(typed_storage, *meta[1:])
                    # preread tensor content to memory: avoid multi-thread read file (e.g. from Fuse) cause cache miss
                    __preload_tensor_content(path, tensor, meta, storage_offset)
                    tensor = tensor.contiguous().to(datatype)

                    return tensor

    def load_tensors(self, device: str = "cuda", direct_io=True):
        file_path = os.path.abspath(self.file_name)
        if file_path.startswith(("/dev/shm", "/run/shm", "/sys/fs/cgroup")):
            logging.info(f"abs path : {file_path} cannot use direct_io")
            direct_io = False

        if self.is_safetensor():
            try:
                from fast_safetensors import load_safetensors_to_device

                use_shm = True
                logging.info(
                    f"use fast_safetensors to device: {device} direct_io:{direct_io} use_shm:{use_shm}"
                )
                res = load_safetensors_to_device(
                    self.file_name,
                    max_buf_size=2 * 1024 * 1024 * 1024,
                    direct_io=direct_io,
                    use_shm=use_shm,
                    device=device,
                )
                logging.debug("load_safetensors_to_device result: %s", list(res.keys()))
                return res
            except ModuleNotFoundError:
                logging.info(f"use safetensors to device: {device}")
                from safetensors.torch import load_file

                return load_file(self.file_name, device=device)
            except RuntimeError as e:
                logging.info(
                    f"use safetensors to device: {device} instead, because fast load failed: {e},"
                )
                from safetensors.torch import load_file

                return load_file(self.file_name, device=device)
        else:
            return torch.load(self.file_name, map_location=torch.device(device))

    def __lt__(self, other):
        if not isinstance(other, CkptFileInfo):
            raise NotImplementedError(
                f"other's type : {type(other)} is not CkptFileInfo"
            )
        if (
            self.finetune_type == FinetuneType.PRETRAIN
            and other.finetune_type != FinetuneType.PRETRAIN
        ):
            return True
        if (
            self.finetune_type != FinetuneType.PRETRAIN
            and other.finetune_type == FinetuneType.PRETRAIN
        ):
            return False
        # 暂时不支持LoRA 和 PTuning 共存
        assert self.finetune_type == other.finetune_type
        return self.file_name < other.file_name


SAFETENSORS_DTYPES: Dict[str, torch.dtype] = {
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F32": torch.float32,
    "I64": torch.int64,
    "I32": torch.int32,
    "I8": torch.int8,
    "U8": torch.uint8,
    "F8_E4M3": torch.float8_e4m3fn,
}
_ST_HEADER_CACHE = CkptMetaCache()
_PARALLEL_PREAD_THRESHOLD = 16 * 1024 * 1024
_PREAD_CHUNK_BYTES = 16 * 1024 * 1024
_DIRECT_SLICE_THRESHOLD = 4 * 1024 * 1024
_DIRECT_SLAB_BYTES = 8 * 1024 * 1024
_DIRECT_IO_ALIGN = 4096

try:
    _O_DIRECT = os.O_DIRECT
except AttributeError:
    _O_DIRECT = 0o40000

try:
    _POSIX_FADV_DONTNEED = os.POSIX_FADV_DONTNEED
except AttributeError:
    _POSIX_FADV_DONTNEED = 4

_DIRECT_FALLBACK_ERRNOS = frozenset(
    {
        errno.EINVAL,
        errno.EOPNOTSUPP,
        errno.EPERM,
        errno.ENOTSUP,
        errno.ENOSYS,
        errno.ENXIO,
    }
)

_LIBC_LOCK = threading.Lock()
_LIBC_HANDLE: Optional[Any] = None


def _get_libc() -> Any:
    global _LIBC_HANDLE
    with _LIBC_LOCK:
        if _LIBC_HANDLE is None:
            lib = ctypes.CDLL("libc.so.6", use_errno=True)
            lib.pread.argtypes = [
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_longlong,
            ]
            lib.pread.restype = ctypes.c_ssize_t
            _LIBC_HANDLE = lib
        return _LIBC_HANDLE


def drop_file_range_cache(fd: int, offset: int, length: int) -> None:
    """Advise the kernel to release clean page-cache pages for a file span."""
    if not _FADVISE_AVAILABLE or length <= 0:
        return
    try:
        os.posix_fadvise(fd, offset, length, _POSIX_FADV_DONTNEED)
    except (AttributeError, OSError):
        pass


def open_direct_or_buffered(path: str) -> Tuple[int, bool]:
    """Open ``path`` with ``O_DIRECT`` when supported, else buffered ``O_RDONLY``."""
    try:
        fd = os.open(path, os.O_RDONLY | _O_DIRECT)
        return fd, True
    except OSError as exc:
        if exc.errno not in _DIRECT_FALLBACK_ERRNOS:
            raise
        return os.open(path, os.O_RDONLY), False


def pread_exact_fd(fd: int, ptr: int, length: int, offset: int) -> int:
    """Read up to ``length`` bytes from ``fd`` into ``ptr`` at ``offset`` via ``libc.pread``."""
    libc = _get_libc()
    got = 0
    while got < length:
        n = libc.pread(fd, ptr + got, length - got, offset + got)
        if n == 0:
            break
        if n < 0:
            err = ctypes.get_errno()
            if err == errno.EINTR:
                continue
            raise OSError(err, os.strerror(err))
        got += int(n)
    return got


def pread_chunk_direct_or_buffered(
    fd: int,
    direct_fd: bool,
    path: str,
    dst_ptr: int,
    file_offset: int,
    length: int,
    align: int = _DIRECT_IO_ALIGN,
) -> Tuple[int, bool]:
    """Read ``length`` bytes from ``file_offset`` into 4 KiB-aligned ``dst_ptr``.

    Returns ``(lead_offset, used_direct)`` where valid bytes occupy
    ``[dst_ptr + lead_offset, dst_ptr + lead_offset + length)``.
    If an ``O_DIRECT`` read hits an unsupported alignment/FS error, falls back
    transparently to a private buffered fd without mutating the shared ``fd``.
    """
    if length <= 0:
        return 0, direct_fd
    if direct_fd:
        aligned_src = file_offset & ~(align - 1)
        lead = file_offset - aligned_src
        read_len = ((lead + length + align - 1) // align) * align
        try:
            got = pread_exact_fd(fd, dst_ptr, read_len, aligned_src)
            if got < lead + length:
                raise EOFError(
                    f"unexpected EOF in {path} at offset {aligned_src + got}"
                )
            return lead, True
        except OSError as exc:
            if exc.errno not in _DIRECT_FALLBACK_ERRNOS:
                raise
            fb_fd = os.open(path, os.O_RDONLY)
            try:
                got = pread_exact_fd(fb_fd, dst_ptr, length, file_offset)
                if got < length:
                    raise EOFError(
                        f"unexpected EOF in {path} at offset {file_offset + got}"
                    )
                drop_file_range_cache(fb_fd, aligned_src, read_len)
            finally:
                os.close(fb_fd)
            return 0, False

    got = pread_exact_fd(fd, dst_ptr, length, file_offset)
    if got < length:
        raise EOFError(f"unexpected EOF in {path} at offset {file_offset + got}")
    aligned_src = file_offset & ~(align - 1)
    aligned_len = (((file_offset - aligned_src) + length + align - 1) // align) * align
    drop_file_range_cache(fd, aligned_src, aligned_len)
    return 0, False


def pread_aligned_span_parallel(
    pool: concurrent.futures.ThreadPoolExecutor,
    fd: int,
    direct_fd: bool,
    path: str,
    dst_ptr: int,
    file_offset: int,
    length: int,
    *,
    num_chunks: int = 8,
    align: int = _DIRECT_IO_ALIGN,
) -> Tuple[int, bool]:
    """Read ``length`` bytes in parallel into 4 KiB-aligned ``dst_ptr``.

    ``dst_ptr`` must be aligned to ``align`` and have capacity for at least
    ``((file_offset & (align - 1)) + length + align - 1) // align * align`` bytes.
    Returns ``(lead_offset, all_direct)``.
    """
    if length <= 0:
        return 0, direct_fd
    aligned_start = file_offset & ~(align - 1)
    lead = file_offset - aligned_start
    total_aligned = ((lead + length + align - 1) // align) * align
    workers = max(1, min(num_chunks, total_aligned // (4 * 1024 * 1024) or 1))
    if workers == 1:
        return pread_chunk_direct_or_buffered(
            fd, direct_fd, path, dst_ptr, file_offset, length, align
        )

    per = ((total_aligned + workers - 1) // workers)
    per = ((per + align - 1) // align) * align
    spans: List[Tuple[int, int, int]] = []
    cur = 0
    while cur < total_aligned:
        span_end = min(cur + per, total_aligned)
        # Compute exact requested bytes covered by this sub-span (handles EOF tail).
        req_start = max(lead, cur)
        req_end = min(lead + length, span_end)
        req_len = max(0, req_end - req_start)
        if req_len > 0:
            spans.append((cur, req_start, req_len))
        cur = span_end

    def _run_sub(sub_off: int, req_start: int, req_len: int) -> bool:
        sub_lead, ok = pread_chunk_direct_or_buffered(
            fd,
            direct_fd,
            path,
            dst_ptr + sub_off,
            aligned_start + req_start,
            req_len,
            align,
        )
        # Note: if req_start > sub_off (first span with lead > 0), sub_lead == req_start - sub_off
        # when direct_fd succeeded; on buffered fallback sub_lead == 0 so slide into place.
        expected_lead = req_start - sub_off
        if sub_lead != expected_lead:
            ctypes.memmove(dst_ptr + req_start, dst_ptr + sub_off + sub_lead, req_len)
        return ok

    futs = [pool.submit(_run_sub, so, rs, rl) for (so, rs, rl) in spans]
    all_direct = all(f.result() for f in futs)
    return lead, all_direct


def read_safetensors_header_fd(fd: int, path: str) -> Tuple[Dict[str, Any], int]:
    """Read and parse the JSON header + data byte offset of a safetensors fd."""
    hdr_len_bytes = os.pread(fd, 8, 0)
    if len(hdr_len_bytes) != 8:
        raise EOFError(f"short safetensors header length in {path}")
    (hdr_len,) = struct.unpack("<Q", hdr_len_bytes)
    hdr_bytes = os.pread(fd, hdr_len, 8)
    if len(hdr_bytes) != hdr_len:
        raise EOFError(f"short safetensors header in {path}")
    return json.loads(hdr_bytes.decode("utf-8")), 8 + hdr_len


def _parse_safetensors_header_and_base(path: str) -> Tuple[Dict[str, Any], int]:
    fd = os.open(path, os.O_RDONLY)
    try:
        return read_safetensors_header_fd(fd, path)
    finally:
        os.close(fd)


def get_safetensors_header(path: str) -> Tuple[Dict[str, Any], int]:
    """Return cached ``(header_dict, data_base_offset)`` for a safetensors shard."""
    return _ST_HEADER_CACHE.get_or_load(path, _parse_safetensors_header_and_base)


def _pread_span_into_buf(
    fd: int,
    file_base: int,
    buf: memoryview,
    path: str,
    name: str,
    span_start: int,
    span_len: int,
) -> None:
    """Copy a contiguous byte span from an open fd into a CPU tensor buffer."""
    copied = 0
    while copied < span_len:
        chunk = os.pread(fd, span_len - copied, file_base + span_start + copied)
        if not chunk:
            raise EOFError(
                f"unexpected EOF in {path}:{name} at offset {span_start + copied}"
            )
        end = span_start + copied + len(chunk)
        buf[span_start + copied : end] = chunk
        copied += len(chunk)


def pread_tensor_bytes(
    fd: int, file_base: int, tensor: torch.Tensor, path: str, name: str, nbytes: int
) -> None:
    """Populate a preallocated CPU tensor via single or multi-threaded os.pread."""
    if nbytes <= 0:
        return
    buf = memoryview(tensor.view(torch.uint8).reshape(-1).numpy())
    if nbytes < _PARALLEL_PREAD_THRESHOLD:
        _pread_span_into_buf(fd, file_base, buf, path, name, 0, nbytes)
        return
    spans = [
        (off, min(_PREAD_CHUNK_BYTES, nbytes - off))
        for off in range(0, nbytes, _PREAD_CHUNK_BYTES)
    ]
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, len(spans))) as pool:
        futs = [
            pool.submit(_pread_span_into_buf, fd, file_base, buf, path, name, off, ln)
            for off, ln in spans
        ]
        for fut in futs:
            fut.result()


def _pread_direct_into_tensor(
    fd: int,
    direct_fd: bool,
    file_base: int,
    tensor: torch.Tensor,
    path: str,
    name: str,
    nbytes: int,
) -> None:
    """Populate a large CPU tensor via multi-threaded aligned ``O_DIRECT`` slabs."""
    align = _DIRECT_IO_ALIGN
    slab_cap = _DIRECT_SLAB_BYTES - align
    spans = [
        (off, min(slab_cap, nbytes - off))
        for off in range(0, nbytes, slab_cap)
    ]
    num_slabs = min(8, len(spans))
    slab_stride = _DIRECT_SLAB_BYTES + align
    total_buf = slab_stride * num_slabs
    mm = mmap.mmap(-1, total_buf)
    arr = (ctypes.c_char * total_buf).from_buffer(mm)
    base_ptr = ctypes.addressof(arr)
    slab_ptrs = [
        (base_ptr + idx * slab_stride + align - 1) & ~(align - 1)
        for idx in range(num_slabs)
    ]
    dst_ptr = tensor.data_ptr()
    slab_queue: "queue.SimpleQueue[int]" = queue.SimpleQueue()
    for idx in range(num_slabs):
        slab_queue.put(idx)

    def _copy_span(off: int, ln: int) -> None:
        slab_id = slab_queue.get()
        try:
            lead, _ = pread_chunk_direct_or_buffered(
                fd, direct_fd, path, slab_ptrs[slab_id], file_base + off, ln, align
            )
            ctypes.memmove(dst_ptr + off, slab_ptrs[slab_id] + lead, ln)
        finally:
            slab_queue.put(slab_id)

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=num_slabs) as pool:
            futs = [pool.submit(_copy_span, off, ln) for off, ln in spans]
            for fut in futs:
                fut.result()
    finally:
        del arr
        mm.close()


def pread_safetensors_dim0_slice(
    path: str, name: str, start: int, end: int
) -> Optional[torch.Tensor]:
    """Read a contiguous ``[start:end]`` dim-0 slice via parallel ``O_DIRECT``/``os.pread``.

    Returns ``None`` when metadata/dtype/shape are unsuitable for raw slicing so
    callers can fall back cleanly to ``CkptDatabase.load_tensor_slice``.
    """
    if start < 0 or end <= start or not path.endswith(".safetensors"):
        return None
    header, data_base = get_safetensors_header(path)
    if name not in header:
        return None
    meta = header[name]
    if meta is None or "dtype" not in meta or meta["dtype"] not in SAFETENSORS_DTYPES:
        return None
    dtype = SAFETENSORS_DTYPES[meta["dtype"]]
    shape = tuple(int(d) for d in (meta["shape"] if "shape" in meta else ()))
    if not shape or end > shape[0]:
        return None
    offsets = meta["data_offsets"] if "data_offsets" in meta else None
    if offsets is None or len(offsets) != 2:
        return None
    raw_begin, raw_end = int(offsets[0]), int(offsets[1])
    total_bytes = raw_end - raw_begin
    expected_bytes = math.prod(shape) * dtype.itemsize
    if total_bytes != expected_bytes:
        return None
    row_bytes = math.prod(shape[1:]) * dtype.itemsize
    slice_rows = end - start
    slice_bytes = slice_rows * row_bytes
    tensor = torch.empty((slice_rows, *shape[1:]), dtype=dtype, device="cpu")
    if slice_bytes <= 0:
        return tensor
    file_off = data_base + raw_begin + start * row_bytes
    if slice_bytes >= _DIRECT_SLICE_THRESHOLD:
        fd, direct_fd = open_direct_or_buffered(path)
    else:
        fd, direct_fd = os.open(path, os.O_RDONLY), False
    try:
        if direct_fd:
            _pread_direct_into_tensor(
                fd, direct_fd, file_off, tensor, path, name, slice_bytes
            )
        else:
            pread_tensor_bytes(fd, file_off, tensor, path, name, slice_bytes)
            aligned_off = file_off & ~(_DIRECT_IO_ALIGN - 1)
            aligned_len = (
                ((file_off - aligned_off) + slice_bytes + _DIRECT_IO_ALIGN - 1)
                // _DIRECT_IO_ALIGN
            ) * _DIRECT_IO_ALIGN
            drop_file_range_cache(fd, aligned_off, aligned_len)
    finally:
        os.close(fd)
    return tensor
