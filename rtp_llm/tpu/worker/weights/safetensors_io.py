# -*- coding: utf-8 -*-
"""Safetensors header scanning, mmap/batch readers, tensor closure checks, and host memory utils."""

from __future__ import annotations

import atexit
import collections
import concurrent.futures
import contextlib
import ctypes
import gc
import glob
import http.server
import json
import logging
import math
import mmap
import os
import re
import resource
import struct
import sys
import threading
import time
import types
import urllib.parse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, IO, List, Mapping, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "INDEX_FILE",
    "SHARD_PATTERN",
    "SAFETENSORS_NP_DTYPE",
    "ErrorFactory",
    "CheckpointError",
    "TensorRef",
    "ShardTensorRef",
    "ShardScan",
    "IndexedScan",
    "SafetensorsByteReader",
    "resolve_st_files",
    "read_shard_header",
    "read_safetensors_header",
    "has_local_safetensors",
    "has_shard_index",
    "has_checkpoint_shards",
    "scan_indexed",
    "scan_indexless",
    "scan_checkpoint",
    "reconcile_specs",
    "validate_tensor_ref",
    "pread_exact",
    "clear_fd_cache",
    "read_local_spans_batch",
    "read_tensor_bytes",
    "decode_raw_tensor",
    "read_tensor",
    "read_tensors_batch",
    "probe_tpu_compiler_options",
    "read_proc_rss_kb",
    "trim_host_memory",
]

ErrorFactory = Callable[[str], Exception]
INDEX_FILE = "model.safetensors.index.json"
SHARD_PATTERN = "model-*.safetensors"
SAFETENSORS_NP_DTYPE: Dict[str, Any] = {
    k: np.dtype(v)
    for k, v in (
        ("BF16", "<u2"),
        ("F8_E4M3", "u1"),
        ("F8_E5M2", "u1"),
        ("F8_E8M0", "u1"),
        ("F32", "<f4"),
        ("F16", "<f2"),
        ("F64", "<f8"),
        ("I64", "<i8"),
        ("I32", "<i4"),
        ("I16", "<i2"),
        ("I8", "i1"),
        ("U8", "u1"),
        ("BOOL", "?"),
    )
}
_LOG = logging.getLogger(__name__)
_START_MONO = time.monotonic()
_TPU_OPTS_CACHE: Dict[str, Dict[str, str]] = {}
_LOCAL_COALESCE_GAP = 64 * 1024
_LOCAL_COALESCE_MAX = 16 * 1024 * 1024
_LOCAL_PARALLEL_SHARD_MIN = 64 * 1024 * 1024
_LOCAL_SPLIT_THRESH = 8 * 1024 * 1024
_DEFAULT_LOCAL_IO_WORKERS = 32
_MAX_LOCAL_IO_WORKERS = 64
_FD_CACHE_DEFAULT_MAX = 256


@dataclass
class _FdEntry:
    path: str
    fd: int
    dev: int
    ino: int
    size: int
    mtime_ns: int
    refs: int = 0
    retired: bool = False


@dataclass(frozen=True)
class _LocalBigState:
    buf: bytearray
    mv: memoryview
    total_n: int
    copy_b: bool


@dataclass(frozen=True)
class _LocalSpanTask:
    kind: str
    sh: str
    path: str
    sig: Tuple[int, int, int, int]
    g0: int
    g1: int
    copy_b: bool
    items: Tuple[Tuple[int, int, int], ...] = ()
    idx: int = -1
    off: int = 0
    big_state: Optional[_LocalBigState] = None


_FD_LOCK = threading.Lock()
_FD_CACHE: collections.OrderedDict[str, _FdEntry] = collections.OrderedDict()
_LOCAL_POOL_LOCK = threading.Lock()
_LOCAL_POOL_ST = types.SimpleNamespace(pool=None, size=0, retired=[])


def _max_fd_cache_entries() -> int:
    try:
        soft, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
        if soft > 0:
            return min(_FD_CACHE_DEFAULT_MAX, max(16, int(soft) // 4))
    except (OSError, ValueError):
        pass
    return _FD_CACHE_DEFAULT_MAX


def clear_fd_cache() -> None:
    to_close: List[int] = []
    with _FD_LOCK:
        while _FD_CACHE:
            _, ent = _FD_CACHE.popitem(last=False)
            ent.retired = True
            if ent.refs <= 0:
                to_close.append(ent.fd)
    for fd in to_close:
        with contextlib.suppress(OSError):
            os.close(fd)


def _shutdown_local_pools() -> None:
    clear_fd_cache()
    with _LOCAL_POOL_LOCK:
        pools = list(_LOCAL_POOL_ST.retired)
        if _LOCAL_POOL_ST.pool is not None:
            pools.append(_LOCAL_POOL_ST.pool)
            _LOCAL_POOL_ST.pool = None
            _LOCAL_POOL_ST.size = 0
        _LOCAL_POOL_ST.retired.clear()
    for pool in pools:
        pool.shutdown(wait=False)


atexit.register(_shutdown_local_pools)


def _get_local_io_pool(max_workers: int = _DEFAULT_LOCAL_IO_WORKERS) -> concurrent.futures.ThreadPoolExecutor:
    with _LOCAL_POOL_LOCK:
        req = min(_MAX_LOCAL_IO_WORKERS, max(1, int(max_workers)))
        if req > _LOCAL_POOL_ST.size or _LOCAL_POOL_ST.pool is None:
            if _LOCAL_POOL_ST.pool is not None:
                _LOCAL_POOL_ST.retired.append(_LOCAL_POOL_ST.pool)
            _LOCAL_POOL_ST.pool = concurrent.futures.ThreadPoolExecutor(
                max_workers=req, thread_name_prefix="tpu-local-io"
            )
            _LOCAL_POOL_ST.size = req
        return _LOCAL_POOL_ST.pool


def _acquire_fd(path: str, sig: Tuple[int, int, int, int]) -> Tuple[int, Optional[_FdEntry]]:
    abs_p = os.path.abspath(path)
    max_entries = _max_fd_cache_entries()
    stale_close: List[int] = []
    with _FD_LOCK:
        ent = _FD_CACHE[abs_p] if abs_p in _FD_CACHE else None
        if ent is not None and (ent.dev, ent.ino, ent.size, ent.mtime_ns) == sig and not ent.retired:
            _FD_CACHE.move_to_end(abs_p)
            ent.refs += 1
            return ent.fd, ent
        if ent is not None:
            _FD_CACHE.pop(abs_p, None)
            ent.retired = True
            if ent.refs <= 0:
                stale_close.append(ent.fd)
    for fd in stale_close:
        with contextlib.suppress(OSError):
            os.close(fd)
    new_fd = os.open(abs_p, os.O_RDONLY)
    to_close: List[int] = []
    try:
        with _FD_LOCK:
            existing = _FD_CACHE[abs_p] if abs_p in _FD_CACHE else None
            if existing is not None and (existing.dev, existing.ino, existing.size, existing.mtime_ns) == sig and not existing.retired:
                _FD_CACHE.move_to_end(abs_p)
                existing.refs += 1
                to_close.append(new_fd)
                return existing.fd, existing
            if len(_FD_CACHE) >= max_entries:
                for k in list(_FD_CACHE.keys()):
                    if len(_FD_CACHE) < max_entries:
                        break
                    cand = _FD_CACHE[k]
                    if cand.refs <= 0:
                        _FD_CACHE.pop(k)
                        cand.retired = True
                        to_close.append(cand.fd)
            if len(_FD_CACHE) >= max_entries:
                return new_fd, None
            ent_new = _FdEntry(abs_p, new_fd, sig[0], sig[1], sig[2], sig[3], refs=1)
            _FD_CACHE[abs_p] = ent_new
            return new_fd, ent_new
    except BaseException:
        with contextlib.suppress(OSError):
            os.close(new_fd)
        raise
    finally:
        for fd in to_close:
            with contextlib.suppress(OSError):
                os.close(fd)


def _release_fd(fd: int, ent: Optional[_FdEntry]) -> None:
    if ent is None:
        with contextlib.suppress(OSError):
            os.close(fd)
        return
    should_close = False
    with _FD_LOCK:
        ent.refs -= 1
        if ent.retired and ent.refs <= 0:
            should_close = True
    if should_close:
        with contextlib.suppress(OSError):
            os.close(ent.fd)


def pread_exact(fd: int, offset: int, num_bytes: int, label: str = "shard") -> bytes:
    chunks: List[bytes] = []
    pos, rem = int(offset), max(0, int(num_bytes))
    while rem > 0 and (part := os.pread(fd, rem, pos)):
        chunks.append(part)
        pos += len(part)
        rem -= len(part)
    data = b"" if num_bytes <= 0 else (chunks[0] if len(chunks) == 1 else b"".join(chunks))
    if len(data) != max(0, num_bytes):
        raise OSError(f"{label!r} short read {len(data)} != {num_bytes}")
    return data


class _ShardLruHttpServer(http.server.ThreadingHTTPServer):
    request_queue_size = 128
    daemon_threads = True
    allow_reuse_address = True


def _serve_shard_lru_dir(
    cache_dir: str | Path, *, host: str = "0.0.0.0", port: int = 0, meta_suf: Tuple[str, ...] = (".lock", ".lease", ".part", ".tmp"),
) -> Tuple[Any, threading.Thread, str]:
    root = Path(cache_dir).resolve()

    class _Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        def log_message(self, fmt: str, *args: Any) -> None:
            del fmt, args
        def _serve(self, send_body: bool) -> None:
            raw_rel = urllib.parse.unquote(self.path.split("?", 1)[0]).lstrip("/")
            if not raw_rel or raw_rel.endswith("/") or "\x00" in raw_rel or "\\" in raw_rel or raw_rel.endswith(meta_suf):
                self.send_error(404)
                return
            parts = raw_rel.split("/")
            if not parts or any(not p or p.startswith(".") or p in (".", "..") or p.endswith(meta_suf) for p in parts):
                self.send_error(404)
                return
            cur = root
            for part in parts:
                nxt: Optional[Path] = None
                with contextlib.suppress(OSError):
                    nxt = next((p for p in cur.iterdir() if p.name == part), None)
                if nxt is None:
                    self.send_error(404)
                    return
                cur = nxt
            cand = cur.resolve()
            if not cand.is_relative_to(root) or not cand.is_file():
                self.send_error(404)
                return
            sz, rng = cand.stat().st_size, self.headers.get("Range")
            r0, r1, status = 0, max(0, sz - 1), 200
            if rng and (m := re.match(r"bytes=(\d+)-(\d*)$", rng.strip())):
                r0, r1, status = int(m.group(1)), (int(m.group(2)) if m.group(2) else sz - 1), 206
                if r0 < 0 or r1 >= sz or r0 > r1:
                    self.send_error(416)
                    return
            length = 0 if sz == 0 else (r1 - r0 + 1)
            self.send_response(status)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(length))
            if status == 206:
                self.send_header("Content-Range", f"bytes {r0}-{r1}/{sz}")
            self.end_headers()
            if send_body and length > 0:
                with cand.open("rb") as fh:
                    pos, rem = r0, length
                    while rem > 0:
                        step = min(rem, 4 * 1024 * 1024)
                        self.wfile.write(pread_exact(fh.fileno(), pos, step, cand.name))
                        pos += step
                        rem -= step
        def do_HEAD(self) -> None:
            self._serve(False)
        def do_GET(self) -> None:
            self._serve(True)

    srv = _ShardLruHttpServer((host, int(port)), _Handler)
    th = threading.Thread(target=srv.serve_forever, name="tpu-shard-lru-srv", daemon=True)
    th.start()
    atexit.register(srv.shutdown)
    bh = "127.0.0.1" if host in ("0.0.0.0", "") else host
    return srv, th, f"http://{bh}:{srv.server_address[1]}"


def _rcache() -> Any:
    from rtp_llm.tpu.worker.weights import remote_cache

    return remote_cache


class CheckpointError(ValueError):
    """Fail-fast checkpoint scanning, layout, or tensor validation error."""


@dataclass(frozen=True)
class TensorRef:
    name: str
    shard: str
    shape: Tuple[int, ...]
    dtype: str
    data_begin: int
    data_end: int
    data_base: int

    @property
    def num_bytes(self) -> int:
        return self.data_end - self.data_begin

    @property
    def abs_start(self) -> int:
        return self.data_base + self.data_begin

    @property
    def abs_end(self) -> int:
        return self.data_base + self.data_end


ShardTensorRef = TensorRef


@dataclass(frozen=True)
class ShardScan:
    refs: Dict[str, TensorRef]
    shards: Tuple[str, ...]
    header_bytes: int
    file_bytes: int

    @property
    def payload_bytes(self) -> int:
        return self.file_bytes - self.header_bytes

    @property
    def declared_bytes(self) -> int:
        return sum(r.num_bytes for r in self.refs.values())


@dataclass(frozen=True)
class IndexedScan(ShardScan):
    weight_map: Dict[str, str]
    index_metadata: Dict[str, Any]


class SafetensorsByteReader:
    def __init__(self, path: str) -> None:
        self.path = str(path)
        self.file_size = os.path.getsize(path)
        self.header, self.data_base = read_shard_header(self.path)
        self._file: IO[bytes] = open(self.path, "rb")
        self._mmap: Optional[mmap.mmap] = mmap.mmap(
            self._file.fileno(), 0, access=mmap.ACCESS_READ
        )

    def keys(self) -> List[str]:
        return list(self.header.keys())

    def __contains__(self, name: object) -> bool:
        return name in self.header

    def meta(self, name: str) -> Dict[str, Any]:
        if name not in self.header:
            raise KeyError(f"{self.path}: tensor {name!r} missing from header")
        return self.header[name]

    def get_raw(self, name: str, *, copy: bool = False) -> Any:
        if self._mmap is None:
            raise ValueError(f"SafetensorsByteReader already closed: {self.path}")
        meta = self.meta(name)
        dtype = str(meta["dtype"])
        np_dt = SAFETENSORS_NP_DTYPE[dtype] if dtype in SAFETENSORS_NP_DTYPE else None
        if np_dt is None:
            raise ValueError(f"{name}: unsupported safetensors dtype {dtype!r}")
        shape = tuple(int(d) for d in meta["shape"])
        start, end = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
        numel = math.prod(shape)
        if end - start != numel * np_dt.itemsize:
            raise ValueError(f"{self.path}:{name} span {end - start}B != {shape} * {np_dt.itemsize}B")
        if self.data_base + end > self.file_size:
            raise ValueError(f"{self.path}:{name} truncated shard ({self.data_base + end} > {self.file_size})")
        arr = np.frombuffer(self._mmap, dtype=np_dt, count=numel, offset=self.data_base + start).reshape(shape)
        return arr.copy() if copy else arr

    get_bits = get_raw

    def close(self) -> None:
        if self._mmap is not None:
            self._mmap.close()
            self._mmap = None
        if not self._file.closed:
            self._file.close()

    def __enter__(self) -> "SafetensorsByteReader":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


def has_shard_index(model_dir: str, *, index_file: str = INDEX_FILE) -> bool:
    """Return True when ``model_dir`` contains a safetensors shard index file."""
    return bool(model_dir) and os.path.isfile(os.path.join(str(model_dir), index_file))


def resolve_st_files(model_dir: str) -> List[str]:
    """Return sorted shard filenames, preferring ``model.safetensors.index.json``."""
    index_path = os.path.join(model_dir, INDEX_FILE)
    if os.path.isfile(index_path):
        with open(index_path, "r", encoding="utf-8") as reader:
            return sorted(set(json.load(reader)["weight_map"].values()))
    if os.path.isfile(os.path.join(model_dir, "model.safetensors")):
        return ["model.safetensors"]
    paths = sorted(glob.glob(os.path.join(model_dir, SHARD_PATTERN)))
    if paths:
        return [os.path.basename(p) for p in paths]
    return ["model.safetensors"]


def read_shard_header(path: str) -> Tuple[Dict[str, Dict[str, Any]], int]:
    with open(path, "rb") as reader:
        raw_len = reader.read(8)
        if len(raw_len) != 8:
            raise CheckpointError(f"truncated safetensors header length in {path!r}")
        (hlen,) = struct.unpack("<Q", raw_len)
        raw_hdr = reader.read(hlen)
        if len(raw_hdr) != hlen:
            raise CheckpointError(f"truncated safetensors header in {path!r}")
        hdr = json.loads(raw_hdr.decode("utf-8"))
    return {k: v for k, v in hdr.items() if k != "__metadata__"}, 8 + hlen


def read_safetensors_header(
    path: str, spec_cls: Optional[Callable[[Tuple[int, ...], str], Any]] = None
) -> Dict[str, Any]:
    entries, _ = read_shard_header(path)
    if spec_cls is None:
        return {
            name: (tuple(int(d) for d in meta["shape"]), str(meta["dtype"]))
            for name, meta in entries.items()
        }
    return {
        name: spec_cls(tuple(int(d) for d in meta["shape"]), str(meta["dtype"]))
        for name, meta in entries.items()
    }


def has_local_safetensors(model_dir: Any) -> bool:
    base = Path(str(model_dir)) if model_dir else None
    if base is None or not base.is_dir():
        return False
    try:
        return any(
            e.name.endswith(".safetensors") and e.is_file() and e.stat().st_size > 0
            for e in base.iterdir()
        )
    except OSError:
        return False


def has_checkpoint_shards(model_dir: str, *, pattern: str = SHARD_PATTERN) -> bool:
    if glob.glob(os.path.join(str(model_dir), pattern)) or has_local_safetensors(model_dir):
        return True
    return _rcache().has_remote_manifest(str(model_dir))


def _tref(name: str, shard: str, meta: Mapping[str, Any], data_base: int) -> TensorRef:
    return TensorRef(
        name=name,
        shard=shard,
        shape=tuple(int(d) for d in meta["shape"]),
        dtype=str(meta["dtype"]),
        data_begin=int(meta["data_offsets"][0]),
        data_end=int(meta["data_offsets"][1]),
        data_base=data_base,
    )


def _remote_scan(
    model_dir: str, *, error: ErrorFactory
) -> Tuple[Dict[str, TensorRef], Tuple[str, ...], int, int]:
    entries, shards, hb, fb = _rcache().scan_from_manifest(model_dir, error=error)
    refs = {
        name: TensorRef(
            name, e.shard, e.shape, e.dtype, e.data_begin, e.data_end, e.data_base
        )
        for name, e in entries.items()
    }
    return refs, shards, hb, fb


def scan_indexed(
    model_dir: str,
    *,
    index_file: str = INDEX_FILE,
    error: ErrorFactory = CheckpointError,
) -> IndexedScan:
    with open(os.path.join(model_dir, index_file), "r", encoding="utf-8") as reader:
        index = json.load(reader)
    wmap: Dict[str, str] = index["weight_map"]
    shards_needed = sorted(set(wmap.values()))
    if not shards_needed:
        raise error(f"{model_dir!r} index {index_file!r} has empty weight_map")
    if any(
        not os.path.isfile(os.path.join(model_dir, shard)) for shard in shards_needed
    ) and _rcache().has_remote_manifest(model_dir):
        refs, _, hb, fb = _remote_scan(model_dir, error=error)
        if set(refs) != set(wmap):
            raise error(f"manifest/index name set mismatch ({len(refs)} vs {len(wmap)})")
        return IndexedScan(
            refs={k: refs[k] for k in wmap},
            shards=tuple(shards_needed),
            header_bytes=hb,
            file_bytes=fb,
            weight_map=dict(wmap),
            index_metadata=(index["metadata"] if "metadata" in index else None) or {},
        )
    headers: Dict[str, Dict[str, Dict[str, Any]]] = {}
    dbase: Dict[str, int] = {}
    seen: Dict[str, str] = {}
    hb = 0
    fb = 0
    for sh in shards_needed:
        path = os.path.join(model_dir, sh)
        entries, base = read_shard_header(path)
        hb += base
        fb += os.path.getsize(path)
        for name in entries:
            if name in seen:
                raise error(f"duplicate tensor {name!r} across shards ({seen[name]}, {sh})")
            seen[name] = sh
        headers[sh] = entries
        dbase[sh] = base
    if set(seen) != set(wmap):
        headers_only = sorted(set(seen) - set(wmap))[:5]
        index_only = sorted(set(wmap) - set(seen))[:5]
        raise error(
            f"index/shard name mismatch: headers_only={headers_only} index_only={index_only}"
        )
    refs = {
        name: _tref(name, sh, headers[sh][name], dbase[sh])
        for name, sh in wmap.items()
    }
    return IndexedScan(
        refs=refs,
        shards=tuple(shards_needed),
        header_bytes=hb,
        file_bytes=fb,
        weight_map=dict(wmap),
        index_metadata=(index["metadata"] if "metadata" in index else None) or {},
    )


def scan_indexless(
    model_dir: str,
    *,
    pattern: str = SHARD_PATTERN,
    error: ErrorFactory = CheckpointError,
) -> ShardScan:
    paths = sorted(glob.glob(os.path.join(model_dir, pattern)))
    if not paths:
        if _rcache().has_remote_manifest(model_dir):
            return ShardScan(*_remote_scan(model_dir, error=error))
        raise error(f"{model_dir!r} contains no {pattern!r} shards")
    refs: Dict[str, TensorRef] = {}
    hb = 0
    fb = 0
    for path in paths:
        sh = os.path.basename(path)
        entries, base = read_shard_header(path)
        hb += base
        fb += os.path.getsize(path)
        for name, meta in entries.items():
            if name in refs:
                raise error(
                    f"duplicate tensor {name!r} across shards ({refs[name].shard}, {sh})"
                )
            refs[name] = _tref(name, sh, meta, base)
    return ShardScan(
        refs=refs,
        shards=tuple(os.path.basename(p) for p in paths),
        header_bytes=hb,
        file_bytes=fb,
    )


def scan_checkpoint(
    model_dir: str,
    *,
    indexed: Optional[bool] = None,
    index_file: str = INDEX_FILE,
    pattern: str = SHARD_PATTERN,
    error: ErrorFactory = CheckpointError,
) -> ShardScan:
    """Scan checkpoint shards with ``model.safetensors.index.json`` precedence over globbing."""
    use_indexed = (
        has_shard_index(model_dir, index_file=index_file)
        if indexed is None
        else bool(indexed)
    )
    if use_indexed:
        return scan_indexed(model_dir, index_file=index_file, error=error)
    return scan_indexless(model_dir, pattern=pattern, error=error)


def reconcile_specs(
    refs: Mapping[str, TensorRef],
    specs: Mapping[str, Any],
    *,
    error: ErrorFactory = CheckpointError,
) -> None:
    if set(refs) != set(specs):
        raise error(f"tensor name set drift ({len(refs)} vs {len(specs)})")
    for name, spec in specs.items():
        ref = refs[name]
        if ref.shape != spec.shape or ref.dtype != spec.dtype:
            raise error(
                f"{name!r} spec drift: {ref.shape}/{ref.dtype} != {spec.shape}/{spec.dtype}"
            )


def validate_tensor_ref(
    ref: TensorRef,
    *,
    allowed_dtypes: Optional[Sequence[str]] = None,
    error: ErrorFactory = CheckpointError,
) -> None:
    if allowed_dtypes is not None and ref.dtype not in allowed_dtypes:
        raise error(f"{ref.name!r} dtype {ref.dtype!r} not in {tuple(allowed_dtypes)}")
    np_dt = SAFETENSORS_NP_DTYPE[ref.dtype] if ref.dtype in SAFETENSORS_NP_DTYPE else None
    if np_dt is None:
        raise error(f"{ref.name!r} unsupported safetensors dtype {ref.dtype!r}")
    numel = math.prod(ref.shape) if ref.shape else 1
    if ref.num_bytes != numel * np_dt.itemsize:
        raise error(
            f"{ref.name!r} bytes {ref.num_bytes} != {numel}*{np_dt.itemsize}B (shape={ref.shape})"
        )


def read_tensor_bytes(
    model_dir: str,
    ref: TensorRef,
    *,
    allow_lru: bool = True,
    error: ErrorFactory = CheckpointError,
) -> bytes:
    shard_path = os.path.join(model_dir, ref.shard)
    if not os.path.isfile(shard_path) and _rcache().has_remote_manifest(model_dir):
        return _rcache().read_remote_span(
            model_dir,
            ref.shard,
            ref.abs_start,
            ref.num_bytes,
            allow_lru=allow_lru,
            error=error,
        )
    with open(shard_path, "rb") as reader:
        reader.seek(ref.abs_start)
        raw = reader.read(ref.num_bytes)
    if len(raw) != ref.num_bytes:
        raise error(f"{ref.name!r} short read {len(raw)} != {ref.num_bytes}")
    return raw


def _ml_bf16(native_bf16: bool) -> Any:
    if not native_bf16:
        return None
    try:
        import ml_dtypes  # noqa: PLC0415

        return ml_dtypes.bfloat16
    except Exception:  # noqa: BLE001
        return None


def decode_raw_tensor(
    ref: TensorRef,
    raw: bytes,
    *,
    native_bf16: bool = False,
    bf16_as_u16: bool = False,
    bf16_dtype: Any = None,
    error: ErrorFactory = CheckpointError,
) -> Any:
    if len(raw) != ref.num_bytes:
        raise error(f"{ref.name!r} short buffer {len(raw)} != {ref.num_bytes}")
    if ref.dtype == "BF16":
        if bf16_as_u16:
            return np.frombuffer(raw, dtype="<u2").reshape(ref.shape)
        eff = bf16_dtype if bf16_dtype is not None else _ml_bf16(native_bf16)
        if eff is not None:
            return np.frombuffer(raw, dtype=eff).reshape(ref.shape)
        from rtp_llm.tpu.worker.runtime import bf16_wire

        return bf16_wire.bf16_u16_to_f32(np.frombuffer(raw, dtype="<u2")).reshape(ref.shape)
    np_dt = SAFETENSORS_NP_DTYPE[ref.dtype] if ref.dtype in SAFETENSORS_NP_DTYPE else None
    if np_dt is None:
        raise error(f"{ref.name!r} unsupported safetensors dtype {ref.dtype!r}")
    return np.frombuffer(raw, dtype=np_dt).reshape(ref.shape)


def read_tensor(
    model_dir: str,
    ref: TensorRef,
    *,
    native_bf16: bool = False,
    bf16_as_u16: bool = False,
    allow_lru: bool = True,
    error: ErrorFactory = CheckpointError,
) -> Any:
    validate_tensor_ref(ref, error=error)
    raw = read_tensor_bytes(model_dir, ref, allow_lru=allow_lru, error=error)
    return decode_raw_tensor(
        ref, raw, native_bf16=native_bf16, bf16_as_u16=bf16_as_u16, error=error
    )


def plan_coalesced_spans(
    spans: Sequence[Tuple[int, int]],
    *,
    max_gap: int = _LOCAL_COALESCE_GAP,
    max_coalesce: int = _LOCAL_COALESCE_MAX,
    split_thresh: int = _LOCAL_SPLIT_THRESH,
    parallel_min: int = _LOCAL_PARALLEL_SHARD_MIN,
) -> Tuple[List[Tuple[int, int, int, int]], List[Tuple[int, int, Tuple[Tuple[int, int, int], ...]]]]:
    big_specs: List[Tuple[int, int, int, int]] = []
    grps: List[Tuple[int, int, List[Tuple[int, int, int]]]] = []
    for i, (a, n) in enumerate(spans):
        ia, in_ = int(a), int(n)
        if in_ > max_coalesce:
            csz = min(max_coalesce, split_thresh) if in_ > parallel_min else max_coalesce
            big_specs.append((i, ia, in_, csz))
    for a, n, i in sorted((int(a), int(n), i) for i, (a, n) in enumerate(spans) if 0 < int(n) <= max_coalesce):
        if grps and a - grps[-1][1] <= max_gap and max(grps[-1][1], a + n) - grps[-1][0] <= max_coalesce:
            grps[-1] = (grps[-1][0], max(grps[-1][1], a + n), grps[-1][2] + [(a, n, i)])
        else:
            grps.append((a, a + n, [(a, n, i)]))
    return big_specs, [(g0, g1, tuple(its)) for g0, g1, its in grps]


def _plan_local_tasks(
    sh: str, path: str, sig: Tuple[int, int, int, int], spans: Sequence[Tuple[int, int]],
    *, max_gap: int, max_coalesce: int, copy_b: bool,
) -> Tuple[List[_LocalSpanTask], List[Tuple[str, int, _LocalBigState]]]:
    tasks: List[_LocalSpanTask] = []
    big_states: List[Tuple[str, int, _LocalBigState]] = []
    big_specs, grp_specs = plan_coalesced_spans(spans, max_gap=max_gap, max_coalesce=max_coalesce)
    for i, ia, in_, chunk_sz in big_specs:
        buf = bytearray(in_)
        st = _LocalBigState(buf=buf, mv=memoryview(buf), total_n=in_, copy_b=copy_b)
        big_states.append((sh, i, st))
        for off in range(0, in_, chunk_sz):
            cn = min(chunk_sz, in_ - off)
            tasks.append(_LocalSpanTask(
                kind="big", sh=sh, path=path, sig=sig, g0=ia + off, g1=ia + off + cn,
                copy_b=False, idx=i, off=off, big_state=st,
            ))
    for g0, g1, its in grp_specs:
        tasks.append(_LocalSpanTask(kind="grp", sh=sh, path=path, sig=sig, g0=g0, g1=g1, copy_b=copy_b, items=its))
    return tasks, big_states


def read_local_spans_batch(
    shard_paths: Mapping[str, str], shard_spans: Mapping[str, Sequence[Tuple[int, int]]],
    *, max_gap: int = _LOCAL_COALESCE_GAP, max_coalesce: int = _LOCAL_COALESCE_MAX,
    copy_bytes: bool = True, max_workers: int = _DEFAULT_LOCAL_IO_WORKERS, error: ErrorFactory = CheckpointError,
) -> Dict[str, List[Any]]:
    out_by_sh: Dict[str, List[Any]] = {}
    tasks: List[_LocalSpanTask] = []
    big_states: List[Tuple[str, int, _LocalBigState]] = []
    eff_coalesce, eff_gap = max(1, int(max_coalesce)), max(0, int(max_gap))
    for sh, spans in shard_spans.items():
        if not any(int(n) > 0 for _, n in spans):
            out_by_sh[sh] = [b""] * len(spans)
            continue
        path = shard_paths[sh]
        st = os.stat(path)
        sig = (int(st.st_dev), int(st.st_ino), int(st.st_size), int(st.st_mtime_ns))
        out_by_sh[sh] = [b""] * len(spans)
        sh_tasks, sh_big = _plan_local_tasks(sh, path, sig, spans, max_gap=eff_gap, max_coalesce=eff_coalesce, copy_b=copy_bytes)
        tasks.extend(sh_tasks)
        big_states.extend(sh_big)

    def _exec_task(task: _LocalSpanTask) -> None:
        fd, ent = _acquire_fd(task.path, task.sig)
        try:
            raw = pread_exact(fd, task.g0, task.g1 - task.g0, task.path)
        except OSError as exc:
            raise error(str(exc)) from exc
        finally:
            _release_fd(fd, ent)
        if task.kind == "grp":
            if task.copy_b:
                for a, n, idx in task.items:
                    out_by_sh[task.sh][idx] = raw[a - task.g0 : a - task.g0 + n]
            else:
                mv = memoryview(raw)
                for a, n, idx in task.items:
                    out_by_sh[task.sh][idx] = mv[a - task.g0 : a - task.g0 + n]
            return
        bst = task.big_state
        assert bst is not None
        bst.mv[task.off : task.off + (task.g1 - task.g0)] = raw

    try:
        if len(tasks) == 1:
            _exec_task(tasks[0])
        elif tasks:
            futs = [_get_local_io_pool(max_workers).submit(_exec_task, t) for t in tasks]
            try:
                for fut in futs:
                    fut.result()
            except BaseException:
                for fut in futs:
                    fut.cancel()
                concurrent.futures.wait(futs)
                raise
    finally:
        for _, _, bst in big_states:
            with contextlib.suppress(BufferError):
                bst.mv.release()
    for sh, idx, bst in big_states:
        out_by_sh[sh][idx] = bytes(bst.buf) if bst.copy_b else bst.buf
    return out_by_sh


def read_tensors_batch(
    model_dir: str, refs: Sequence[TensorRef], *, max_workers: int = _DEFAULT_LOCAL_IO_WORKERS,
    native_bf16: bool = False, bf16_as_u16: bool = False, allow_lru: bool = False,
    allow_lru_write: bool = True, pin_lru: bool = False, copy_bytes: bool = False,
    error: ErrorFactory = CheckpointError,
) -> Dict[str, Any]:
    ref_list = list(refs)
    if not ref_list:
        return {}
    rc, bf16_dt = _rcache(), (None if bf16_as_u16 else _ml_bf16(native_bf16))
    has_remote = bool(rc.find_manifest_source(model_dir))
    out: Dict[str, Any] = {}
    local_flag: Dict[str, bool] = {}
    local_paths: Dict[str, str] = {}
    local_by_sh: Dict[str, List[TensorRef]] = {}
    remote_by_sh: Dict[str, List[TensorRef]] = {}
    for ref in ref_list:
        validate_tensor_ref(ref, error=error)
        is_loc = local_flag[ref.shard] if ref.shard in local_flag else None
        if is_loc is None:
            sp = os.path.join(model_dir, ref.shard)
            is_loc = (not has_remote) or os.path.isfile(sp)
            local_flag[ref.shard] = is_loc
            if is_loc:
                local_paths[ref.shard] = sp
        (local_by_sh if is_loc else remote_by_sh).setdefault(ref.shard, []).append(ref)
    if sum(len(v) for v in local_by_sh.values()) == 1:
        only_ref = next(iter(local_by_sh.values()))[0]
        if only_ref.num_bytes <= _LOCAL_COALESCE_MAX:
            raw = read_tensor_bytes(model_dir, only_ref, allow_lru=allow_lru, error=error)
            out[only_ref.name] = decode_raw_tensor(only_ref, raw, bf16_as_u16=bf16_as_u16, bf16_dtype=bf16_dt, error=error)
            local_by_sh = {}
    if local_by_sh:
        loc_spans = {s: [(r.abs_start, r.num_bytes) for r in items] for s, items in local_by_sh.items()}
        raw_loc = read_local_spans_batch(local_paths, loc_spans, copy_bytes=copy_bytes, max_workers=max(1, int(max_workers)), error=error)
        for s, items in local_by_sh.items():
            for ref, raw in zip(items, raw_loc[s]):
                out[ref.name] = decode_raw_tensor(ref, raw, bf16_as_u16=bf16_as_u16, bf16_dtype=bf16_dt, error=error)
    if remote_by_sh:
        spans = {s: [(r.abs_start, r.num_bytes) for r in items] for s, items in remote_by_sh.items()}
        raw_by = rc.read_remote_batch(
            model_dir, spans, allow_lru=allow_lru, allow_lru_write=allow_lru_write, pin_lru=pin_lru,
            copy_bytes=copy_bytes, max_workers=max(rc._DEFAULT_IO_WORKERS, int(max_workers)), error=error,
        )
        for s in list(remote_by_sh):
            for ref, raw in zip(remote_by_sh[s], raw_by.pop(s)):
                out[ref.name] = decode_raw_tensor(ref, raw, bf16_as_u16=bf16_as_u16, bf16_dtype=bf16_dt, error=error)
    return out


def probe_tpu_compiler_options(
    jax: Any, jnp: Any, candidates: Sequence[Tuple[str, str]], cache_key: str, *, verify_combined: bool = False,
) -> Dict[str, str]:
    cached = _TPU_OPTS_CACHE[cache_key] if cache_key in _TPU_OPTS_CACHE else None
    if cached is not None:
        return dict(cached)
    accepted: Dict[str, str] = {}
    px = jnp.zeros((8,), dtype=jnp.float32)
    for k, v in candidates:
        try:
            jax.jit(lambda a: a + 1, compiler_options={k: v}).lower(px).compile()
            accepted[k] = v
        except (RuntimeError, ValueError, TypeError) as exc:
            _LOG.debug("TPU opt %s=%s unsupported: %s", k, v, exc)
    if verify_combined and accepted:
        try:
            jax.jit(lambda a: a + 1, compiler_options=accepted).lower(px).compile()
        except (RuntimeError, ValueError, TypeError) as exc:
            _LOG.warning("Combined TPU opts rejected (%s): %s", cache_key, exc)
            accepted = {}
    _TPU_OPTS_CACHE[cache_key] = accepted
    return dict(accepted)


def read_proc_rss_kb() -> int:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1])
    except (OSError, ValueError):
        return 0
    return 0


def trim_host_memory(
    tag: str = "", *, min_rss_kb: int = 0, force: bool = True, log_prefix: str = "", include_elapsed: bool = False,
) -> int:
    pre_rss_kb = read_proc_rss_kb() if (min_rss_kb > 0 or log_prefix) else 0
    trimmed = force or pre_rss_kb == 0 or pre_rss_kb >= min_rss_kb
    if trimmed:
        gc.collect()
        if sys.platform == "linux":
            try:
                ctypes.CDLL("libc.so.6").malloc_trim(0)
            except OSError:
                pass
    rss_kb = read_proc_rss_kb() if trimmed else pre_rss_kb
    if log_prefix:
        sfx = f" elapsed={time.monotonic() - _START_MONO:.1f}s" if include_elapsed else ""
        pre_sfx = f" pre_rss_gib={pre_rss_kb / (1024.0 * 1024.0):.2f}" if trimmed else ""
        print(f"[{log_prefix}] {tag} rss_gib={rss_kb / (1024.0 * 1024.0):.2f}{pre_sfx}{sfx}", flush=True)
    return rss_kb
