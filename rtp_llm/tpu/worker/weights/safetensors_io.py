# -*- coding: utf-8 -*-
"""Safetensors header scanning, mmap/batch readers, tensor closure checks, and host memory utils."""

from __future__ import annotations

import ctypes
import gc
import glob
import json
import logging
import math
import mmap
import os
import struct
import sys
import time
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
        np_dt = SAFETENSORS_NP_DTYPE.get(dtype)
        if np_dt is None:
            raise ValueError(f"{name}: unsupported safetensors dtype {dtype!r}")
        shape = tuple(int(d) for d in meta["shape"])
        start = int(meta["data_offsets"][0])
        end = int(meta["data_offsets"][1])
        numel = math.prod(shape)
        if end - start != numel * np_dt.itemsize:
            raise ValueError(
                f"{self.path}:{name} span {end - start}B != {shape} * {np_dt.itemsize}B"
            )
        if self.data_base + end > self.file_size:
            raise ValueError(
                f"{self.path}:{name} truncated shard ({self.data_base + end} > {self.file_size})"
            )
        arr = np.frombuffer(
            self._mmap, dtype=np_dt, count=numel, offset=self.data_base + start
        ).reshape(shape)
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
            index_metadata=index.get("metadata") or {},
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
        index_metadata=index.get("metadata") or {},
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
    np_dt = SAFETENSORS_NP_DTYPE.get(ref.dtype)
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
    np_dt = SAFETENSORS_NP_DTYPE.get(ref.dtype)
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


def read_tensors_batch(
    model_dir: str,
    refs: Sequence[TensorRef],
    *,
    max_workers: int = 16,
    native_bf16: bool = False,
    bf16_as_u16: bool = False,
    allow_lru: bool = False,
    error: ErrorFactory = CheckpointError,
) -> Dict[str, Any]:
    del max_workers
    ref_list = list(refs)
    if not ref_list:
        return {}
    rc = _rcache()
    bf16_dt = None if bf16_as_u16 else _ml_bf16(native_bf16)
    has_remote = bool(rc.find_manifest_source(model_dir))
    out: Dict[str, Any] = {}
    by_sh: Dict[str, List[TensorRef]] = {}
    for ref in ref_list:
        validate_tensor_ref(ref, error=error)
        if not has_remote or os.path.isfile(os.path.join(model_dir, ref.shard)):
            raw = read_tensor_bytes(model_dir, ref, allow_lru=allow_lru, error=error)
            out[ref.name] = decode_raw_tensor(
                ref, raw, bf16_as_u16=bf16_as_u16, bf16_dtype=bf16_dt, error=error
            )
        else:
            by_sh.setdefault(ref.shard, []).append(ref)
    if by_sh:
        spans = {
            s: [(r.abs_start, r.num_bytes) for r in items] for s, items in by_sh.items()
        }
        raw_by = rc.read_remote_batch(model_dir, spans, allow_lru=allow_lru, error=error)
        for s in list(by_sh):
            for ref, raw in zip(by_sh[s], raw_by.pop(s)):
                out[ref.name] = decode_raw_tensor(
                    ref, raw, bf16_as_u16=bf16_as_u16, bf16_dtype=bf16_dt, error=error
                )
    return out


def probe_tpu_compiler_options(
    jax: Any,
    jnp: Any,
    candidates: Sequence[Tuple[str, str]],
    cache_key: str,
    *,
    verify_combined: bool = False,
) -> Dict[str, str]:
    cached = _TPU_OPTS_CACHE.get(cache_key)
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
    tag: str = "",
    *,
    min_rss_kb: int = 0,
    force: bool = True,
    log_prefix: str = "",
    include_elapsed: bool = False,
) -> int:
    rss_kb = read_proc_rss_kb() if (min_rss_kb > 0 or log_prefix) else 0
    if force or rss_kb == 0 or rss_kb >= min_rss_kb:
        gc.collect()
        if sys.platform == "linux":
            try:
                ctypes.CDLL("libc.so.6").malloc_trim(0)
            except OSError:
                pass
    if log_prefix:
        sfx = f" elapsed={time.monotonic() - _START_MONO:.1f}s" if include_elapsed else ""
        print(
            f"[{log_prefix}] {tag} rss_gib={rss_kb / (1024.0 * 1024.0):.2f}{sfx}",
            flush=True,
        )
    return rss_kb
