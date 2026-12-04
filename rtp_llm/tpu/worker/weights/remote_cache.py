# -*- coding: utf-8 -*-
"""Unified remote manifest streaming, keepalive HTTP Byte-Range I/O, and bounded shard LRU."""

from __future__ import annotations

import atexit
import collections
import concurrent.futures
import contextlib
import dataclasses
import fcntl
import glob
import http.client
import importlib
import itertools
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import threading
import time
import types
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence
import urllib.error
import urllib.parse
import urllib.request

from rtp_llm.tpu import _oss_io
from rtp_llm.tpu.worker.weights import _remote_manifest as _rm, safetensors_io as stio
from rtp_llm.tpu.worker.weights._remote_manifest import (
    _UNSET, RemoteTensorEntry, TensorMeta, _decode_arr, _is_mapping, _manifest_urls,
    _mv, _read_json, _resolve_layout, _san_tok, _sha_hex, compute_shard_namespace, strip_oss_auth,
)

__all__ = [
    "DEFAULT_SHARD_CACHE_DIR", "DEFAULT_LRU_MAX_BYTES", "DEFAULT_MAX_CACHE_BYTES",
    "HARD_MAX_CACHE_BYTES", "MAX_LRU_SHARD_BYTES", "MIN_FREE_HEADROOM_BYTES",
    "RemoteTensorEntry", "TensorMeta", "BoundedShardLRU", "TensorSource",
    "redact_url", "strip_oss_auth", "configure_shard_cache", "resolve_shard_cache_dir",
    "resolve_max_cache_bytes", "resolve_min_free_headroom", "resolve_peer_base_urls", "resolve_trunk_lru_policy",
    "start_shard_lru_server", "maybe_start_shard_lru_server", "compute_shard_namespace",
    "pread_exact", "maybe_use_oss_internal", "get_io_pool", "download_shard_to_part",
    "manifest_env_url", "manifest_configured", "find_manifest_source",
    "has_remote_manifest", "scan_from_manifest", "read_remote_span",
    "read_remote_batch", "read_remote_ranges", "iter_layer_buffers",
]

DEFAULT_SHARD_CACHE_DIR = "/tmp/rtp_tpu_ci_models/shard_lru"
DEFAULT_LRU_MAX_BYTES = 256 * 1024**3
DEFAULT_MAX_CACHE_BYTES = DEFAULT_LRU_MAX_BYTES
HARD_MAX_CACHE_BYTES, MAX_LRU_SHARD_BYTES, MIN_FREE_HEADROOM_BYTES = 512 * 1024**3, 20 * 1024**3, 200 * 1024**3
_MIN_FREE_RATIO, _PEER_TIMEOUT_S, _SHM_MIN_AVAIL_BYTES = 0.20, 2.0, 32 * 1024**3
_PARALLEL_SHARD_MIN, _PARALLEL_CHUNK, _SPLIT_THRESH = 64 * 1024**2, 16 * 1024**2, 8 * 1024**2
_COALESCE_GAP, _STREAM_GAP, _COALESCE_MAX = 64 * 1024, 8 * 1024**2, 16 * 1024**2
_DEFAULT_IO_WORKERS, _MAX_IO_WORKERS, _DEFAULT_LOOKAHEAD = 64, 96, 3
_HTTP_TIMEOUT_S, _HTTP_RETRIES, _IDLE_MAX_S = 20, 8, 40.0
_OSS_HOST_RE = _rm._OSS_HOST_RE
_RETRY_CODES = frozenset({408, 429, 500, 502, 503, 504})
_TRUE_TOKENS = frozenset(("1", "true", "yes", "on"))
_META_SUF = (".lock", ".lease", ".part", ".tmp", ".pin")
_CACHE_CFG: dict[str, Any] = {
    "cache_dir": None, "shared": False, "max_bytes": None, "min_free_bytes": None, "peer_base_urls": None,
    "allow_shm": None, "serve_port": None, "ple_allow_lru": None, "ple_pin": None, "trunk_allow_lru": None, "trunk_allow_lru_write": True,
}
_LRU_SRV_LOCK, _LRU_SRV_ST = threading.Lock(), types.SimpleNamespace(srv=None, port=None, url=None)

redact_url, maybe_use_oss_internal = _oss_io.redact_url, _oss_io.maybe_use_oss_internal
_OPENER, _ROUTE_CACHE, _qclose, _CR_RE = (
    _oss_io._NO_PROXY_OPENER, _oss_io._OSS_INTERNAL_CACHE, _oss_io.quiet_close, _oss_io._CONTENT_RANGE_RE,
)


@dataclasses.dataclass(frozen=True)
class _BigTensorState:
    buf: bytearray
    mv: memoryview
    total_n: int
    copy_b: bool


@dataclasses.dataclass(frozen=True)
class _LeafTask:
    kind: str
    url: str
    sh: str
    g0: int
    g1: int
    copy_b: bool
    items: tuple[tuple[int, int, int], ...] = ()
    idx: int = -1
    off: int = 0
    big_state: _BigTensorState | None = None
    peer_cands: tuple[tuple[str, str], ...] = ()


class _ConnLocal(threading.local):
    def __init__(self) -> None:
        self.conns: dict[tuple[str, str], tuple[Any, float]] = {}


_TLS = _ConnLocal()
_CTX_LOCK, _CTX_CACHE = threading.Lock(), {}
_POOL_LOCK, _POOL_ST = threading.Lock(), types.SimpleNamespace(pool=None, size=0, retired=[])
atexit.register(lambda: [p.shutdown(wait=False) for p in list(_POOL_ST.retired)])


def _run_futs(futs: Sequence[concurrent.futures.Future[Any]]) -> list[Any]:
    try:
        return [f.result() for f in futs]
    except BaseException:
        for f in futs:
            f.cancel()
        concurrent.futures.wait(futs)
        raise


def _proc_mem_available_bytes() -> int | None:
    with contextlib.suppress(OSError, ValueError, IndexError):
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    return None


def _is_shm(p: str | Path) -> bool:
    s = os.fspath(p).strip()
    return any(x == "/dev/shm" or x.startswith("/dev/shm/") for x in (s, os.path.realpath(s)))


def _shm_cache_allowed(min_avail_bytes: int = _SHM_MIN_AVAIL_BYTES) -> bool:
    if _CACHE_CFG["allow_shm"] is False:
        return False
    if _CACHE_CFG["allow_shm"] is not True and str(_mv(os.environ, "RTP_TPU_ALLOW_SHM_SHARD_CACHE", "")).strip().lower() not in _TRUE_TOKENS:
        return False
    avail = _proc_mem_available_bytes()
    return avail is not None and avail >= int(min_avail_bytes)


def _is_user_writable_dir(p: str | Path) -> bool:
    cur = os.path.abspath(os.path.expanduser(os.fspath(p)))
    while cur and not os.path.exists(cur):
        parent = os.path.dirname(cur)
        if parent == cur:
            return False
        cur = parent
    return bool(cur) and os.path.isdir(cur) and os.access(cur, os.W_OK | os.X_OK)


def _norm_peer_urls(raw: Any) -> tuple[str, ...]:
    items = raw.split(",") if type(raw) is str else list(raw or ())
    return tuple(u.strip().rstrip("/") for u in items if str(u).strip())


def configure_shard_cache(
    *, cache_dir: Any = _UNSET, shared: Any = _UNSET, max_bytes: Any = _UNSET,
    min_free_bytes: Any = _UNSET, peer_base_urls: Any = _UNSET, allow_shm: Any = _UNSET,
    serve_port: Any = _UNSET, ple_allow_lru: Any = _UNSET, ple_pin: Any = _UNSET,
    trunk_allow_lru: Any = _UNSET, trunk_allow_lru_write: Any = _UNSET,
) -> dict[str, Any]:
    prev = dict(_CACHE_CFG)
    updates = (
        ("cache_dir", cache_dir, lambda x: os.fspath(x).strip() or None),
        ("shared", shared, bool),
        ("max_bytes", max_bytes, lambda x: max(0, int(x))),
        ("min_free_bytes", min_free_bytes, lambda x: max(0, int(x))),
        ("peer_base_urls", peer_base_urls, lambda x: _norm_peer_urls(x) or None),
        ("allow_shm", allow_shm, bool),
        ("serve_port", serve_port, lambda x: max(0, int(x))),
        ("ple_allow_lru", ple_allow_lru, bool),
        ("ple_pin", ple_pin, bool),
        ("trunk_allow_lru", trunk_allow_lru, bool),
        ("trunk_allow_lru_write", trunk_allow_lru_write, bool),
    )
    for k, v, fn in updates:
        if v is not _UNSET:
            _CACHE_CFG[k] = (False if k == "shared" else (True if k == "trunk_allow_lru_write" else None)) if v is None else fn(v)
    return prev


def resolve_shard_cache_dir(cache_dir: str | Path | None = None) -> Path:
    allow_shm = _shm_cache_allowed()
    r0 = Path(_CACHE_CFG["cache_dir"] or DEFAULT_SHARD_CACHE_DIR)
    r = Path(DEFAULT_SHARD_CACHE_DIR) if (_is_shm(r0) and not allow_shm) else r0
    if _CACHE_CFG["shared"] or cache_dir is None or not os.fspath(cache_dir).strip() or (_is_shm(cache_dir) and not allow_shm):
        return r
    return Path(cache_dir)


def resolve_max_cache_bytes(max_cache_bytes: int | None = None) -> int:
    if max_cache_bytes is not None:
        return max(0, int(max_cache_bytes))
    return DEFAULT_LRU_MAX_BYTES if _CACHE_CFG["max_bytes"] is None else int(_CACHE_CFG["max_bytes"])


def resolve_min_free_headroom(path: str | Path | None = None) -> int:
    if _CACHE_CFG["min_free_bytes"] is not None:
        return int(_CACHE_CFG["min_free_bytes"])
    if raw_env := str(_mv(os.environ, "RTP_TPU_SHARD_CACHE_MIN_FREE_BYTES", "")).strip():
        return max(0, int(raw_env))
    if path is not None:
        p = Path(os.path.abspath(os.fspath(path)))
        probe = p if p.exists() else next((par for par in p.parents if par.exists()), Path("/"))
        with contextlib.suppress(OSError):
            return max(MIN_FREE_HEADROOM_BYTES, int(shutil.disk_usage(probe).total * _MIN_FREE_RATIO))
    return MIN_FREE_HEADROOM_BYTES


def resolve_peer_base_urls(peer_base_urls: Sequence[str] | str | None = None) -> tuple[str, ...]:
    if peer_base_urls is not None:
        return _norm_peer_urls(peer_base_urls)
    return tuple(_CACHE_CFG["peer_base_urls"]) if _CACHE_CFG["peer_base_urls"] else _norm_peer_urls(_mv(os.environ, "RTP_TPU_PEER_SHARD_BASE_URLS", ""))


def resolve_trunk_lru_policy(*, ple_allow_lru: bool = False) -> tuple[bool, bool]:
    if _CACHE_CFG["trunk_allow_lru"] is not None:
        allow = bool(_CACHE_CFG["trunk_allow_lru"])
    else:
        cdir = _CACHE_CFG["cache_dir"]
        non_shm = cdir is not None and bool(str(cdir).strip()) and not _is_shm(cdir) and _is_user_writable_dir(os.fspath(resolve_shard_cache_dir()))
        allow = bool(ple_allow_lru or _shm_cache_allowed() or non_shm)
    return allow, (True if _CACHE_CFG["trunk_allow_lru_write"] is None else bool(_CACHE_CFG["trunk_allow_lru_write"]))


pread_exact = stio.pread_exact


def _lease_fd(e: Path, flags: int, sz: int = -1) -> int | None:
    lp = Path(f"{e}.lease")
    for _ in range(3 if (sz < 0 or e.is_file()) else 0):
        fd = -1
        try:
            fd = os.open(lp, os.O_CREAT | os.O_RDWR, 0o644)
            fcntl.flock(fd, flags | fcntl.LOCK_NB)
            if os.fstat(fd).st_ino != os.stat(lp).st_ino or (sz >= 0 and (not e.is_file() or e.stat().st_size != sz)):
                os.close(fd)
                if sz >= 0 and e.is_file() and e.stat().st_size != sz:
                    return None
                continue
            if sz >= 0:
                with contextlib.suppress(OSError):
                    os.utime(e, None)
            return fd
        except FileNotFoundError:
            if fd >= 0:
                os.close(fd)
        except OSError:
            if fd >= 0:
                os.close(fd)
            return None
    return None


def _pin_path(v: Path) -> Path:
    return Path(f"{v}.pin")


def _touch_pin(v: Path) -> None:
    with contextlib.suppress(OSError):
        os.close(os.open(_pin_path(v), os.O_CREAT | os.O_RDWR, 0o644))


def _unlink_unleased(v: Path) -> bool:
    if (fd := _lease_fd(v, fcntl.LOCK_EX)) is None:
        return False
    try:
        v.unlink(missing_ok=True)
        Path(f"{v}.lease").unlink(missing_ok=True)
        _pin_path(v).unlink(missing_ok=True)
        v.with_name(f".{_sha_hex(str(v.parent), 8)}_{v.name}.lock").unlink(missing_ok=True)
        return True
    except OSError:
        return False
    finally:
        os.close(fd)


class BoundedShardLRU:
    def __init__(self, cache_dir: str | Path, max_bytes: int | None = None, *, namespace: str = "", min_free_bytes: int | None = None) -> None:
        self.cache_dir, self.max_bytes = Path(cache_dir), resolve_max_cache_bytes(max_bytes)
        self.namespace = _san_tok(namespace, max_len=80, fallback="") if namespace else ""
        self.min_free_bytes = None if min_free_bytes is None else max(0, int(min_free_bytes))
        if self.writable and self.cache_dir.exists():
            self._evict(0, allow_same_ns=True)

    @property
    def writable(self) -> bool: return _is_user_writable_dir(self.cache_dir)
    @property
    def entry_dir(self) -> Path: return (self.cache_dir / self.namespace) if self.namespace else self.cache_dir
    @property
    def total_bytes(self) -> int: return sum(x[2] for x in self._scan_disk())
    def entry_path(self, filename: str) -> Path: return self.cache_dir / self._entry_rel(filename)

    def _entry_rel(self, filename: str) -> str:
        c = str(filename).strip()
        if not c or "/" in c or "\\" in c or c in (".", "..") or c.startswith("."):
            raise ValueError(f"unsafe shard filename {filename!r}")
        return f"{self.namespace}/{c}" if self.namespace else c

    def _scan_disk(self) -> list[tuple[float, str, int, Path]]:
        out: list[tuple[float, str, int, Path]] = []
        with contextlib.suppress(OSError):
            for t in os.scandir(self.cache_dir):
                if t.name.startswith("."):
                    continue
                for p in ([t] if not t.is_dir(follow_symlinks=False) else list(os.scandir(t.path))):
                    if p.is_file(follow_symlinks=False) and not p.name.startswith(".") and ".part." not in p.name and not p.name.endswith(_META_SUF):
                        with contextlib.suppress(OSError):
                            st = p.stat(follow_symlinks=False)
                            out.append((st.st_mtime, Path(p.path).relative_to(self.cache_dir).as_posix(), st.st_size, Path(p.path)))
        return sorted(out, key=lambda x: (x[0], x[1]))

    def _evict(self, needed: int, *, exclude_rel: str = "", allow_same_ns: bool = True) -> bool:
        if not self.writable:
            return False
        if needed > 0:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        ents = [e for e in self._scan_disk() if e[1] != exclude_rel]
        cached = sum(e[2] for e in ents)
        mf = self.min_free_bytes if self.min_free_bytes is not None else resolve_min_free_headroom(self.cache_dir)
        probe = self.cache_dir if self.cache_dir.exists() else next((p for p in self.cache_dir.parents if p.exists()), Path("/"))
        fr = int(shutil.disk_usage(probe).free)
        pfx = f"{self.namespace}/" if self.namespace else ""
        same = (lambda r: r.startswith(pfx)) if pfx else (lambda r: "/" not in r)

        def _ok(c: int, avail_f: int) -> bool:
            cap = min(self.max_bytes, c + max(0, avail_f - mf))
            return avail_f - needed >= mf and c + needed <= cap

        victims = [e for e in ents if not same(e[1])] + ([e for e in ents if same(e[1]) and not _pin_path(e[3]).exists()] if allow_same_ns else [])
        for _, _, sz, vp in victims:
            if _ok(cached, fr):
                break
            if _unlink_unleased(vp):
                cached -= sz
                fr += sz
        return _ok(cached, fr) and needed <= self.max_bytes

    @contextlib.contextmanager
    def lease_file(
        self, filename: str, expected_size: int, url: str,
        download_fn: Callable[[str, Path, int], None] | None = None, *,
        allow_skip: bool = True, allow_write: bool = True, pin: bool = False,
    ) -> Iterator[Path | None]:
        if not self.writable:
            if allow_skip:
                yield None
                return
            raise PermissionError(f"shard cache dir not writable: {self.cache_dir}")
        if expected_size <= 0 or self.max_bytes <= 0 or expected_size > self.max_bytes:
            if allow_skip and expected_size > 0:
                yield None
                return
            raise OSError(f"invalid shard size {expected_size}B for {filename!r} (max={self.max_bytes})")
        rel, dl = self._entry_rel(filename), (download_fn or download_shard_to_part)
        entry, part = self.cache_dir / rel, Path(f"{self.cache_dir / rel}.part.{os.getpid()}.{threading.get_ident()}")

        def _dl() -> int | None:
            if (hit := _lease_fd(entry, fcntl.LOCK_SH, expected_size)) is not None:
                return (_touch_pin(entry), hit)[1] if pin else hit
            if not allow_write:
                return None
            if not self._evict(expected_size, exclude_rel=rel, allow_same_ns=(not allow_skip) or pin):
                if not allow_skip:
                    raise OSError(f"insufficient free headroom for {filename!r} ({expected_size}B)")
                return None
            try:
                part.unlink(missing_ok=True)
                dl(url, part, expected_size)
                written = part.stat().st_size if part.is_file() else 0
                if written != expected_size:
                    raise OSError(f"shard size mismatch for {filename!r} ({redact_url(url)}): {written} != {expected_size}")
                os.replace(part, entry)
                if pin:
                    _touch_pin(entry)
                os.utime(entry, None)
                return _lease_fd(entry, fcntl.LOCK_SH, expected_size)
            finally:
                part.unlink(missing_ok=True)

        lfd = _lease_fd(entry, fcntl.LOCK_SH, expected_size)
        if lfd is not None:
            if pin:
                _touch_pin(entry)
        elif allow_write:
            lfd = _oss_io.with_model_flock(f"{_sha_hex(str(entry.parent), 8)}_{entry.name}", entry.parent, _dl)
        try:
            yield (entry if lfd is not None else None)
        finally:
            if lfd is not None:
                os.close(lfd)

    def ensure_file(self, filename: str, expected_size: int, url: str, *, download_fn: Callable[[str, Path, int], None] | None = None, allow_skip: bool = False, pin: bool = False) -> Path | None:
        with self.lease_file(filename, expected_size, url, download_fn=download_fn, allow_skip=allow_skip, pin=pin) as p:
            return p
    def ensure_shard(self, meta: Any, *, allow_skip: bool = False) -> Path | None:
        return self.ensure_file(meta.filename, int(meta.size_bytes), meta.url, allow_skip=allow_skip)
    def get_slice(self, meta: TensorMeta, url: str, *, allow_skip: bool = False) -> bytes | None:
        got = self.read_slices(str(meta.shard), int(meta.file_size), url, [(int(meta.abs_start), int(meta.nbytes))], allow_skip=allow_skip, copy_bytes=True)
        return None if got is None else bytes(got[0])
    def read_slices(
        self, filename: str, file_size: int, url: str, spans: Sequence[tuple[int, int]], *,
        allow_skip: bool = True, download_fn: Callable[[str, Path, int], None] | None = None,
        allow_write: bool = True, pin: bool = False, copy_bytes: bool = False,
    ) -> list[Any] | None:
        with self.lease_file(filename, int(file_size), url, download_fn=download_fn, allow_skip=allow_skip, allow_write=allow_write, pin=pin) as p:
            if p is None:
                return None
            return stio.read_local_spans_batch(
                {filename: str(p)}, {filename: spans}, copy_bytes=copy_bytes, error=OSError,
            )[filename]


def get_io_pool(max_workers: int = _DEFAULT_IO_WORKERS) -> concurrent.futures.ThreadPoolExecutor:
    with _POOL_LOCK:
        req = min(_MAX_IO_WORKERS, max(1, int(max_workers)))
        if req > _POOL_ST.size or _POOL_ST.pool is None:
            if _POOL_ST.pool is not None:
                _POOL_ST.retired.append(_POOL_ST.pool)
            _POOL_ST.pool = concurrent.futures.ThreadPoolExecutor(max_workers=req, thread_name_prefix="tpu-remote-io")
            _POOL_ST.size = req
        return _POOL_ST.pool


def _read_stream_into(resp: Any, mv: memoryview, target: int) -> None:
    if type(resp) is http.client.HTTPResponse:
        pos = 0
        while pos < target:
            if not (n_read := resp.readinto(mv[pos:])):
                raise OSError(f"truncated HTTP body {pos} != {target}")
            pos += n_read
    else:
        data = resp.read()
        if len(data) != target:
            raise OSError(f"truncated HTTP body {len(data)} != {target}")
        mv[:] = data


def _read_resp(url: str, resp: Any, br: tuple[int, int] | None, copy_b: bool, out_mv: memoryview | None = None) -> Any:
    if (br is not None and int(resp.status) != 206) or (br is None and int(resp.status) not in (200, 206)):
        _qclose(resp)
        raise urllib.error.HTTPError(redact_url(url), int(resp.status), str(resp.reason or ""), resp.headers, None)
    if br is not None and (cr := _mv(resp.headers, "Content-Range")):
        m = _CR_RE.match(cr.strip())
        if m is None or (int(m.group(1)), int(m.group(2))) != (int(br[0]), int(br[1])):
            _qclose(resp)
            raise OSError(f"Content-Range mismatch: {cr!r}")
    exp: int | None = (int(br[1]) - int(br[0]) + 1) if br is not None else (int(cl) if (cl := _mv(resp.headers, "Content-Length")) and str(cl).isdigit() else None)
    if out_mv is not None:
        if exp is not None and len(out_mv) != exp:
            raise OSError(f"output buffer size mismatch {len(out_mv)} != {exp}")
        _read_stream_into(resp, out_mv, len(out_mv))
        return out_mv
    if not copy_b and exp is not None and type(resp) is http.client.HTTPResponse:
        buf = bytearray(exp)
        mv = memoryview(buf)
        try:
            _read_stream_into(resp, mv, exp)
        finally:
            mv.release()
        return buf
    data = resp.read()
    if exp is not None and len(data) != exp:
        raise OSError(f"truncated HTTP body {len(data)} != {exp}")
    return data if copy_b else bytearray(data)


def _ka_stream(
    url: str, br: tuple[int, int] | None, *, copy_bytes: bool = True,
    out_mv: memoryview | None = None, timeout: float = _HTTP_TIMEOUT_S, method: str = "GET",
) -> Any:
    p = urllib.parse.urlsplit(url)
    if p.scheme not in ("http", "https") or not p.netloc:
        return None
    conns, key, now = _TLS.conns, (p.scheme, p.netloc), time.monotonic()
    ent = _mv(conns, key)
    if ent and (now - ent[1]) > _IDLE_MAX_S:
        _qclose(conns.pop(key)[0])
        ent = None
    conn_cls = http.client.HTTPSConnection if p.scheme == "https" else http.client.HTTPConnection
    conn = ent[0] if ent is not None else conn_cls(p.hostname or "", p.port, timeout=timeout)
    conns[key], resp = (conn, now), None
    try:
        headers = {"Connection": "keep-alive"}
        if br is not None:
            headers["Range"] = f"bytes={int(br[0])}-{int(br[1])}"
        conn.request(method, (p.path or "/") + (f"?{p.query}" if p.query else ""), headers=headers)
        resp = conn.getresponse()
        if method == "HEAD":
            resp.read()
            body: Any = (int(resp.status), _mv(resp.headers, "Content-Length"))
        else:
            if br is None and resp.status in (301, 302, 303, 307, 308):
                _qclose(resp)
                _qclose(conns.pop(key, (None,))[0])
                return None
            body = _read_resp(url, resp, br, copy_bytes, out_mv=out_mv)
    except BaseException:
        _qclose(resp)
        _qclose(conns.pop(key, (None,))[0])
        raise
    if resp.version == 10 or (_mv(resp.headers, "Connection") or "").lower() == "close":
        _qclose(conns.pop(key)[0])
    else:
        conns[key] = (conn, time.monotonic())
    return body


_PEER_DOWN_LOCK, _PEER_DOWN_UNTIL = threading.Lock(), {}


def _peer_is_up(base: str) -> bool:
    with _PEER_DOWN_LOCK:
        return time.monotonic() >= _mv(_PEER_DOWN_UNTIL, base, 0.0)


def _mark_peer_down(base: str) -> None:
    with _PEER_DOWN_LOCK:
        _PEER_DOWN_UNTIL[base] = time.monotonic() + 30.0


def _peer_candidates(sh: str, namespace: str, bases: Sequence[str]) -> tuple[tuple[str, str], ...]:
    return tuple(
        (b, u) for b in bases if _peer_is_up(b)
        for u in ((f"{b}/{namespace}/{sh}", f"{b}/{sh}") if namespace else (f"{b}/{sh}",))
    )


def _filter_peer_shard_hits(peer_cands: Sequence[tuple[str, str]], expected_size: int = 0) -> tuple[tuple[str, str], ...]:
    hits: list[tuple[str, str]] = []
    for base, pu in peer_cands:
        if not _peer_is_up(base):
            continue
        try:
            res = _ka_stream(pu, None, timeout=_PEER_TIMEOUT_S, method="HEAD")
        except (TimeoutError, urllib.error.URLError, http.client.HTTPException, OSError):
            _mark_peer_down(base)
            continue
        if res is None:
            hits.append((base, pu))
            continue
        st_code, cl_raw = res
        if st_code in (200, 206):
            if expected_size > 0 and cl_raw and str(cl_raw).isdigit() and int(cl_raw) != int(expected_size):
                continue
            hits.append((base, pu))
        elif st_code in (405, 501):
            hits.append((base, pu))
        elif st_code == 404:
            continue
        elif st_code >= 500:
            _mark_peer_down(base)
    return tuple(hits)


def _http_get(
    url: str, br: tuple[int, int], copy_b: bool = True, out_mv: memoryview | None = None,
    *, peer_cands: Sequence[tuple[str, str]] = (),
) -> Any:
    r0, r1, last = int(br[0]), int(br[1]), None
    if url.startswith("file://") or "://" not in url:
        lp = Path(urllib.parse.unquote(url[7:]) if url.startswith("file://") else url)
        with lp.open("rb") as f:
            raw = pread_exact(f.fileno(), r0, r1 - r0 + 1, lp.name)
            if out_mv is not None:
                out_mv[:] = raw
                return out_mv
            return raw if copy_b else bytearray(raw)
    for base, pu in peer_cands:
        if not _peer_is_up(base):
            continue
        try:
            if (res := _ka_stream(pu, (r0, r1), copy_bytes=copy_b, out_mv=out_mv, timeout=_PEER_TIMEOUT_S)) is not None:
                return res
        except urllib.error.HTTPError as e:
            _qclose(e)
            if int(e.code) >= 500:
                _mark_peer_down(base)
        except (TimeoutError, urllib.error.URLError, http.client.HTTPException, OSError):
            _mark_peer_down(base)
    for att in range(_HTTP_RETRIES):
        eff = maybe_use_oss_internal(url)
        try:
            if att < 3 and (res := _ka_stream(eff, (r0, r1), copy_bytes=copy_b, out_mv=out_mv)) is not None:
                return res
            with _OPENER.open(urllib.request.Request(eff, headers={"Range": f"bytes={r0}-{r1}"}), timeout=_HTTP_TIMEOUT_S) as r:
                return _read_resp(eff, r, (r0, r1), copy_b, out_mv=out_mv)
        except urllib.error.HTTPError as e:
            last = e
            _qclose(e)
            if e.code not in _RETRY_CODES:
                raise urllib.error.HTTPError(redact_url(eff), e.code, str(e.reason or ""), e.hdrs, None) from None
        except (TimeoutError, urllib.error.URLError, http.client.HTTPException, OSError) as e:
            last = e
            if att >= 1 and (r1 - r0 + 1) > _SPLIT_THRESH:
                mid = (r0 + r1) // 2
                if out_mv is not None:
                    ln = mid - r0 + 1
                    _http_get(url, (r0, mid), False, out_mv=out_mv[:ln])
                    _http_get(url, (mid + 1, r1), False, out_mv=out_mv[ln:])
                    return out_mv
                buf = _http_get(url, (r0, mid), False) + _http_get(url, (mid + 1, r1), False)
                return bytes(buf) if copy_b else buf
        if att + 1 < _HTTP_RETRIES:
            time.sleep(min(8.0, 0.25 * (2 ** min(att, 5))) * random.uniform(0.75, 1.25))
    raise RuntimeError(f"HTTP GET failed after {_HTTP_RETRIES} retries ({urllib.parse.urlsplit(url).path or '/'}): {redact_url(str(last))}")


def download_shard_to_part(url: str, dest: Path, expected_size: int, *, peer_cands: Sequence[tuple[str, str]] = ()) -> None:
    if url.startswith("file://") or "://" not in url:
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(urllib.parse.unquote(url[7:]) if url.startswith("file://") else url, dest)
        return
    for base, pu in peer_cands:
        if not _peer_is_up(base):
            continue
        try:
            dest.parent.mkdir(parents=True, exist_ok=True)
            with _OPENER.open(urllib.request.Request(pu), timeout=_PEER_TIMEOUT_S) as r, dest.open("wb") as out:
                if "status" in dir(r) and int(r.status) not in (200, 206):
                    continue
                shutil.copyfileobj(r, out, 4 * 1024 * 1024)
            if dest.is_file() and dest.stat().st_size == expected_size:
                return
        except urllib.error.HTTPError as e:
            _qclose(e)
        except (TimeoutError, urllib.error.URLError, http.client.HTTPException, OSError):
            _mark_peer_down(base)
        dest.unlink(missing_ok=True)
    eff = maybe_use_oss_internal(url)
    if expected_size >= _PARALLEL_SHARD_MIN and _oss_io.probe_range_support(eff)[0]:
        _oss_io.parallel_range_download(eff, dest, expected_size, chunk_bytes=_PARALLEL_CHUNK)
    else:
        _oss_io.download_single_file(eff, dest, allow_range=False)


def manifest_env_url(model_id: str | None = None) -> str | None:
    if model_id and (val := str(_mv(os.environ, _oss_io.manifest_env_name(model_id), "")).strip()):
        return val
    return str(_mv(os.environ, "TPU_MODEL_MANIFEST_URL", "")).strip() or None

def manifest_configured(cfg: Mapping[str, Any], *, model_id: str | None = None) -> bool:
    return bool(_mv(cfg, "shard_manifest_path") or _mv(cfg, "worker_layout_path") or _mv(cfg, "range_fetch") is not None or manifest_env_url(model_id))

def _local_checkpoint_complete(base: Path) -> bool:
    if not base.is_dir() or (base / "tpu_engine_minimal.json").is_file():
        return False
    idx_p = base / stio.INDEX_FILE
    if idx_p.is_file():
        try:
            raw = json.loads(idx_p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        wmap = _mv(raw, "weight_map") if _is_mapping(raw) else None
        if not _is_mapping(wmap) or not wmap:
            return False
        shards = {str(v).strip() for v in wmap.values() if str(v).strip()}
        return bool(shards) and all((sp := base / sh).is_file() and sp.stat().st_size > 0 for sh in shards)
    lay_p = base / "worker_layout.json"
    if lay_p.is_file():
        try:
            lay = json.loads(lay_p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        files = _mv(lay, "files") if _is_mapping(lay) else None
        if type(files) is list and files:
            return all(
                (fn := str(_mv(f, "filename") or "").strip()) and (sp := base / fn).is_file() and sp.stat().st_size > 0
                and (int(_mv(f, "size_bytes", 0) or 0) <= 0 or sp.stat().st_size == int(_mv(f, "size_bytes", 0)))
                for f in files if _is_mapping(f)
            )
    return stio.has_local_safetensors(base)

def find_manifest_source(model_dir: str, *, model_id: str | None = None) -> str | None:
    base = Path(model_dir)
    for cand in (base.parent / "manifest.json", base / "manifest.json"):
        if cand.is_file():
            return str(cand)
    if (env_url := manifest_env_url(model_id)) is None:
        return None
    return None if _local_checkpoint_complete(base) else env_url

def has_remote_manifest(model_dir: str) -> bool: return find_manifest_source(model_dir) is not None

def _context(model_dir: str, error: Callable[[str], Exception] = ValueError) -> TensorSource:
    if not (msrc := find_manifest_source(model_dir)):
        raise error(f"{model_dir!r} has neither local shards nor remote manifest.json")
    key = (str(Path(model_dir).resolve()), msrc, str(resolve_shard_cache_dir()), resolve_max_cache_bytes())
    with _CTX_LOCK:
        if (src := _mv(_CTX_CACHE, key)) is None:
            data = _read_json(msrc)
            layout = _resolve_layout(data, Path(model_dir), manifest_src=msrc, cache_local=True)
            src = _CTX_CACHE[key] = TensorSource.from_layout_dict(layout, _manifest_urls(data), model_dir=model_dir, model_id=_mv(data, "model_id"), manifest_src=msrc)
        return src

def scan_from_manifest(model_dir: str, *, error: Callable[[str], Exception] = ValueError) -> tuple[dict[str, RemoteTensorEntry], tuple[str, ...], int, int]:
    src = _context(model_dir, error=error)
    if not src._shards:
        raise error(f"{model_dir!r} remote worker_layout.json has no shards")
    shards = tuple(sorted(src._shards))
    entries = {n: RemoteTensorEntry(n, m.shard, m.shape, m.dtype, m.abs_start - src._shards[m.shard][1], m.abs_end - src._shards[m.shard][1], src._shards[m.shard][1]) for n, m in src._metas.items()}
    return entries, shards, sum(src._shards[s][1] for s in shards), sum(src._shards[s][0] for s in shards)

def _plan_shard_tasks(sh: str, url: str, spans: Sequence[tuple[int, int]], max_gap: int, copy_b: bool, peer_cands: tuple[tuple[str, str], ...] = ()) -> tuple[list[_LeafTask], list[tuple[str, int, _BigTensorState]]]:
    tasks, big_states = [], []
    big_specs, grp_specs = stio.plan_coalesced_spans(spans, max_gap=max_gap, max_coalesce=_COALESCE_MAX, split_thresh=_SPLIT_THRESH, parallel_min=_PARALLEL_SHARD_MIN)
    for i, ia, in_, chunk_sz in big_specs:
        buf = bytearray(in_)
        st = _BigTensorState(buf=buf, mv=memoryview(buf), total_n=in_, copy_b=copy_b)
        big_states.append((sh, i, st))
        for off in range(0, in_, chunk_sz):
            tasks.append(_LeafTask(kind="big", url=url, sh=sh, g0=ia + off, g1=ia + off + min(chunk_sz, in_ - off), copy_b=False, idx=i, off=off, big_state=st, peer_cands=peer_cands))
    for g0, g1, its in grp_specs:
        tasks.append(_LeafTask(kind="grp", url=url, sh=sh, g0=g0, g1=g1, copy_b=copy_b, items=its, peer_cands=peer_cands))
    return tasks, big_states

def _fetch_batch(
    lru: BoundedShardLRU, reqs: Sequence[tuple[str, int, str, Sequence[tuple[int, int]]]], *,
    allow_lru: bool = True, allow_lru_write: bool = True, pin_lru: bool = False,
    max_gap: int = _COALESCE_GAP, copy_bytes: bool = True,
    max_workers: int = _DEFAULT_IO_WORKERS, peer_base_urls: Sequence[str] | str | None = None,
) -> dict[str, list[Any]]:
    out_by_sh: dict[str, list[Any]] = {}
    leaf_tasks, big_states, peer_bases = [], [], resolve_peer_base_urls(peer_base_urls)
    for sh, fsz, url, spans in reqs:
        if not any(int(n) > 0 for _, n in spans):
            out_by_sh[sh] = [b""] * len(spans)
            continue
        p_cands = _peer_candidates(sh, lru.namespace, peer_bases) if peer_bases else ()
        if allow_lru and 0 < fsz <= min(MAX_LRU_SHARD_BYTES, lru.max_bytes):
            if (got := lru.read_slices(sh, fsz, url, spans, allow_skip=True, allow_write=False, pin=pin_lru, copy_bytes=copy_bytes)) is not None:
                out_by_sh[sh] = got
                continue
            p_cands = _filter_peer_shard_hits(p_cands, fsz) if p_cands else ()
            if not p_cands and allow_lru_write:
                dl_fn = lambda u, d, s: download_shard_to_part(u, d, s, peer_cands=())
                if (got := lru.read_slices(sh, fsz, url, spans, allow_skip=True, download_fn=dl_fn, allow_write=True, pin=pin_lru, copy_bytes=copy_bytes)) is not None:
                    out_by_sh[sh] = got
                    continue
        elif p_cands:
            p_cands = _filter_peer_shard_hits(p_cands, fsz)
        out_by_sh[sh] = [b""] * len(spans)
        tasks, b_sts = _plan_shard_tasks(sh, url, spans, max_gap, copy_bytes, p_cands)
        leaf_tasks.extend(tasks)
        big_states.extend(b_sts)

    def _exec_leaf(task: _LeafTask) -> None:
        p_kw = {"peer_cands": task.peer_cands} if task.peer_cands else {}
        if task.kind == "grp":
            buf = _http_get(task.url, (task.g0, task.g1 - 1), task.copy_b, **p_kw)
            mv = None if task.copy_b else memoryview(buf)
            for a, n, idx in task.items:
                out_by_sh[task.sh][idx] = bytes(buf[a - task.g0 : a - task.g0 + n]) if task.copy_b else mv[a - task.g0 : a - task.g0 + n]
            return
        st = task.big_state
        assert st is not None
        _http_get(task.url, (task.g0, task.g1 - 1), False, out_mv=st.mv[task.off : task.off + (task.g1 - task.g0)], **p_kw)

    try:
        if len(leaf_tasks) == 1:
            _exec_leaf(leaf_tasks[0])
        elif leaf_tasks:
            _run_futs([get_io_pool(max_workers).submit(_exec_leaf, t) for t in leaf_tasks])
    finally:
        for _, _, st in big_states:
            with contextlib.suppress(BufferError):
                st.mv.release()
    for sh, idx, st in big_states:
        out_by_sh[sh][idx] = bytes(st.buf) if st.copy_b else st.buf
    return out_by_sh

def start_shard_lru_server(cache_dir: str | Path, *, host: str = "0.0.0.0", port: int = 0) -> tuple[Any, threading.Thread, str]:
    return stio._serve_shard_lru_dir(cache_dir, host=host, port=port, meta_suf=_META_SUF)

def maybe_start_shard_lru_server(cache_dir: str | Path | None = None, *, port: int | None = None) -> str | None:
    cfg_port = _CACHE_CFG["serve_port"] if port is None else port
    raw = str(cfg_port) if cfg_port is not None else str(_mv(os.environ, "RTP_TPU_SERVE_SHARD_LRU_PORT", "")).strip()
    if not raw:
        return None
    with _LRU_SRV_LOCK:
        if _LRU_SRV_ST.srv is None:
            cdir = resolve_shard_cache_dir(cache_dir)
            cdir.mkdir(parents=True, exist_ok=True)
            srv, _, url = start_shard_lru_server(cdir, port=max(0, int(raw)))
            _LRU_SRV_ST.srv, _LRU_SRV_ST.port, _LRU_SRV_ST.url = srv, srv.server_address[1], url
        return _LRU_SRV_ST.url

def read_remote_batch(model_dir: str, shard_spans: Mapping[str, Sequence[tuple[int, int]]], *, allow_lru: bool = True, allow_lru_write: bool = True, pin_lru: bool = False, copy_bytes: bool = True, max_workers: int = _DEFAULT_IO_WORKERS, error: Callable[[str], Exception] = ValueError) -> dict[str, list[Any]]:
    if not shard_spans:
        return {}
    src = _context(model_dir, error=error)
    if miss := [sh for sh, sp in shard_spans.items() if any(int(n) > 0 for _, n in sp) and not src._shards[sh][2]]:
        raise error(f"manifest missing shard URL: {miss[0]!r}")
    return _fetch_batch(src._lru, [(sh, src._shards[sh][0], src._shards[sh][2], sp) for sh, sp in shard_spans.items()], allow_lru=allow_lru, allow_lru_write=allow_lru_write, pin_lru=pin_lru, copy_bytes=copy_bytes, max_workers=max_workers)

def read_remote_span(model_dir: str, shard: str, abs_start: int, num_bytes: int, *, allow_lru: bool = True, error: Callable[[str], Exception] = ValueError) -> bytes:
    return b"" if num_bytes == 0 else read_remote_batch(model_dir, {shard: [(abs_start, num_bytes)]}, allow_lru=allow_lru, error=error)[shard][0]

def read_remote_ranges(model_dir: str, shard: str, spans: Sequence[tuple[int, int]], *, max_workers: int = _DEFAULT_IO_WORKERS, allow_lru: bool = True, copy_bytes: bool = True, error: Callable[[str], Exception] = ValueError) -> list[Any]:
    return [] if not spans else read_remote_batch(model_dir, {shard: spans}, allow_lru=allow_lru, copy_bytes=copy_bytes, max_workers=max_workers, error=error)[shard]


class TensorSource:
    def __init__(
        self, metas: Mapping[str, TensorMeta], *, model_dir: str | None = None, local_refs: Mapping[str, stio.TensorRef] | None = None,
        shard_urls: Mapping[str, str] | Callable[[str], str] | None = None, range_fetch: Callable[[TensorMeta], bytes] | None = None,
        cache_dir: str | Path | None = None, max_cache_bytes: int | None = None, namespace: str | None = None,
        model_id: str | None = None, _shards: dict[str, tuple[int, int, str]] | None = None,
        peer_base_urls: Sequence[str] | str | None = None,
    ) -> None:
        self._metas, self._model_dir, self._local_refs = dict(metas), model_dir, dict(local_refs or {})
        self._shard_urls, self._range_fetch, self._shards = shard_urls, range_fetch, dict(_shards or {})
        self._peer_base_urls = peer_base_urls
        cdir = resolve_shard_cache_dir(cache_dir)
        maybe_start_shard_lru_server(cdir)
        eff_max = min(resolve_max_cache_bytes(max_cache_bytes), max(HARD_MAX_CACHE_BYTES, DEFAULT_MAX_CACHE_BYTES))
        mkey = str(model_id or (Path(model_dir).name if model_dir else "") or "model")
        if not namespace:
            by_sh: dict[str, list[TensorMeta]] = {}
            for m in self._metas.values():
                by_sh.setdefault(m.shard, []).append(m)
            fspec = [
                (sh, max(int(m.file_size) for m in ms), 0, _sha_hex(sorted((m.name, m.dtype, m.shape, int(m.abs_start), int(m.abs_end)) for m in ms)))
                for sh, ms in sorted(by_sh.items())
            ]
            namespace = compute_shard_namespace(mkey, fspec, shard_urls)
        self.namespace, self._lru = namespace, BoundedShardLRU(cdir, eff_max, namespace=namespace)

    @classmethod
    def from_local_dir(cls, model_dir: str) -> TensorSource:
        if os.path.isfile(os.path.join(model_dir, stio.INDEX_FILE)):
            scan = stio.scan_indexed(model_dir)
        elif glob.glob(os.path.join(model_dir, stio.SHARD_PATTERN)):
            scan = stio.scan_indexless(model_dir, pattern=stio.SHARD_PATTERN)
        elif os.path.isfile(os.path.join(model_dir, "model.safetensors")):
            scan = stio.scan_indexless(model_dir, pattern="model.safetensors")
        else:
            raise stio.CheckpointError(f"no safetensors found in {model_dir!r}")
        metas = {n: TensorMeta(n, r.dtype, r.shape, r.num_bytes, r.shard, r.abs_start, r.abs_end) for n, r in scan.refs.items()}
        return cls(metas, model_dir=model_dir, local_refs=scan.refs)

    @classmethod
    def from_layout_dict(
        cls, layout: Mapping[str, Any], shard_urls: Mapping[str, str] | Callable[[str], str] | None = None, *,
        model_dir: str | None = None, range_fetch: Callable[[TensorMeta], bytes] | None = None,
        cache_dir: str | Path | None = None, max_cache_bytes: int | None = None,
        model_id: str | None = None, manifest_src: str | None = None, peer_base_urls: Sequence[str] | str | None = None,
    ) -> TensorSource:
        urls = shard_urls if _is_mapping(shard_urls) else {}
        shards, metas, local_refs, fspec = {}, {}, {}, []
        for fobj in (_mv(layout, "files", ()) or ()):
            fn, fsz, db, tmap = str(fobj["filename"]), int(_mv(fobj, "size_bytes", 0) or 0), int(fobj["data_base"]), (_mv(fobj, "tensors", {}) or {})
            shards[fn] = (fsz, db, _mv(urls, fn, ""))
            fp = os.path.join(model_dir, fn) if model_dir else ""
            has_loc = bool(fp and os.path.isfile(fp) and (fsz <= 0 or os.path.getsize(fp) == fsz))
            fspec.append((fn, fsz, db, _sha_hex(sorted((k, v[0], v[1], v[2]) for k, v in tmap.items()))))
            for tn, sp in tmap.items():
                s0, s1, shp, dt, name_s = int(sp[2][0]), int(sp[2][1]), tuple(int(d) for d in sp[1]), str(sp[0]), str(tn)
                metas[name_s] = TensorMeta(name_s, dt, shp, s1 - s0, fn, db + s0, db + s1, fsz)
                if has_loc:
                    local_refs[name_s] = stio.TensorRef(name_s, fn, shp, dt, s0, s1, db)
        mkey = str(_mv(layout, "model_id") or model_id or (Path(model_dir).name if model_dir else "") or "model")
        return cls(
            metas, model_dir=model_dir, local_refs=local_refs, shard_urls=shard_urls, range_fetch=range_fetch,
            cache_dir=cache_dir, max_cache_bytes=max_cache_bytes,
            namespace=compute_shard_namespace(mkey, fspec, shard_urls, manifest_src), model_id=mkey, _shards=shards,
            peer_base_urls=peer_base_urls,
        )

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any], *, model_id: str | None = None) -> TensorSource:
        mp, rf = _mv(cfg, "model_path"), _mv(cfg, "range_fetch")
        msrc = _mv(cfg, "shard_manifest_path") or _mv(cfg, "worker_layout_path") or (find_manifest_source(str(mp), model_id=model_id) if mp else manifest_env_url(model_id))
        if not msrc and rf is None:
            if mp:
                return cls.from_local_dir(str(mp))
            raise ValueError("TensorSource requires model_path or shard_manifest_path")
        data = _read_json(str(msrc)) if msrc else {}
        eid, rmax = _mv(cfg, "model_id") or _mv(data, "model_id") or model_id, _mv(cfg, "shard_cache_bytes")
        return cls.from_layout_dict(
            _resolve_layout(data, Path(str(mp)) if mp else None, fallback=_mv(cfg, "worker_layout", {"files": []})),
            _mv(cfg, "shard_urls") or _manifest_urls(data),
            model_dir=str(mp) if mp else None, range_fetch=rf, cache_dir=_mv(cfg, "shard_cache_dir"),
            max_cache_bytes=(None if rmax is None else int(rmax)),
            model_id=str(eid) if eid else None, manifest_src=str(msrc) if msrc else None,
            peer_base_urls=_mv(cfg, "peer_shard_base_urls"),
        )

    def keys(self) -> list[str]: return list(self._metas.keys())
    def __contains__(self, name: str) -> bool: return name in self._metas
    def tensor_spec(self, name: str) -> TensorMeta: return self._metas[name]

    def read_tensor(self, name: str, *, allow_lru: bool = True) -> Any:
        m = self._metas[name]
        return _decode_arr(self.read_bytes(name, allow_lru=allow_lru), m.dtype, m.shape)

    def select_names(self, stage: Any, *, include_mtp: bool | None = None, keep_embed_for_tied: bool = False) -> list[str]:
        return [n for n in self._metas if stage.includes_tensor(n, include_mtp=include_mtp, keep_embed_for_tied=keep_embed_for_tied)]

    def _resolve_url(self, shard: str) -> str:
        if _is_mapping(self._shard_urls) and shard in self._shard_urls:
            return str(self._shard_urls[shard])
        if self._shard_urls is not None and not _is_mapping(self._shard_urls):
            return str(self._shard_urls(shard))
        raise KeyError(f"missing signed URL for shard {shard!r}")

    def read_bytes(self, name: str, *, allow_lru: bool = True) -> bytes:
        m = self._metas[name]
        if m.nbytes == 0:
            return b""
        if name in self._local_refs and self._model_dir:
            return stio.read_tensor_bytes(self._model_dir, self._local_refs[name], allow_lru=allow_lru)
        if self._range_fetch is not None:
            return self._range_fetch(m)
        return _fetch_batch(self._lru, [(m.shard, m.file_size, self._resolve_url(m.shard), [(m.abs_start, m.nbytes)])], allow_lru=allow_lru, peer_base_urls=self._peer_base_urls)[m.shard][0]

    def iter_tensors(self, names: Iterable[str], *, max_workers: int = _DEFAULT_IO_WORKERS, allow_lru: bool = True) -> Iterator[tuple[str, Any]]:
        ordered = list(names)
        if all(n in self._local_refs for n in ordered) or self._range_fetch is not None or self._shard_urls is None:
            buf = None
            if self._model_dir and len(ordered) > 1 and all(n in self._local_refs for n in ordered):
                by_off = sorted(dict.fromkeys(ordered), key=lambda n: (self._local_refs[n].shard, self._local_refs[n].abs_start))
                buf = stio.read_tensors_batch(
                    self._model_dir, [self._local_refs[n] for n in by_off],
                    max_workers=max(1, int(max_workers)), bf16_as_u16=True, allow_lru=allow_lru, copy_bytes=False,
                )
            for n in ordered:
                yield n, (buf[n] if buf is not None else self.read_tensor(n, allow_lru=allow_lru))
            return
        by_f: dict[str, list[TensorMeta]] = {}
        for n in ordered:
            if n not in self._local_refs and (m := self._metas[n]).nbytes > 0:
                by_f.setdefault(m.shard, []).append(m)
        reqs = [(sh, int(its[0].file_size), self._resolve_url(sh), [(it.abs_start, it.nbytes) for it in its]) for sh, its in sorted(by_f.items())]
        raw_by = _fetch_batch(self._lru, reqs, allow_lru=allow_lru, max_gap=_STREAM_GAP, copy_bytes=False, max_workers=max(1, int(max_workers)), peer_base_urls=self._peer_base_urls) if by_f else {}
        dec = {it.name: _decode_arr(raw, it.dtype, it.shape, copy=False) for sh, its in by_f.items() for it, raw in zip(its, _mv(raw_by, sh, ())) if raw}
        for n in ordered:
            yield n, (dec.pop(n) if n in dec else self.read_tensor(n, allow_lru=allow_lru))


def iter_layer_buffers(
    src: TensorSource, layer_specs: Iterable[tuple[Any, Iterable[str]]], *, lookahead: int = _DEFAULT_LOOKAHEAD, allow_lru: bool = True,
) -> Iterator[tuple[Any, dict[str, Any]]]:
    it = iter(layer_specs)
    if (first := next(it, None)) is None:
        return
    fkeys = list(first[1])
    est, rd = sum(src.tensor_spec(k).nbytes for k in fkeys if k in src), max(1, int(lookahead))
    avail = _proc_mem_available_bytes() if (int(1.5 * 1024**3) < est <= 8 * 1024**3) else None
    if est <= int(1.5 * 1024**3):
        depth = rd
    elif est <= 8 * 1024**3:
        if avail is not None and avail >= max(64 * 1024**3, 4 * est):
            depth = min(rd, 4)
        elif avail is not None and avail >= max(_SHM_MIN_AVAIL_BYTES, 3 * est):
            depth = min(rd, 2)
        else:
            depth = min(rd, 1)
    else:
        depth = 0
    chain = itertools.chain([(first[0], fkeys)], ((lid, list(ks)) for lid, ks in it))
    pending: collections.deque[tuple[Any, Any]] = collections.deque()
    pool_ctx: Any = concurrent.futures.ThreadPoolExecutor(max_workers=depth, thread_name_prefix="layer-prefetch") if depth else contextlib.nullcontext()
    with pool_ctx as pool:
        def _enq() -> bool:
            if (nxt := next(chain, None)) is None:
                return False
            pending.append((nxt[0], pool.submit(lambda a: dict(src.iter_tensors(a, allow_lru=allow_lru)), nxt[1]) if pool else nxt[1]))
            return True

        for _ in range(max(1, depth)):
            if not _enq():
                break
        idx = 0
        try:
            while pending:
                lid, item = pending.popleft()
                buf = item.result() if pool else dict(src.iter_tensors(item, allow_lru=allow_lru))
                _enq()
                yield lid, buf
                if est > 1024**3 or not pool:
                    buf.clear()
                    stio.trim_host_memory(f"layer={lid}", min_rss_kb=16 * 1024**2, force=(idx == 0), log_prefix="shard-stream-mem" if (idx == 0 or idx % 5 == 0) else "")
                idx += 1
        finally:
            if pool:
                for _, fut in pending:
                    fut.cancel()
