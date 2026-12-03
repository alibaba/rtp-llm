# -*- coding: utf-8 -*-
"""Unified persistent JAX compilation cache manager (scope, setup, stats, pruning; lazy JAX)."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

__all__ = [
    "CacheSnapshot",
    "CompileCacheManager",
    "active_scope_dir",
    "active_scope_key",
    "arm_compile_cache",
    "build_scope_key",
    "reset_active_scope",
    "weight_fingerprint",
]

_META_PREFIX = "_rtp_"
_DEFAULT_HIT_THRESHOLD_S = 120.0
_META_FILE = _META_PREFIX + "scope_meta.json"
_PROBE_FILE = _META_PREFIX + "probe"
_FP8_SCOPE_KEYS = (
    "fp8_kv",
    "fp8_weights",
    "fp8",
    "fp8_kv_dtype",
    "fp8_kv_scale",
    "fp8_weight_scheme",
    "fp8_weight_block",
    "fp8_w8a16_max_rows",
)
_JAX_MIN_COMPILE_KNOBS = (
    "jax_persistent_cache_min_compile_time_secs",
    "jax_compilation_cache_min_compile_time_secs",
)
_JAX_MIN_SIZE_KNOBS = (
    "jax_persistent_cache_min_entry_size_bytes",
    "jax_compilation_cache_size_threshold",
)
_HAS_JAX: Optional[bool] = None
jax: Any = None


@lru_cache(maxsize=1)
def _import_jax() -> Any:
    try:
        import jax as _jax  # type: ignore

        return _jax
    except Exception:  # noqa: BLE001
        return None


def _get_jax() -> Any:
    if _HAS_JAX is False:
        return None
    return jax if jax is not None else _import_jax()


def _fp8_scope_input(cfg_map: Optional[Mapping[str, Any]] = None) -> str:
    sub = {k: v for k, v in (cfg_map or {}).items() if k in _FP8_SCOPE_KEYS and v is not None}
    return json.dumps(sub, sort_keys=True, default=str) if sub else "fp8:absent-default-on"


def _atomic_write(path: str, data: bytes) -> None:
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        fh.write(data)
    os.replace(tmp, path)


def _walk_stats(root_dir: str, *, skip_meta: bool = False) -> Tuple[int, int, float]:
    files = 0
    total = 0
    newest = 0.0
    if not os.path.isdir(root_dir):
        return 0, 0, 0.0
    for dp, _dn, fns in os.walk(root_dir):
        for fn in fns:
            if skip_meta and fn.startswith(_META_PREFIX):
                continue
            try:
                st = os.stat(os.path.join(dp, fn))
            except OSError:
                continue
            if st.st_size > 0 or not skip_meta:
                files += int(st.st_size > 0)
                total += st.st_size
                newest = max(newest, st.st_mtime)
    return files, total, newest


@dataclass
class CacheSnapshot:
    files: int = 0
    bytes: int = 0

    def to_dict(self) -> Dict[str, int]:
        return {"files": self.files, "bytes": self.bytes}


def weight_fingerprint(model_dir: str, strict: bool = False) -> str:
    h = hashlib.sha1(b"v1")
    try:
        names = sorted(os.listdir(model_dir))
    except OSError as exc:
        h.update(f"listdir-error:{type(exc).__name__}".encode())
        return h.hexdigest()
    for fn in names:
        if fn.endswith(".safetensors") or fn == "model.safetensors.index.json":
            st = os.stat(os.path.join(model_dir, fn))
            suffix = f":{int(st.st_mtime)}" if strict else ""
            h.update(f"{fn}:{st.st_size}{suffix}".encode())
    try:
        with open(os.path.join(model_dir, "config.json"), "rb") as fh:
            h.update(fh.read())
    except OSError as exc:
        h.update(f"cfg-error:{type(exc).__name__}".encode())
    return h.hexdigest()


def build_scope_key(
    *,
    version: int,
    model_dir: str,
    fingerprint: str,
    num_layers: int,
    buckets: Sequence[int],
    pages_per_seq: int,
    page_size: Optional[int],
    num_pages: Optional[int],
    platform: str,
    jax_version: str,
    fp8_scope: str,
    cache_scope_id: Optional[str] = None,
) -> str:
    sid = str(cache_scope_id).strip() if cache_scope_id is not None else ""
    raw_name = sid or os.path.basename(os.path.normpath(model_dir or "model"))
    name = "".join(ch if (ch.isalnum() or ch in "-._") else "_" for ch in raw_name)[:48] or "model"
    parts = {
        "v": version,
        "fingerprint": fingerprint,
        "num_layers": num_layers,
        "buckets": list(buckets),
        "pages_per_seq": pages_per_seq,
        "page_size": page_size,
        "num_pages": num_pages,
        "platform": platform,
        "jax": jax_version,
        "fp8": fp8_scope,
        ("scope_id" if sid else "model_dir"): (sid or os.path.realpath(model_dir or "")),
    }
    b_tag = "x".join(str(b) for b in sorted(set(buckets)))
    digest = hashlib.sha1(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:12]
    return f"{name}__b{b_tag}__{digest}"


@dataclass
class _ActiveScope:
    scope_dir: Optional[str] = None
    scope_key: Optional[str] = None


_ACTIVE_SCOPE = _ActiveScope()


def active_scope_dir() -> Optional[str]:
    if _ACTIVE_SCOPE.scope_dir:
        return _ACTIVE_SCOPE.scope_dir
    env_dir = (os.environ["JAX_COMPILATION_CACHE_DIR"] if "JAX_COMPILATION_CACHE_DIR" in os.environ else "").strip()
    return os.path.expanduser(env_dir) if env_dir else None


def active_scope_key() -> Optional[str]:
    if _ACTIVE_SCOPE.scope_key:
        return _ACTIVE_SCOPE.scope_key
    sdir = active_scope_dir()
    return os.path.basename(os.path.normpath(sdir)) if sdir else None


def reset_active_scope() -> None:
    _ACTIVE_SCOPE.scope_dir = None
    _ACTIVE_SCOPE.scope_key = None


def _apply_process_env(cache_dir: str, min_compile_s: Optional[float], min_size_mb: Optional[float]) -> None:
    os.environ["JAX_COMPILATION_CACHE_DIR"] = cache_dir
    os.environ.setdefault("JAX_ENABLE_COMPILATION_CACHE", "true")
    os.environ.setdefault("JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES", "all")
    if min_compile_s is not None:
        os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", str(min_compile_s))
    if min_size_mb is not None:
        os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", str(int(min_size_mb * (1 << 20))))
        os.environ.setdefault("JAX_COMPILATION_CACHE_SIZE_THRESHOLD", str(min_size_mb))


def _apply_process_jax(cache_dir: str, min_compile_s: Optional[float], min_size_mb: Optional[float]) -> Dict[str, Any]:
    applied: Dict[str, Any] = {}
    jm = _get_jax()
    if jm is None:
        return applied

    def _set(knobs: Tuple[str, ...], val: Any) -> None:
        for name in knobs:
            try:
                jm.config.update(name, val)
                applied[name] = val
                return
            except Exception:  # noqa: BLE001
                continue

    try:
        raw_prev = jm.config.jax_compilation_cache_dir
        prev = str(raw_prev).strip() if raw_prev else None
    except Exception:  # noqa: BLE001
        prev = None
    _set(("jax_compilation_cache_dir",), cache_dir)
    _set(("jax_enable_compilation_cache",), True)
    _set(("jax_persistent_cache_enable_xla_caches",), "all")
    if min_compile_s is not None:
        _set(_JAX_MIN_COMPILE_KNOBS, float(min_compile_s))
    if min_size_mb is not None:
        _set(_JAX_MIN_SIZE_KNOBS, int(min_size_mb * (1 << 20)))
        _set(("jax_compilation_cache_size_threshold",), float(min_size_mb))
    if "jax_compilation_cache_dir" in applied and (prev or "") != str(cache_dir).strip():
        try:
            from jax.experimental.compilation_cache import compilation_cache as _jcc

            _jcc.reset_cache()
        except Exception:  # noqa: BLE001
            pass
    return applied


class CompileCacheManager:
    """Scoped JAX persistent compilation cache lifecycle, warmup tracking, and pruning."""

    VERSION = 1

    def __init__(
        self,
        *,
        model_dir: str,
        buckets: Sequence[int],
        pages_per_seq: int,
        num_layers: int,
        page_size: Optional[int] = None,
        num_pages: Optional[int] = None,
        platform: Optional[str] = None,
        jax_version: Optional[str] = None,
        enabled: bool = True,
        root: Optional[str] = None,
        max_gb: Optional[float] = None,
        min_compile_time_secs: Optional[float] = -1.0,
        min_entry_size_mb: Optional[float] = -1.0,
        hit_threshold_secs: float = _DEFAULT_HIT_THRESHOLD_S,
        strict_fingerprint: bool = False,
        fp8_scope: Optional[str] = None,
        cache_scope_id: Optional[str] = None,
    ) -> None:
        self.model_dir = model_dir
        self.buckets = [int(b) for b in buckets]
        self.pages_per_seq = int(pages_per_seq)
        self.num_layers = int(num_layers)
        self.page_size = page_size
        self.num_pages = num_pages
        self._platform: Optional[str] = platform
        self._jax_version: Optional[str] = jax_version
        self.hit_threshold_secs = float(hit_threshold_secs)
        self.strict_fingerprint = bool(strict_fingerprint)
        self.enabled = bool(enabled)
        self.root = root
        self.max_bytes: Optional[int] = int(max_gb * (1 << 30)) if (max_gb is not None and max_gb >= 0) else None
        self.min_compile_time_secs = min_compile_time_secs
        self.min_entry_size_mb = min_entry_size_mb
        self._fp8_scope = fp8_scope if fp8_scope is not None else _fp8_scope_input(None)
        self.cache_scope_id = (str(cache_scope_id).strip() or None) if cache_scope_id is not None else None
        self._scope_dir: Optional[str] = None
        self._scope_key: Optional[str] = None
        self._fingerprint: Optional[str] = None
        self._phase = "pending"
        self._reason: Optional[str] = None
        self._setup_snapshot = CacheSnapshot()
        self._rolling_before = CacheSnapshot()
        self._bucket_records: Dict[str, Dict[str, Any]] = {}
        self._applied_knobs: Dict[str, Any] = {}
        self.precompile_workers: Optional[int] = None

    @classmethod
    def from_runner_config(
        cls,
        cfg_map: Mapping[str, Any],
        *,
        model_dir: str,
        buckets: Sequence[int],
        pages_per_seq: int,
        num_layers: int,
        page_size: Optional[int] = None,
        num_pages: Optional[int] = None,
        platform: Optional[str] = None,
        jax_version: Optional[str] = None,
    ) -> "CompileCacheManager":
        def cfg(*ns: str, default: Any = None) -> Any:
            return next((cfg_map[n] for n in ns if n in cfg_map and cfg_map[n] is not None), default)

        def cfg_f(*ns: str, default: Any = None) -> Optional[float]:
            val = cfg(*ns, default=default)
            return None if val is None else float(val)

        return cls(
            model_dir=model_dir,
            buckets=list(buckets),
            pages_per_seq=pages_per_seq,
            num_layers=num_layers,
            page_size=page_size,
            num_pages=num_pages,
            platform=platform,
            jax_version=jax_version,
            enabled=bool(cfg("jit_cache", "decode_jit_cache", default=True)),
            root=cfg("jit_cache_dir"),
            max_gb=cfg("jit_cache_max_gb"),
            min_compile_time_secs=cfg_f("jit_cache_min_compile_time_secs", default=-1.0),
            min_entry_size_mb=cfg_f("jit_cache_min_entry_size_mb", default=-1.0),
            hit_threshold_secs=float(cfg("jit_cache_hit_threshold_secs", default=_DEFAULT_HIT_THRESHOLD_S)),
            strict_fingerprint=bool(cfg("jit_cache_strict_weight_fingerprint", default=False)),
            fp8_scope=_fp8_scope_input(cfg_map),
            cache_scope_id=cfg("jit_cache_scope_id"),
        )

    @classmethod
    def attach(cls, runner: Any) -> "CompileCacheManager":
        cm = dict(runner.config or {})
        mc = runner.m_cfg
        kv = runner.kv
        model_dir = (cm["model_path"] if "model_path" in cm else None) or runner._model_dir_hint
        num_layers = int(mc.num_layers) if mc is not None else 0
        num_pages = kv.num_pages if kv is not None else None
        cc = cls.from_runner_config(
            cm,
            model_dir=model_dir,
            buckets=list(runner.decode_buckets or [1]),
            pages_per_seq=int(runner.decode_pages_per_seq or 1),
            num_layers=num_layers,
            page_size=runner.page_size,
            num_pages=num_pages,
        )
        cc.setup()
        return cc

    @classmethod
    def configure_process_cache(
        cls,
        cache_dir: Optional[str] = None,
        *,
        min_compile_time_secs: Optional[float] = -1.0,
        min_entry_size_mb: Optional[float] = -1.0,
    ) -> Optional[str]:
        raw = cache_dir if cache_dir is not None else (os.environ["JAX_COMPILATION_CACHE_DIR"] if "JAX_COMPILATION_CACHE_DIR" in os.environ else None)
        res = os.path.expanduser(str(raw).strip()) if raw else ""
        if not res:
            return None
        try:
            os.makedirs(res, exist_ok=True)
        except OSError:
            return None
        _apply_process_env(res, min_compile_time_secs, min_entry_size_mb)
        _apply_process_jax(res, min_compile_time_secs, min_entry_size_mb)
        _ACTIVE_SCOPE.scope_dir = res
        _ACTIVE_SCOPE.scope_key = os.path.basename(os.path.normpath(res))
        return res

    @property
    def platform(self) -> str:
        if self._platform is None:
            self._platform = self._detect_jax_field(True)
        return self._platform

    @platform.setter
    def platform(self, value: Optional[str]) -> None:
        self._platform = value

    @property
    def jax_version(self) -> str:
        if self._jax_version is None:
            self._jax_version = self._detect_jax_field(False)
        return self._jax_version

    @jax_version.setter
    def jax_version(self, value: Optional[str]) -> None:
        self._jax_version = value

    def _detect_jax_field(self, backend: bool) -> str:
        jm = _get_jax()
        if jm is not None:
            try:
                return str(jm.default_backend() if backend else jm.__version__)
            except Exception:  # noqa: BLE001
                pass
        return "unknown" if backend else "no-jax"

    def fingerprint(self) -> str:
        if self._fingerprint is None:
            self._fingerprint = weight_fingerprint(self.model_dir, self.strict_fingerprint)
        return self._fingerprint

    def scope_key(self) -> str:
        if self._scope_key is None:
            self._scope_key = build_scope_key(
                version=self.VERSION,
                model_dir=self.model_dir,
                fingerprint=self.fingerprint(),
                num_layers=self.num_layers,
                buckets=self.buckets,
                pages_per_seq=self.pages_per_seq,
                page_size=self.page_size,
                num_pages=self.num_pages,
                platform=self.platform,
                jax_version=self.jax_version,
                fp8_scope=self._fp8_scope,
                cache_scope_id=self.cache_scope_id,
            )
        return self._scope_key

    def scope_dir(self) -> str:
        if self._scope_dir is None:
            if not self.root:
                raise ValueError("jit_cache is enabled but jit_cache_dir is not configured")
            self._scope_dir = os.path.join(os.path.expanduser(self.root), self.scope_key())
        return self._scope_dir

    def setup(self) -> bool:
        if self._phase in ("cold", "warm", "disabled"):
            return self._phase != "disabled"
        if not self.enabled:
            self._phase = "disabled"
            self._reason = "config disabled"
            return False
        try:
            scope = self.scope_dir()
        except ValueError as exc:
            self._phase = "disabled"
            self._reason = str(exc)
            return False
        try:
            os.makedirs(scope, exist_ok=True)
            probe = os.path.join(scope, _PROBE_FILE)
            _atomic_write(probe, b"probe")
            with open(probe, "rb") as fh:
                if fh.read() != b"probe":
                    raise OSError("probe readback mismatch")
            os.remove(probe)
            meta = {
                "v": self.VERSION,
                "scope_key": self.scope_key(),
                "model_dir": os.path.realpath(self.model_dir or ""),
                "cache_scope_id": self.cache_scope_id,
                "fingerprint": self.fingerprint(),
                "buckets": self.buckets,
                "pages_per_seq": self.pages_per_seq,
                "num_layers": self.num_layers,
                "platform": self.platform,
                "jax": self.jax_version,
                "created": time.time(),
            }
            _atomic_write(os.path.join(scope, _META_FILE), json.dumps(meta, indent=2, sort_keys=True).encode())
        except OSError as exc:
            self._phase = "disabled"
            self._reason = f"scope setup failed: {exc}"
            return False
        self._setup_snapshot = self.snapshot()
        self._rolling_before = self._setup_snapshot
        self._phase = "cold" if self._setup_snapshot.files == 0 else "warm"
        _ACTIVE_SCOPE.scope_dir = scope
        _ACTIVE_SCOPE.scope_key = self.scope_key()
        _apply_process_env(scope, self.min_compile_time_secs, self.min_entry_size_mb)
        self._applied_knobs = _apply_process_jax(scope, self.min_compile_time_secs, self.min_entry_size_mb)
        print(
            f"[compile_cache] phase={self._phase} scope={scope} "
            f"entries={self._setup_snapshot.files} bytes={self._setup_snapshot.bytes}",
            flush=True,
        )
        return True

    def applied_jax_knobs(self) -> Dict[str, Any]:
        return dict(self._applied_knobs)

    def snapshot(self) -> CacheSnapshot:
        if self._scope_dir is None:
            return CacheSnapshot()
        files, nbytes, _ = _walk_stats(self._scope_dir, skip_meta=True)
        return CacheSnapshot(files, nbytes)

    @property
    def degraded(self) -> bool:
        return self._phase == "warm" and any(not r["hit"] for r in self._bucket_records.values())

    def suggest_clear(self) -> bool:
        return self.degraded

    def observe_warmup(self, bucket: Any, seconds: float, before: Optional[CacheSnapshot] = None) -> Dict[str, Any]:
        try:
            bid: Any = int(bucket)
        except (TypeError, ValueError):
            bid = str(bucket)
        after = self.snapshot()
        base = before if before is not None else self._rolling_before
        nf = after.files - base.files
        nb = after.bytes - base.bytes
        rec = {
            "bucket": bid,
            "warmup_s": round(float(seconds), 1),
            "entries_before": base.files,
            "entries_after": after.files,
            "new_entries": nf,
            "new_bytes": nb,
            "hit": (self._phase == "warm" and seconds < self.hit_threshold_secs and base.files > 0 and nf == 0),
        }
        self._bucket_records[str(bid)] = rec
        self._rolling_before = after
        return rec

    def stats(self) -> Dict[str, Any]:
        lat = self._rolling_before
        recs = list(self._bucket_records.values())
        return {
            "enabled": self._phase != "disabled",
            "phase": self._phase,
            "reason": self._reason,
            "root": os.path.expanduser(self.root or ""),
            "scope": self._scope_dir or "",
            "scope_key": self.scope_key(),
            "fingerprint": self.fingerprint()[:16],
            "platform": self.platform,
            "jax": self.jax_version,
            "entries": lat.files,
            "bytes": lat.bytes,
            "buckets": {k: dict(v) for k, v in sorted(self._bucket_records.items())},
            "hits": sum(1 for r in recs if r["hit"]),
            "misses": sum(1 for r in recs if not r["hit"]),
            "degraded": self.degraded,
            "suggest_clear": self.suggest_clear(),
            "max_bytes": self.max_bytes,
            "applied_jax_knobs": dict(self._applied_knobs),
        }

    def clear(self) -> int:
        if self._scope_dir is None or not os.path.isdir(self._scope_dir):
            return 0
        freed = 0
        for entry in os.listdir(self._scope_dir):
            if entry.startswith(_META_PREFIX):
                continue
            path = os.path.join(self._scope_dir, entry)
            try:
                if os.path.isdir(path) and not os.path.islink(path):
                    freed += _walk_stats(path)[1]
                    shutil.rmtree(path)
                else:
                    freed += os.path.getsize(path)
                    os.remove(path)
            except OSError:
                continue
        self._setup_snapshot = CacheSnapshot()
        self._rolling_before = CacheSnapshot()
        self._phase = "cold"
        return freed

    def prune(self, max_bytes: Optional[int] = None) -> int:
        budget = max_bytes if max_bytes is not None else self.max_bytes
        if budget is None or not self.root:
            return 0
        root = os.path.expanduser(self.root)
        if not os.path.isdir(root):
            return 0
        cur = os.path.basename(self.scope_dir())
        sibs = []
        total = 0
        for name in os.listdir(root):
            path = os.path.join(root, name)
            if os.path.isdir(path) and name != cur:
                _, sz, mt = _walk_stats(path)
                sibs.append((mt, name, sz))
                total += sz
        cur_bytes = _walk_stats(self.scope_dir())[1]
        if cur_bytes + total <= budget:
            return 0
        freed = 0
        for _mt, name, sz in sorted(sibs):
            if cur_bytes + total - freed <= budget:
                break
            try:
                shutil.rmtree(os.path.join(root, name))
                freed += sz
            except OSError:
                continue
        return freed


def arm_compile_cache(
    cfg_map: Mapping[str, Any],
    *,
    model_dir: str,
    buckets: Sequence[int],
    pages_per_seq: int,
    num_layers: int,
    page_size: Optional[int] = None,
    num_pages: Optional[int] = None,
) -> CompileCacheManager:
    cc = CompileCacheManager.from_runner_config(
        dict(cfg_map or {}),
        model_dir=str(model_dir),
        buckets=[int(b) for b in buckets] or [1],
        pages_per_seq=max(1, int(pages_per_seq)),
        num_layers=int(num_layers),
        page_size=page_size,
        num_pages=num_pages,
    )
    cc.setup()
    return cc
