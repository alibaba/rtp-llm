# -*- coding: utf-8 -*-
"""L0 pure-stdlib OSS V1 signing, parallel Range HTTP, FUSE discovery, and tar staging."""
from __future__ import annotations

import base64
import concurrent.futures
import email.utils
import errno
import fcntl
import hashlib
import hmac
import os
import re
import shutil
import sys
import tarfile
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

DEFAULT_CACHE_BASE = Path(os.environ.get("TPU_CI_MODEL_CACHE_BASE", "/tmp/rtp_tpu_ci_models"))
KIMI_SLICE_CACHE_DIR = DEFAULT_CACHE_BASE / "kimi-slice"
OSS_FUSE_MOUNT_ROOTS: tuple[Path, ...] = (Path("/tmp/rtp_tpu_oss_mnt"),)
DEFAULT_OSS_SIGN_TTL_S, PARALLEL_TAR_MIN_BYTES = 14400, 128 * 1024**2
_PROXY_VARS = ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY")
_OSS_PUBLIC_HOST_RE = re.compile(r"^([^.]+)\.oss-([a-z0-9-]+)\.([a-z0-9.-]+)$", re.IGNORECASE)
_CONTENT_RANGE_RE = re.compile(r"^bytes\s+(\d+)-(\d+)/(\d+|\*)$", re.IGNORECASE)
_OSS_AUTH_PARAMS = frozenset({
    "ossaccesskeyid", "expires", "signature", "security-token", "x-oss-security-token", "x-oss-signature",
    "x-oss-date", "x-oss-credential", "x-oss-expires", "x-oss-signature-version", "x-oss-additional-headers", "x-oss-signature-nonce",
})
_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
_OSS_INTERNAL_LOCK, _OSS_INTERNAL_CACHE = threading.Lock(), {}
_STAGE_LOCKS_GUARD, _STAGE_LOCKS = threading.Lock(), {}


def quiet_close(obj: Any) -> None:
    try:
        if obj is not None:
            obj.close()
    except Exception:  # noqa: BLE001
        pass

def clean_proxy_env(env: Mapping[str, str] | None = None) -> dict[str, str]:
    return {k: v for k, v in (os.environ if env is None else env).items() if k not in _PROXY_VARS}

def cache_root(base: Path | None = None) -> Path:
    return Path(base) if base is not None else Path(os.environ.get("TPU_CI_MODEL_CACHE_BASE", str(DEFAULT_CACHE_BASE)))

def sha256_str(val: str) -> str:
    return hashlib.sha256(val.encode("utf-8")).hexdigest()

def redact_url(url: str) -> str:
    return url.split("?", 1)[0]

def redact_stderr(raw: bytes | str | None, limit: int = 240) -> str:
    text = raw.decode("utf-8", errors="replace") if type(raw) in (bytes, bytearray) else str(raw or "")
    compact = " ".join(re.sub(r"\?[^\s\"']+", "?<redacted>", text).split())
    return compact[-limit:] if len(compact) > limit else compact

def strip_oss_auth(url: str) -> str:
    p = urllib.parse.urlsplit(url)
    if not p.query:
        return url
    kept = [(k, v) for k, v in urllib.parse.parse_qsl(p.query, keep_blank_values=True) if k.lower() not in _OSS_AUTH_PARAMS]
    return urllib.parse.urlunsplit((p.scheme, p.netloc, p.path, urllib.parse.urlencode(kept, doseq=True), p.fragment))

def manifest_env_name(model_id: str) -> str:
    return "TPU_CI_MANIFEST_" + re.sub(r"[^A-Z0-9]+", "_", model_id.upper()).strip("_")

def is_writable_dir(path: Path) -> bool:
    cur = Path(path)
    while not cur.exists() and cur.parent != cur:
        cur = cur.parent
    if not cur.is_dir():
        return False
    try:
        if os.statvfs(cur).f_flag & os.ST_RDONLY:
            return False
    except OSError:
        pass
    return os.access(cur, os.W_OK | os.X_OK)

def export_envs(path: Path, keys: Iterable[str]) -> Path:
    for k in keys:
        os.environ[k] = str(path)
    return path

def explicit_dir(dir_env_vars: Iterable[str]) -> Path | None:
    for env_var in dir_env_vars:
        if (explicit := os.environ.get(env_var, "").strip()) and Path(explicit).is_dir():
            resolved = Path(explicit)
            for k in dir_env_vars:
                os.environ.setdefault(k, str(resolved))
            return resolved
    return None

def _fuse_roots(fuse_roots: Sequence[Path] | None = None) -> tuple[Path, ...]:
    if fuse_roots is not None:
        return tuple(Path(p) for p in fuse_roots)
    if base_env := os.environ.get("TPU_CI_MODEL_CACHE_BASE", "").strip():
        return (Path(os.path.expanduser(base_env)),)
    if roots_env := os.environ.get("TPU_OSS_FUSE_MOUNT_ROOTS", "").strip():
        return tuple(Path(os.path.expanduser(p)) for p in roots_env.split(os.pathsep) if p.strip())
    return OSS_FUSE_MOUNT_ROOTS

def resolve_fuse_model_root(model_id: str, *, fuse_roots: Sequence[Path] | None = None) -> Path | None:
    return next((c for r in _fuse_roots(fuse_roots) if ((c := r / "models" / model_id) / "worker" / "config.json").is_file()), None)

def resolve_fuse_slice_tar(tar_filename: str, *, fuse_roots: Sequence[Path] | None = None) -> Path | None:
    return next((c for r in _fuse_roots(fuse_roots) if (c := r / "slices" / tar_filename).is_file()), None)

def with_model_flock(lock_key: str, lock_dir: Path, fn: Callable[[], Any], *, timeout_s: float = 600.0) -> Any:
    lock_dir.mkdir(parents=True, exist_ok=True)
    with _STAGE_LOCKS_GUARD:
        tlock = _STAGE_LOCKS.setdefault(lock_key, threading.Lock())
    with tlock, (lock_dir / f".{lock_key}.lock").open("a+", encoding="utf-8") as fh:
        fd, t0, deadline = fh.fileno(), time.monotonic(), time.monotonic() + max(0.0, float(timeout_s))
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError as exc:
                if exc.errno not in (errno.EAGAIN, errno.EACCES, errno.EWOULDBLOCK):
                    raise
                if (now := time.monotonic()) >= deadline:
                    raise TimeoutError(f"model stage flock {lock_key!r} busy after {now - t0:.1f}s (pid={os.getpid()})") from None
                time.sleep(min(0.2, max(0.01, deadline - now)))
        try:
            return fn()
        finally:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass

def derive_internal_host(hostname: str) -> str:
    if not hostname:
        return ""
    env_ep, env_int = os.environ.get("TPU_OSS_ENDPOINT", "").strip().lower(), os.environ.get("TPU_OSS_INTERNAL_ENDPOINT", "").strip()
    if env_ep and env_int and hostname.lower().endswith("." + env_ep):
        return f"{hostname[: -len(env_ep) - 1]}.{env_int}"
    m = _OSS_PUBLIC_HOST_RE.match(hostname)
    return "" if (m is None or m.group(2).lower().endswith("-internal")) else f"{m.group(1)}.oss-{m.group(2)}-internal.{m.group(3)}"

def maybe_use_oss_internal(url: str) -> str:
    p = urllib.parse.urlsplit(url)
    if not (ihost := derive_internal_host(p.hostname or "") if p.scheme in ("http", "https") else ""):
        return url
    netloc = f"{ihost}:{p.port}" if p.port else ihost
    key = (p.scheme, netloc.lower())
    with _OSS_INTERNAL_LOCK:
        if (chosen := _OSS_INTERNAL_CACHE.get(key)) is None:
            for c in ([(p.scheme, netloc)] if p.port else [("http", ihost), ("https", ihost)]):
                try:
                    with _NO_PROXY_OPENER.open(urllib.request.Request(urllib.parse.urlunsplit((c[0], c[1], p.path, p.query, p.fragment)), headers={"Range": "bytes=0-0"}), timeout=2.0) as r:
                        if r.status in (200, 206, 416):
                            chosen = _OSS_INTERNAL_CACHE[key] = c
                            break
                except urllib.error.HTTPError as exc:
                    quiet_close(exc)
                    if exc.code == 416:
                        chosen = _OSS_INTERNAL_CACHE[key] = c
                        break
                except Exception:  # noqa: BLE001
                    pass
    return urllib.parse.urlunsplit((chosen[0], chosen[1], p.path, p.query, p.fragment)) if chosen else url

def load_oss_credentials() -> tuple[str, str] | None:
    for id_k, sec_k in (("TPU_OSS_ACCESS_KEY_ID", "TPU_OSS_ACCESS_KEY_SECRET"), ("OSS_ACCESS_KEY_ID", "OSS_ACCESS_KEY_SECRET")):
        ak_id, ak_sec = os.environ.get(id_k, "").strip(), os.environ.get(sec_k, "").strip()
        if id_k in os.environ or sec_k in os.environ or ak_id or ak_sec:
            if not (ak_id and ak_sec):
                raise RuntimeError(f"missing required OSS credential env(s): {', '.join(k for k, v in ((id_k, ak_id), (sec_k, ak_sec)) if not v)}")
            return ak_id, ak_sec
    return None

def oss_direct_config() -> tuple[str, str, str, str, str] | None:
    bucket, endpoint = os.environ.get("TPU_OSS_BUCKET", "").strip(), os.environ.get("TPU_OSS_ENDPOINT", "").strip()
    if not bucket and not endpoint:
        return None
    if not (bucket and endpoint) or (creds := load_oss_credentials()) is None:
        raise RuntimeError("TPU_OSS_BUCKET, TPU_OSS_ENDPOINT, and OSS credentials must be set together")
    return creds[0], creds[1], bucket, endpoint, os.environ.get("TPU_OSS_INTERNAL_ENDPOINT", "").strip()

def _hmac_sha1_b64(secret: str, msg: str) -> str:
    return base64.b64encode(hmac.new(secret.encode(), msg.encode(), hashlib.sha1).digest()).decode("ascii")

def sign_oss_v1_url(ak_id: str, ak_secret: str, bucket: str, endpoint: str, object_key: str, ttl_s: int = DEFAULT_OSS_SIGN_TTL_S, *, method: str = "GET", content_type: str = "", content_md5: str = "", now: int | None = None) -> str:
    key = object_key.lstrip("/")
    if not key or ttl_s <= 0:
        raise ValueError(f"invalid object_key={object_key!r} or ttl_s={ttl_s}")
    exp = (int(time.time()) if now is None else int(now)) + int(ttl_s)
    sig = _hmac_sha1_b64(ak_secret, f"{method}\n{content_md5}\n{content_type}\n{exp}\n/{bucket}/{key}")
    enc_key = "/".join(urllib.parse.quote(s, safe="") for s in key.split("/"))
    q = "&".join(f"{k}={urllib.parse.quote(v, safe='')}" for k, v in (("OSSAccessKeyId", ak_id), ("Expires", str(exp)), ("Signature", sig)))
    return f"https://{bucket}.{endpoint}/{enc_key}?{q}"

def sign_oss_v1_headers(ak_id: str, ak_secret: str, method: str, bucket: str, object_key: str = "") -> dict[str, str]:
    date_hdr, clean_key = email.utils.formatdate(usegmt=True), object_key.lstrip("/")
    sig = _hmac_sha1_b64(ak_secret, f"{method}\n\n\n{date_hdr}\n/{bucket}/{clean_key}")
    return {"Date": date_hdr, "Authorization": f"OSS {ak_id}:{sig}"}

def list_oss_objects(ak_id: str, ak_secret: str, bucket: str, endpoint: str, prefix: str, *, internal_endpoint: str = "") -> list[str]:
    base, keys, marker = maybe_use_oss_internal(f"https://{bucket}.{internal_endpoint or endpoint}/").rstrip("/"), [], ""
    while True:
        qs = urllib.parse.urlencode({"prefix": prefix, "max-keys": "1000", **({"marker": marker} if marker else {})})
        body = _open_with_retry(f"{base}/?{qs}", timeout_s=30.0, retries=3, on_resp=lambda r: r.read(), label="OSS list", headers_fn=lambda: sign_oss_v1_headers(ak_id, ak_secret, "GET", bucket))
        root = ET.fromstring(body)
        ns = "{" + root.tag.split("}", 1)[0].lstrip("{") + "}" if "}" in root.tag else ""
        keys.extend(k for item in root.findall(f"{ns}Contents") if (k := item.findtext(f"{ns}Key")))
        if (root.findtext(f"{ns}IsTruncated") or "").strip().lower() != "true" or not (marker := (root.findtext(f"{ns}NextMarker") or (keys[-1] if keys else "")).strip()):
            break
    return keys

def probe_range_support(url: str, *, try_head: bool = False) -> tuple[bool, int | None]:
    if urllib.parse.urlsplit(url).scheme not in ("http", "https"):
        return False, None
    if try_head:
        try:
            with _NO_PROXY_OPENER.open(urllib.request.Request(url, method="HEAD"), timeout=20.0) as resp:
                ar, cl = (resp.headers.get("Accept-Ranges") or "").lower(), (resp.headers.get("Content-Length") or "").strip()
                return (True, int(cl)) if (200 <= resp.status < 300 and "bytes" in [t.strip() for t in ar.split(",")] and cl.isdigit() and int(cl) > 0) else (False, None)
        except urllib.error.HTTPError as exc:
            quiet_close(exc)
            if exc.code not in (403, 405):
                return False, None
        except Exception:  # noqa: BLE001
            return False, None
    try:
        with _NO_PROXY_OPENER.open(urllib.request.Request(url, headers={"Range": "bytes=0-0"}), timeout=10.0) as resp:
            if resp.status != 206:
                return False, None
            m = re.match(r"^bytes\s+0-0/(\d+)$", (resp.headers.get("Content-Range") or "").strip(), re.IGNORECASE)
            return True, (int(m.group(1)) if m is not None else None)
    except Exception:  # noqa: BLE001
        return False, None

def _range_pwrite(url: str, fd: int, start: int, end: int) -> None:
    expected = end - start + 1
    for attempt in range(4):
        try:
            with _NO_PROXY_OPENER.open(urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"}), timeout=30.0) as resp:
                if resp.status != 206:
                    raise urllib.error.HTTPError(redact_url(url), resp.status, f"expected 206 for range {(start, end)}", resp.headers, None)
                if (cr := resp.headers.get("Content-Range")) and ((m := _CONTENT_RANGE_RE.match(cr.strip())) is None or (int(m.group(1)), int(m.group(2))) != (start, end)):
                    raise OSError(f"Content-Range mismatch: {cr!r}")
                offset, total = start, 0
                while chunk := resp.read(262144):
                    os.pwrite(fd, chunk, offset)
                    offset += len(chunk)
                    total += len(chunk)
                if total != expected:
                    raise OSError(f"truncated range {start}-{end}: {total} != {expected}")
                return
        except urllib.error.HTTPError:
            raise
        except (urllib.error.URLError, TimeoutError, OSError):
            if attempt == 3:
                raise
            time.sleep(min(2.0, 0.3 * (attempt + 1)))

def parallel_range_download(url: str, dest: Path, total_size: int, *, chunk_bytes: int = 0) -> None:
    n_chunks = min(16, max(8, (total_size + 16 * 1024**2 - 1) // (16 * 1024**2)))
    step = chunk_bytes if chunk_bytes > 0 else (total_size + n_chunks - 1) // n_chunks
    ranges = [(s, min(total_size - 1, s + step - 1)) for s in range(0, total_size, step)]
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(dest, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        os.ftruncate(fd, total_size)
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(16, len(ranges)), thread_name_prefix="tar-range") as pool:
            futs = [pool.submit(_range_pwrite, url, fd, s, e) for s, e in ranges]
            try:
                for fut in futs:
                    fut.result(timeout=600.0)
            except BaseException:
                for fut in futs:
                    fut.cancel()
                raise
    finally:
        os.close(fd)
    if dest.stat().st_size != total_size:
        raise OSError(f"parallel download size mismatch: {dest.stat().st_size} != {total_size}")

def _open_with_retry(url: str, *, timeout_s: float, retries: int, on_resp: Callable[[Any], Any], label: str, headers_fn: Callable[[], dict[str, str]] | None = None) -> Any:
    dl_url, last_exc, last_msg = maybe_use_oss_internal(url), None, ""
    for attempt in range(retries):
        try:
            with _NO_PROXY_OPENER.open(urllib.request.Request(dl_url, headers=headers_fn()) if headers_fn else dl_url, timeout=timeout_s) as resp:
                return on_resp(resp)
        except urllib.error.HTTPError as exc:
            quiet_close(exc)
            last_exc, last_msg = exc, f"HTTP {exc.code}"
            if exc.code < 500 and exc.code != 429:
                raise RuntimeError(f"Failed {label}: {last_msg}") from None
        except (urllib.error.URLError, OSError) as exc:
            last_exc, last_msg = exc, redact_stderr(str(exc))
        time.sleep(min(2.0, 0.3 * (attempt + 1)))
    raise RuntimeError(f"Failed {label}: {last_msg}") from last_exc

def fetch_bytes(url: str, *, timeout_s: float = 60.0) -> bytes:
    return _open_with_retry(url, timeout_s=timeout_s, retries=3, on_resp=lambda r: r.read(), label=f"fetch {redact_url(url)}")

def download_single_file(url: str, dst: Path, *, allow_range: bool = True) -> None:
    dl_url, tmp = maybe_use_oss_internal(url), dst.with_name(f".{dst.name}.{os.getpid()}.{threading.get_ident()}.part")
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        if allow_range and (pr := probe_range_support(dl_url))[0] and pr[1] and pr[1] >= PARALLEL_TAR_MIN_BYTES:
            parallel_range_download(dl_url, tmp, pr[1])
            os.replace(tmp, dst)
            return
        def _copy(resp: Any) -> None:
            with open(tmp, "wb") as out:
                shutil.copyfileobj(resp, out, length=8 * 1024 * 1024)
            os.replace(tmp, dst)
        _open_with_retry(dl_url, timeout_s=180.0, retries=4, on_resp=_copy, label=f"staging {dst.name!r}")
    finally:
        tmp.unlink(missing_ok=True)

def extract_tar_safe(tar_path: Path, dst: Path, preferred_subdir: str = "") -> Path:
    root = dst.resolve()
    with tarfile.open(tar_path, "r:*") as tf:
        for m in tf.getmembers():
            t = (dst / m.name).resolve()
            if m.isdev() or m.isfifo() or (t != root and root not in t.parents):
                raise RuntimeError(f"unsafe tar member: {m.name!r}")
            if (m.issym() or m.islnk()) and (lt := ((t.parent if m.issym() else dst) / m.linkname).resolve()) != root and root not in lt.parents:
                raise RuntimeError(f"unsafe tar link target: {m.name!r} -> {m.linkname!r}")
        tf.extractall(dst)
    if (dst / "config.json").is_file():
        return dst
    if preferred_subdir and (dst / preferred_subdir / "config.json").is_file():
        return dst / preferred_subdir
    if len(sub := [d for d in dst.iterdir() if d.is_dir() and (d / "config.json").is_file()]) != 1:
        raise RuntimeError(f"tar missing unique config.json: {[d.name for d in sub]}")
    return sub[0]

def extract_and_commit_tar(tar_path: Path, dst: Path, marker_name: str, marker_val: str, preferred_subdir: str = "") -> Path:
    tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True, exist_ok=True)
    try:
        extracted = extract_tar_safe(tar_path, tmp, preferred_subdir=preferred_subdir)
        (extracted / marker_name).write_text(marker_val, encoding="utf-8")
        shutil.rmtree(dst, ignore_errors=False) if (dst.exists() and not dst.is_symlink()) else dst.unlink(missing_ok=True)
        os.replace(extracted, dst)
        return dst
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

def stage_local_tar_cached(tar_path: Path, dst_dir: Path, *, lock_key: str, preferred_subdir: str = "") -> Path:
    src, dst = Path(tar_path), Path(dst_dir)
    st = src.stat()
    ready_val, ready_mark = sha256_str(f"{src}:{st.st_size}:{st.st_mtime_ns}"), dst / ".ready"
    _ready = lambda: (dst / "config.json").is_file() and ready_mark.is_file() and ready_mark.read_text(encoding="utf-8").strip() == ready_val
    if not _ready():
        with_model_flock(lock_key, dst.parent, lambda: None if _ready() else extract_and_commit_tar(src, dst, ".ready", ready_val, preferred_subdir))
    return dst

def stage_tar_model(cache_dir: Path, *, url_env_vars: Iterable[str], dir_env_vars: Iterable[str] = (), tar_name: str, preferred_subdir: str = "", check_url_change: bool = False) -> Path:
    if (resolved := explicit_dir(dir_env_vars)) is not None:
        return resolved
    url = next((v for k in url_env_vars if (v := os.environ.get(k, "").strip())), "")
    marker, url_dig = cache_dir / ".url_marker", sha256_str(strip_oss_auth(url)) if url else ""
    _ready = lambda: (cache_dir / "config.json").is_file() and (not check_url_change or not url or (marker.is_file() and marker.read_text(encoding="utf-8").strip() == url_dig))
    if _ready():
        return export_envs(cache_dir, dir_env_vars)
    if not url:
        raise RuntimeError(f"{'/'.join(url_env_vars)} unset and model not cached at {cache_dir}")
    def _do() -> None:
        if _ready():
            return
        cache_dir.parent.mkdir(parents=True, exist_ok=True)
        part_tar = cache_dir.parent / f".{tar_name}.{os.getpid()}.tar"
        try:
            download_single_file(url, part_tar, allow_range=True)
            extract_and_commit_tar(part_tar, cache_dir, ".url_marker", url_dig, preferred_subdir)
        finally:
            part_tar.unlink(missing_ok=True)
    with_model_flock(f"tar_{cache_dir.name}", cache_dir.parent, _do)
    return export_envs(cache_dir, dir_env_vars)

def stage_kimi_slice(*, exit_on_error: bool = True) -> Path | None:
    dir_vars = ("TPU_CI_MODEL_DIR_KIMI_SLICE", "TPU_CI_MODEL_DIR_KIMI", "RTP_TPU_KIMI_MODEL_DIR", "RTP_TPU_KIMI_MODEL")
    try:
        if (resolved := explicit_dir(dir_vars)) is not None:
            return resolved
        if (fuse_root := resolve_fuse_model_root("kimi-48b")) is not None:
            return export_envs(fuse_root / "worker", dir_vars)
        if (fuse_tar := resolve_fuse_slice_tar("kimi-slice-0-1-3.tar")) is not None:
            dst = KIMI_SLICE_CACHE_DIR if is_writable_dir(KIMI_SLICE_CACHE_DIR) else Path(tempfile.gettempdir()) / "rtp_tpu_ci_models" / "kimi-slice"
            return export_envs(stage_local_tar_cached(fuse_tar, dst, lock_key="tar_kimi-slice"), dir_vars)
        return stage_tar_model(KIMI_SLICE_CACHE_DIR, url_env_vars=("TPU_CI_KIMI_SLICE_URL", "TPU_CI_KIMI_URL"), dir_env_vars=dir_vars, tar_name="kimi-slice", check_url_change=True)
    except Exception as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        if exit_on_error:
            sys.exit(2)
        raise

def _exc_brief(exc: BaseException) -> str:
    if urllib.error.HTTPError in type(exc).__mro__:
        return f"{type(exc).__name__} HTTP {int(exc.code)}"  # type: ignore[attr-defined]
    return type(exc).__name__

def download_bundle_cli(out_path: str) -> int:
    url = os.environ.get("TPU_CI_PY_BUNDLE_URL", "").strip()
    direct_oss = not url
    if direct_oss:
        bucket, endpoint, obj_key = (os.environ.get(k, "").strip() for k in ("TPU_OSS_BUCKET", "TPU_OSS_ENDPOINT", "TPU_OSS_PY_BUNDLE_KEY"))
        if not (bucket and endpoint and obj_key):
            print("tpu_device_env: missing TPU_OSS_BUCKET/TPU_OSS_ENDPOINT/TPU_OSS_PY_BUNDLE_KEY", file=sys.stderr)
            return 2
        try:
            if (creds := load_oss_credentials()) is None:
                raise RuntimeError("missing OSS credentials")
        except RuntimeError:
            print("tpu_device_env: missing or incomplete OSS credentials", file=sys.stderr)
            return 2
        url = sign_oss_v1_url(creds[0], creds[1], bucket, endpoint, obj_key, ttl_s=3600)
    eff_url, dst, part = maybe_use_oss_internal(url), Path(out_path), Path(out_path).with_name(f"{Path(out_path).name}.part.{os.getpid()}")
    ok, total_size = probe_range_support(eff_url, try_head=True)
    if not ok or not total_size or total_size <= 0:
        if not direct_oss:
            print("tpu_device_env: range probe unsupported", file=sys.stderr)
            return 3
        try:
            download_single_file(eff_url, dst, allow_range=False)
            return 0
        except Exception as exc:  # noqa: BLE001
            print(f"tpu_device_env: stream download failed ({_exc_brief(exc)})", file=sys.stderr)
            return 1
    try:
        parallel_range_download(eff_url, part, total_size, chunk_bytes=32 * 1024**2)
        os.replace(part, dst)
        return 0
    except Exception as exc:  # noqa: BLE001
        part.unlink(missing_ok=True)
        print(f"tpu_device_env: parallel range download failed ({_exc_brief(exc)})", file=sys.stderr)
        return 1

if __name__ == "__main__":
    raise SystemExit(download_bundle_cli(sys.argv[2]) if len(sys.argv) == 3 and sys.argv[1] == "--download-bundle" else "Usage: _oss_io.py --download-bundle <out_path>")
