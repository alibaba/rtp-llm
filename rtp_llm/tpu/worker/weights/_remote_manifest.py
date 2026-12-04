# -*- coding: utf-8 -*-
"""Manifest, layout, namespace, and tensor-decoding helpers for ``remote_cache``."""

from __future__ import annotations

import dataclasses
import importlib
import json
import math
from pathlib import Path
import re
from typing import Any, Mapping, Sequence
import urllib.parse

from rtp_llm.tpu import _oss_io
from rtp_llm.tpu.worker.weights import safetensors_io as stio

_OSS_HOST_RE = re.compile(r"^([^.]+)\.oss-([a-z0-9-]+?)(?:-internal)?\.aliyuncs\.com$", re.IGNORECASE)
_UNSET = object()


@dataclasses.dataclass(frozen=True)
class RemoteTensorEntry:
    name: str
    shard: str
    shape: tuple[int, ...]
    dtype: str
    data_begin: int
    data_end: int
    data_base: int


@dataclasses.dataclass(frozen=True)
class TensorMeta:
    name: str
    dtype: str
    shape: tuple[int, ...]
    nbytes: int
    shard: str = ""
    abs_start: int = 0
    abs_end: int = 0
    file_size: int = 0


def _is_mapping(obj: Any) -> bool:
    return type(obj) is dict or Mapping in type(obj).__mro__


def _mv(m: Any, k: Any, default: Any = None) -> Any:
    return m[k] if (m is not None and k in m) else default


def _sha_hex(obj: Any, n: int = 16, *, sort_keys: bool = False) -> str:
    return _oss_io.sha256_str(json.dumps(obj, separators=(",", ":"), sort_keys=sort_keys))[:n]


def _san_tok(raw: str, *, max_len: int = 48, fallback: str = "model") -> str:
    return (re.sub(r"[^A-Za-z0-9._-]+", "_", str(raw or "").strip()).strip("._-") or fallback)[:max_len]


def strip_oss_auth(url: str) -> str:
    c = _oss_io.strip_oss_auth(url)
    p = urllib.parse.urlsplit(c)
    if (m := _OSS_HOST_RE.match(p.hostname or "")) is None:
        return c
    host = f"{m.group(1)}.oss-{m.group(2)}.aliyuncs.com" + (f":{p.port}" if p.port else "")
    return urllib.parse.urlunsplit(("oss", host, p.path, p.query, p.fragment))


def compute_shard_namespace(
    model_key: str, files_spec: Sequence[tuple[str, int, int, str]], shard_urls: Any = None, manifest_src: str | None = None,
) -> str:
    sk = _san_tok(model_key)
    if shard_urls is None:
        uc: Any = None
    elif _is_mapping(shard_urls):
        uc = sorted((str(k), strip_oss_auth(str(v))) for k, v in shard_urls.items())
    else:
        uc = "call" + "able"
    manifest_id = None
    if not uc and manifest_src:
        s_src = str(manifest_src)
        manifest_id = strip_oss_auth(s_src) if "://" in s_src else Path(s_src).name
    payload = {
        "model_key": sk, "urls": uc, "manifest": manifest_id,
        "files": sorted([str(fn), int(sz), int(db), str(td)] for fn, sz, db, td in files_spec),
    }
    return f"{sk}_{_sha_hex(payload, 12, sort_keys=True)}"


def _read_json(src: str) -> dict[str, Any]:
    if "://" in src and not src.startswith("file://"):
        return json.loads(_oss_io.fetch_bytes(src).decode("utf-8"))
    return json.loads(Path(src[7:] if src.startswith("file://") else src).read_text(encoding="utf-8"))


def _manifest_urls(data: Mapping[str, Any]) -> dict[str, str]:
    raw = _mv(data, "shard_urls") or _mv(data, "shards") or _mv(data, "files") or {}
    return {str(k): str(v["url"] if type(v) is dict else v) for k, v in raw.items()} if type(raw) is dict else {}


def _resolve_layout(data: Mapping[str, Any], base: Path | None, *, manifest_src: str = "", cache_local: bool = False, fallback: Any = _UNSET) -> Mapping[str, Any]:
    if "files" in data and type(data["files"]) is list:
        return data
    if base is not None:
        for cand in (base / "worker_layout.json", base.parent / "worker_layout.json"):
            if cand.is_file():
                return json.loads(cand.read_text(encoding="utf-8"))
    lpath = str(_mv(data, "worker_layout_path") or "").strip()
    if lpath and Path(lpath).is_file():
        return json.loads(Path(lpath).read_text(encoding="utf-8"))
    if lsrc := str(_mv(data, "worker_layout_url") or lpath).strip():
        layout = _read_json(lsrc)
        if cache_local and base is not None and base.parent.is_dir():
            import os
            tmp = base.parent / f".worker_layout.{os.getpid()}.json"
            tmp.write_text(json.dumps(layout), encoding="utf-8")
            os.replace(tmp, base.parent / "worker_layout.json")
        return layout
    if fallback is not _UNSET:
        return fallback
    raise RuntimeError(f"manifest missing worker_layout_url: {manifest_src}")


def _decode_arr(raw: Any, dt_s: str, shape: tuple[int, ...], *, copy: bool = True) -> Any:
    if (np_dt := _mv(stio.SAFETENSORS_NP_DTYPE, dt_s)) is None:
        raise ValueError(f"unsupported safetensors dtype {dt_s!r}")
    arr = importlib.import_module("numpy").frombuffer(raw, dtype=np_dt, count=math.prod(shape)).reshape(shape)
    return arr.copy() if (copy or not arr.flags.writeable) else arr
