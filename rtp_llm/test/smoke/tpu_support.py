# -*- coding: utf-8 -*-
"""TPU hooks for the native ``rtp_llm/test/smoke`` framework (model staging, multi-port workers, E/P/D, PLE check)."""
from __future__ import annotations

import contextlib
import json
import logging
import os
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

_TRUTHY, _SP_PLACEHOLDER = ("1", "true", "yes", "on"), "__TPU_MODEL_DIR__"
_MODEL_ID_ALIASES = {"qwen3.5-35b-a3b-fp8": "qwen35-35b-fp8", "qwen3.8-flash-next": "qwen38-flash-fp8"}
_MODEL_TYPE_TO_RUNNER = {
    "qwen_3_5_tpu": "qwen35", "qwen_3_5_dense_tpu": "qwen35", "qwen_4_exp_tpu": "qwen38", "qwen_3_tpu": "qwen3",
    "kimi_linear_tpu": "kimi", "dsv_41_tpu": "dsv41", "dsv_32_tpu": "dsv32", "glm_5_tpu": "glm5", "glm_53_tpu": "glm53",
}
_OSS_SECRET_ENVS = ("TPU_OSS_ACCESS_KEY_ID", "TPU_OSS_ACCESS_KEY_SECRET", "OSS_ACCESS_KEY_ID", "OSS_ACCESS_KEY_SECRET")
_HOST_WEIGHT_KEYS = frozenset({
    "model.language_model.embed_tokens.weight", "model.embed_tokens.weight", "embed.weight",
    "lm_head.weight", "head.weight",
    "dspark_markov_w1.weight", "dspark_markov_w2.weight",
    "model.dspark_markov_w1.weight", "model.dspark_markov_w2.weight",
    "dspark_markov_w1", "dspark_markov_w2", "markov_w1.weight", "markov_w2.weight",
    "markov_head.embed.weight", "markov_head.head.weight",
    "markov_head.markov_w1.weight", "markov_head.markov_w2.weight",
    "d2t", "model.d2t", "multi_tokens_predict_d2t_map",
})
_VISION_WEIGHT_PREFIXES = (
    "model.visual.", "visual.", "vision.", "aligner.", "image_start",
    "image_newline", "image_end", "vision_tower.", "vision_model.",
    "vision_proj.", "multi_modal_projector.",
)


def is_tpu_card(gpu_card: str) -> bool:
    return str(gpu_card or "").strip().lower().startswith(("tv", "tpu"))


def _env_str(name: str, default: str = "") -> str:
    return os.environ[name] if name in os.environ else default


def _flag_on(name: str) -> bool:
    return _env_str(name).strip().lower() in _TRUTHY


def build_epd_service_route_json(prefill_port: int, decode_port: int, vit_port: int, *, service_id: str = "test") -> str:
    """Build compact ``MODEL_SERVICE_CONFIG`` ServiceRoute JSON binding PREFILL, DECODE, and VIT roles."""
    entry: Dict[str, Any] = {
        "group": "default",
        "prefill_endpoint": {"type": "Vipserver", "address": f"127.0.0.1:{int(prefill_port)}", "protocol": "http", "path": "/"},
        "decode_endpoint": {"type": "Vipserver", "address": f"127.0.0.1:{int(decode_port)}", "protocol": "http", "path": "/"},
        "vit_endpoint": {"type": "Vipserver", "address": f"127.0.0.1:{int(vit_port)}", "protocol": "http", "path": "/"},
    }
    return json.dumps({"service_id": str(service_id), "use_local": True, "role_endpoints": [entry]}, separators=(",", ":"))


def build_vit_server_cmd(
    engine_py: str, *, model_type: str, vit_dir: Path | str, start_port: int, act_type: str = "BF16",
    vit_model_type: Optional[str] = None,
) -> List[str]:
    """Build the ``rtp_llm.start_server --role_type VIT --vit_separation 1`` CLI command."""
    return [
        str(engine_py), "-m", "rtp_llm.start_server",
        "--checkpoint_path", str(vit_dir), "--tokenizer_path", str(vit_dir),
        "--model_type", str(vit_model_type or model_type), "--act_type", str(act_type),
        "--role_type", "VIT", "--vit_separation", "1",
        "--start_port", str(int(start_port)), "--vit_server_count", "1", "--tp_size", "1",
    ]


def _is_host_or_vision_weight_key(key: str) -> bool:
    k = str(key)
    if k in _HOST_WEIGHT_KEYS:
        return True
    if not k.startswith("mtp.") and k.endswith((".embed_tokens.weight", ".lm_head.weight")):
        return True
    if k.startswith("mtp.") and (".markov_head." in k or k.endswith(".d2t")):
        return True
    return any(k.startswith(p) for p in _VISION_WEIGHT_PREFIXES)


def _atomic_write_text(dst: Path, text: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.{os.getppid()}.tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, dst)
    finally:
        tmp.unlink(missing_ok=True)


def _entry_url_and_size(entry: Any, rel: str, layout_sizes: Dict[str, int]) -> Tuple[str, Optional[int]]:
    url = str(entry["url"] if type(entry) is dict else entry)
    exp: Optional[int] = None
    if type(entry) is dict and "size_bytes" in entry and entry["size_bytes"] is not None:
        val = int(entry["size_bytes"])
        if val > 0:
            exp = val
    if exp is None and rel in layout_sizes and layout_sizes[rel] > 0:
        exp = layout_sizes[rel]
    return url, exp


def _stage_verified_file(
    _oss_io: Any, url: str, dst: Path, *, expected_size: Optional[int] = None, allow_range: bool = False
) -> None:
    exp = expected_size if (expected_size is not None and expected_size > 0) else None
    if exp is None and allow_range and url.startswith(("http://", "https://")):
        _, probed = _oss_io.probe_range_support(_oss_io.maybe_use_oss_internal(url), try_head=True)
        if probed is not None and probed > 0:
            exp = int(probed)
    if dst.is_file() and dst.stat().st_size > 0 and (exp is None or dst.stat().st_size == exp):
        return
    _oss_io.download_single_file(url, dst, allow_range=allow_range)
    if not dst.is_file():
        raise RuntimeError(f"staged file missing after download: {dst}")
    actual = dst.stat().st_size
    if actual <= 0 or (exp is not None and actual != exp):
        raise RuntimeError(f"staged file incomplete/size mismatch for {dst}: actual={actual} expected={exp}")


def _copy_non_safetensors_missing(src_dir: Path, dst_dir: Path) -> None:
    if not src_dir.is_dir():
        return
    dst_dir.mkdir(parents=True, exist_ok=True)
    for item in sorted(src_dir.iterdir()):
        if item.name.startswith(".") or item.name == "__pycache__" or item.name.endswith(".safetensors"):
            continue
        if item.is_file():
            dst = dst_dir / item.name
            if not dst.is_file() or dst.stat().st_size <= 0:
                shutil.copy2(item, dst)


def _has_complete_local_weights(model_dir: Path) -> bool:
    if not model_dir.is_dir():
        return False
    if (model_dir / "tpu_engine_minimal.json").is_file():
        ms = model_dir / "model.safetensors"
        return ms.is_file() and ms.stat().st_size > 0
    idx = model_dir / "model.safetensors.index.json"
    if idx.is_file():
        try:
            data = json.loads(idx.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        wmap = data["weight_map"] if type(data) is dict and "weight_map" in data else None
        if type(wmap) is not dict or not wmap:
            return False
        shards = {str(v).strip() for v in wmap.values() if str(v).strip()}
        return bool(shards) and all((sp := model_dir / sh).is_file() and sp.stat().st_size > 0 for sh in shards)
    return any(p.is_file() and p.stat().st_size > 0 for p in model_dir.glob("*.safetensors"))


def _read_manifest_source(_oss_io: Any, src: str) -> Dict[str, Any]:
    if "://" in src and not src.startswith("file://"):
        return json.loads(_oss_io.fetch_bytes(src).decode("utf-8"))
    lp = Path(src[7:] if src.startswith("file://") else src)
    return json.loads(lp.read_text(encoding="utf-8"))


def _stage_from_oss(model_id: str) -> Optional[Path]:
    from rtp_llm.tpu import _oss_io
    url = _env_str(_oss_io.manifest_env_name(model_id)).strip() or _env_str("TPU_MODEL_MANIFEST_URL").strip()
    oss_cfg = None if url else _oss_io.oss_direct_config()
    if not url and oss_cfg is None:
        return None
    root = _oss_io.cache_root(None)

    def _do_stage() -> Path:
        if url:
            manifest = _read_manifest_source(_oss_io, url)
        else:
            assert oss_cfg is not None
            ak_id, ak_sec, bucket, endpoint, int_ep = oss_cfg
            prefix_root = _env_str("TPU_OSS_MODEL_PREFIX", "models").strip("/") or "models"
            mp, wp, now = f"{prefix_root}/{model_id}/", f"{prefix_root}/{model_id}/worker/", int(time.time())
            keys = _oss_io.list_oss_objects(ak_id, ak_sec, bucket, endpoint, mp, internal_endpoint=int_ep)
            key_set = set(keys)
            manifest = {
                "model_id": model_id,
                "files": {
                    k[len(wp) :]: _oss_io.sign_oss_v1_url(ak_id, ak_sec, bucket, endpoint, k, now=now)
                    for k in sorted(keys)
                    if k.startswith(wp) and k[len(wp) :]
                },
            }
            if f"{mp}worker_layout.json" in key_set:
                manifest["worker_layout_url"] = _oss_io.sign_oss_v1_url(
                    ak_id, ak_sec, bucket, endpoint, f"{mp}worker_layout.json", now=now
                )
            if f"{mp}engine_minimal.tar" in key_set:
                manifest["engine_minimal_url"] = _oss_io.sign_oss_v1_url(
                    ak_id, ak_sec, bucket, endpoint, f"{mp}engine_minimal.tar", now=now
                )

        mpath, wdir = root / f"{model_id}_manifest.json", root / f"{model_id}_worker"
        wdir.mkdir(parents=True, exist_ok=True)
        layout_path = root / f"{model_id}_worker_layout.json"
        layout_data: Optional[Dict[str, Any]] = None
        layout_sizes: Dict[str, int] = {}
        lurl = str((manifest["worker_layout_url"] if "worker_layout_url" in manifest else "") or "").strip()
        lpath_in = str((manifest["worker_layout_path"] if "worker_layout_path" in manifest else "") or "").strip()
        if lurl:
            if not layout_path.is_file() or layout_path.stat().st_size <= 0:
                _stage_verified_file(_oss_io, lurl, layout_path, allow_range=False)
            layout_data = json.loads(layout_path.read_text(encoding="utf-8"))
            manifest["worker_layout_path"] = str(layout_path)
            _atomic_write_text(wdir / "worker_layout.json", layout_path.read_text(encoding="utf-8"))
        elif lpath_in and Path(lpath_in).is_file():
            layout_data = json.loads(Path(lpath_in).read_text(encoding="utf-8"))
            _atomic_write_text(wdir / "worker_layout.json", Path(lpath_in).read_text(encoding="utf-8"))
        if type(layout_data) is dict and "files" in layout_data and type(layout_data["files"]) is list:
            for fobj in layout_data["files"]:
                if type(fobj) is dict and "filename" in fobj and "size_bytes" in fobj:
                    sz = int(fobj["size_bytes"] or 0)
                    if sz > 0:
                        layout_sizes[str(fobj["filename"])] = sz

        _atomic_write_text(mpath, json.dumps(manifest, separators=(",", ":")))
        os.environ["TPU_MODEL_MANIFEST_URL"] = str(mpath)

        files_map = (manifest["files"] if "files" in manifest else None) or {}
        for rel, entry in sorted(files_map.items()):
            clean = str(rel).lstrip("/")
            if clean and ".." not in Path(clean).parts and not clean.endswith(".safetensors"):
                furl, fsz = _entry_url_and_size(entry, clean, layout_sizes)
                _stage_verified_file(_oss_io, furl, wdir / clean, expected_size=fsz, allow_range=False)

        idx_path = wdir / "model.safetensors.index.json"
        if idx_path.is_file():
            idx_obj = json.loads(idx_path.read_text(encoding="utf-8"))
            wmap = idx_obj["weight_map"] if type(idx_obj) is dict and "weight_map" in idx_obj else None
            if type(wmap) is not dict or not wmap:
                raise RuntimeError(f"invalid model.safetensors.index.json weight_map: {idx_path}")
            wanted_shards = sorted({str(sh) for k, sh in wmap.items() if _is_host_or_vision_weight_key(str(k))})
            for sh in wanted_shards:
                if sh not in files_map:
                    raise RuntimeError(f"required host/vision shard {sh!r} missing from manifest['files']")
                surl, ssz = _entry_url_and_size(files_map[sh], sh, layout_sizes)
                _stage_verified_file(_oss_io, surl, wdir / sh, expected_size=ssz, allow_range=True)
            return wdir

        eurl = str((manifest["engine_minimal_url"] if "engine_minimal_url" in manifest else "") or "").strip()
        if eurl:
            edir = root / f"{model_id}_engine"
            url_dig = _oss_io.sha256_str(_oss_io.strip_oss_auth(eurl))
            mark = edir / ".url_marker"
            eng_ms = edir / "model.safetensors"
            ready = (
                (edir / "config.json").is_file()
                and eng_ms.is_file()
                and eng_ms.stat().st_size > 0
                and mark.is_file()
                and mark.read_text(encoding="utf-8").strip() == url_dig
            )
            if not ready:
                part_tar = root / f".{model_id}_engine.{os.getpid()}.tar"
                try:
                    raw_eb = manifest["engine_minimal_bytes"] if "engine_minimal_bytes" in manifest else (
                        manifest["tar_bytes"] if "tar_bytes" in manifest else None
                    )
                    eb = int(raw_eb) if raw_eb is not None and int(raw_eb) > 0 else None
                    _stage_verified_file(_oss_io, eurl, part_tar, expected_size=eb, allow_range=True)
                    _oss_io.extract_and_commit_tar(part_tar, edir, ".url_marker", url_dig)
                finally:
                    part_tar.unlink(missing_ok=True)
            _copy_non_safetensors_missing(wdir, edir)
            if not eng_ms.is_file() or eng_ms.stat().st_size <= 0:
                raise RuntimeError(f"staged engine_minimal missing model.safetensors: {edir}")
            return edir

        if type(layout_data) is dict and "files" in layout_data and type(layout_data["files"]) is list:
            wanted_from_layout = sorted({
                str(fobj["filename"])
                for fobj in layout_data["files"]
                if type(fobj) is dict and "filename" in fobj and "tensors" in fobj and type(fobj["tensors"]) is dict
                and any(_is_host_or_vision_weight_key(str(k)) for k in fobj["tensors"])
            })
            for sh in wanted_from_layout:
                if sh in files_map:
                    surl, ssz = _entry_url_and_size(files_map[sh], sh, layout_sizes)
                    _stage_verified_file(_oss_io, surl, wdir / sh, expected_size=ssz, allow_range=True)
        if "model.safetensors" in files_map:
            surl, ssz = _entry_url_and_size(files_map["model.safetensors"], "model.safetensors", layout_sizes)
            _stage_verified_file(_oss_io, surl, wdir / "model.safetensors", expected_size=ssz, allow_range=True)
        return wdir

    return _oss_io.with_model_flock(f"stage_{model_id}", root, _do_stage)


def _rewrite_sp(args_str: str, old_path: str, new_path: str) -> str:
    if not args_str or "--sp_checkpoint_path" not in args_str:
        return args_str
    toks = shlex.split(args_str)
    for i in range(len(toks) - 1):
        if toks[i] == "--sp_checkpoint_path" and toks[i + 1] in (_SP_PLACEHOLDER, old_path):
            toks[i + 1] = new_path
    return shlex.join(toks)


def stage_tpu_task_model(task_info: Any, smoke_args: Any) -> Any:
    from rtp_llm.tpu import _oss_io
    old_path, base_name = str(task_info.model_path or ""), Path(str(task_info.model_path or "")).name
    base_key = base_name.lower()
    model_id = _env_str("TPU_SMOKE_MODEL_ID").strip() or (
        _MODEL_ID_ALIASES[base_key] if base_key in _MODEL_ID_ALIASES else base_name
    )
    ov = _env_str("TPU_CI_MODEL_DIR").strip()
    resolved: Optional[Path] = Path(ov) if (ov and Path(ov).is_dir()) else None
    if resolved is None:
        oss_avail = bool(
            model_id and (
                _env_str(_oss_io.manifest_env_name(model_id)).strip()
                or _env_str("TPU_MODEL_MANIFEST_URL").strip()
                or _oss_io.oss_direct_config() is not None
            )
        )
        roots = [r for r in (_env_str("TPU_SMOKE_MODEL_ROOT").strip(), "/dev/shm/models", "/tmp/tpu_smoke_models") if r]
        root_match = next(
            (
                cand for r in roots for n in dict.fromkeys(x for x in (base_name, model_id) if x)
                if (cand := Path(r) / n).is_dir() and (not oss_avail or _has_complete_local_weights(cand))
            ),
            None,
        )
        fuse_root = _oss_io.resolve_fuse_model_root(model_id) if model_id else None
        fuse_worker = (fuse_root / "worker") if fuse_root is not None else None
        fuse_match = fuse_worker if (fuse_worker is not None and (not oss_avail or _has_complete_local_weights(fuse_worker))) else None
        resolved = (
            root_match
            or fuse_match
            or (_stage_from_oss(model_id) if model_id else None)
            or (Path(old_path) if (old_path and Path(old_path).is_dir()) else None)
        )
    if resolved is None:
        return smoke_args
    task_info.model_path = task_info.tokenizer_path = (new_path := str(resolved))
    if type(smoke_args) is dict:
        smoke_args.update({r: _rewrite_sp(v, old_path, new_path) for r, v in smoke_args.items()})
        return smoke_args
    return _rewrite_sp(str(smoke_args), old_path, new_path)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _merge_engine_cfg(env_dict: Dict[str, str], updates: Dict[str, Any]) -> None:
    prev = json.loads(env_dict["TPU_ENGINE_CONFIG"]) if ("TPU_ENGINE_CONFIG" in env_dict and env_dict["TPU_ENGINE_CONFIG"]) else {}
    env_dict["TPU_ENGINE_CONFIG"] = json.dumps({**prev, **updates}, separators=(",", ":"))


def _wait_health(port: int, proc: subprocess.Popen[Any], timeout_s: float) -> None:
    from rtp_llm.tpu import protocol
    deadline, last_err = time.monotonic() + timeout_s, ""
    while time.monotonic() < deadline:
        if (rc := proc.poll()) is not None:
            raise RuntimeError(f"multi_port_server exited early rc={rc}")
        client = protocol.WorkerClient("127.0.0.1", port, timeout=10.0)
        try:
            client.health()
            return
        except Exception as exc:  # noqa: BLE001
            last_err = type(exc).__name__
        finally:
            client.close()
        time.sleep(0.1)
    raise TimeoutError(f"TPU worker 127.0.0.1:{port} health timed out after {timeout_s}s ({last_err})")


@contextlib.contextmanager
def tpu_multi_port_worker_context(smoke_args: Any, envs: Dict[str, Dict[str, str]], model_type: str = "", *, enabled: bool = True) -> Iterator[Dict[str, int]]:
    del smoke_args
    wpy = _env_str("TPU_WORKER_PYTHON").strip() or _env_str("TPU_CI_PY312_PYTHON").strip()
    wsite = _env_str("TPU_CI_PY312_SITE").strip()
    if not enabled or not _flag_on("SMOKE_TPU_MULTI_PORT_WORKERS"):
        if enabled and wpy:
            for r, e in envs.items():
                if r not in ("vit", "frontend") and not r.startswith("vit_"):
                    _merge_engine_cfg(e, {"worker_python": wpy, **({"worker_pythonpath": wsite} if wsite else {})})
        yield {}
        return
    from rtp_llm.tpu import _oss_io
    p_port, d_port = _free_port(), _free_port()
    while d_port == p_port:
        d_port = _free_port()
    mt_key = str(model_type or "").strip()
    runner = _env_str("TPU_WORKER_RUNNER").strip() or (
        _MODEL_TYPE_TO_RUNNER[mt_key] if mt_key in _MODEL_TYPE_TO_RUNNER else "qwen35"
    )
    wenv = {k: v for k, v in _oss_io.clean_proxy_env(os.environ).items() if k not in _OSS_SECRET_ENVS}
    if wsite:
        wenv["PYTHONPATH"] = f"{wsite}{os.pathsep}{wenv['PYTHONPATH']}" if ("PYTHONPATH" in wenv and wenv["PYTHONPATH"]) else wsite
    (out_dir := Path(_env_str("TEST_UNDECLARED_OUTPUTS_DIR", tempfile.gettempdir()))).mkdir(parents=True, exist_ok=True)
    with (out_dir / "tpu_multi_port_worker.log").open("w", encoding="utf-8") as log_fh:
        proc = subprocess.Popen([wpy or sys.executable, "-m", "rtp_llm.tpu.worker.multi_port_server", "--host", "127.0.0.1", "--prefill-port", str(p_port), "--decode-port", str(d_port), "--runner", runner], env=wenv, stdout=log_fh, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            to = float(_env_str("SMOKE_TPU_WORKER_HEALTH_TIMEOUT_S", "180"))
            for role, port in (("prefill", p_port), ("decode", d_port)):
                _wait_health(port, proc, to)
                if role in envs:
                    _merge_engine_cfg(envs[role], {"worker_spawn": "0", "worker_host": "127.0.0.1", "worker_port": str(port)})
            logging.info("[TPU-SMOKE] multi-port worker ready prefill=%d decode=%d runner=%s", p_port, d_port, runner)
            yield {"prefill": p_port, "decode": d_port}
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=2.0)


def verify_tpu_ple_placement(worker_ports: Dict[str, int]) -> None:
    if not _flag_on("SMOKE_CHECK_PLE_PLACEMENT"):
        return
    from rtp_llm.tpu import protocol
    for role, expected in (("prefill", "cpu"), ("decode", "tpu")):
        if not (port := int(worker_ports[role] if role in worker_ports else 0)):
            raise RuntimeError(f"PLE placement check missing worker port for role={role}")
        client = protocol.WorkerClient("127.0.0.1", port, timeout=10.0)
        try:
            raw = client.state()
        finally:
            client.close()
        payload = raw["state"] if type(raw) is dict and "state" in raw and type(raw["state"]) is dict else raw
        weights = (payload["weights"] if (type(payload) is dict and "weights" in payload) else None) or {}
        actual = str((weights["ple_placement"] if (type(weights) is dict and "ple_placement" in weights) else None) or "").strip().lower()
        if actual != expected:
            raise RuntimeError(f"TPU {role} weights.ple_placement={actual!r} != expected {expected!r}")
    logging.info("[TPU-SMOKE] ple_placement verified: prefill=cpu decode=tpu")
