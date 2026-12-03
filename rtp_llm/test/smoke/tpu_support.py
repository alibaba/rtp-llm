# -*- coding: utf-8 -*-
"""TPU hooks for the native ``rtp_llm/test/smoke`` framework (model staging, multi-port workers, E/P/D, PLE check)."""
from __future__ import annotations

import contextlib
import json
import logging
import os
import shlex
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

_TRUTHY, _SP_PLACEHOLDER = ("1", "true", "yes", "on"), "__TPU_MODEL_DIR__"
_MODEL_ID_ALIASES = {"qwen3.5-35b-a3b-fp8": "qwen35-35b-fp8", "qwen3.8-flash-next": "qwen38-flash-fp8"}
_MODEL_TYPE_TO_RUNNER = {
    "qwen_3_5_tpu": "qwen35", "qwen_3_5_dense_tpu": "qwen35", "qwen_4_exp_tpu": "qwen38", "qwen_3_tpu": "qwen3",
    "kimi_linear_tpu": "kimi", "dsv_41_tpu": "dsv41", "dsv_32_tpu": "dsv32", "glm_5_tpu": "glm5", "glm_53_tpu": "glm53",
}
_OSS_SECRET_ENVS = ("TPU_OSS_ACCESS_KEY_ID", "TPU_OSS_ACCESS_KEY_SECRET", "OSS_ACCESS_KEY_ID", "OSS_ACCESS_KEY_SECRET")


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


def _stage_from_oss(model_id: str) -> Optional[Path]:
    from rtp_llm.tpu import _oss_io
    url = _env_str(_oss_io.manifest_env_name(model_id)).strip() or _env_str("TPU_MODEL_MANIFEST_URL").strip()
    root, manifest = _oss_io.cache_root(None), None
    if url:
        manifest = json.loads(_oss_io.fetch_bytes(url).decode("utf-8"))
    elif (oss_cfg := _oss_io.oss_direct_config()) is not None:
        ak_id, ak_sec, bucket, endpoint, int_ep = oss_cfg
        wp, now = f"{_env_str('TPU_OSS_MODEL_PREFIX', 'models').strip('/') or 'models'}/{model_id}/worker/", int(time.time())
        keys = _oss_io.list_oss_objects(ak_id, ak_sec, bucket, endpoint, wp, internal_endpoint=int_ep)
        manifest = {"model_id": model_id, "files": {k[len(wp) :]: _oss_io.sign_oss_v1_url(ak_id, ak_sec, bucket, endpoint, k, now=now) for k in sorted(keys) if k.startswith(wp)}}
    if manifest is None:
        return None
    mpath, wdir = root / f"{model_id}_manifest.json", root / f"{model_id}_worker"
    wdir.mkdir(parents=True, exist_ok=True)
    mpath.write_text(json.dumps(manifest, separators=(",", ":")), encoding="utf-8")
    os.environ["TPU_MODEL_MANIFEST_URL"] = str(mpath)
    files_map = (manifest["files"] if "files" in manifest else None) or {}
    for rel, entry in sorted(files_map.items()):
        clean = str(rel).lstrip("/")
        if clean and ".." not in Path(clean).parts and not clean.endswith(".safetensors") and (not (dst := wdir / clean).is_file() or dst.stat().st_size <= 0):
            _oss_io.download_single_file(str(entry["url"] if type(entry) is dict else entry), dst, allow_range=False)
    return wdir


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
    roots = [r for r in (_env_str("TPU_SMOKE_MODEL_ROOT").strip(), "/dev/shm/models", "/tmp/tpu_smoke_models") if r]
    resolved: Optional[Path] = (
        (Path(ov) if ((ov := _env_str("TPU_CI_MODEL_DIR").strip()) and Path(ov).is_dir()) else None)
        or next((Path(r) / n for r in roots for n in dict.fromkeys(x for x in (base_name, model_id) if x) if (Path(r) / n).is_dir()), None)
        or ((fuse / "worker") if (model_id and (fuse := _oss_io.resolve_fuse_model_root(model_id)) is not None) else None)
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
