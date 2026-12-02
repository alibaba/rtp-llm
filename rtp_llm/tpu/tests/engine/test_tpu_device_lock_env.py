# -*- coding: utf-8 -*-
"""Critical CPU test for ``tools/tpu_device_env.sh`` bundle Range download, redaction, and flock timeouts."""

from __future__ import annotations

import gzip
import io
import os
import re
import subprocess
import sys
import tarfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[4]
_SCRIPT_PATH, _OSS_IO_PATH = _REPO_ROOT / "tools" / "tpu_device_env.sh", _REPO_ROOT / "rtp_llm" / "tpu" / "_oss_io.py"
_RANGE_RE = re.compile(r"^bytes=(\d+)-(\d+)$")


@pytest.fixture(autouse=True)
def _sanitize_curl_ld_library_path(monkeypatch):
    ld = os.environ.get("LD_LIBRARY_PATH", "")
    if ld and subprocess.run(["curl", "--version"], capture_output=True).returncode != 0:
        cleaned = ":".join(p for p in ld.split(":") if p and "conda" not in p)
        monkeypatch.setenv("LD_LIBRARY_PATH", cleaned) if cleaned else monkeypatch.delenv("LD_LIBRARY_PATH", raising=False)


def _make_bundle_tar_gz(payload_bytes: int = 0) -> bytes:
    tar_buf, entries = io.BytesIO(), [("py/bin/python3.12", b"#!/usr/bin/env bash\necho fake-py312\n", 0o755), ("site/marker.txt", b"bundle-ok\n", 0o644)]
    if payload_bytes > 0:
        entries.append(("site/pad.bin", b"X" * payload_bytes, 0o644))
    with tarfile.open(fileobj=tar_buf, mode="w") as tf:
        for name, data, mode in entries:
            ti = tarfile.TarInfo(name=name)
            ti.size, ti.mode = len(data), mode
            tf.addfile(ti, io.BytesIO(data))
    out = io.BytesIO()
    with gzip.GzipFile(fileobj=out, mode="wb", compresslevel=0) as gz:
        gz.write(tar_buf.getvalue())
    return out.getvalue()


def _build_sandbox_script(tmp_path: Path, *, bundle_timeout: int = 2, device_timeout: int = 2) -> Tuple[Path, Path, Path, Path]:
    assert _SCRIPT_PATH.is_file(), "tpu_device_env.sh must be staged in runfiles"
    src = _SCRIPT_PATH.read_text(encoding="utf-8")
    br, bl, dl = tmp_path / "bundle_root", tmp_path / "bundle.lock", tmp_path / "device.lock"
    for old, new in (
        ("BUNDLE_ROOT=/tmp/rtp_tpu_ci_py_v4", f"BUNDLE_ROOT={br}"),
        ("BUNDLE_LOCK=/tmp/rtp_tpu_ci_bundle.lock", f"BUNDLE_LOCK={bl}"),
        ("LOCK=/tmp/rtp_tpu_ci_device.lock", f"LOCK={dl}"),
        ("BUNDLE_LOCK_TIMEOUT_S=960", f"BUNDLE_LOCK_TIMEOUT_S={int(bundle_timeout)}"),
        ("DEVICE_LOCK_TIMEOUT_S=1800", f"DEVICE_LOCK_TIMEOUT_S={int(device_timeout)}"),
    ):
        assert old in src
        src = src.replace(old, new, 1)
    sh = tmp_path / "tpu_device_lock_env_sandbox.sh"
    sh.write_text(src, encoding="utf-8")
    sh.chmod(0o755)
    return sh, br, bl, dl


class _BundleHTTP:
    def __init__(self, body: bytes, *, support_range: bool, head_status: int = 200, status_code: int = 200) -> None:
        self.body, self.support_range, self.head_status, self.status_code = body, support_range, head_status, status_code
        self.requests: List[Tuple[str, str, str]] = []
        self._lock = threading.Lock()
        parent = self

        class _H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            log_message = lambda self, *a: None

            def _send(self, code: int, hdrs: Dict[str, str], data: bytes = b"") -> None:
                self.send_response(code)
                for k, v in hdrs.items():
                    self.send_header(k, v)
                self.end_headers()
                if data:
                    self.wfile.write(data)

            def do_HEAD(self) -> None:
                with parent._lock:
                    parent.requests.append(("HEAD", self.path.split("?", 1)[0], ""))
                if parent.status_code != 200:
                    return self._send(parent.status_code, {"Content-Length": "0"})
                self._send(parent.head_status, {"Content-Length": str(len(parent.body)), **({"Accept-Ranges": "bytes"} if parent.support_range else {})})

            def do_GET(self) -> None:
                p, rng = self.path.split("?", 1)[0], self.headers.get("Range", "")
                with parent._lock:
                    parent.requests.append(("GET", p, rng))
                if parent.status_code != 200:
                    return self._send(parent.status_code, {"Content-Length": "0"})
                if parent.support_range and rng and (m := _RANGE_RE.match(rng.strip())):
                    s, e = int(m.group(1)), int(m.group(2))
                    if s > e or e >= len(parent.body):
                        return self._send(416, {"Content-Length": "0"})
                    chunk = parent.body[s : e + 1]
                    return self._send(206, {"Content-Range": f"bytes {s}-{e}/{len(parent.body)}", "Content-Length": str(len(chunk))}, chunk)
                self._send(200, {"Content-Length": str(len(parent.body))}, parent.body)

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), _H)
        self.thread = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self.thread.start()

    @property
    def base_url(self) -> str:
        return f"http://{self.srv.server_address[0]}:{self.srv.server_address[1]}"

    def close(self) -> None:
        self.srv.shutdown()
        self.srv.server_close()
        self.thread.join(timeout=2.0)


def _clean_env(extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    drop = {"http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "TPU_E2E_HOST_PY310", "TPU_NO_PY312_BUNDLE", "TPU_CI_PY_BUNDLE_URL"}
    return {**{k: v for k, v in os.environ.items() if k not in drop}, "JAX_PLATFORMS": "cpu", "TPU_OSS_IO_PY": str(_OSS_IO_PATH), **(extra or {})}


def _hold_flock(lock_path: Path) -> subprocess.Popen:
    proc = subprocess.Popen(
        [sys.executable, "-c", "import fcntl, sys, time\nfh = open(sys.argv[1], 'a+')\nfcntl.flock(fh.fileno(), fcntl.LOCK_EX)\nprint('LOCKED', flush=True)\ntime.sleep(20)", str(lock_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert proc.stdout is not None and proc.stdout.readline().strip() == "LOCKED"
    return proc


def test_bundle_range_fallback_redaction_and_lock_timeouts(tmp_path: Path) -> None:
    assert subprocess.run(["bash", "-n", str(_SCRIPT_PATH)], capture_output=True, text=True, timeout=15).returncode == 0

    for sub, body, sr, hs, sc, want_rc, check_fn in (
        ("h403", _make_bundle_tar_gz(4096), True, 403, 200, 0, lambda p, br, s: (br / "site/marker.txt").read_text() == "bundle-ok\n" and ("GET", "/b.tar.gz", "bytes=0-0") in s.requests),
        ("fb", _make_bundle_tar_gz(), False, 200, 200, 0, lambda p, br, s: (br / "site/marker.txt").read_text() == "bundle-ok\n" and "falling back to curl" in p.stderr),
        ("err", b"", False, 200, 404, 2, lambda p, br, s: "b.tar.gz" not in p.stdout + p.stderr),
    ):
        d = tmp_path / sub
        d.mkdir()
        srv = _BundleHTTP(body, support_range=sr, head_status=hs, status_code=sc)
        try:
            sh, br, _, _ = _build_sandbox_script(d)
            sig = f"DUMMY_SIG_{sub}"
            proc = subprocess.run(["bash", str(sh), "true"], env=_clean_env({"TPU_CI_PY_BUNDLE_URL": f"{srv.base_url}/b.tar.gz?Signature={sig}"}), capture_output=True, text=True, timeout=60)
            assert proc.returncode == want_rc and sig not in proc.stdout + proc.stderr and check_fn(proc, br, srv), proc.stderr
        finally:
            srv.close()

    lock_dir = tmp_path / "locks"
    lock_dir.mkdir()
    sh, br, bl, dl = _build_sandbox_script(lock_dir, bundle_timeout=1, device_timeout=1)
    h1 = _hold_flock(bl)
    try:
        p1 = subprocess.run(["bash", str(sh), "true"], env=_clean_env(), capture_output=True, text=True, timeout=15)
        assert p1.returncode == 75 and "bundle flock" in p1.stderr and "timeout=1s" in p1.stderr
        p_bypass = subprocess.run(["bash", str(sh), sys.executable, "-c", "print('OK_NO_BUNDLE')"], env=_clean_env({"TPU_NO_PY312_BUNDLE": "1"}), capture_output=True, text=True, timeout=15)
        assert p_bypass.returncode == 0 and "OK_NO_BUNDLE" in p_bypass.stdout and not br.exists()
    finally:
        h1.terminate()
        h1.wait(timeout=5)

    py_bin = br / "py" / "bin" / "python3.12"
    py_bin.parent.mkdir(parents=True, exist_ok=True)
    py_bin.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    py_bin.chmod(0o755)
    h2 = _hold_flock(dl)
    try:
        for extra, marker in (({"JAX_PLATFORMS": "tpu", "TPU_MULTI_NODE_GANG": "0"}, "device flock"), ({"JAX_PLATFORMS": "tpu", "TPU_MULTI_NODE_GANG": "1", "TPU_GANG_LOCK_TIMEOUT_S": "1"}, "multi-node gang run")):
            p = subprocess.run(["bash", str(sh), "true"], env=_clean_env(extra), capture_output=True, text=True, timeout=15)
            assert p.returncode == 75 and marker in p.stderr and "timeout=1s" in p.stderr
    finally:
        h2.terminate()
        h2.wait(timeout=5)
