"""Rendezvous transport helpers for cross-machine TPU workers (stdlib only, L3)."""

import json
import os
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Dict, Optional


def _redact_url(url: str) -> str:
    return url.split("?", 1)[0] + "?<redacted>" if "?" in url else url


def _http_req(url: str, method: str, data: Optional[bytes], timeout: float) -> bytes:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    hdr = {"Content-Type": "application/json"} if data is not None else {}
    with opener.open(urllib.request.Request(url, data=data, method=method, headers=hdr), timeout=timeout) as resp:
        return resp.read()


class MultiNodeRendezvous:
    """Publish and poll small JSON endpoints across pods via HTTP or file."""

    def __init__(self, *, put_url: str = "", get_url: str = "", file_path: str = "") -> None:
        self.put_url, self.get_url, self.file_path = str(put_url or ""), str(get_url or ""), str(file_path or "")

    @classmethod
    def from_config(cls, cfg: Dict[str, Any]) -> "MultiNodeRendezvous":
        rdv = cfg["rendezvous"] if ("rendezvous" in cfg and type(cfg["rendezvous"]) is dict) else {}

        def _pick(k1: str, k2: str, env: str) -> str:
            return str((rdv[k1] if k1 in rdv else None) or (cfg[k2] if k2 in cfg else None) or (os.environ[env] if env in os.environ else ""))

        return cls(
            put_url=_pick("put_url", "rendezvous_put_url", "TPU_E2E_RENDEZVOUS_PUT_URL"),
            get_url=_pick("get_url", "rendezvous_get_url", "TPU_E2E_RENDEZVOUS_GET_URL"),
            file_path=_pick("file_path", "rendezvous_file", "TPU_E2E_RENDEZVOUS_FILE"),
        )

    def publish(self, payload: Dict[str, Any]) -> None:
        encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
        if self.file_path:
            os.makedirs(os.path.dirname(os.path.abspath(self.file_path)), exist_ok=True)
            tmp = f"{self.file_path}.tmp.{os.getpid()}.{threading.get_ident()}"
            with open(tmp, "wb") as fh:
                fh.write(encoded)
            os.replace(tmp, self.file_path)
            return
        if not self.put_url:
            raise ValueError("MultiNodeRendezvous has no configured publish backend")
        err: Optional[Exception] = None
        for i in range(4):
            try:
                _http_req(self.put_url, "PUT", encoded, 30.0)
                return
            except urllib.error.HTTPError as exc:
                exc.close()
                err = exc
            except (urllib.error.URLError, OSError) as exc:
                err = exc
            time.sleep(min(2.0, 0.5 * (i + 1)))
        raise RuntimeError(f"Rendezvous PUT failed ({_redact_url(self.put_url)}): {err}")

    def _try_fetch_once(self) -> Optional[Dict[str, Any]]:
        if not (self.file_path or self.get_url):
            raise ValueError("MultiNodeRendezvous has no configured fetch backend")
        try:
            if self.file_path:
                with open(self.file_path, "rb") as fh:
                    raw = fh.read()
            else:
                raw = _http_req(self.get_url, "GET", None, 15.0)
            data = json.loads(raw.decode("utf-8")) if raw else None
            return data if type(data) is dict else None
        except urllib.error.HTTPError as exc:
            exc.close()
            return None
        except (OSError, urllib.error.URLError, RuntimeError, ValueError):
            return None

    def wait(self, timeout_s: float = 600.0, poll_interval_s: float = 0.5) -> Dict[str, Any]:
        deadline = time.monotonic() + float(timeout_s)
        while True:
            data = self._try_fetch_once()
            if data is not None:
                return data
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out after {timeout_s}s waiting for rendezvous ({_redact_url(self.get_url) or self.file_path})")
            time.sleep(min(poll_interval_s, max(0.05, deadline - time.monotonic())))
