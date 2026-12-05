"""Master-driven auto-weight snapshot client and local dispatcher for Embedding frontend.

Control plane (FlexLB Master):
  - Discovers heterogeneous backend workers across groups/quotas.
  - Polls C++ EmbeddingEngine GetWorkerStatus and computes zero-config auto weights.
  - Publishes immutable snapshots at GET /rtp_llm/embedding/weight_snapshot.

Data plane (this module, running inside Frontend):
  - Pulls weight snapshots in a background thread (~1s) with 304 Not Modified support.
  - Retains Last-Known-Good snapshot across transient Master outages or leader failovers.
  - Selects backend per request in-memory using weighted least-inflight (0 ms extra RPC).
"""

import json
import logging
import os
import random
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Set, Tuple

logger = logging.getLogger(__name__)

DEFAULT_SNAPSHOT_PATH = "/rtp_llm/embedding/weight_snapshot"


def _parse_bool_env(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _parse_float_env(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw.strip())
    except ValueError:
        logger.warning("Invalid float for %s=%r, using default %s", name, raw, default)
        return default


def _parse_int_env(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError:
        logger.warning("Invalid int for %s=%r, using default %s", name, raw, default)
        return default


def _normalize_master_base_url(raw_addr: str) -> str:
    addr = raw_addr.strip().rstrip("/")
    if not addr:
        return ""
    if addr.startswith("http://") or addr.startswith("https://"):
        return addr
    return f"http://{addr}"


@dataclass(frozen=True)
class WeightedBackendTarget:
    address: str
    http_address: str = ""
    group: str = ""
    weight: float = 1.0
    state: str = "ACTIVE"


@dataclass(frozen=True)
class EmbeddingWeightSnapshot:
    model: str
    version: int
    generated_at_ms: int
    ttl_ms: int
    targets: Tuple[WeightedBackendTarget, ...]

    @classmethod
    def from_dict(cls, data: Dict) -> "EmbeddingWeightSnapshot":
        raw_targets = data.get("targets") or []
        parsed_targets: List[WeightedBackendTarget] = []
        for item in raw_targets:
            if not isinstance(item, dict):
                continue
            address = str(item.get("address") or "").strip()
            if not address:
                continue
            try:
                weight = float(item.get("weight", 1.0))
            except (TypeError, ValueError):
                continue
            if weight <= 0.0:
                continue
            parsed_targets.append(
                WeightedBackendTarget(
                    address=address,
                    http_address=str(item.get("http_address") or "").strip(),
                    group=str(item.get("group") or "").strip(),
                    weight=weight,
                    state=str(item.get("state") or "ACTIVE").strip() or "ACTIVE",
                )
            )
        return cls(
            model=str(data.get("model") or ""),
            version=int(data.get("version") or 0),
            generated_at_ms=int(data.get("generated_at_ms") or 0),
            ttl_ms=max(1000, int(data.get("ttl_ms") or 15000)),
            targets=tuple(parsed_targets),
        )


@dataclass(frozen=True)
class EmbeddingMasterRouterConfig:
    master_addrs: Tuple[str, ...] = ()
    model_name: str = ""
    snapshot_path: str = DEFAULT_SNAPSHOT_PATH
    refresh_interval_s: float = 1.0
    http_timeout_s: float = 1.0
    unhealthy_cooldown_s: float = 10.0
    max_retries: int = 1
    rpc_timeout_s: Optional[float] = None

    @classmethod
    def from_env(cls, model_name: str = "") -> "EmbeddingMasterRouterConfig":
        raw_addrs = os.environ.get("EMBEDDING_MASTER_ADDR", "").strip()
        addrs = tuple(
            normalized
            for part in raw_addrs.split(",")
            if (normalized := _normalize_master_base_url(part))
        )
        rpc_timeout_raw = os.environ.get("EMBEDDING_RPC_TIMEOUT_SEC", "").strip()
        rpc_timeout: Optional[float] = None
        if rpc_timeout_raw:
            parsed = _parse_float_env("EMBEDDING_RPC_TIMEOUT_SEC", 0.0)
            if parsed > 0.0:
                rpc_timeout = parsed
        return cls(
            master_addrs=addrs,
            model_name=os.environ.get("EMBEDDING_MASTER_MODEL_NAME", model_name).strip(),
            snapshot_path=os.environ.get(
                "EMBEDDING_MASTER_SNAPSHOT_PATH", DEFAULT_SNAPSHOT_PATH
            ).strip()
            or DEFAULT_SNAPSHOT_PATH,
            refresh_interval_s=max(
                0.1, _parse_float_env("EMBEDDING_WEIGHT_REFRESH_INTERVAL_SEC", 1.0)
            ),
            http_timeout_s=max(
                0.1, _parse_float_env("EMBEDDING_MASTER_HTTP_TIMEOUT_SEC", 1.0)
            ),
            unhealthy_cooldown_s=max(
                0.5, _parse_float_env("EMBEDDING_BACKEND_UNHEALTHY_COOLDOWN_SEC", 10.0)
            ),
            max_retries=max(0, _parse_int_env("EMBEDDING_MASTER_MAX_RETRIES", 1)),
            rpc_timeout_s=rpc_timeout,
        )

    @staticmethod
    def should_enable(host_service=None) -> bool:
        if os.environ.get("EMBEDDING_MASTER_ADDR", "").strip():
            return True
        if _parse_bool_env("EMBEDDING_USE_MASTER_BALANCE", False):
            if host_service is not None and getattr(
                host_service, "service_available", False
            ):
                return True
            logger.warning(
                "EMBEDDING_USE_MASTER_BALANCE is enabled but neither "
                "EMBEDDING_MASTER_ADDR nor HostService master discovery is configured"
            )
        return False


SnapshotFetcher = Callable[[str, float], Tuple[int, Optional[Dict]]]


def _default_http_fetcher(url: str, timeout_s: float) -> Tuple[int, Optional[Dict]]:
    req = urllib.request.Request(
        url,
        headers={"Accept": "application/json"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            status = int(resp.status if hasattr(resp, "status") else resp.getcode())
            body = resp.read().decode("utf-8")
            if status == 304 or not body:
                return status, None
            return status, json.loads(body)
    except urllib.error.HTTPError as e:
        if e.code == 304:
            e.close()
            return 304, None
        raise


class EmbeddingMasterRouter:
    """Consumes FlexLB Master auto-weight snapshots and dispatches locally with 0 ms RPC."""

    def __init__(
        self,
        config: EmbeddingMasterRouterConfig,
        host_service=None,
        fetcher: Optional[SnapshotFetcher] = None,
        clock: Callable[[], float] = time.monotonic,
        start_background: bool = True,
    ):
        self.config = config
        self._host_service = host_service
        self._fetcher: SnapshotFetcher = fetcher or _default_http_fetcher
        self._clock = clock

        self._lock = threading.Lock()
        self._snapshot: Optional[EmbeddingWeightSnapshot] = None
        self._last_sync_monotonic: Optional[float] = None
        self._inflight: Dict[str, int] = {}
        self._unhealthy_until: Dict[str, float] = {}
        self._stale_warned: bool = False

        self._stop_event = threading.Event()
        self._refresh_thread: Optional[threading.Thread] = None

        if start_background:
            # Perform one bounded initial sync so first requests immediately see weights.
            self.refresh_once()
            self._refresh_thread = threading.Thread(
                target=self._refresh_loop,
                name="embedding-master-snapshot-sync",
                daemon=True,
            )
            self._refresh_thread.start()

    def close(self) -> None:
        self._stop_event.set()
        thread = self._refresh_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=max(1.0, self.config.http_timeout_s + 0.5))
        self._refresh_thread = None

    def snapshot(self) -> Optional[EmbeddingWeightSnapshot]:
        with self._lock:
            return self._snapshot

    def has_healthy_targets(self) -> bool:
        now = self._clock()
        with self._lock:
            snap = self._snapshot
            if snap is None or not snap.targets:
                return False
            return any(
                self._unhealthy_until.get(t.address, 0.0) <= now for t in snap.targets
            )

    def _candidate_master_urls(self) -> List[str]:
        candidates: List[str] = list(self.config.master_addrs)
        if self._host_service is not None:
            for getter_name in ("get_master_addr", "get_slave_addr"):
                getter = getattr(self._host_service, getter_name, None)
                if callable(getter):
                    addr = getter()
                    if addr:
                        normalized = _normalize_master_base_url(str(addr))
                        if normalized and normalized not in candidates:
                            candidates.append(normalized)
        return candidates

    def _build_snapshot_url(self, base_url: str, since_version: int) -> str:
        params: Dict[str, str] = {}
        if self.config.model_name:
            params["model"] = self.config.model_name
        if since_version > 0:
            params["since_version"] = str(since_version)
        path = self.config.snapshot_path
        if not path.startswith("/"):
            path = "/" + path
        query = urllib.parse.urlencode(params)
        return f"{base_url}{path}?{query}" if query else f"{base_url}{path}"

    def refresh_once(self) -> bool:
        candidates = self._candidate_master_urls()
        if not candidates:
            self._check_staleness()
            return False

        with self._lock:
            since_version = self._snapshot.version if self._snapshot is not None else 0

        last_err: Optional[Exception] = None
        for base_url in candidates:
            url = self._build_snapshot_url(base_url, since_version)
            try:
                status, payload = self._fetcher(url, self.config.http_timeout_s)
                now = self._clock()
                if status == 304:
                    with self._lock:
                        self._last_sync_monotonic = now
                        self._stale_warned = False
                    return True
                if status == 200 and isinstance(payload, dict):
                    new_snapshot = EmbeddingWeightSnapshot.from_dict(payload)
                    with self._lock:
                        self._snapshot = new_snapshot
                        self._last_sync_monotonic = now
                        self._stale_warned = False
                        active_addrs = {t.address for t in new_snapshot.targets}
                        for addr in list(self._inflight.keys()):
                            if addr not in active_addrs and self._inflight[addr] <= 0:
                                del self._inflight[addr]
                        for addr in list(self._unhealthy_until.keys()):
                            if addr not in active_addrs:
                                del self._unhealthy_until[addr]
                    return True
                last_err = RuntimeError(
                    f"unexpected status={status} from {url}"
                )
            except Exception as e:
                last_err = e

        if last_err is not None:
            logger.warning(
                "Failed to pull embedding weight snapshot from masters=%s: %s",
                candidates,
                last_err,
            )
        self._check_staleness()
        return False

    def _check_staleness(self) -> None:
        now = self._clock()
        with self._lock:
            if self._snapshot is None or self._last_sync_monotonic is None:
                return
            age_ms = (now - self._last_sync_monotonic) * 1000.0
            if age_ms > self._snapshot.ttl_ms and not self._stale_warned:
                self._stale_warned = True
                logger.warning(
                    "Embedding weight snapshot is stale (age_ms=%.0f > ttl_ms=%d, "
                    "version=%d, targets=%d); retaining last-known-good snapshot",
                    age_ms,
                    self._snapshot.ttl_ms,
                    self._snapshot.version,
                    len(self._snapshot.targets),
                )

    def _refresh_loop(self) -> None:
        while not self._stop_event.wait(self.config.refresh_interval_s):
            try:
                self.refresh_once()
            except Exception:
                logger.exception("Unhandled error in embedding weight snapshot sync loop")

    def select_target(
        self, exclude: Optional[Set[str]] = None
    ) -> Optional[WeightedBackendTarget]:
        now = self._clock()
        excluded = exclude or set()
        with self._lock:
            snap = self._snapshot
            if snap is None or not snap.targets:
                return None

            candidates = [t for t in snap.targets if t.address not in excluded]
            if not candidates:
                return None

            healthy = [
                t for t in candidates if self._unhealthy_until.get(t.address, 0.0) <= now
            ]
            pool = healthy if healthy else candidates

            # Under low concurrency (especially across independent frontend workers),
            # deterministic min((inflight + 1) / weight) always picks the single
            # highest-weight idle target. Sample idle targets proportionally to
            # weight so low-QPS traffic matches Master auto-weights smoothly, while
            # saturated pools still use strict weighted least-inflight.
            idle = [t for t in pool if self._inflight.get(t.address, 0) == 0]
            if idle:
                if len(idle) == 1:
                    return idle[0]
                return random.choices(idle, weights=[t.weight for t in idle], k=1)[0]

            best_score: Optional[float] = None
            tied: List[WeightedBackendTarget] = []
            for target in pool:
                inflight = self._inflight.get(target.address, 0)
                score = (inflight + 1.0) / target.weight
                if best_score is None or score < best_score - 1e-9:
                    best_score = score
                    tied = [target]
                elif abs(score - best_score) <= 1e-9:
                    tied.append(target)
            return random.choice(tied) if len(tied) > 1 else tied[0]

    def acquire(self, address: str) -> None:
        with self._lock:
            self._inflight[address] = self._inflight.get(address, 0) + 1

    def release(self, address: str) -> None:
        with self._lock:
            current = self._inflight.get(address, 0)
            if current <= 1:
                self._inflight.pop(address, None)
            else:
                self._inflight[address] = current - 1

    @contextmanager
    def track_inflight(self, address: str) -> Iterator[None]:
        self.acquire(address)
        try:
            yield
        finally:
            self.release(address)

    def mark_failure(self, address: str) -> None:
        until = self._clock() + self.config.unhealthy_cooldown_s
        with self._lock:
            self._unhealthy_until[address] = until

    def mark_success(self, address: str) -> None:
        with self._lock:
            self._unhealthy_until.pop(address, None)
