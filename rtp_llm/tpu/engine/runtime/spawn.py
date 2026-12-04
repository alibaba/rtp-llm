"""TPU Worker subprocess lifecycle manager and env/address helpers (L2, stdlib)."""

import atexit
import fcntl
import logging
import os
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from ... import protocol
from ..._spmd_parse import parse_bool_flag, parse_local_device_ids, parse_peer_addrs
from ...protocol import WorkerClient
from ..config.engine_config import cfg_bool, cfg_float, cfg_int, cfg_str, cfg_value, resolve_sync_debug

LOGGER = logging.getLogger("rtp_llm.tpu.engine.runtime.spawn")
DEFAULT_WORKER_PYTHON = "/opt/rtp-llm/worker-venv/bin/python"
DEFAULT_WORKER_HOST, DEFAULT_WORKER_PORT, DEFAULT_WORKER_BIND = protocol.DEFAULT_HOST, protocol.DEFAULT_PORT, "127.0.0.1"
DEFAULT_PAGE_SIZE, DEFAULT_NUM_BLOCKS = 128, 64
DEFAULT_HEALTH_TIMEOUT_S, DEFAULT_HEALTH_POLL_S = 180.0, 2.0
DEFAULT_INIT_TIMEOUT_S, DEFAULT_STOP_TIMEOUT_S = 1800.0, 10.0
DEFAULT_LIBTPU_LOCKFILE, CFG_DEV_LOCK_FD = "/tmp/libtpu_lockfile", "dev_lock_fd"

#: Frozen top-level literal reconciled by check_planes.py against planes_policy.json.
DEFAULT_RUNNER = "rtp_llm.tpu.worker.models.qwen3:Qwen3Runner"

MODEL_TYPE_TO_RUNNER: Dict[str, str] = {
    "qwen_3_tpu": DEFAULT_RUNNER, "qwen_3_tpu_mtp": DEFAULT_RUNNER, "qwen_3_tpu_dspark": DEFAULT_RUNNER,
    "qwen_3_5_tpu": "qwen35", "qwen_3_5_dense_tpu": "qwen35", "qwen_3_5_tpu_mtp": "qwen35",
    "qwen_4_exp_tpu": "qwen38", "qwen_4_exp_tpu_mtp": "qwen38",
    "glm_53_tpu": "glm53", "glm_53_tpu_mtp": "glm53",
    "glm_5_tpu": "glm5",
    "kimi_linear_tpu": "kimi", "kimi_linear_tpu_mtp": "kimi",
    "dsv_41_tpu": "dsv41", "dsv_41_tpu_dspark": "dsv41",
    "dsv_32_tpu": "dsv32", "dsv_32_tpu_mtp": "dsv32",
}
_RETIRED_CHILD_ENV_KEYS = ("TPU_WORKER_HOST", "TPU_WORKER_PORT", "TPU_WORKER_BIND", "TPU_WORKER_SPAWN", "TPU_WORKER_RUNNER", "TPU_WORKER_CWD", "TPU_WORKER_LOG_DIR", "TPU_DEV_LOCK", "TPU_DEV_LOCK_FD", "TPU_DEV_LOCK_WAIT_S")


class TpuSpawnError(RuntimeError):
    """Worker spawn or bootstrap failed (fail-fast)."""


def _env_str(name: str, default: Optional[str] = None) -> Optional[str]:
    val = os.environ[name] if name in os.environ else None
    return default if val is None or val == "" else val


def _positive_int(raw: Any, name: str) -> int:
    try:
        parsed = int(raw)
    except (TypeError, ValueError):
        raise TpuSpawnError(f"{name}={raw!r} is not an int")
    if parsed <= 0:
        raise TpuSpawnError(f"{name}={parsed} must be positive")
    return parsed


def resolve_page_size(page_size: Optional[int] = None) -> int:
    if page_size is not None and page_size > 0:
        return int(page_size)
    return _positive_int(ev, "TPU_PAGE_SIZE") if (ev := _env_str("TPU_PAGE_SIZE")) is not None else DEFAULT_PAGE_SIZE


def resolve_num_blocks(num_blocks: Any = None) -> int:
    return DEFAULT_NUM_BLOCKS if num_blocks is None else _positive_int(num_blocks, "num_blocks")


def resolve_decode_jit(decode_jit: Optional[bool] = None) -> bool:
    return parse_bool_flag(decode_jit, default=True)


def resolve_decode_buckets(decode_buckets: Any = None) -> Optional[List[int]]:
    if decode_buckets is None:
        return None
    if type(decode_buckets) is str:
        try:
            parsed = [int(x) for x in decode_buckets.split(",") if x.strip()]
        except ValueError:
            raise TpuSpawnError(f"decode_buckets={decode_buckets!r} is not comma-separated ints")
    else:
        parsed = list(decode_buckets)
    if not parsed or any(type(b) is not int or b <= 0 for b in parsed):
        raise TpuSpawnError(f"decode_buckets must be positive ints, got {parsed!r}")
    return sorted(set(parsed))


def resolve_worker_python(python_path: Optional[str] = None) -> str:
    resolved = python_path or DEFAULT_WORKER_PYTHON
    if not os.path.isfile(resolved):
        raise TpuSpawnError(f"worker_python not found: {resolved} (default {DEFAULT_WORKER_PYTHON})")
    if not os.access(resolved, os.X_OK):
        raise TpuSpawnError(f"worker python not executable: {resolved}")
    return resolved


def resolve_jit_cache_dir(explicit: Optional[str] = None) -> Optional[str]:
    val = ((explicit if explicit is not None else (os.environ["JAX_COMPILATION_CACHE_DIR"] if "JAX_COMPILATION_CACHE_DIR" in os.environ else None)) or "").strip()
    return os.path.expanduser(val) if val else None


def merge_jit_cache_init_config(extra: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    merged = dict(extra) if extra else {}
    if not ("jit_cache_dir" in merged and merged["jit_cache_dir"]) and ("jit_cache" not in merged or merged["jit_cache"] is not False) and (d := resolve_jit_cache_dir()):
        merged["jit_cache_dir"] = d
    return merged or None


def resolve_log_dir(log_dir: Optional[str] = None) -> str:
    resolved = log_dir or cfg_str(None, "worker_log_dir") or _env_str("LOG_DIR") or os.getcwd()
    os.makedirs(resolved, exist_ok=True)
    return resolved


class _SpawnState:
    addr: Optional[Tuple[str, int]] = None
    active: Optional["TpuWorkerSpawner"] = None
    atexit_registered: bool = False


_STATE = _SpawnState()
resolved_worker_addr = lambda: _STATE.addr
active_spawner = lambda: _STATE.active
atexit_registered = lambda: _STATE.atexit_registered
spawn_enabled = lambda: cfg_bool(None, "worker_spawn", True)


def _reset_worker_addr_for_tests() -> None:
    _STATE.addr = None


def reset_for_tests() -> None:
    _STATE.active, _STATE.atexit_registered = None, False


def read_log_tail(path: str, lines: int = 30, max_bytes: int = 8 * 1024) -> str:
    try:
        with open(path, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            fh.seek(max(0, fh.tell() - max_bytes))
            return "\n".join(fh.read().decode("utf-8", errors="replace").splitlines()[-lines:])
    except OSError:
        return f"<no log at {path}>"


def resolve_runner_for_model_type(model_type: Optional[str] = None, *, pp_size: int = 1, extra_init_config: Optional[Dict[str, Any]] = None, runner: Optional[str] = None) -> Optional[str]:
    if (explicit := runner if runner is not None else cfg_str(None, "worker_runner")):
        return explicit
    mt_key = str(model_type or "").strip()
    if mt_key not in MODEL_TYPE_TO_RUNNER:
        return None
    mapped = MODEL_TYPE_TO_RUNNER[mt_key]
    if pp_size > 1:
        if extra_init_config is not None:
            extra_init_config.setdefault("inner_runner", mapped)
        return "pipeline"
    if pp_size <= 1 and extra_init_config is not None and mapped != "spmd":
        raw_procs = extra_init_config["jax_num_processes"] if "jax_num_processes" in extra_init_config else None
        if raw_procs is None:
            raw_procs = cfg_str(None, "jax_num_processes")
        raw_pid = extra_init_config["jax_process_id"] if "jax_process_id" in extra_init_config else None
        if raw_pid is None:
            raw_pid = cfg_str(None, "jax_process_id")
        try:
            num_procs = int(raw_procs) if raw_procs is not None else 1
        except (TypeError, ValueError):
            num_procs = 1
        try:
            proc_id = int(raw_pid) if raw_pid is not None else 0
        except (TypeError, ValueError):
            proc_id = 0
        if num_procs > 1 and proc_id == 0:
            extra_init_config.setdefault("inner_runner", mapped)
            return "spmd"
    return mapped


@dataclass
class TpuWorkerSpec:
    python_path: str
    host: str
    port: int
    bind: str
    runner: str = DEFAULT_RUNNER
    log_dir: str = ""
    pythonpath: Optional[str] = None
    cwd: Optional[str] = None
    extra_args: List[str] = field(default_factory=list)
    extra_env: Dict[str, str] = field(default_factory=dict)
    device_indices: Optional[List[int]] = None
    jax_coordinator_address: Optional[str] = None
    jax_num_processes: Optional[int] = None
    jax_process_id: Optional[int] = None
    jax_local_device_ids: Optional[List[int]] = None
    spmd_peer_addrs: List[Tuple[str, int]] = field(default_factory=list)
    slice_topology: Optional[str] = None
    multihost_spmd: bool = False
    spmd_coordinator_timeout_s: Optional[float] = None

    @classmethod
    def from_config(
        cls,
        python_path: Optional[str] = None,
        host: Optional[str] = None,
        port: Optional[int] = None,
        bind: Optional[str] = None,
        runner: Optional[str] = None,
        log_dir: Optional[str] = None,
        pythonpath: Optional[str] = None,
        cwd: Optional[str] = None,
        model_type: Optional[str] = None,
        extra_init_config: Optional[Dict[str, Any]] = None,
        device_indices: Optional[List[int]] = None,
        extra_env: Optional[Dict[str, str]] = None,
        jax_coordinator_address: Optional[str] = None,
        jax_num_processes: Optional[int] = None,
        jax_process_id: Optional[int] = None,
        jax_local_device_ids: Optional[List[int]] = None,
        spmd_peer_addrs: Optional[List[Tuple[str, int]]] = None,
        slice_topology: Optional[str] = None,
        multihost_spmd: Optional[bool] = None,
        spmd_coordinator_timeout_s: Optional[float] = None,
    ) -> "TpuWorkerSpec":
        init_cfg = dict(extra_init_config) if extra_init_config is not None else None
        pp_size = int((init_cfg["pp_size"] if "pp_size" in init_cfg else 1) or 1) if init_cfg else 1
        resolved_runner = (
            resolve_runner_for_model_type(
                model_type, pp_size=pp_size, extra_init_config=init_cfg, runner=runner
            )
            or DEFAULT_RUNNER
        )
        if init_cfg is not None and extra_init_config is not None:
            for k, v in init_cfg.items():
                extra_init_config.setdefault(k, v)

        def _pick(explicit: Any, key: str) -> Any:
            if explicit is not None:
                return explicit
            if extra_init_config is not None and key in extra_init_config and extra_init_config[key] is not None:
                return extra_init_config[key]
            return cfg_value(None, key)

        raw_coord = _pick(jax_coordinator_address, "jax_coordinator_address")
        coord = str(raw_coord).strip() if raw_coord is not None and str(raw_coord).strip() else None

        raw_num_procs = _pick(jax_num_processes, "jax_num_processes")
        num_procs = int(raw_num_procs) if raw_num_procs is not None else None

        raw_proc_id = _pick(jax_process_id, "jax_process_id")
        proc_id = int(raw_proc_id) if raw_proc_id is not None else None

        parsed_local_devs = parse_local_device_ids(_pick(jax_local_device_ids, "jax_local_device_ids"))
        local_devs: Optional[List[int]] = list(parsed_local_devs) if parsed_local_devs is not None else None

        parsed_peers: List[Tuple[str, int]] = list(parse_peer_addrs(_pick(spmd_peer_addrs, "spmd_peer_addrs")))

        raw_topo = _pick(slice_topology, "slice_topology")
        topo = str(raw_topo).strip() if raw_topo is not None and str(raw_topo).strip() else None

        raw_mh = _pick(multihost_spmd, "multihost_spmd")
        mh = parse_bool_flag(raw_mh, default=(num_procs is not None and num_procs > 1))

        raw_timeout = _pick(spmd_coordinator_timeout_s, "spmd_coordinator_timeout_s")
        coord_timeout = float(raw_timeout) if raw_timeout is not None and raw_timeout != "" else None

        return cls(
            python_path=resolve_worker_python(python_path or cfg_str(None, "worker_python")),
            host=host or cfg_str(None, "worker_host") or DEFAULT_WORKER_HOST,
            port=int(port if port is not None else cfg_int(None, "worker_port", DEFAULT_WORKER_PORT)),
            bind=bind or cfg_str(None, "worker_bind") or DEFAULT_WORKER_BIND,
            runner=resolved_runner,
            log_dir=resolve_log_dir(log_dir),
            pythonpath=pythonpath if pythonpath is not None else cfg_str(None, "worker_pythonpath"),
            cwd=cwd or cfg_str(None, "worker_cwd"),
            extra_env=dict(extra_env) if extra_env is not None else {},
            device_indices=list(device_indices) if device_indices is not None else None,
            jax_coordinator_address=coord,
            jax_num_processes=num_procs,
            jax_process_id=proc_id,
            jax_local_device_ids=local_devs,
            spmd_peer_addrs=parsed_peers,
            slice_topology=topo,
            multihost_spmd=mh,
            spmd_coordinator_timeout_s=coord_timeout,
        )

    @property
    def log_path(self) -> str:
        return os.path.join(self.log_dir or tempfile.gettempdir(), f"tpu_worker_{self.port}.log")

    @property
    def address(self) -> Tuple[str, int]:
        return (self.host, self.port)

    def build_argv(self) -> List[str]:
        argv = [
            self.python_path,
            "-m",
            "rtp_llm.tpu.worker.server",
            "--host",
            self.bind,
            "--port",
            str(self.port),
        ]
        if self.runner:
            argv += ["--runner", self.runner]
        if self.jax_coordinator_address is not None:
            argv += ["--jax-coordinator-address", str(self.jax_coordinator_address)]
        if self.jax_num_processes is not None:
            argv += ["--jax-num-processes", str(int(self.jax_num_processes))]
        if self.jax_process_id is not None:
            argv += ["--jax-process-id", str(int(self.jax_process_id))]
        if self.jax_local_device_ids is not None:
            argv += ["--jax-local-device-ids", ",".join(str(int(d)) for d in self.jax_local_device_ids)]
        argv += list(self.extra_args)
        return argv

    def build_child_env(self, page_size: int) -> Dict[str, str]:
        env = {k: v for k, v in os.environ.items() if k not in _RETIRED_CHILD_ENV_KEYS}
        env["TPU_PAGE_SIZE"] = str(page_size)
        if self.pythonpath:
            env["PYTHONPATH"] = self.pythonpath
        env.update(self.extra_env)
        return env


@dataclass
class TpuWorkerHandle:
    host: str
    port: int
    pid: Optional[int]
    log_path: str
    spawned: bool
    health: Optional[Dict[str, Any]] = None
    init_result: Optional[Dict[str, Any]] = None

    @property
    def address(self) -> Tuple[str, int]:
        return (self.host, self.port)


_default_popen = lambda argv, env, **kw: subprocess.Popen(argv, env=env, **kw)
_default_client_factory = lambda h, p, t: WorkerClient(h, p, timeout=t)
_PR_SET_PDEATHSIG = 1


def _make_pdeathsig_preexec(parent_pid: int) -> Optional[Callable[[], None]]:
    """Build a Linux PR_SET_PDEATHSIG(SIGTERM) preexec_fn closing the fork->prctl race."""
    if not sys.platform.startswith("linux"):
        return None
    try:
        import ctypes
        libc = ctypes.CDLL(None)
        prctl_fn = libc.prctl
        prctl_fn.argtypes = (ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong)
        prctl_fn.restype = ctypes.c_int
    except Exception:  # noqa: BLE001
        return None
    sig = int(signal.SIGTERM)

    def _preexec() -> None:
        try:
            prctl_fn(_PR_SET_PDEATHSIG, sig, 0, 0, 0)
        except OSError:
            return
        if os.getppid() != parent_pid:
            try:
                os.kill(os.getpid(), sig)
            except OSError:
                pass
            os._exit(128 + sig)

    return _preexec


def _close_quietly(client: Any) -> None:
    try:
        client.close()
    except Exception:  # noqa: BLE001
        pass


def _default_version_runner(python_path: str) -> str:
    res = subprocess.run([python_path, "-c", "import sys; print('%d.%d' % sys.version_info[:2])"], capture_output=True, text=True, timeout=30)
    if res.returncode != 0:
        raise TpuSpawnError(f"worker python version check failed: {python_path} (rc={res.returncode}, stderr={res.stderr.strip()[:500]})")
    return res.stdout.strip()


class TpuWorkerSpawner:
    """TPU worker subprocess lifecycle manager (spawn -> health -> init -> stop)."""

    def __init__(
        self, spec: Optional[TpuWorkerSpec] = None, *,
        health_timeout_s: Optional[float] = None, health_poll_s: Optional[float] = None,
        init_timeout_s: Optional[float] = None, stop_timeout_s: Optional[float] = None,
        dev_lock_path: Optional[str] = None, dev_lock_wait_s: Optional[float] = None,
        dev_lock_fd: Optional[int] = None, check_python_version: Optional[bool] = None,
        expected_python: Tuple[int, int] = (3, 12), libtpu_lockfile: Optional[str] = None,
        popen_factory: Callable[..., subprocess.Popen] = _default_popen,
        client_factory: Callable[[str, int, float], Any] = _default_client_factory,
        version_runner: Callable[[str], str] = _default_version_runner,
        clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.spec = spec or TpuWorkerSpec.from_config()
        self.health_timeout_s = health_timeout_s if health_timeout_s is not None else cfg_float(None, "worker_health_timeout_s", DEFAULT_HEALTH_TIMEOUT_S)
        self.health_poll_s = health_poll_s if health_poll_s is not None else DEFAULT_HEALTH_POLL_S
        self.init_timeout_s = init_timeout_s if init_timeout_s is not None else cfg_float(None, "worker_init_timeout_s", DEFAULT_INIT_TIMEOUT_S)
        self.stop_timeout_s = stop_timeout_s if stop_timeout_s is not None else DEFAULT_STOP_TIMEOUT_S
        self.dev_lock_path = dev_lock_path if dev_lock_path is not None else cfg_str(None, "dev_lock")
        self.dev_lock_wait_s = dev_lock_wait_s if dev_lock_wait_s is not None else cfg_float(None, "dev_lock_wait_s", 600.0)
        self.dev_lock_fd = dev_lock_fd if dev_lock_fd is not None else cfg_int(None, "dev_lock_fd", -1)
        self.check_python_version = check_python_version if check_python_version is not None else cfg_bool(None, "worker_py_version_check", True)
        self.expected_python, self.libtpu_lockfile = expected_python, (libtpu_lockfile if libtpu_lockfile is not None else DEFAULT_LIBTPU_LOCKFILE)
        self._popen_factory, self._client_factory, self._version_runner, self._clock, self._sleep = popen_factory, client_factory, version_runner, clock, sleep
        self._proc: Optional[subprocess.Popen] = None
        self._lock_fd = self._adopted_lock_fd = None
        self._handle: Optional[TpuWorkerHandle] = None
        self._stopped = self._worker_identity_confirmed = False

    @property
    def log_path(self) -> str: return self.spec.log_path
    @property
    def handle(self) -> Optional[TpuWorkerHandle]: return self._handle
    @property
    def worker_pid(self) -> Optional[int]: return self._proc.pid if self._proc is not None else (self._handle.pid if (self._handle is not None and type(self._handle.pid) is int) else None)

    def _check_python(self) -> None:
        if self.check_python_version and (v := self._version_runner(self.spec.python_path)) != (exp := "%d.%d" % self.expected_python):
            raise TpuSpawnError(f"worker python version {v} != expected {exp}: {self.spec.python_path}")

    def _acquire_dev_lock(self) -> None:
        if int(self.dev_lock_fd) >= 0:
            self._adopt_inherited_dev_lock(int(self.dev_lock_fd))
            return
        if not self.dev_lock_path:
            return
        fd, deadline = os.open(self.dev_lock_path, os.O_RDWR | os.O_CREAT, 0o644), self._clock() + self.dev_lock_wait_s
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                self._lock_fd = fd
                return
            except OSError:
                if self._clock() >= deadline:
                    os.close(fd)
                    raise TpuSpawnError(f"TPU device lock {self.dev_lock_path} busy after {self.dev_lock_wait_s}s")
                self._sleep(0.5)

    def _adopt_inherited_dev_lock(self, fd: int) -> None:
        if fd <= 2:
            raise TpuSpawnError(f"dev_lock_fd={fd} must be > 2 (0/1/2 are standard streams)")
        try:
            st_fd = os.fstat(fd)
        except OSError as exc:
            raise TpuSpawnError(f"dev_lock_fd={fd} fstat failed: {exc}") from exc
        if self.dev_lock_path:
            try:
                st_p = os.stat(self.dev_lock_path)
            except OSError as exc:
                raise TpuSpawnError(f"failed to stat dev_lock={self.dev_lock_path} for fd={fd}: {exc}") from exc
            if (st_fd.st_dev, st_fd.st_ino) != (st_p.st_dev, st_p.st_ino):
                raise TpuSpawnError(f"dev_lock_fd={fd} does not match dev_lock={self.dev_lock_path}")
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise TpuSpawnError(f"flock failed on inherited dev_lock_fd={fd}: {exc}") from exc
        self._adopted_lock_fd = fd

    def spawn_process(self, page_size: int) -> subprocess.Popen:
        if self._proc is None:
            argv, env = self.spec.build_argv(), self.spec.build_child_env(page_size)
            popen_kw: Dict[str, Any] = {"cwd": self.spec.cwd, "close_fds": True}
            if (preexec := _make_pdeathsig_preexec(os.getpid())) is not None:
                popen_kw["preexec_fn"] = preexec
            with open(self.spec.log_path, "ab") as log_fh:
                self._proc = self._popen_factory(argv, env=env, stdout=log_fh, stderr=log_fh, **popen_kw)
            LOGGER.info("TPU worker spawned pid=%s log=%s argv=%s", self.worker_pid, self.spec.log_path, argv)
        return self._proc

    @staticmethod
    def build_init_config(model_path: str, page_size: int, num_blocks: int, device_index: int, decode_jit: bool, kv_pool: Optional[Dict[str, Any]], extra: Optional[Dict[str, Any]], decode_buckets: Optional[List[int]] = None) -> Dict[str, Any]:
        cfg: Dict[str, Any] = {"model_path": model_path, "num_blocks": num_blocks, "page_size": page_size, "device_index": device_index, "decode_jit": decode_jit}
        if decode_buckets is not None:
            cfg["decode_buckets"] = list(decode_buckets)
        if kv_pool is not None:
            cfg["kv_pool"] = kv_pool
        if extra:
            cfg.update(extra)
        if resolve_sync_debug(cfg):
            cfg["sync_debug"] = True
            cfg["async_max_in_flight"] = 1
            cfg["async_token_subst"] = False
            LOGGER.warning(
                "%s sync_debug=True enabled via typed TPUConfig: forcing async_max_in_flight=1, async_token_subst=False",
                protocol.SYNC_DEBUG_LOG_PREFIX,
            )
        return cfg

    def wait_health(self) -> Dict[str, Any]:
        deadline, last_err = self._clock() + self.health_timeout_s, None
        while (rem := deadline - self._clock()) > 0:
            if self._proc is not None and self._proc.poll() is not None:
                raise TpuSpawnError(f"worker exited before healthy (rc={self._proc.returncode}); log tail:\n" + read_log_tail(self.spec.log_path))
            client = self._client_factory(self.spec.host, self.spec.port, min(self.health_timeout_s, max(0.1, rem)))
            try:
                health = client.health()
            except Exception as exc:  # noqa: BLE001
                last_err, health = exc, None
            finally:
                _close_quietly(client)
            if health is not None:
                if self._proc is not None and (type(hpid := (health["pid"] if "pid" in health else None) if type(health) is dict else None) is not int or hpid != self._proc.pid):
                    raise TpuSpawnError(f"worker identity mismatch on {self.spec.host}:{self.spec.port}: health pid={hpid!r} != spawned pid={self._proc.pid}")
                return health
            self._sleep(self.health_poll_s)
        raise TpuSpawnError(f"worker {self.spec.host}:{self.spec.port} unhealthy after {self.health_timeout_s}s (last error: {last_err}); log tail:\n" + read_log_tail(self.spec.log_path))

    def bootstrap_init(self, config: Dict[str, Any]) -> Dict[str, Any]:
        client = self._client_factory(self.spec.host, self.spec.port, self.init_timeout_s)
        try:
            result = client.init(config, timeout=self.init_timeout_s)
        finally:
            _close_quietly(client)
        if self._proc is not None and self._proc.poll() is not None:
            raise TpuSpawnError(f"worker exited after init reply (rc={self._proc.returncode}); log tail:\n" + read_log_tail(self.spec.log_path))
        self._worker_identity_confirmed = True
        return result

    def stop(self) -> None:
        if self._stopped:
            return
        self._stopped, proc, self._proc = True, self._proc, None
        if proc is not None:
            for op in (proc.terminate, proc.kill):
                if proc.poll() is None:
                    try:
                        op()
                    except OSError:
                        pass
                try:
                    proc.wait(timeout=self.stop_timeout_s)
                    break
                except subprocess.TimeoutExpired:
                    pass
            if self.libtpu_lockfile and proc.poll() is not None and self._worker_identity_confirmed:
                try:
                    os.remove(self.libtpu_lockfile)
                except OSError:
                    pass
        if self._lock_fd is not None:
            for op in (lambda fd: fcntl.flock(fd, fcntl.LOCK_UN), os.close):
                try:
                    op(self._lock_fd)
                except OSError:
                    pass
            self._lock_fd = None
        self._adopted_lock_fd = None

    def __enter__(self) -> "TpuWorkerSpawner": return self
    def __exit__(self, *a: Any) -> bool:
        self.stop()
        return False

    def ensure_worker(self, model_path: str, *, page_size: Optional[int] = None, num_blocks: Optional[int] = None, device_index: int = 0, decode_jit: Optional[bool] = None, decode_buckets: Optional[List[int]] = None, kv_pool: Optional[Dict[str, Any]] = None, extra_init_config: Optional[Dict[str, Any]] = None) -> TpuWorkerHandle:
        if self._handle is not None:
            return self._handle
        if self._stopped:
            raise TpuSpawnError("spawner already stopped and cannot be reused")
        if not model_path:
            raise TpuSpawnError("model_path is empty; worker init cannot load weights")
        page = resolve_page_size(page_size)
        blocks = resolve_num_blocks(num_blocks if num_blocks is not None else cfg_value(None, "num_blocks"))
        jit = resolve_decode_jit(decode_jit if decode_jit is not None else cfg_value(None, "decode_jit"))
        buckets = resolve_decode_buckets(decode_buckets if decode_buckets is not None else cfg_value(None, "decode_buckets"))
        try:
            self._check_python()
            self._acquire_dev_lock()
            self.spawn_process(page_size=page)
            health = self.wait_health()
            init_res = self.bootstrap_init(self.build_init_config(model_path, page, blocks, device_index, jit, kv_pool, merge_jit_cache_init_config(extra_init_config), decode_buckets=buckets))
        except TpuSpawnError:
            self.stop()
            raise
        except Exception as exc:
            self.stop()
            raise TpuSpawnError(f"worker bootstrap failed: {exc}") from exc
        except BaseException:
            self.stop()
            raise
        self._handle = TpuWorkerHandle(self.spec.host, self.spec.port, self.worker_pid, self.spec.log_path, True, health, init_res)
        _STATE.addr = (self.spec.host, int(self.spec.port))
        os.environ["TPU_PAGE_SIZE"] = str(page)
        LOGGER.info("TPU worker ready %s:%d (pid=%s, page_size=%d, num_blocks=%d)", self.spec.host, self.spec.port, self.worker_pid, page, blocks)
        return self._handle


def ensure_worker(model_path: str, *, page_size: Optional[int] = None, num_blocks: Optional[int] = None, device_index: int = 0, decode_jit: Optional[bool] = None, decode_buckets: Optional[List[int]] = None, kv_pool: Optional[Dict[str, Any]] = None, extra_init_config: Optional[Dict[str, Any]] = None, spawner: Optional[TpuWorkerSpawner] = None, model_type: Optional[str] = None, runner: Optional[str] = None) -> TpuWorkerHandle:
    if not spawn_enabled():
        host, port = cfg_str(None, "worker_host") or DEFAULT_WORKER_HOST, cfg_int(None, "worker_port", DEFAULT_WORKER_PORT)
        return TpuWorkerHandle(host=host, port=port, pid=None, log_path="", spawned=False)
    if _STATE.active is not None and _STATE.active.handle is not None:
        return _STATE.active.handle
    if spawner is None:
        init_extra = dict(extra_init_config) if extra_init_config is not None else {}
        pp = int((init_extra["pp_size"] if "pp_size" in init_extra else 1) or 1)
        resolved_runner = resolve_runner_for_model_type(
            model_type, pp_size=pp, extra_init_config=init_extra, runner=runner
        )
        spec = TpuWorkerSpec.from_config(
            runner=resolved_runner, model_type=model_type, extra_init_config=init_extra
        )
        if spec.device_indices is not None:
            init_extra.setdefault("device_indices", list(spec.device_indices))
        if spec.jax_coordinator_address is not None:
            init_extra.setdefault("jax_coordinator_address", spec.jax_coordinator_address)
        if spec.jax_num_processes is not None:
            init_extra.setdefault("jax_num_processes", int(spec.jax_num_processes))
        if spec.jax_process_id is not None:
            init_extra.setdefault("jax_process_id", int(spec.jax_process_id))
        if spec.jax_local_device_ids is not None:
            init_extra.setdefault("jax_local_device_ids", list(spec.jax_local_device_ids))
        if spec.spmd_peer_addrs:
            init_extra.setdefault("spmd_peer_addrs", [[str(h), int(p)] for h, p in spec.spmd_peer_addrs])
        if spec.slice_topology is not None:
            init_extra.setdefault("slice_topology", spec.slice_topology)
        if spec.multihost_spmd:
            init_extra.setdefault("multihost_spmd", True)
        if spec.spmd_coordinator_timeout_s is not None:
            init_extra.setdefault("spmd_coordinator_timeout_s", float(spec.spmd_coordinator_timeout_s))
        spawner = TpuWorkerSpawner(spec)
        if extra_init_config is not None or init_extra:
            extra_init_config = init_extra
    prev, _STATE.active = _STATE.active, spawner
    if not _STATE.atexit_registered:
        atexit.register(shutdown_worker)
        _STATE.atexit_registered = True
    try:
        return spawner.ensure_worker(model_path, page_size=page_size, num_blocks=num_blocks, device_index=device_index, decode_jit=decode_jit, decode_buckets=decode_buckets, kv_pool=kv_pool, extra_init_config=extra_init_config)
    except BaseException:
        _STATE.active = prev
        raise


def wait_worker_ready(host: Optional[str] = None, port: Optional[int] = None, *, timeout_s: Optional[float] = None, poll_s: float = DEFAULT_HEALTH_POLL_S, client_factory: Callable[[str, int, float], Any] = _default_client_factory, clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep) -> Dict[str, Any]:
    rh = host or cfg_str(None, "worker_host") or DEFAULT_WORKER_HOST
    rp = int(port if port is not None else cfg_int(None, "worker_port", DEFAULT_WORKER_PORT))
    budget = float(timeout_s if timeout_s is not None else cfg_float(None, "worker_init_timeout_s", DEFAULT_INIT_TIMEOUT_S))
    client, deadline, last_err = client_factory(rh, rp, min(budget, protocol.METHOD_TIMEOUT_S["state"])), clock() + budget, None
    try:
        while True:
            try:
                info: Optional[Dict[str, Any]] = client.state()
            except Exception as exc:  # noqa: BLE001
                last_err, info = exc, None
            if type(info) is dict and "state" in info and info["state"]:
                return info
            if clock() >= deadline:
                raise TpuSpawnError(f"worker readiness handshake timed out on {rh}:{rp} after {budget}s (last error: {last_err})")
            sleep(poll_s)
    finally:
        _close_quietly(client)


def shutdown_worker() -> None:
    spawner, _STATE.active = _STATE.active, None
    if spawner is not None:
        try:
            spawner.stop()
        except Exception:  # noqa: BLE001
            LOGGER.exception("TPU worker shutdown error (ignored)")
