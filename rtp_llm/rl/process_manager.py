"""Per-node native RTP-LLM process supervisor (flat, single-incarnation, no inheritance)."""

from __future__ import annotations

import asyncio
import atexit
import csv
from dataclasses import asdict, dataclass, field
import http.client
import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import time
from typing import Mapping, Optional, Sequence

import psutil

from rtp_llm.rl.env import build_native_environment, default_launcher_path
from rtp_llm.rl.topology import BackendTopology, canonical_uuid

# CLI flags owned by NodeProcessManager/launch_native.sh; callers may not
# shadow them through LaunchConfig.extra_args.
_MANAGED_CLI_FLAGS = frozenset(
    {
        "--model_type",
        "--checkpoint_path",
        "--start_port",
        "--worker_info_port_num",
        "--world_size",
        "--local_world_size",
        "--world_rank",
        "--tp_size",
        "--dp_size",
        "--ep_size",
        "--enable_return_routed_experts",
        "--enable_rl_vmm_sleep",
        "--rl_mode",
        "--rl_run_id",
        "--rl_manifest_dir",
    }
)


def _validate_extra_args(extra_args: Sequence[str]) -> None:
    for arg in extra_args:
        flag = str(arg).partition("=")[0]
        if flag in _MANAGED_CLI_FLAGS:
            raise ValueError(
                f"LaunchConfig.extra_args cannot override managed flag {flag!r}; "
                "configure it through BackendTopology or LaunchConfig instead"
            )


@dataclass(frozen=True)
class LaunchConfig:
    model_path: str
    model_type: str
    rtp_python: Optional[str] = None
    launcher_path: Optional[str] = None
    enable_return_routed_experts: bool = False
    vmm_sleep_level: int = 0
    startup_timeout_s: float = 5400.0
    extra_args: tuple[str, ...] = ()
    extra_env: dict[str, str] = field(default_factory=dict)
    log_dir: Optional[str] = None


@dataclass(frozen=True)
class ProcessIdentity:
    incarnation: str
    replica_id: int
    node_index: int
    owner_hostname: str
    owner_ip: str
    pid: int
    create_time: float
    pgid: int
    owned_world_ranks: tuple[int, ...]
    started_unix: float

    def to_dict(self) -> dict:
        return asdict(self)


def check_http_health(host: str, port: int, world_rank: int, timeout: float = 2.0) -> dict:
    """Verify a native rank's HTTP /health endpoint returns 200."""
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        conn.request("GET", "/health")
        response = conn.getresponse()
        response.read(65536)
        if response.status != 200:
            raise RuntimeError(
                f"RTP world_rank {world_rank} HTTP /health returned {response.status} on {host}:{port}"
            )
        return {"world_rank": world_rank, "url": f"http://{host}:{port}/health", "status": 200}
    finally:
        conn.close()


def query_gpu_inventory() -> dict:
    """Query local physical GPU indices and UUIDs via nvidia-smi."""
    devices = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid,memory.total,memory.used",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    return {
        "hostname": socket.gethostname(),
        "devices": [
            {
                "index": int(a),
                "uuid": b.strip(),
                "total_mib": int(c),
                "used_mib": int(d),
            }
            for a, b, c, d in csv.reader(devices.splitlines())
        ],
    }


def _is_process_alive(process: psutil.Process) -> bool:
    try:
        return process.is_running() and process.status() not in (
            psutil.STATUS_ZOMBIE,
            psutil.STATUS_DEAD,
        )
    except (psutil.NoSuchProcess, psutil.ZombieProcess):
        return False


class NodeProcessManager:
    """Owns one node's native RTP-LLM process tree for a single incarnation.

    Deliberately stateless across restarts: never mutates ``os.environ`` and
    never copies manifests to shared directories. Returns verified in-memory
    manifests to ``RlEngineClient``.
    """

    def __init__(
        self,
        topology: Mapping | BackendTopology,
        node_index: int,
        launch_config: LaunchConfig | Mapping,
    ):
        self.topology = (
            topology if isinstance(topology, BackendTopology) else BackendTopology.from_dict(topology)
        )
        self.node_index = int(node_index)
        self.node = self.topology.node_groups[self.node_index]
        self.members = tuple(
            m for m in self.topology.members if m.node_index == self.node_index
        )
        self.launch_config = (
            launch_config
            if isinstance(launch_config, LaunchConfig)
            else LaunchConfig(**launch_config)
        )
        self._process: Optional[subprocess.Popen] = None
        self._log_file = None
        self._identity: Optional[ProcessIdentity] = None
        self._owned_pids: dict[int, float] = {}
        self._cleanup_receipt: Optional[dict] = None
        self._manifest_dir: Optional[Path] = None
        atexit.register(self._terminate_sync)

    async def ipc_manifest_dir(self) -> Optional[str]:
        """Per-incarnation directory holding this node's refit and IPC manifests.

        Besides ``rank-<world_rank>.json`` it receives ``ple_host.json`` and, for
        MXFP4 MegaMoE models, ``frozen_moe.rank-<world_rank>.json`` (see
        ``rtp_llm.model_loader.rl_ipc_manifest``). None before ``start()``.
        """
        return None if self._manifest_dir is None else str(self._manifest_dir)

    async def identity(self) -> dict:
        return {
            "pid": os.getpid(),
            "create_time": psutil.Process().create_time(),
            "hostname": socket.gethostname(),
            "host": self.node["host"],
            "replica_id": self.topology.replica_id,
            "node_index": self.node_index,
            "world_ranks": list(self.node["world_ranks"]),
            "incarnation": self._identity.incarnation if self._identity else None,
        }

    def _capture_process_tree(self) -> None:
        for pid, created in list(self._owned_pids.items()):
            try:
                proc = psutil.Process(pid)
                if proc.create_time() != created:
                    continue
                for child in proc.children(recursive=True):
                    self._owned_pids[child.pid] = child.create_time()
            except (psutil.NoSuchProcess, psutil.ZombieProcess):
                continue

    def _probe_ports_free(self) -> None:
        local_world = len(self.node["world_ranks"])
        end_port = self.topology.start_port + local_world * self.topology.rank_port_stride + 12
        for port in range(self.topology.start_port, end_port):
            with socket.socket() as probe:
                probe.bind((self.node["host"], port))

    def _terminate_sync(self, expected_incarnation: Optional[str] = None) -> dict:
        if self._identity is None:
            if expected_incarnation is not None:
                return {
                    "process_tree_terminated": False,
                    "incarnation_mismatch": True,
                    "expected_incarnation": expected_incarnation,
                    "actual_incarnation": None,
                    "node_index": self.node_index,
                }
            return {
                "process_tree_terminated": True,
                "incarnation": None,
                "node_index": self.node_index,
                "owned_pids": [],
                "already_stopped": True,
            }
        if (
            expected_incarnation is not None
            and self._identity.incarnation != expected_incarnation
        ):
            return {
                "process_tree_terminated": False,
                "incarnation_mismatch": True,
                "expected_incarnation": expected_incarnation,
                "actual_incarnation": self._identity.incarnation,
                "node_index": self.node_index,
            }
        if self._cleanup_receipt is not None:
            return dict(self._cleanup_receipt)
        if self._process is None:
            raise RuntimeError("supervisor has process identity without subprocess handle")

        identity = self._identity
        if self._process.pid != identity.pid:
            raise RuntimeError("launcher PID differs from captured process identity")

        self._capture_process_tree()
        try:
            leader = psutil.Process(identity.pid)
            if leader.create_time() != identity.create_time:
                raise RuntimeError("leader PID was reused; refusing to signal unrelated process")
            if _is_process_alive(leader) and os.getpgid(leader.pid) != identity.pgid:
                raise RuntimeError("leader process group changed; refusing unverified termination")
        except (psutil.NoSuchProcess, psutil.ZombieProcess, ProcessLookupError):
            pass

        targets: list[psutil.Process] = []
        for pid, created in self._owned_pids.items():
            try:
                proc = psutil.Process(pid)
                if proc.create_time() == created and _is_process_alive(proc):
                    targets.append(proc)
            except (psutil.NoSuchProcess, psutil.ZombieProcess):
                continue

        for proc in targets:
            try:
                proc.terminate()
            except psutil.NoSuchProcess:
                pass
        exited, alive = psutil.wait_procs(targets, timeout=20)
        for proc in alive:
            try:
                proc.kill()
            except psutil.NoSuchProcess:
                pass
        killed_exited, survivors = psutil.wait_procs(alive, timeout=10)
        survivors = [p.pid for p in survivors if _is_process_alive(p)]
        if survivors:
            raise RuntimeError(f"owned RTP processes did not terminate: {survivors}")

        for observed in exited + killed_exited:
            if (
                observed.pid == self._process.pid
                and getattr(observed, "returncode", None) is not None
            ):
                self._process.returncode = observed.returncode
        self._process.wait(timeout=10)
        if self._log_file is not None:
            self._log_file.close()
            self._log_file = None

        self._cleanup_receipt = {
            "process_tree_terminated": True,
            "incarnation": identity.incarnation,
            "node_index": self.node_index,
            "owner_hostname": identity.owner_hostname,
            "owner_ip": identity.owner_ip,
            "pid": identity.pid,
            "pgid": identity.pgid,
            "create_time": identity.create_time,
            "leader_returncode": self._process.returncode,
            "owned_pids": sorted(self._owned_pids),
            "finished_at_unix": time.time(),
        }
        return dict(self._cleanup_receipt)

    async def start(self, incarnation: str) -> dict:
        if self._process is not None and self._process.poll() is None:
            raise RuntimeError("NodeProcessManager already holds a live incarnation")
        if self._process is not None and self._cleanup_receipt is None:
            await asyncio.to_thread(self._terminate_sync)

        cfg = self.launch_config
        if cfg.vmm_sleep_level not in (0, 2):
            raise ValueError("RTP RL supports resident pause (0) and VMM sleep (2)")

        self._probe_ports_free()

        if cfg.log_dir:
            run_dir = Path(cfg.log_dir) / f"replica-{self.topology.replica_id}-node-{self.node_index:02d}-{incarnation[:8]}"
            run_dir.mkdir(parents=True, exist_ok=True)
        else:
            run_dir = Path(
                tempfile.mkdtemp(
                    prefix=f"rtp_rl_r{self.topology.replica_id}_n{self.node_index}_{incarnation[:8]}_"
                )
            )
        self._manifest_dir = run_dir / "manifests"
        self._manifest_dir.mkdir(parents=True, exist_ok=True)

        extra_env = dict(cfg.extra_env)
        extra_env.setdefault("RTP_MODEL_TYPE", cfg.model_type)
        env = build_native_environment(
            os.environ,
            self.topology,
            self.node_index,
            incarnation,
            model_path=cfg.model_path,
            manifest_dir=str(self._manifest_dir),
            rtp_python=cfg.rtp_python,
            log_path=str(run_dir / "native_logs"),
            extra_env=extra_env,
        )

        launcher = cfg.launcher_path or str(default_launcher_path())
        _validate_extra_args(cfg.extra_args)
        command = ["/bin/bash", launcher]
        if cfg.enable_return_routed_experts:
            command.extend(["--enable_return_routed_experts", "1"])
        if cfg.vmm_sleep_level:
            command.extend(["--enable_rl_vmm_sleep", "1"])
        command.extend(cfg.extra_args)

        self._log_file = (run_dir / "launcher.log").open("wb")
        self._process = subprocess.Popen(
            command,
            env=env,
            stdout=self._log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        leader = psutil.Process(self._process.pid)
        self._identity = ProcessIdentity(
            incarnation=incarnation,
            replica_id=self.topology.replica_id,
            node_index=self.node_index,
            owner_hostname=socket.gethostname(),
            owner_ip=self.node["host"],
            pid=leader.pid,
            create_time=leader.create_time(),
            pgid=os.getpgid(leader.pid),
            owned_world_ranks=tuple(self.node["world_ranks"]),
            started_unix=time.time(),
        )
        self._owned_pids = {leader.pid: leader.create_time()}
        self._cleanup_receipt = None

        deadline = time.monotonic() + float(cfg.startup_timeout_s)
        last_error: Optional[str] = None
        try:
            while time.monotonic() < deadline:
                self._capture_process_tree()
                if self._process.poll() is not None:
                    raise RuntimeError(
                        f"native node {self.node_index} exited with code {self._process.returncode} "
                        f"(log: {run_dir / 'launcher.log'})"
                    )
                try:
                    health = await asyncio.gather(
                        *[
                            asyncio.to_thread(
                                check_http_health,
                                member.host,
                                member.http_health_port,
                                member.world_rank,
                                2.0,
                            )
                            for member in self.members
                        ]
                    )
                    manifests = []
                    for member in self.members:
                        mpath = self._manifest_dir / f"rank-{member.world_rank:05d}.json"
                        record = json.loads(mpath.read_text())
                        if (
                            int(record["world_rank"]) != member.world_rank
                            or int(record["world_size"]) != self.topology.world_size
                            or int(record["tp_rank"]) != member.tp_rank
                            or int(record["dp_rank"]) != member.dp_rank
                        ):
                            raise RuntimeError(
                                f"manifest rank mismatch at world_rank {member.world_rank}"
                            )
                        proc = psutil.Process(int(record["pid"]))
                        if self._owned_pids.get(proc.pid) != proc.create_time() or not _is_process_alive(proc):
                            raise RuntimeError(
                                f"native world_rank {member.world_rank} PID {proc.pid} is not a live owned process"
                            )
                        record.update(
                            owner_hostname=socket.gethostname(),
                            owner_ip=member.host,
                            owner_node_index=self.node_index,
                            incarnation=incarnation,
                        )
                        manifests.append(record)

                    inventory = await asyncio.to_thread(query_gpu_inventory)
                    by_index = {
                        str(row["index"]): canonical_uuid(row["uuid"])
                        for row in inventory["devices"]
                    }
                    expected_uuids = [
                        by_index.get(
                            m.gpu_id,
                            canonical_uuid(m.gpu_id) if m.gpu_id.startswith("GPU-") else "",
                        )
                        for m in self.members
                    ]
                    actual_uuids = [canonical_uuid(row["gpu_uuid"]) for row in manifests]
                    if actual_uuids != expected_uuids:
                        raise RuntimeError(
                            f"node {self.node_index} GPU UUIDs {actual_uuids} != expected {expected_uuids}"
                        )

                    return {
                        "passed": True,
                        "node_index": self.node_index,
                        "incarnation": incarnation,
                        "hostname": socket.gethostname(),
                        "host": self.node["host"],
                        "world_ranks": list(self.node["world_ranks"]),
                        "manifests": manifests,
                        "process_identity": self._identity.to_dict(),
                        "http_health": health,
                        "log_path": str(run_dir / "launcher.log"),
                        "ready_unix": time.time(),
                    }
                except Exception as exc:
                    last_error = repr(exc)
                    await asyncio.sleep(1.0)
            raise TimeoutError(
                f"node {self.node_index} native startup timed out after {cfg.startup_timeout_s}s: {last_error}"
            )
        except BaseException:
            await asyncio.to_thread(self._terminate_sync)
            raise

    async def terminate(self, expected_incarnation: Optional[str] = None) -> dict:
        return await asyncio.to_thread(self._terminate_sync, expected_incarnation)
