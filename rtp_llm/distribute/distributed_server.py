import datetime
import ipaddress
import json
import logging
import os
import socket
import time
from dataclasses import dataclass
from datetime import timedelta
from typing import Any, Dict, List, Optional

from torch.distributed import TCPStore

from rtp_llm.config.py_config_modules import (
    COORDINATOR_INFO_PORT_NUM,
    DistributeConfig,
    PyEnvConfigs,
    ServerConfig,
)
from rtp_llm.distribute.worker_info import WorkerInfo
from rtp_llm.ops import NcclCommConfig, ParallelismConfig
from rtp_llm.utils import scr_vip
from rtp_llm.utils.gang_info import GangInfoReader, get_gang_member
from rtp_llm.utils.scr_local_comm import local_comm_enabled, validate_local_members


def _template_loopback_enabled(parallelism_config: ParallelismConfig) -> bool:
    """Select loopback automatically for a single-Pod SCR template."""
    return local_comm_enabled(
        parallelism_config.world_size, parallelism_config.local_world_size
    )


class BackendStopConsensusError(TimeoutError):
    """The store failed before collective-stop safety could be established."""


@dataclass
class WorldInfo:
    members: List[WorkerInfo]
    master: Optional[WorkerInfo]  # None until bootstrap completes
    self: Optional[WorkerInfo]  # None in default-constructed state
    num_nodes: int
    initialized: bool

    def workers(self) -> List[WorkerInfo]:
        if self.master is None:
            return []
        return [member for member in self.members if not member.equals(self.master)]


def _build_nccl_comm_config(ip: str, base_port: int, dp_rank: int) -> NcclCommConfig:
    """Build NcclCommConfig from ip, base_port, dp_rank (same port layout as former NodeCommInfo)."""
    rank_base_port = base_port - dp_rank * COORDINATOR_INFO_PORT_NUM
    return NcclCommConfig(
        nccl_ip=ip,
        tp_nccl_port=rank_base_port - 2,
        dp_tp_nccl_port=base_port - 10,
        ffn_tp_nccl_port=rank_base_port - 5,
    )


def get_world_info(
    server_config: ServerConfig,
    distribute_config: DistributeConfig,
    parallelism_config: ParallelismConfig,
    distributed_server: Optional["DistributedServer"] = None,
) -> WorldInfo:
    """Get world info. When distributed_server is provided (e.g. from backend), returns
    its member world_info; otherwise returns local/single-rank world info."""
    if distributed_server is not None:
        return distributed_server.get_world_info(
            server_config, distribute_config, parallelism_config
        )

    if parallelism_config.world_size == 1:
        ip = server_config.ip or socket.gethostbyname(socket.gethostname())
        self_info = WorkerInfo(
            ip=ip,
            local_rank=parallelism_config.local_rank,
            world_rank=parallelism_config.world_rank,
            name="",
            server_port=server_config.start_port,
            worker_info_port_num=server_config.worker_info_port_num,
            remote_server_port=distribute_config.remote_server_port,
        )
        return WorldInfo(
            members=[self_info],
            self=self_info,
            master=self_info,
            num_nodes=1,
            initialized=True,
        )

    return get_local_world_info(
        server_config,
        distribute_config,
        parallelism_config,
    )


def get_dp_addrs_from_world_info(
    world_info: WorldInfo, parallelism_config: ParallelismConfig
) -> list[str]:
    """RPC addresses for DP fan-out: one per DP group (tp_rank==0 per group), or a
    single serving rank when FFN disaggregate is enabled.

    Pure function over WorldInfo / ParallelismConfig — shared by FrontendWorker and
    any other caller that needs to address the backend model_rpc servers (e.g.
    DashScApp building its own BackendRPCServerVisitor).
    """
    ffn_disaggregate_config = parallelism_config.ffn_disaggregate_config
    logging.info(
        f"frontend worker ffn_disaggregate_config: {ffn_disaggregate_config.to_string()}"
    )
    if ffn_disaggregate_config.enable_ffn_disaggregate:
        serving_ranks = (
            ffn_disaggregate_config.attention_tp_size
            * ffn_disaggregate_config.attention_dp_size
        )
        members = world_info.members[:serving_ranks]
        logging.info(
            f"FFN disaggregate enabled, limiting addresses to {serving_ranks} serving ranks: {members}"
        )
    else:
        members = [
            member
            for member in world_info.members
            if (member.world_rank % parallelism_config.tp_size) == 0
        ]

    if local_comm_enabled(
        parallelism_config.world_size,
        parallelism_config.local_world_size,
        world_info.num_nodes,
    ):
        validate_local_members(world_info, parallelism_config)
        addresses = [f"127.0.0.1:{member.rpc_server_port}" for member in members]
    else:
        addresses = [f"{member.ip}:{member.rpc_server_port}" for member in members]
    logging.info(
        f"[world_rank: {parallelism_config.world_rank}] "
        f"using addresses from world_info: {addresses}"
    )
    return addresses


def get_local_world_info(
    server_config: ServerConfig,
    distribute_config: DistributeConfig,
    parallelism_config: ParallelismConfig,
) -> WorldInfo:
    ip = server_config.ip or socket.gethostbyname(socket.gethostname())
    multi_node_scr = scr_vip.enabled(parallelism_config)
    if multi_node_scr:
        ip = scr_vip.internal_ip(
            parallelism_config, ip, GangInfoReader.from_config(distribute_config)
        )
    self_info = WorkerInfo(
        ip=ip,
        local_rank=parallelism_config.local_rank,
        world_rank=parallelism_config.world_rank,
        name="",
        server_port=server_config.start_port,
        worker_info_port_num=server_config.worker_info_port_num,
        remote_server_port=distribute_config.remote_server_port,
    )
    num_nodes = (
        parallelism_config.world_size + parallelism_config.local_world_size - 1
    ) // parallelism_config.local_world_size
    all_members: List[WorkerInfo] = []
    logging.info(
        f"get_local_world_info world_size: {parallelism_config.world_size}, local_world_size: {parallelism_config.local_world_size}"
    )
    for local_rank in range(parallelism_config.local_world_size):
        logging.info(
            f"get_local_world_info local_world_size: {parallelism_config.local_world_size} local_rank: {local_rank}"
        )
        rank = (
            parallelism_config.world_rank
            // parallelism_config.local_world_size
            * parallelism_config.local_world_size
            + local_rank
        )
        new_member = WorkerInfo(
            ip=ip if multi_node_scr else socket.gethostbyname(socket.gethostname()),
            local_rank=local_rank,
            world_rank=rank,
            name=f"{distribute_config.zone_name}_rank_{rank}_{local_rank}",
            server_port=server_config.start_port,
            worker_info_port_num=server_config.worker_info_port_num,
            remote_server_port=distribute_config.remote_server_port,
        )
        all_members.append(new_member)

    return WorldInfo(
        members=all_members,
        self=self_info,
        master=None,
        num_nodes=num_nodes,
        initialized=True,
    )


def get_frontend_world_info(
    server_config: ServerConfig,
    distribute_config: DistributeConfig,
    parallelism_config: ParallelismConfig,
) -> WorldInfo:
    """Resolve only the TP leaders needed by this frontend's local workers.

    A TP group can span nodes, leaving a frontend with no local TP leader.
    Read the leaders' actual ports from the backend registry. A separated
    frontend with this layout must use its backend's master address. The
    temporary store is not retained for SCR.
    """
    current = get_world_info(server_config, distribute_config, parallelism_config)
    pc = parallelism_config
    if not scr_vip.enabled(pc) or pc.ffn_disaggregate_config.enable_ffn_disaggregate:
        return current
    present = {member.world_rank for member in current.members}
    leaders = {rank // pc.tp_size * pc.tp_size for rank in present}
    missing = sorted(leaders - present)
    if not missing:
        return current
    # Match backend registration's total budget. The communication timeout
    # controls each attempt, so a late leader can still register and be found.
    budget = distribute_config.gang_timeout_min * 60
    attempt_timeout = 3
    if distribute_config.dist_comm_timeout is not None:
        attempt_timeout = min(attempt_timeout, distribute_config.dist_comm_timeout)
    deadline = time.monotonic() + budget
    members = list(current.members)
    # Resolve the topology first so an invalid master configuration is reported
    # directly. The registry can take longer to start and announce its leaders.
    master_ip, master_port = get_master(distribute_config, pc)
    while missing:
        try:
            timeout = timedelta(
                seconds=max(0.001, min(attempt_timeout, deadline - time.monotonic()))
            )
            store = TCPStore(
                host_name=master_ip,
                port=int(master_port or server_config.start_port) - 1,
                is_master=False,
                wait_for_workers=False,
                timeout=timeout,
            )
            for rank in missing[:]:
                address = store.get(
                    DistributedServer.REGISTRY_RANK_ADDRESS_KEY + str(rank)
                ).decode("utf-8")
                ip, port = split_ip_port(address)
                if not ip or not 0 < port < 65535:
                    raise ValueError(
                        f"Invalid registered TP leader address for rank {rank}: {address!r}"
                    )
                members.append(
                    WorkerInfo(
                        ip=ip,
                        local_rank=rank % pc.local_world_size,
                        world_rank=rank,
                        name=f"rank_{rank}",
                        server_port=port,
                        worker_info_port_num=0,
                        remote_server_port=distribute_config.remote_server_port,
                    )
                )
                missing.remove(rank)
        except (OSError, RuntimeError) as exc:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RuntimeError(
                    f"Timed out discovering frontend TP leaders {missing}"
                ) from exc
            time.sleep(min(remaining, distribute_config.gang_sleep_time))
    return WorldInfo(
        members, current.master, current.self, current.num_nodes, current.initialized
    )


class DistributedServer(object):
    """Registry key prefix for rank address in TCPStore."""

    REGISTRY_RANK_ADDRESS_KEY = "registry_rank_address_"
    BACKEND_SHUTDOWN_KEY = "backend_shutdown_"
    BACKEND_SHUTDOWN_DECISION_KEY = "backend_shutdown_decision_"
    BACKEND_SHUTDOWN_REQUEST_KEY = "backend_shutdown_requested"
    BACKEND_SHUTDOWN_STEP_KEY = "backend_shutdown_step_rank_"
    BACKEND_SHUTDOWN_TARGET_KEY = "backend_shutdown_target_step"
    BACKEND_SHUTDOWN_STEP_ACK_KEY = "backend_shutdown_step_armed_rank_"
    BACKEND_SHUTDOWN_STEP_CANCEL_KEY = "backend_shutdown_step_cancelled_rank_"
    BACKEND_SHUTDOWN_STEP_DECISION_KEY = "backend_shutdown_step_decision"

    def __init__(
        self,
        py_env_configs: PyEnvConfigs,
        rank: int = -1,
        world_size: int = -1,
        wait_for_workers=True,
    ):
        server_config = py_env_configs.server_config
        distribute_config = py_env_configs.distribute_config
        pc = py_env_configs.parallelism_config
        ip = server_config.ip or socket.gethostbyname(socket.gethostname())
        if scr_vip.enabled(pc):
            ip = scr_vip.internal_ip(
                pc, ip, GangInfoReader.from_config(distribute_config)
            )
            scr_vip.configure_network(pc)
        self.worker_info = WorkerInfo(
            ip=ip,
            local_rank=pc.local_rank,
            world_rank=pc.world_rank,
            name="",
            server_port=server_config.start_port,
            worker_info_port_num=server_config.worker_info_port_num,
            remote_server_port=distribute_config.remote_server_port,
        )
        logging.info(
            f"init DistributedServer, rank: {pc.world_rank},  size: {pc.world_size}"
        )
        self._world_info = WorldInfo(
            members=[],
            master=None,
            self=self.worker_info,
            num_nodes=(
                (pc.world_size + pc.local_world_size - 1) // pc.local_world_size
                if pc.world_size > 1
                else -1
            ),
            initialized=False,
        )

        if rank == -1:
            rank = pc.world_rank
        if world_size == -1:
            world_size = pc.world_size
        self.rank = rank
        self.world_size = world_size

        if pc.world_size == 1:
            logging.info("world_size == 1, do not start distributed_server")
            self.master_server_port = server_config.start_port
            self._nccl_comm_config = _build_nccl_comm_config(
                self.worker_info.ip, server_config.start_port, pc.dp_rank
            )
            return

        self._initialized = True
        self.py_env_configs = py_env_configs

        self.master_ip, master_server_port = get_master(
            self.py_env_configs.distribute_config,
            self.py_env_configs.parallelism_config,
        )
        if master_server_port == "":
            self.master_server_port = py_env_configs.server_config.start_port
        else:
            self.master_server_port = int(master_server_port)

        if _template_loopback_enabled(pc):
            self.master_ip = "127.0.0.1"

        self._nccl_comm_config = _build_nccl_comm_config(
            self.master_ip,
            self.master_server_port,
            pc.dp_rank,
        )

        logging.info(
            f"{pc} init tcpstore " f"{self.master_ip}:{self.master_server_port - 1}"
        )

        init_process_timeout = py_env_configs.distribute_config.dist_comm_timeout
        if init_process_timeout is not None:
            init_process_timeout = timedelta(seconds=init_process_timeout)
        store = TCPStore(
            host_name=self._nccl_comm_config.nccl_ip,
            port=self.master_server_port - 1,
            world_size=world_size,
            is_master=(rank == 0),
            wait_for_workers=wait_for_workers,
            timeout=init_process_timeout,
        )
        logging.info(f"{pc} init tcpstore done")
        self.store = store

    def get_world_info(
        self,
        server_config: ServerConfig,
        distribute_config: DistributeConfig,
        parallelism_config: ParallelismConfig,
    ) -> WorldInfo:
        """Return this server's world_info (filled after start/bootstrap)."""
        if parallelism_config.world_size == 1:
            return WorldInfo(
                members=[self.worker_info],
                self=self.worker_info,
                master=self.worker_info,
                num_nodes=1,
                initialized=True,
            )
        return self._world_info

    def get_nccl_comm_config(self) -> NcclCommConfig:
        """Return the NCCL communication config (ip and ports)."""
        return self._nccl_comm_config

    def get_nccl_init_port(self) -> int:
        """Return the port used for torch.distributed init (base_port - 11)."""
        return self.master_server_port - 11

    def safe_store_set(self, key: str, value: str) -> None:
        if not isinstance(value, str):
            raise TypeError("Value must be a string for safe serialization")

        try:
            self.store.set(key, value)
            logging.debug(f"Set key '{key}' successfully")
        except RuntimeError as e:
            logging.error(f"Failed to set key '{key}': {e}")
            raise
        except Exception as e:
            logging.error(f"Unexpected error when setting key '{key}': {e}")
            raise

    def safe_store_get(self, key: str, encoding: str = "utf-8") -> str:
        try:
            value_bytes = self.store.get(key)  # 阻塞直到 key 出现或超时
            try:
                value_str = value_bytes.decode(encoding)
                return value_str
            except UnicodeDecodeError as e:
                logging.error(f"Failed to decode value for key '{key}': {e}")
                return ""
        except RuntimeError as e:
            # 通常是 timeout 或 connection error
            logging.error(f"Failed to get key '{key}': {e}")
            return ""
        except Exception as e:
            logging.error(f"Unexpected error when getting key '{key}': {e}")
            return ""

    def wait_for_backend_shutdown(self, timeout: float, phase: str) -> None:
        """Rendezvous every backend rank at one shutdown phase."""
        if self.world_size <= 1:
            return
        rank_key_prefix = self.BACKEND_SHUTDOWN_KEY + phase + "_rank_"
        decision_key = self.BACKEND_SHUTDOWN_DECISION_KEY + phase
        self.store.set(rank_key_prefix + str(self.rank), "ready")
        keys = [rank_key_prefix + str(rank) for rank in range(self.world_size)]
        deadline = time.monotonic() + timeout
        while True:
            if self.store.check([decision_key]):
                decision = self.store.get(decision_key).decode("utf-8")
                if decision == "success":
                    return
                raise TimeoutError(
                    f"backend shutdown rendezvous {phase} aborted by a peer rank"
                )
            if self.store.check(keys):
                self.store.compare_set(decision_key, "", "success")
                continue
            if time.monotonic() >= deadline:
                # TCPStore.wait() times out independently on each caller. A
                # shared abort key gives every surviving rank the equivalent of
                # multiprocessing.BrokenBarrierError within one polling period.
                decision = self.store.compare_set(
                    decision_key, "", f"abort:{self.rank}"
                ).decode("utf-8")
                if decision == "success":
                    return
                raise TimeoutError(
                    f"backend shutdown rendezvous {phase} timed out on rank {self.rank}"
                )
            time.sleep(0.1)

    def request_backend_shutdown(self) -> None:
        """Publish a job-wide shutdown request for peer nodes/ranks."""
        if self.world_size > 1:
            self.store.set(self.BACKEND_SHUTDOWN_REQUEST_KEY, str(self.rank))

    def choose_backend_stop_step(
        self, timeout: float, local_step: int, arm_stop, cancel_armed_stop
    ) -> int:
        """Atomically commit one future MTP stop step across all ranks."""
        if self.world_size <= 1:
            return -1
        step_keys = [
            self.BACKEND_SHUTDOWN_STEP_KEY + str(rank)
            for rank in range(self.world_size)
        ]
        armed_keys = [
            self.BACKEND_SHUTDOWN_STEP_ACK_KEY + str(rank)
            for rank in range(self.world_size)
        ]
        cancelled_keys = [
            self.BACKEND_SHUTDOWN_STEP_CANCEL_KEY + str(rank)
            for rank in range(self.world_size)
        ]
        deadline = time.monotonic() + timeout
        step_published = False
        armed_target = None
        armed_ack_published = False

        def abort_and_wait(message: str) -> None:
            nonlocal armed_target
            decision = self.store.compare_set(
                self.BACKEND_SHUTDOWN_STEP_DECISION_KEY,
                "",
                f"abort:{self.rank}",
            ).decode("utf-8")
            if decision == "success":
                raise BackendStopConsensusError(
                    "stop-step success became visible after this rank failed to arm"
                )
            if armed_target is not None and armed_target >= 0:
                cancel_armed_stop()
            armed_target = None
            self.store.set(
                self.BACKEND_SHUTDOWN_STEP_CANCEL_KEY + str(self.rank), "ready"
            )
            cancel_deadline = time.monotonic() + timeout
            while not self.store.check(cancelled_keys):
                if time.monotonic() >= cancel_deadline:
                    raise BackendStopConsensusError(
                        f"{message}; cancellation rendezvous timed out"
                    )
                time.sleep(0.1)
            raise TimeoutError(message)

        while True:
            try:
                if not step_published:
                    self.store.set(
                        self.BACKEND_SHUTDOWN_STEP_KEY + str(self.rank),
                        str(local_step),
                    )
                    step_published = True
                if self.store.check([self.BACKEND_SHUTDOWN_STEP_DECISION_KEY]):
                    decision = self.store.get(
                        self.BACKEND_SHUTDOWN_STEP_DECISION_KEY
                    ).decode("utf-8")
                    if decision == "success":
                        return int(
                            self.store.get(self.BACKEND_SHUTDOWN_TARGET_KEY).decode(
                                "utf-8"
                            )
                        )
                    abort_and_wait("backend stop-step selection aborted by a peer rank")

                if self.store.check(step_keys):
                    # Snapshots lag by at most 63 steps. The arm handshake below
                    # rejects a target that is no longer future, so the margin
                    # does not need a per-step atomic on the runtime hot path.
                    steps = [
                        int(self.store.get(key).decode("utf-8")) for key in step_keys
                    ]
                    candidate = (
                        -1 if any(step < 0 for step in steps) else max(steps) + 256
                    )
                    chosen = self.store.compare_set(
                        self.BACKEND_SHUTDOWN_TARGET_KEY, "", str(candidate)
                    ).decode("utf-8")
                    target_step = int(chosen or candidate)
                    if armed_target is None:
                        armed_target = target_step
                        try:
                            if target_step >= 0:
                                arm_stop(target_step)
                        except Exception:
                            abort_and_wait("backend stop-step arming failed")
                    if not armed_ack_published:
                        self.store.set(
                            self.BACKEND_SHUTDOWN_STEP_ACK_KEY + str(self.rank),
                            str(target_step),
                        )
                        armed_ack_published = True

                    if self.store.check(armed_keys):
                        armed_steps = [
                            int(self.store.get(key).decode("utf-8"))
                            for key in armed_keys
                        ]
                        decision_value = (
                            "success"
                            if all(step == target_step for step in armed_steps)
                            else f"abort:{self.rank}"
                        )
                        decision = self.store.compare_set(
                            self.BACKEND_SHUTDOWN_STEP_DECISION_KEY,
                            "",
                            decision_value,
                        ).decode("utf-8")
                        if decision == "success":
                            return target_step
                        abort_and_wait(
                            "backend stop-step selection aborted by a peer rank"
                        )

                    # Once armed, do not publish a unilateral timeout abort: the
                    # target is already installed and a peer may be about to
                    # publish the last armed key. Keep resolving the shared
                    # decision to preserve collective safety.
                if time.monotonic() >= deadline:
                    decision = self.store.compare_set(
                        self.BACKEND_SHUTDOWN_STEP_DECISION_KEY,
                        "",
                        f"abort:{self.rank}",
                    ).decode("utf-8")
                    if decision == "success":
                        return int(
                            self.store.get(self.BACKEND_SHUTDOWN_TARGET_KEY).decode(
                                "utf-8"
                            )
                        )
                    abort_and_wait("backend stop-step consensus timed out")
                time.sleep(0.1)
            except TimeoutError:
                raise
            except Exception:
                if time.monotonic() >= deadline:
                    try:
                        decision = self.store.compare_set(
                            self.BACKEND_SHUTDOWN_STEP_DECISION_KEY,
                            "",
                            f"abort:{self.rank}",
                        ).decode("utf-8")
                        if decision.startswith("abort:"):
                            abort_and_wait(
                                "backend stop-step store unavailable during consensus"
                            )
                    except TimeoutError:
                        raise
                    except Exception as abort_error:
                        # Without a readable shared decision/cancel rendezvous,
                        # forcing this rank down could race an armed peer.
                        raise BackendStopConsensusError(
                            "backend stop-step store unavailable after consensus timeout"
                        ) from abort_error
                # A local read/CAS error must not make this rank choose force-stop
                # while a peer may have committed success. Keep resolving the
                # shared decision; a persistent store partition sacrifices
                # shutdown liveness rather than collective safety.
                logging.exception(
                    "backend stop-step store operation failed; retrying shared decision"
                )
                time.sleep(0.1)

    def is_backend_shutdown_requested(self) -> bool:
        """Return whether any rank has published a job-wide shutdown request."""
        return self.world_size > 1 and self.store.check(
            [self.BACKEND_SHUTDOWN_REQUEST_KEY]
        )

    def regist(self) -> None:
        key = self.REGISTRY_RANK_ADDRESS_KEY + str(self.rank)
        ip = "127.0.0.1" if _template_loopback_enabled(self.py_env_configs.parallelism_config) else self.worker_info.ip
        self.safe_store_set(
            key, f"{ip}:{self.worker_info.server_port}"
        )

    def bootstrap(self) -> None:
        timeout_minutes = self.py_env_configs.distribute_config.gang_timeout_min
        sleep_time = self.py_env_configs.distribute_config.gang_sleep_time

        start_time = datetime.datetime.now()
        retry_time = 0
        while True:
            self.regist()
            members_address: Dict[int, str] = {}

            for i in range(self.world_size):
                key = self.REGISTRY_RANK_ADDRESS_KEY + str(i)
                address = self.safe_store_get(key)
                if not address:
                    logging.info(
                        "get regist members failed, address is empty, "
                        f"key {key}, retry_time {retry_time}, "
                        f"start_time {start_time}"
                    )
                    continue
                members_address[i] = address
                logging.info(f"get rank {i} address: {address}")

            if len(members_address) == self.world_size:
                for i in range(self.world_size):
                    rank = i
                    ip, server_port = split_ip_port(members_address[i])
                    if ip == "":
                        raise Exception(
                            f"rank {rank} error address: {members_address[i]}"
                        )
                    local_rank = (
                        rank % self.py_env_configs.parallelism_config.local_world_size
                    )
                    # server_port from address is already the base port for this worker
                    new_member = WorkerInfo(
                        ip=ip,
                        local_rank=local_rank,
                        world_rank=rank,
                        name=f"{self.py_env_configs.distribute_config.zone_name}_rank_{rank}_{local_rank}",
                        server_port=server_port,
                        worker_info_port_num=0,
                        remote_server_port=self.py_env_configs.distribute_config.remote_server_port,
                    )
                    self._world_info.members.append(new_member)
                    if rank == 0:
                        self._world_info.master = new_member
                self._world_info.initialized = True
                setattr(self._world_info, "bootstrap", True)
                return

            cur_time = datetime.datetime.now()
            if cur_time - start_time > datetime.timedelta(minutes=timeout_minutes):
                raise Exception(
                    "regist members failed, timeout "
                    f"{timeout_minutes} minutes, retry_time {retry_time}, "
                    f"start_time {start_time}"
                )

            retry_time += 1
            time.sleep(sleep_time)

    def start(self, py_env_configs: PyEnvConfigs) -> None:
        pc = py_env_configs.parallelism_config
        logging.info(
            f"DistributedServer start, rank: {pc.world_rank},  size: {pc.world_size}"
        )
        if pc.world_size == 1:
            return
        self.bootstrap()

        master_url = (
            f"tcp://{self._nccl_comm_config.nccl_ip}:{self.master_server_port - 1}"
        )
        logging.info(
            f"DistributedServer bootstrap done, rank: {pc.world_rank},  size: {pc.world_size}, master {master_url}"
        )
        logging.info(
            f"DistributedServer started, rank: {pc.world_rank},  size: {pc.world_size}, master {master_url}"
        )


def get_ip(leader_address: str) -> str:
    try:
        ipaddress.ip_address(leader_address)
        return leader_address
    except Exception:
        return socket.gethostbyname(leader_address)


def split_ip_port(addr: str):
    addr = addr.strip()
    if not addr:
        return "", 0

    if ":" not in addr:
        logging.warning(f"error address: {addr}")
        return "", 0

    ip, port_str = addr.rsplit(":", 1)
    if not ip:
        logging.warning(f"error address: {addr}")
        return "", 0

    if not port_str.isdigit():
        logging.warning(f"error address: {addr}")
        return "", 0

    port = int(port_str)
    return ip, port


def get_master(
    distribute_config: DistributeConfig,
    parallelism_config: ParallelismConfig,
) -> (str, str):
    port = ""
    if scr_vip.enabled(parallelism_config):
        gang_info = GangInfoReader.from_config(distribute_config)
        nodes = scr_vip.topology(parallelism_config, gang_info)
        address, port = get_master_from_json(gang_info.read())
        if address != nodes[0]:
            raise RuntimeError("SCR master changed after validating C2 gang info")
        return address, port
    if parallelism_config.local_world_size < parallelism_config.world_size:
        # from config file
        if distribute_config.distribute_config_file:
            address, port = get_master_from_file(distribute_config)
            logging.info(
                f"get master address from distribute_config_file {address} {distribute_config.distribute_config_file}"
            )
        # for distributed test
        elif distribute_config.gang_config_string:
            address, port = get_master_from_test_env(
                distribute_config.gang_config_string
            )
            logging.info(
                f"get master address from GANG_CONFIG_STRING {address} {distribute_config.gang_config_string}"
            )
        # for lws
        elif distribute_config.leader_address:
            address = distribute_config.leader_address
            logging.info(f"get master address from LEADER_ADDRESS {address}")
        # from c2 annotation
        else:
            address, port = get_master_from_c2(distribute_config)
    else:
        # 单机/特殊分布式场景，这里原先逻辑没有 else 分支，保持空值或自行约定
        address = socket.gethostbyname(socket.gethostname())
        logging.info(f"no other workers, leader is self: {address}")

    return get_ip(address), port


def get_master_from_json(gang_info_json: Dict[str, Any]) -> (str, str):
    info = get_gang_member(gang_info_json, 0)
    if info is None:
        return "", ""
    port = info.get("port", 0)
    return info["ip"], str(port) if port else ""


def get_master_from_test_env(env_str: str) -> (str, str):
    for member_str in env_str.split(";"):
        member_info: Dict[str, str] = {}
        for item in member_str.split(","):
            key, value = item.split(":")
            member_info[key] = value

        if member_info.get("name", "").endswith("part0"):
            return member_info["ip"], member_info.get("port", "")
    return "", ""


def get_master_from_file(distribute_config) -> (str, str):
    file = distribute_config.distribute_config_file
    with open(file, "r") as reader:
        config_json = json.loads(reader.read())
    return get_master_from_json(config_json)


def get_master_from_c2(distribute_config) -> (str, str):
    file_name = distribute_config.gang_annocation_path
    if not os.path.exists(file_name):
        raise Exception(f"not found file: {file_name}")
    with open(file_name, "r") as reader:
        content = reader.read()
    infos = [x for x in content.split("\n") if "app.c2.io/biz-detail-ganginfo" in x]
    if len(infos) != 1:
        raise Exception("ganginfo length is not equal to 1, " f"actual: {infos}")
    gang_info = infos[0].replace("\\", "")
    logging.info(f"gang info: {gang_info[gang_info.index('=') + 2: -1]}")
    gang_info_json = json.loads(gang_info[gang_info.index("=") + 2 : -1])
    logging.info(f"gang info json: {gang_info_json}")
    return get_master_from_json(gang_info_json)


"""
test env example:
name:smoke_part0,ip:127.0.0.1,port:13045;name:smoke_part1,ip:127.0.0.1,port:12053
"""


def members_from_test_env(env_str: str) -> List[WorkerInfo]:
    members: List[WorkerInfo] = []
    for member_str in env_str.split(";"):
        member_info = {}
        for item in member_str.split(","):
            key, value = item.split(":")
            member_info[key] = value
        port = int(member_info["port"])
        members.append(
            WorkerInfo(
                ip=member_info["ip"],
                local_rank=0,
                world_rank=0,
                name=member_info["name"],
                server_port=port,
                worker_info_port_num=0,
                remote_server_port=port,
            )
        )
    masters = [member for member in members if member.name.endswith("part0")]
    if len(masters) != 1:
        raise Exception(f"gang master should contains 1 but got {len(masters)}")
    sorted_members = sorted(members, key=lambda x: x.name)
    if masters[0].name != sorted_members[0].name:
        raise Exception(
            f"gang master should be the first one but got {sorted_members[0].name}"
        )
    return sorted_members
