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
from rtp_llm.utils.gang_info import GangInfoReader, get_gang_member
from rtp_llm.utils.scr import network
from rtp_llm.utils.scr.network import local_comm_enabled, validate_local_members


def _template_loopback_enabled(parallelism_config: ParallelismConfig) -> bool:
    """Select loopback automatically for a single-Pod SCR template."""
    return local_comm_enabled(
        parallelism_config.world_size, parallelism_config.local_world_size
    )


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


def get_global_world_info_from_store(
    server_config: ServerConfig,
    distribute_config: DistributeConfig,
    parallelism_config: ParallelismConfig,
    timeout_seconds: int = 3,
) -> Optional[WorldInfo]:
    """Read global backend rank membership from the distributed bootstrap store.

    This is used by instance-level coordinators such as the frontend sleep
    coordinator. The coordinator must not register itself as a backend rank; it
    only connects as a TCPStore client and reads the rank addresses published by
    backend ``DistributedServer.bootstrap``.
    """
    if parallelism_config.world_size == 1:
        return get_world_info(server_config, distribute_config, parallelism_config)

    try:
        master_ip, master_server_port = get_master(
            distribute_config, parallelism_config
        )
    except Exception as e:
        logging.warning("failed to resolve master for global world_info store: %s", e)
        return None
    if not master_ip:
        logging.warning("failed to resolve master ip for global world_info store")
        return None
    if master_server_port == "":
        master_server_port = server_config.start_port
    try:
        store_port = int(master_server_port) - 1
    except (TypeError, ValueError):
        logging.warning(
            "invalid master port for global world_info store: %s", master_server_port
        )
        return None

    try:
        store = TCPStore(
            host_name=master_ip,
            port=store_port,
            world_size=None,
            is_master=False,
            timeout=timedelta(seconds=timeout_seconds),
            wait_for_workers=False,
        )
    except Exception as e:
        logging.warning(
            "failed to connect distributed store for global world_info: %s:%s, error: %s",
            master_ip,
            store_port,
            e,
        )
        return None

    keys = [
        DistributedServer.REGISTRY_RANK_ADDRESS_KEY + str(rank)
        for rank in range(parallelism_config.world_size)
    ]
    try:
        store.wait(keys)
    except Exception as e:
        logging.warning(
            "failed to wait backend rank addresses from distributed store, keys=%s, error=%s",
            keys,
            e,
        )
        return None

    members: List[WorkerInfo] = []
    master: Optional[WorkerInfo] = None
    for rank, key in enumerate(keys):
        try:
            address_bytes = store.get(key)
            address = address_bytes.decode("utf-8")
        except Exception as e:
            logging.warning(
                "failed to read backend rank address from distributed store, key=%s, error=%s",
                key,
                e,
            )
            return None
        ip, server_port = split_ip_port(address)
        if ip == "":
            logging.warning(
                "invalid backend rank address from distributed store: %s", address
            )
            return None
        local_rank = rank % parallelism_config.local_world_size
        member = WorkerInfo(
            ip=ip,
            local_rank=local_rank,
            world_rank=rank,
            name=f"{distribute_config.zone_name}_rank_{rank}_{local_rank}",
            server_port=server_port,
            worker_info_port_num=0,
            remote_server_port=distribute_config.remote_server_port,
        )
        members.append(member)
        if rank == 0:
            master = member

    world_info = WorldInfo(
        members=members,
        self=None,
        master=master,
        num_nodes=(
            parallelism_config.world_size + parallelism_config.local_world_size - 1
        )
        // parallelism_config.local_world_size,
        initialized=True,
    )
    logging.info(
        "loaded global world_info from distributed store: %s",
        [f"{member.ip}:{member.rpc_server_port}" for member in members],
    )
    return world_info


def get_global_tcp_store(
    server_config: ServerConfig,
    distribute_config: DistributeConfig,
    parallelism_config: ParallelismConfig,
    timeout_seconds: int = 3,
) -> Optional[Any]:
    """Connect to the instance TCPStore without registering as a backend rank."""
    try:
        if parallelism_config.world_size == 1:
            master_ip = server_config.ip or socket.gethostbyname(socket.gethostname())
            master_server_port = server_config.start_port
        else:
            master_ip, master_server_port = get_master(
                distribute_config, parallelism_config
            )
            if master_server_port == "":
                master_server_port = server_config.start_port
        if not master_ip:
            raise ValueError("master ip is empty")
        store_port = int(master_server_port) - 1
        return TCPStore(
            host_name=master_ip,
            port=store_port,
            world_size=None,
            is_master=False,
            timeout=timedelta(seconds=timeout_seconds),
            wait_for_workers=False,
        )
    except Exception as e:
        logging.warning("failed to connect instance TCPStore: %s", e)
        return None


def get_local_world_info(
    server_config: ServerConfig,
    distribute_config: DistributeConfig,
    parallelism_config: ParallelismConfig,
) -> WorldInfo:
    ip = network.internal_ip(
        parallelism_config,
        server_config.ip or socket.gethostbyname(socket.gethostname()),
        GangInfoReader.from_config(distribute_config),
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
            ip=ip,
            local_rank=local_rank,
            world_rank=rank,
            name=f"{distribute_config.zone_name}_rank_{rank}_{local_rank}",
            server_port=server_config.start_port,
            worker_info_port_num=server_config.worker_info_port_num,
            remote_server_port=distribute_config.remote_server_port,
        )
        all_members.append(new_member)

    result = WorldInfo(
        members=all_members,
        self=self_info,
        master=None,
        num_nodes=num_nodes,
        initialized=True,
    )
    return result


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
    present = {member.world_rank for member in current.members}
    leaders = dict.fromkeys(
        member.world_rank // pc.tp_size * pc.tp_size for member in current.members
    )
    missing = [rank for rank in leaders if rank not in present]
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
        self.gang_info = GangInfoReader.from_config(distribute_config)
        ip = network.internal_ip(
            pc,
            server_config.ip or socket.gethostbyname(socket.gethostname()),
            self.gang_info,
        )
        # internal_ip has validated the platform network before transports open.
        network.configure_network(pc)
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
        self.py_env_configs = py_env_configs
        self.rank = pc.world_rank if rank == -1 else rank
        self.world_size = pc.world_size if world_size == -1 else world_size
        self._initialized = True

        if pc.world_size == 1:
            logging.info("world_size == 1, start TCPStore for instance coordination")
            self.master_server_port = server_config.start_port
            self._nccl_comm_config = _build_nccl_comm_config(
                self.worker_info.ip, server_config.start_port, pc.dp_rank
            )
            self.store = TCPStore(
                host_name=self.worker_info.ip,
                port=self.master_server_port - 1,
                world_size=None,
                is_master=True,
                wait_for_workers=False,
                timeout=timedelta(seconds=distribute_config.dist_comm_timeout or 300),
            )
            return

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
            world_size=self.world_size,
            is_master=(self.rank == 0),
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

    def regist(self) -> None:
        key = self.REGISTRY_RANK_ADDRESS_KEY + str(self.rank)
        ip = (
            "127.0.0.1"
            if _template_loopback_enabled(self.py_env_configs.parallelism_config)
            else self.worker_info.ip
        )
        self.safe_store_set(key, f"{ip}:{self.worker_info.server_port}")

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
    if network.enabled(parallelism_config):
        nodes = network.topology(
            parallelism_config,
            GangInfoReader.from_config(distribute_config),
        )
        address, port = get_master_from_c2(distribute_config)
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
    if info is not None:
        port = info.get("port", 0)
        port_str = str(port) if port else ""
        return info["ip"], port_str
    return "", ""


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
    gang_info_json = GangInfoReader.from_config(distribute_config).read()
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
