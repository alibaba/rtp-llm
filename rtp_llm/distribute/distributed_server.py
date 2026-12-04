import ipaddress
import json
import logging
import os
import socket
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import timedelta
from typing import Any, Dict, Iterator, List, Optional

from torch.distributed import TCPStore
from torch.distributed.elastic.utils.store import get_all

from rtp_llm.config.py_config_modules import (
    DistributeConfig,
    PyEnvConfigs,
    ServerConfig,
)
from rtp_llm.distribute.worker_info import HostInfo, WorkerInfo
from rtp_llm.distribute.worker_info import WorldInfo as HostWorldInfo
from rtp_llm.models_py.distributed.rank_layout import RankLayout
from rtp_llm.ops import ParallelismConfig
from rtp_llm.utils.gang_info import GangInfoReader, get_gang_member
from rtp_llm.utils.scr import network
from rtp_llm.utils.scr.network import local_comm_enabled, validate_local_members
from rtp_llm.utils.util import split_ip_port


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
        return [
            member
            for member in self.members
            if member.world_rank != self.master.world_rank
        ]


def get_dp_addrs_from_world_info(
    world_info: WorldInfo, parallelism_config: ParallelismConfig
) -> list[str]:
    """Select TP=0, PP=0 serving RPC addresses from the supplied members only.

    Missing serving ranks are not discovered or replaced with remote ranks.
    """
    layout = RankLayout.from_parallelism_config(parallelism_config)
    members = [
        member
        for member in world_info.members
        if (coord := layout.coord_of(member.world_rank)).tp == 0 and coord.pp == 0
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


def get_dp_rpc_addresses(py_env_configs: PyEnvConfigs) -> list[str]:
    """Select serving backends from the frontend's local world info."""
    pc = py_env_configs.parallelism_config
    world_info = get_local_world_info(
        py_env_configs.server_config, py_env_configs.distribute_config, pc
    )
    return get_dp_addrs_from_world_info(world_info, pc)


def get_local_workers(configs: PyEnvConfigs) -> list[WorkerInfo]:
    return get_local_world_info(
        configs.server_config, configs.distribute_config, configs.parallelism_config
    ).members


def get_local_world_info(
    server_config: ServerConfig,
    distribute_config: DistributeConfig,
    parallelism_config: ParallelismConfig,
) -> WorldInfo:
    pc = parallelism_config
    host_index = pc.world_rank // pc.local_world_size
    world = distribute_config.world_info
    if world is None:
        ip = network.internal_ip(
            pc,
            server_config.ip or socket.gethostbyname(socket.gethostname()),
            GangInfoReader.from_config(distribute_config),
        )
        host = HostInfo(
            f"{ip}:{server_config.start_port}", server_config.worker_info_port_num
        )
        num_nodes = (pc.world_size + pc.local_world_size - 1) // pc.local_world_size
    else:
        host = world.hosts[host_index]
        num_nodes = len(world.hosts)
    members = host.workers(pc, distribute_config, host_index)
    return WorldInfo(
        members,
        members[0] if pc.world_size == 1 else None,
        members[pc.world_rank % pc.local_world_size],
        num_nodes,
        True,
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
    current = get_local_world_info(server_config, distribute_config, parallelism_config)
    pc = parallelism_config
    present = {member.world_rank for member in current.members}
    layout = RankLayout.from_parallelism_config(pc)
    leaders = dict.fromkeys(
        member.world_rank // pc.tp_size * pc.tp_size
        for member in current.members
        if layout.coord_of(member.world_rank).pp == 0
    )
    missing = [rank for rank in leaders if rank not in present]
    if not missing:
        return current
    world = distribute_config.world_info
    if world is not None:
        members = list(current.members)
        for rank in missing:
            host_index, local_rank = divmod(rank, pc.local_world_size)
            members.append(
                world.hosts[host_index].workers(pc, distribute_config, host_index)[
                    local_rank
                ]
            )
        return WorldInfo(members, current.master, current.self, current.num_nodes, True)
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


class DistributedServer:
    """Own the TCPStore rendezvous in the host launcher, before workers exist."""

    REGISTRY_RANK_ADDRESS_KEY = "registry_rank_address_"

    def __init__(self, py_env_configs: PyEnvConfigs):
        self.py_env_configs = py_env_configs
        pc = py_env_configs.parallelism_config
        self.rank = pc.world_rank
        self.world_size = pc.world_size
        self.local_world_size = pc.local_world_size
        if (
            self.local_world_size <= 0
            or self.world_size <= 0
            or (self.world_size > 1 and self.world_size % self.local_world_size)
        ):
            raise ValueError(
                f"Invalid host layout: WORLD_SIZE={self.world_size}, LOCAL_WORLD_SIZE={self.local_world_size}"
            )
        if not 0 <= self.rank < self.world_size or self.rank % self.local_world_size:
            raise ValueError(
                f"WORLD_RANK={self.rank} must identify the first rank on this host"
            )
        self.host_index = self.rank // self.local_world_size

        sc = py_env_configs.server_config
        local_ip = network.internal_ip(
            pc,
            sc.ip or socket.gethostbyname(socket.gethostname()),
            GangInfoReader.from_config(py_env_configs.distribute_config),
        )
        network.configure_network(pc)
        self.local_host = HostInfo(
            f"{local_ip}:{sc.start_port}", sc.worker_info_port_num
        )
        # Indexed by the original host_index before selection.
        self.hosts: tuple[HostInfo, ...] = ()
        self.master_ip = local_ip
        self.master_base_port = sc.start_port
        self.store: Optional[TCPStore] = None

    @contextmanager
    def rendezvous(self) -> Iterator["DistributedServer"]:
        """Keep the startup store alive through the last host exchange."""
        try:
            self.start()
            yield self
        finally:
            self.store = None

    @property
    def world_info(self) -> HostWorldInfo:
        return HostWorldInfo(self.hosts, (self.master_ip, self.master_base_port))

    def start(self) -> None:
        dc = self.py_env_configs.distribute_config
        if self.world_size > 1:
            self.master_ip, port = get_master(
                dc, self.py_env_configs.parallelism_config
            )
            if port:
                self.master_base_port = int(port)
        if local_comm_enabled(self.world_size, self.local_world_size):
            self.master_ip = "127.0.0.1"
        if self.world_size == 1 or self.world_size == self.local_world_size:
            self.hosts = (self.local_host,)
            return
        self.store = TCPStore(
            self.master_ip,
            self.master_base_port - 1,
            world_size=self.world_size // self.local_world_size,
            is_master=self.rank == 0,
            wait_for_workers=True,
            timeout=timedelta(minutes=dc.gang_timeout_min),
        )
        self.bootstrap()

    def regist(self) -> None:
        """Register this host once, using the master's original gang dimensions."""
        layout = [self.world_size, self.local_world_size]
        if (
            self.host_index
            and layout != json.loads(self.store.get("startup_host/0"))["layout"]
        ):
            raise ValueError(
                f"Host rank {self.rank} layout {layout} disagrees with the original master"
            )
        self.store.set(
            f"startup_host/{self.host_index}",
            json.dumps(
                {
                    "layout": layout,
                    "address": self.local_host.address,
                    "worker_info_port_num": self.local_host.worker_info_port_num,
                }
            ),
        )

    def bootstrap(self) -> None:
        self.regist()
        host_count = self.world_size // self.local_world_size
        records = get_all(self.store, self.host_index, "startup_host/", host_count)
        self.hosts = tuple(
            HostInfo(record["address"], record["worker_info_port_num"])
            for record in map(json.loads, records)
        )
        logging.info(
            "DistributedServer bootstrap complete: host=%d hosts=%s",
            self.host_index,
            self.hosts,
        )


def get_ip(leader_address: str) -> str:
    try:
        ipaddress.ip_address(leader_address)
        return leader_address
    except Exception:
        return socket.gethostbyname(leader_address)


def get_master(
    distribute_config: DistributeConfig,
    parallelism_config: ParallelismConfig,
) -> tuple[str, str]:
    if distribute_config.world_info is not None:
        ip, port = distribute_config.world_info.collective_master
        return ip, str(port)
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
        port = info["port"] if "port" in info else 0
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
