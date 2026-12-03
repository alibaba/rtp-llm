"""Pure-CPU topology and manifest contract for an RTP-LLM RL replica.

Every rank in a replica is addressed by its replica-local ``world_rank``
(``0 .. world_size - 1``), never by ``tp_rank``. Cross-node ports are always
derived from the node-local rank index (``local_rank * rank_port_stride``).
"""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

from rtp_llm.distribute.rank_layout import RankLayout
from rtp_llm.distribute.worker_info import WorkerInfo


def canonical_uuid(value: object) -> str:
    return str(uuid.UUID(str(value).removeprefix("GPU-")))


@dataclass(frozen=True)
class RankMember:
    world_rank: int
    dp_rank: int
    tp_rank: int
    ep_rank: int
    host: str
    node_index: int
    local_rank: int
    gpu_id: str
    control_address: str
    http_health_port: int
    is_request_entry: bool

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping) -> "RankMember":
        return cls(
            world_rank=int(data["world_rank"]),
            dp_rank=int(data["dp_rank"]),
            tp_rank=int(data["tp_rank"]),
            ep_rank=int(data["ep_rank"]),
            host=str(data["host"]),
            node_index=int(data["node_index"]),
            local_rank=int(data["local_rank"]),
            gpu_id=str(data["gpu_id"]),
            control_address=str(data["control_address"]),
            http_health_port=int(data["http_health_port"]),
            is_request_entry=bool(data["is_request_entry"]),
        )


@dataclass(frozen=True)
class BackendTopology:
    replica_id: int
    tp_size: int
    gpu_ids: tuple[str, ...]
    start_port: int
    dp_size: int = 1
    ep_size: int = 1
    pp_size: int = 1
    rank_port_stride: int = 9
    host: str = "127.0.0.1"
    rank_hosts: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.replica_id < 0:
            raise ValueError("replica_id must be nonnegative")
        if self.pp_size != 1:
            raise NotImplementedError(
                "PP > 1 is not implemented for RTP-LLM RL replicas"
            )
        if self.tp_size < 1 or self.dp_size < 1:
            raise ValueError("tp_size and dp_size must be positive")
        world_size = self.world_size
        if self.ep_size < 1 or world_size % self.ep_size != 0:
            raise ValueError("ep_size must divide world_size (= tp_size * dp_size)")
        hosts = self.rank_hosts or (self.host,) * world_size
        if len(hosts) != world_size or len(self.gpu_ids) != world_size:
            raise ValueError("one host and GPU ID per replica world rank is required")
        if len(set(zip(hosts, self.gpu_ids))) != world_size:
            raise ValueError("a physical (host, gpu_id) pair cannot serve two ranks")
        groups = self.node_groups
        local_sizes = {len(node["world_ranks"]) for node in groups}
        if len(local_sizes) != 1:
            raise ValueError(
                "native distributed launch requires equal local_world_size on every node"
            )
        local_world = next(iter(local_sizes))
        for node in groups:
            ranks = node["world_ranks"]
            if (
                ranks != list(range(ranks[0], ranks[0] + local_world))
                or ranks[0] % local_world
            ):
                raise ValueError(
                    "node world ranks must form an aligned contiguous block"
                )
        if self.rank_port_stride < 9:
            raise ValueError(
                "rank_port_stride must be at least 9 to reserve native endpoints"
            )
        max_port = self.start_port + local_world * self.rank_port_stride + 11
        if not 1024 <= self.start_port or max_port >= 65536:
            raise ValueError("RTP port block exceeds the usable TCP range")

    @property
    def world_size(self) -> int:
        return self.tp_size * self.dp_size

    @property
    def node_groups(self) -> list[dict]:
        hosts = self.rank_hosts or (self.host,) * self.world_size
        groups: list[dict] = []
        for node_index, host in enumerate(dict.fromkeys(hosts)):
            ranks = [r for r, value in enumerate(hosts) if value == host]
            groups.append(
                {
                    "node_index": node_index,
                    "host": host,
                    "world_ranks": ranks,
                    "gpu_ids": [self.gpu_ids[r] for r in ranks],
                }
            )
        return groups

    @property
    def members(self) -> tuple[RankMember, ...]:
        layout = RankLayout(
            world_size=self.world_size,
            pp_size=self.pp_size,
            dp_size=self.dp_size,
            tp_size=self.tp_size,
        )
        result: list[RankMember] = []
        for node in self.node_groups:
            host = node["host"]
            node_index = node["node_index"]
            for local_rank, world_rank in enumerate(node["world_ranks"]):
                coord = layout.coord_of(world_rank)
                worker = WorkerInfo(
                    ip=host,
                    local_rank=local_rank,
                    world_rank=world_rank,
                    name=f"rl_part{node_index}_rank{world_rank}",
                    server_port=self.start_port,
                    worker_info_port_num=self.rank_port_stride,
                )
                ep_rank = world_rank % self.ep_size
                result.append(
                    RankMember(
                        world_rank=world_rank,
                        dp_rank=coord.dp,
                        tp_rank=coord.tp,
                        ep_rank=ep_rank,
                        host=host,
                        node_index=node_index,
                        local_rank=local_rank,
                        gpu_id=self.gpu_ids[world_rank],
                        control_address=f"{host}:{worker.rpc_server_port}",
                        http_health_port=worker.http_port,
                        is_request_entry=(coord.tp == 0),
                    )
                )
        result.sort(key=lambda m: m.world_rank)
        return tuple(result)

    @property
    def addresses(self) -> list[str]:
        return [m.control_address for m in self.members]

    @property
    def entry_members(self) -> tuple[RankMember, ...]:
        return tuple(m for m in self.members if m.is_request_entry)

    def node_environment(self, node_index: int, incarnation: str) -> dict[str, str]:
        groups = self.node_groups
        node = groups[int(node_index)]
        gang = ";".join(
            f"name:rl_part{i},ip:{group['host']},port:{self.start_port}"
            for i, group in enumerate(groups)
        )
        local_world = str(len(node["world_ranks"]))
        return {
            "CUDA_VISIBLE_DEVICES": ",".join(node["gpu_ids"]),
            "RTP_START_PORT": str(self.start_port),
            "RLLM_RTP_RANK_PORT_STRIDE": str(self.rank_port_stride),
            "RTP_REPLICA_RANK": str(self.replica_id),
            "RTP_TP_SIZE": str(self.tp_size),
            "RTP_DP_SIZE": str(self.dp_size),
            "RTP_EP_SIZE": str(self.ep_size),
            "RTP_WORLD_SIZE": str(self.world_size),
            "RTP_LOCAL_WORLD_SIZE": local_world,
            "LOCAL_WORLD_SIZE": local_world,
            "RTP_WORLD_RANK": str(node["world_ranks"][0]),
            "RTP_LLM_RL_MODE": "1",
            "RTP_LLM_RL_RUN_ID": str(incarnation),
            "GANG_CONFIG_STRING": gang,
        }

    def control_topology_dict(self) -> dict[str, int]:
        return {
            "world_size": self.world_size,
            "tp_size": self.tp_size,
            "dp_size": self.dp_size,
            "ep_size": self.ep_size,
        }

    def to_dict(self) -> dict:
        value = asdict(self)
        value.update(
            schema="rtp-rl-topology-v2",
            world_size=self.world_size,
            control_addresses=self.addresses,
            entry_world_ranks=[m.world_rank for m in self.entry_members],
            node_groups=self.node_groups,
            members=[m.to_dict() for m in self.members],
        )
        return value

    @classmethod
    def from_dict(cls, value: Mapping) -> "BackendTopology":
        replica_id = int(
            value["replica_id"] if "replica_id" in value else value["replica_rank"]
        )
        result = cls(
            replica_id=replica_id,
            tp_size=int(value["tp_size"]),
            dp_size=int(value.get("dp_size", 1)),
            ep_size=int(value.get("ep_size", 1)),
            pp_size=int(value.get("pp_size", 1)),
            gpu_ids=tuple(map(str, value["gpu_ids"])),
            start_port=int(value["start_port"]),
            rank_port_stride=int(value.get("rank_port_stride", 9)),
            host=str(value.get("host", "127.0.0.1")),
            rank_hosts=tuple(map(str, value.get("rank_hosts", ()))),
        )
        if value.get("control_addresses", result.addresses) != result.addresses:
            raise ValueError(
                "recorded control_addresses differ from derived world_rank mapping"
            )
        return result


def replica_rank_layout(
    global_rank: int,
    global_world_size: int,
    tp_size: int,
    dp_size: int = 1,
    pp_size: int = 1,
) -> dict:
    """Map a training worker global_rank into its replica group and local world_rank."""
    if pp_size != 1:
        raise NotImplementedError("PP > 1 is not implemented for RTP-LLM RL replicas")
    replica_world_size = tp_size * dp_size
    if (
        global_world_size < 1
        or replica_world_size < 1
        or global_world_size % replica_world_size != 0
        or not 0 <= global_rank < global_world_size
    ):
        raise ValueError(
            "training ranks must form complete contiguous RTP replica groups"
        )
    replica_id = global_rank // replica_world_size
    replica_world_rank = global_rank % replica_world_size
    return {
        "replica_id": replica_id,
        "replica_world_rank": replica_world_rank,
        "replica_world_size": replica_world_size,
        "dp_rank": replica_world_rank // tp_size,
        "tp_rank": replica_world_rank % tp_size,
        "tp_size": tp_size,
        "dp_size": dp_size,
        "replica_count": global_world_size // replica_world_size,
        "group_ranks": list(
            range(
                replica_id * replica_world_size, (replica_id + 1) * replica_world_size
            )
        ),
    }


def _read_safetensors_header(path: Path) -> dict[str, Any]:
    with path.open("rb") as handle:
        size_bytes = handle.read(8)
        if len(size_bytes) != 8:
            raise ValueError(f"truncated safetensors header length in {path}")
        header_len = int.from_bytes(size_bytes, "little")
        header_bytes = handle.read(header_len)
        if len(header_bytes) != header_len:
            raise ValueError(f"truncated safetensors header payload in {path}")
    return json.loads(header_bytes)


def checkpoint_source_names(checkpoint_dir: Path) -> Optional[set[str]]:
    """Return all HF parameter names from a sharded index or single model.safetensors."""
    root = Path(checkpoint_dir)
    index_path = root / "model.safetensors.index.json"
    if index_path.is_file():
        return set(json.loads(index_path.read_text())["weight_map"])
    single_path = root / "model.safetensors"
    if single_path.is_file():
        header = _read_safetensors_header(single_path)
        return {k for k in header if k != "__metadata__"}
    return None


def checkpoint_source_dtypes(checkpoint_dir: Path, names: set[str]) -> dict[str, str]:
    """Read canonical on-disk safetensors dtypes (e.g. 'BF16', 'F32') for names."""
    root = Path(checkpoint_dir)
    index_path = root / "model.safetensors.index.json"
    dtypes: dict[str, str] = {}
    if index_path.is_file():
        weight_map = json.loads(index_path.read_text())["weight_map"]
        for shard in sorted({weight_map[n] for n in names if n in weight_map}):
            header = _read_safetensors_header(root / shard)
            for key, meta in header.items():
                if key in names and weight_map.get(key) == shard:
                    dtypes[key] = meta["dtype"]
        return dtypes
    single_path = root / "model.safetensors"
    if single_path.is_file():
        header = _read_safetensors_header(single_path)
        for key, meta in header.items():
            if key in names and key != "__metadata__":
                dtypes[key] = meta["dtype"]
        return dtypes
    raise FileNotFoundError(
        f"checkpoint lacks both model.safetensors.index.json and model.safetensors: {root}"
    )


def validate_manifests(
    manifests: Sequence[Mapping],
    topology: BackendTopology,
    incarnation: str,
) -> tuple[dict[int, dict], set[str], list[int]]:
    """Validate all replica world-rank manifests and extract required HF names & entry ranks."""
    by_rank: dict[int, dict] = {}
    expected_members = {m.world_rank: m for m in topology.members}
    for raw in manifests:
        record = dict(raw)
        wr = int(record["world_rank"])
        if wr in by_rank:
            raise ValueError(f"duplicate manifest for replica world_rank {wr}")
        by_rank[wr] = record

    if set(by_rank) != set(expected_members):
        raise ValueError(
            f"manifest world_ranks {sorted(by_rank)} do not match expected {sorted(expected_members)}"
        )

    uuids: set[str] = set()
    expected_names: set[str] | None = None
    entry_ranks: list[int] = []

    for wr in range(topology.world_size):
        record = by_rank[wr]
        member = expected_members[wr]
        if (
            int(record["world_size"]) != topology.world_size
            or int(record["tp_rank"]) != member.tp_rank
            or int(record["tp_size"]) != topology.tp_size
            or int(record.get("dp_rank", 0)) != member.dp_rank
            or int(record.get("dp_size", 1)) != topology.dp_size
            or int(record.get("ep_rank", wr % topology.ep_size)) != member.ep_rank
            or int(record.get("ep_size", 1)) != topology.ep_size
        ):
            raise ValueError(f"manifest topology mismatch at world_rank {wr}")
        rec_incarnation = str(
            record.get("incarnation_id") or record.get("incarnation") or ""
        )
        if incarnation and rec_incarnation and rec_incarnation != incarnation:
            raise ValueError(
                f"manifest incarnation mismatch at world_rank {wr}: {rec_incarnation!r} != {incarnation!r}"
            )
        owner_ip = record.get("owner_ip")
        if owner_ip is not None and str(owner_ip) != member.host:
            raise ValueError(
                f"manifest host mismatch at world_rank {wr}: {owner_ip!r} != {member.host!r}"
            )
        gpu_uuid = record.get("gpu_uuid")
        if not gpu_uuid:
            raise ValueError(f"manifest missing gpu_uuid at world_rank {wr}")
        uuids.add(canonical_uuid(gpu_uuid))

        names = record.get("names") or []
        if not names or len(names) != len(set(names)):
            raise ValueError(
                f"manifest at world_rank {wr} has empty or duplicate HF source names"
            )
        name_set = set(names)
        if expected_names is not None and name_set != expected_names:
            raise ValueError("native ranks disagree on mutable HF source key sets")
        expected_names = name_set

        if "is_request_entry" in record:
            is_entry = bool(record["is_request_entry"])
        else:
            is_entry = member.is_request_entry
        if is_entry:
            entry_ranks.append(wr)

    if len(uuids) != topology.world_size:
        raise ValueError(
            "native replica manifests do not map to distinct physical GPUs"
        )
    if not entry_ranks:
        raise ValueError("native replica reported zero request entry ranks")
    return by_rank, expected_names or set(), entry_ranks
