"""Peer addressing for a multi-node SCR template."""

import ipaddress
import json
import logging
import os
import socket
import subprocess
import time
from pathlib import Path

from rtp_llm.utils.gang_info import GangInfoReader, get_gang_member
from rtp_llm.utils.scr_template_lifecycle import template_phase_active

VIP_INTERFACE = "scr_vxlan0"
NETWORK_READY_SOCKET = Path("/scr-share/snm/daemon.sock")
# Platform readiness is normally seconds; the upper bound only prevents a
# permanent misconfiguration from parking startup forever.
NETWORK_READY_TIMEOUT_SECONDS = 1800.0
NETWORK_WARNING_INTERVAL_SECONDS = 30.0
NETWORK_RETRY_INTERVAL_SECONDS = 0.5


class ScrNetworkConfigurationError(RuntimeError):
    """Permanent SCR network misconfiguration; retrying cannot fix it."""


def enabled(pc) -> bool:
    return template_phase_active() and pc.world_size > pc.local_world_size


def read_node_addresses(
    world_size: int, local_world_size: int, gang_info: GangInfoReader
) -> dict[int, tuple[str, str]]:
    if local_world_size <= 0 or world_size % local_world_size:
        raise ValueError("SCR VIP requires equally sized nodes")
    match gang_info.read():
        case dict() as rows:
            pass
        case _:
            raise ValueError("SCR gang info must be an object")
    nodes: dict[int, tuple[str, str]] = {}
    vips: set[str] = set()
    node_count = world_size // local_world_size
    if len(rows) != node_count:
        raise ValueError("SCR gang info does not match the complete node topology")
    for rank in range(node_count):
        info = get_gang_member(rows, rank)
        if info is None:
            raise ValueError(f"SCR gang info is missing node {rank}")
        vip = str(ipaddress.IPv4Address(info["ip"]))
        real = str(ipaddress.IPv4Address(info["real_ip"]))
        for address in (vip, real):
            parsed = ipaddress.IPv4Address(address)
            if parsed.is_loopback or parsed.is_unspecified or parsed.is_multicast:
                raise ValueError("SCR gang addresses must be unicast")
        if vip == real or vip in vips:
            raise ValueError(
                "SCR gang info requires distinct VIPs and unique node ranks"
            )
        vips.add(vip)
        nodes[rank] = (vip, real)
    return nodes


def validate_device(address: str) -> None:
    device = VIP_INTERFACE
    try:
        output = subprocess.check_output(
            ["ip", "-j", "-4", "address", "show", "dev", device],
            text=True,
            timeout=5,
        )
    except FileNotFoundError as e:
        # A missing `ip` binary is an image defect, not a readiness race.
        raise ScrNetworkConfigurationError(
            f"SCR network inspection requires the `ip` command: {e}"
        ) from e
    rows = json.loads(output)
    if not any(
        item.get("local") == address
        for row in rows
        for item in row.get("addr_info", [])
    ):
        raise RuntimeError(f"SCR interface {device} does not own {address}")
    ready_socket = NETWORK_READY_SOCKET
    if not ready_socket.is_socket():
        raise RuntimeError(
            f"SCR network manager has not published readiness socket {ready_socket}"
        )
    # Binding checks the current namespace, including after CRIU restore.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind((address, 0))


def _network_ready_timeout_seconds() -> float:
    raw = os.environ.get("RTPLLM_SCR_NETWORK_TIMEOUT_SECONDS", "").strip()
    if not raw:
        return NETWORK_READY_TIMEOUT_SECONDS
    try:
        value = float(raw)
    except ValueError as e:
        raise ValueError(
            "RTPLLM_SCR_NETWORK_TIMEOUT_SECONDS must be a positive number"
        ) from e
    if value <= 0:
        raise ValueError(
            "RTPLLM_SCR_NETWORK_TIMEOUT_SECONDS must be a positive number"
        )
    return value


def topology(pc, gang_info: GangInfoReader) -> dict[int, str]:
    if not 0 <= pc.world_rank < pc.world_size:
        raise ValueError("SCR world rank is outside the topology")
    if pc.local_world_size <= 0 or pc.world_size % pc.local_world_size:
        raise ValueError("SCR VIP requires equally sized nodes")
    # The runc interposer reads node topology separately from RTP's GPU ranks.
    # Missing RANK_SIZE silently selects its single-node IPC registry.
    node_count = pc.world_size // pc.local_world_size
    if os.environ.get("RANK_SIZE") != str(node_count):
        raise ValueError(
            f"SCR VIP requires RANK_SIZE={node_count} in the worker environment"
        )
    deadline = time.monotonic() + _network_ready_timeout_seconds()
    last_warning = 0.0
    while True:
        try:
            addresses = read_node_addresses(
                pc.world_size, pc.local_world_size, gang_info
            )
            nodes = {rank: vip for rank, (vip, _) in addresses.items()}
            validate_device(nodes[pc.world_rank // pc.local_world_size])
            return nodes
        except ScrNetworkConfigurationError:
            raise
        except (
            # Transient: the projection/device is not published yet. A
            # partially merged gang projection can also miss `real_ip` until
            # the restore fixup completes, so KeyError stays retryable.
            OSError,
            KeyError,
            RuntimeError,
            subprocess.SubprocessError,
        ) as e:
            # ValueError means the gang annotation itself is malformed; retrying
            # cannot fix it, so surface it immediately.
            now = time.monotonic()
            if now >= deadline:
                raise RuntimeError(
                    "SCR network did not become ready within "
                    f"{_network_ready_timeout_seconds():.0f}s: {e}"
                ) from e
            if now - last_warning >= NETWORK_WARNING_INTERVAL_SECONDS:
                logging.warning("Waiting for SCR network readiness: %s", e)
                last_warning = now
            time.sleep(NETWORK_RETRY_INTERVAL_SECONDS)


def internal_ip(pc, fallback: str, gang_info: GangInfoReader) -> str:
    if not enabled(pc):
        return fallback
    return topology(pc, gang_info)[pc.world_rank // pc.local_world_size]


def configure_network(pc) -> None:
    """Select the platform interface before constructing collective transports."""
    if enabled(pc):
        os.environ["NCCL_SOCKET_IFNAME"] = VIP_INTERFACE
        os.environ["GLOO_SOCKET_IFNAME"] = VIP_INTERFACE


def validate_world_info(current, pc, gang_info: GangInfoReader):
    """Validate checkpointed endpoints without changing membership or port layout.

    The network manager owns underlay and transport recovery. RTP verifies its
    existing VIP topology after the restore barrier, including frontend subsets.
    """
    nodes = topology(pc, gang_info)
    if current.self is None:
        raise ValueError("SCR VIP world requires a local worker")
    if current.self.world_rank != pc.world_rank:
        raise ValueError("SCR VIP local worker does not match world rank")
    for member in [
        *current.members,
        current.self,
        *([current.master] if current.master else []),
    ]:
        if (
            not 0 <= member.world_rank < pc.world_size
            or member.ip != nodes[member.world_rank // pc.local_world_size]
            or member.local_rank != member.world_rank % pc.local_world_size
        ):
            raise RuntimeError(
                "SCR restore cannot change the checkpointed VIP/rank topology"
            )
    return current
