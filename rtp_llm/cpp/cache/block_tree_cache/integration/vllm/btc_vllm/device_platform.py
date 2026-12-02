# SPDX-License-Identifier: Apache-2.0
"""Device initialization contract for vLLM's joint prefix cache."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from importlib import import_module
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from block_tree_cache.device import RankResult
    from vllm.config import VllmConfig
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from .host_region import HostGeometry, HostRegion


class DeviceWorker(Protocol):
    @property
    def rank(self) -> int: ...

    def register_kv_caches(self, kv_caches: dict) -> None: ...
    def submit(self, job_id: int, load: bool, pages: Sequence[tuple[int, int, int]]) -> None: ...
    def wait(self, job_ids: Iterable[int]) -> bool: ...
    def get_finished(self) -> list[tuple[int, RankResult]]: ...
    def handshake(self): ...
    def close(self) -> None: ...


@dataclass(frozen=True)
class DevicePlatform:
    geometry: HostGeometry
    create_worker: Callable[[VllmConfig, KVCacheConfig, HostGeometry], DeviceWorker]
    open_host_region: Callable[[HostGeometry], HostRegion]


def select_platform(config, kv_config, default: str) -> DevicePlatform:
    selected = config.kv_transfer_config.get_from_extra_config("btc_device_platform", default)
    builtins = {"torchtpu": "btc_vllm.torchtpu.worker:open_platform",
                "cuda": "btc_vllm.cuda:open_platform"}
    if not isinstance(selected, str):
        raise ValueError("btc_device_platform must name a platform or module:factory")
    module, sep, name = builtins.get(selected, selected).partition(":")
    if not sep or not module or not name:
        raise ValueError(f"Invalid btc_device_platform {selected!r}")
    return getattr(import_module(module), name)(config, kv_config)


@dataclass(frozen=True)
class BtcHostRows:
    """Address the payload each group occupies in a rank-local Host slot."""

    num_slots: int
    row_bytes: int
    group_bytes: tuple[int, ...]

    def bounds(self, group: int, slot: int) -> tuple[int, int]:
        if type(group) is not int or not 0 <= group < len(self.group_bytes):
            raise ValueError(f"Invalid BTC Host group {group!r}")
        if type(slot) is not int or not 0 <= slot < self.num_slots:
            raise ValueError(f"Invalid BTC Host slot {slot!r}")
        first = slot * self.row_bytes
        return first, first + self.group_bytes[group]
