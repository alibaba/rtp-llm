# SPDX-License-Identifier: Apache-2.0
"""Storage providers for whole Host rows owned by the rank workers."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from block_tree_cache import StorageDriverV1


class RankStorage(Protocol):
    capacity: int
    driver: StorageDriverV1

    def bind_driver(self, config: dict) -> None: ...
    def close(self) -> None: ...


def storage_settings(extra):
    legacy = extra.get("btc_pace")
    plugin = extra.get("btc_storage")
    if plugin is None:
        return ("btc_vllm.rank_storage:PaceProvider", legacy) if legacy is not None else (None, None)
    if legacy is not None:
        raise ValueError("Specify only one of btc_storage and btc_pace")
    if not isinstance(plugin, dict) or not isinstance(plugin.get("factory"), str):
        raise ValueError("btc_storage requires a module:factory")
    options = plugin.get("options", {})
    if not isinstance(options, dict):
        raise ValueError("btc_storage.options must be a mapping")
    return plugin["factory"], options


def open_provider(factory, options):
    module, sep, name = factory.partition(":")
    if not sep or not module or not name:
        raise ValueError(f"Invalid BTC storage factory {factory!r}")
    return getattr(import_module(module), name)(options)


class PaceProvider:
    def __init__(self, options):
        self.options = options

    def open_scheduler(self, geometry, checkpoints, step, endpoint):
        from btc_kvcm import PaceRankStorage
        from btc_vllm.rank_rpc import RankClient

        options = self.options
        if geometry.wire_layout:
            options = dict(options, instance_group=f"{options['instance_group']}-{geometry.wire_layout}")
        return PaceRankStorage.whole_rows(options, geometry, checkpoints, step, RankClient(endpoint, 0))

    def open_worker(self, rank, rows, region):
        from btc_vllm.storage_worker import RankStorageWorker

        with region.create_kv_memoryview() as memory:
            return RankStorageWorker("127.0.0.1", rank, rows, lambda: region, memory, region.fd)
