# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""BTC's rank-local PJRT transport for whole TPU KV pages."""

from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Any

import torch
from btc_vllm.torchtpu.host_region import (
    BtcHostGeometry,
    BtcTpuHostRegion,
    open_tpu_host_region,
)
from btc_vllm.torchtpu.layout import BtcHostRows
from btc_vllm.torchtpu.rank_transfers import PageSegments, RankResult, RankTransfers

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.kv_cache_interface import KVCacheConfig


class BtcTpuWorker:
    def __init__(
        self,
        vllm_config: "VllmConfig",
        kv_cache_config: "KVCacheConfig",
        geometry: BtcHostGeometry,
    ) -> None:
        from vllm.distributed.parallel_state import get_tensor_model_parallel_rank

        self._config = kv_cache_config
        self._geometry = geometry
        self._rank = get_tensor_model_parallel_rank()
        self._remote_enabled = vllm_config.kv_transfer_config.get_from_extra_config("btc_pace", None) is not None
        self._storage_worker = None
        if not 0 <= self._rank < geometry.num_ranks:
            raise ValueError(f"TPU rank {self._rank} is outside the Host row layout")
        self._host_rows = BtcHostRows(
            geometry.num_slots, geometry.row_bytes,
            (geometry.rank_bytes,) * len(kv_cache_config.kv_cache_groups),
        )
        self._region: BtcTpuHostRegion | None = None
        self._jobs: RankTransfers | None = None
        self._tensors: list[torch.Tensor] = []
        # Pairs of (offset within a rank's wire row, bytes per HBM block).
        self._regions: list[tuple[int, int]] = []

    @property
    def rank(self) -> int:
        return self._rank

    def handshake(self):
        from btc_vllm.connector import BtcHostHandshakeMetadata

        assert self._region is not None, "BTC TPU buffers have not been registered"
        return BtcHostHandshakeMetadata(self.rank, self._region.backing_identity(), self._geometry,
                                        self._storage_worker.endpoint if self._storage_worker is not None else None)

    def _rank_buffers(
        self, kv_caches: dict[str, Any]
    ) -> tuple[list[torch.Tensor], list[tuple[int, int]]]:
        from btc_vllm.torchtpu.worker_layout import resolve_rank_page

        tensors = []
        regions = []
        offset = 0
        for tensor, page_bytes in resolve_rank_page(self._config, kv_caches):
            tensors.append(tensor)
            regions.append((offset, page_bytes))
            offset += page_bytes
        if offset != self._geometry.rank_bytes:
            raise ValueError(
                f"BTC TPU rank layout is {offset} bytes, "
                f"expected {self._geometry.rank_bytes}"
            )
        return tensors, regions

    def _open_pace_worker(self, region: BtcTpuHostRegion):
        from btc_vllm.torchtpu.storage_worker import RankStorageWorker

        row_size = self._geometry.rank_bytes * self._geometry.num_ranks
        rows = BtcHostRows(self._geometry.num_slots, self._geometry.row_bytes,
                           (row_size,) * len(self._config.kv_cache_groups))
        with region.create_kv_memoryview() as memory:
            return RankStorageWorker("127.0.0.1", self.rank, rows, lambda: region, memory, region.fd)

    def register_kv_caches(self, kv_caches: dict[str, Any]) -> None:
        from _btc_tpu_transfer import RankTransfer
        from vllm_torchtpu.utils import synchronize_tensors

        if self._region is not None:
            raise RuntimeError("BTC TPU buffers were already registered")
        tensors, regions = self._rank_buffers(kv_caches)
        synchronize_tensors(tensors, wait=True)
        self._region = open_tpu_host_region(self._geometry)
        try:
            runtime = RankTransfer(
                tensors, self._region.base_tensor.view(torch.uint8), self._config.num_blocks,
                self._geometry.num_slots, len(self._config.kv_cache_groups), self._rank,
            )
            self._jobs = RankTransfers(runtime, self._rank)
            self._tensors = tensors
            self._regions = regions
            if runtime.buffer_sizes() != [size * self._config.num_blocks for _, size in regions]:
                raise ValueError("PJRT physical buffer sizes disagree with the BTC wire layout")
            if self._geometry.num_ranks > 1:
                from vllm.distributed.parallel_state import get_tp_group

                get_tp_group().barrier()
            if self.rank == 0:
                if not self._region.detach_name():
                    raise RuntimeError("BTC Host rendezvous no longer names the attached backing")
                if self._remote_enabled:
                    self._storage_worker = self._open_pace_worker(self._region)
        except BaseException:
            self.close()
            raise

    def submit(
        self, job_id: int, load: bool, pages: Sequence[tuple[int, int, int]]
    ) -> None:
        """Submit (cache group, HBM block, BTC host slot) pages on this rank."""
        from vllm_torchtpu.utils import synchronize_device, synchronize_tensors

        if self._jobs is None:
            raise RuntimeError("BTC TPU transfer requires registered buffers")
        rows: list[PageSegments] = []
        for group, block, slot in pages:
            if not 0 < block < self._config.num_blocks:
                raise ValueError(f"BTC job {job_id} has invalid HBM page {block}")
            start, _ = self._host_rows.bounds(group, slot)
            host = start + self._rank * self._geometry.rank_bytes
            spans = [
                (buffer_idx, block * size, host + region_offset, size)
                for buffer_idx, (region_offset, size) in enumerate(self._regions)
            ]
            rows.append((group, block, slot, spans))
        # Materialize deferred KV producers before taking the source snapshot.
        # The hardware barrier also orders reuse behind already-enqueued readers.
        synchronize_tensors(self._tensors, wait=True)
        synchronize_device()
        self._jobs.submit(job_id, load, rows)

    def wait(self, job_ids: Iterable[int]) -> bool:
        assert self._jobs is not None
        return self._jobs.wait(job_ids)

    def get_finished(self) -> list[tuple[int, RankResult]]:
        assert self._jobs is not None
        return self._jobs.get_finished()

    def transfer_stats(self) -> tuple[int, int, int]:
        assert self._jobs is not None
        return self._jobs.stats()

    def close(self) -> None:
        if self._jobs is not None:
            self._jobs.close()
            self._jobs = None
        self._tensors.clear()
        safe_to_unmap = self._storage_worker is None or self._storage_worker.close()
        self._storage_worker = None
        if self._region is not None and safe_to_unmap:
            self._region.cleanup()
        self._region = None
