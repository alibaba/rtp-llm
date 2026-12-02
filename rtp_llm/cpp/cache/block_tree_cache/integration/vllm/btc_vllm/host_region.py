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

"""Engine-local shared Host rows. BTC owns the slot numbers."""

import fcntl
import hashlib
import mmap
import os
from dataclasses import dataclass

from btc_vllm.device_platform import BtcHostRows
from vllm.logger import init_logger
from vllm.v1.kv_offload.cpu.shared_offload_region import SharedOffloadRegion

logger = init_logger(__name__)


@dataclass(frozen=True)
class HostGeometry:
    engine_id: str
    num_ranks: int
    rank_bytes: int
    row_bytes: int
    num_slots: int
    wire_layout: str = ""

    @classmethod
    def for_rank_bytes(cls, vllm_config, kv_cache_config, rank_bytes, wire_layout=""):
        parallel = vllm_config.parallel_config
        ranks = parallel.tensor_parallel_size
        if (
            ranks != parallel.local_world_size
            or ranks != parallel.world_size
            or parallel.nnodes_within_dp != 1
            or parallel.pipeline_parallel_size != 1
            or parallel.prefill_context_parallel_size != 1
            or parallel.decode_context_parallel_size != 1
        ):
            raise ValueError(
                "BTC Host storage requires node-local TP within each DP engine"
            )
        groups = kv_cache_config.kv_cache_groups
        if (
            not groups
            or not kv_cache_config.kv_cache_tensors
            or kv_cache_config.num_blocks <= 0
        ):
            raise ValueError("BTC transfer requires allocated, paged KV groups")

        if rank_bytes <= 0:
            raise ValueError("BTC requires one whole page per rank")
        size = ranks * rank_bytes
        stride = ((size + mmap.PAGESIZE - 1) // mmap.PAGESIZE) * mmap.PAGESIZE
        transfer = vllm_config.kv_transfer_config
        assert transfer is not None and transfer.engine_id is not None
        budget = transfer.get_from_extra_config("cpu_bytes_to_use", 0)
        if type(budget) is not int or budget < stride:
            raise ValueError(
                f"BTC cpu_bytes_to_use must hold at least one {stride}-byte Host slot"
            )
        identity = f"{os.getuid()}/{parallel.data_parallel_index}/{transfer.engine_id}"
        name = "btc_" + hashlib.sha256(identity.encode()).hexdigest()
        return cls(name, ranks, rank_bytes, stride, budget // stride, wire_layout)


class HostRegion(SharedOffloadRegion):
    """Keep the shared mapping after its engine-private name is detached."""

    def backing_identity(self) -> tuple[int, int, int]:
        assert self.fd is not None
        backing = os.fstat(self.fd)
        return backing.st_dev, backing.st_ino, backing.st_size

    def detach_name(self) -> bool:
        assert self.fd is not None
        # Serialize detaching the name with the creator's failure cleanup
        # on this inode. After unlink, an engine may reuse the pathname.
        fcntl.flock(self.fd, fcntl.LOCK_EX)
        try:
            backing = os.fstat(self.fd)
            if not backing.st_nlink:
                return True
            try:
                named = os.stat(self.mmap_path, follow_symlinks=False)
            except FileNotFoundError:
                return False
            if (named.st_dev, named.st_ino) != (backing.st_dev, backing.st_ino):
                return False
            os.unlink(self.mmap_path)
            return True
        finally:
            fcntl.flock(self.fd, fcntl.LOCK_UN)

    def cleanup(self) -> None:
        if self._creator and self.fd is not None:
            try:
                self.detach_name()
            except OSError:
                logger.warning("Failed to detach BTC Host rendezvous %s", self.mmap_path,
                               exc_info=True)
            # The base class closes fd before unlinking and cannot check the inode.
            self._creator = False
        super().cleanup()


def open_host_region(geometry: HostGeometry) -> HostRegion:
    return HostRegion(
        engine_id=geometry.engine_id,
        num_chunks=geometry.num_slots,
        rank=None,
        kv_bytes_per_chunk=geometry.row_bytes,
        cpu_page_size=geometry.rank_bytes,
    )


def attach_worker(region, geometry, config, rank, num_groups):
    from btc_vllm.rank_storage import open_provider, storage_settings

    factory, options = storage_settings(config.kv_transfer_config.kv_connector_extra_config)
    # All TP workers must have the same inode open before rank zero unlinks it.
    if geometry.num_ranks > 1:
        from vllm.distributed.parallel_state import get_tp_group

        get_tp_group().barrier()
    if rank == 0:
        if not region.detach_name():
            raise RuntimeError("BTC Host rendezvous no longer names the attached backing")
        if factory is not None:
            row_size = geometry.rank_bytes * geometry.num_ranks
            rows = BtcHostRows(geometry.num_slots, geometry.row_bytes,
                               (row_size,) * num_groups)
            return open_provider(factory, options).open_worker(rank, rows, region)
    return None


# A provider with no drain proof may still have a native pointer into these rows.
_retained_registrations = []


def close_worker_region(region, storage):
    if storage is not None:
        try:
            safe = storage.close()
        except BaseException:
            _retained_registrations.append((region, storage))
            raise
        if not safe:
            _retained_registrations.append((region, storage))
            return
    if region is not None:
        region.cleanup()
