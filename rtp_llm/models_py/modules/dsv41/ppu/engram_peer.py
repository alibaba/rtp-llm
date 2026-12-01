# SPDX-License-Identifier: Apache-2.0
"""Startup-only FABRIC mappings for immutable Engram shards."""

import json
import logging
import os
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import timedelta
from itertools import count
from pathlib import Path

import torch
import torch.distributed as dist

from .engram import (
    FP8_BLOCK_SIZE,
    _capture_local_engram_bindings,
    _engram_host_tensor_key,
    _triton_kernels,
)


ENV = "RTP_V41_PPU_ENGRAM_IN_HBM"
_LEGACY_VRAM_ENV = "RTP_V41_PPU_ENGRAM_IN_VRAM"
_LEGACY_PREFILL_ENV = "RTP_V41_PPU_LOCAL_PREFILL_ENGRAM_PEER_SHARDS"
_STARTUP_EPOCH = count()
# A local module destructor cannot know whether other ranks still read its
# tables. Keep device mappings and their descriptors until process teardown.
_LIVE_TABLES = []


def engram_in_hbm_flag(*, decode):
    """Resolve the HBM switch, the VRAM alias and the Prefill-only alias."""
    prefill_default = "0" if decode else os.environ.get(_LEGACY_PREFILL_ENV, "0")
    return os.environ.get(ENV, os.environ.get(_LEGACY_VRAM_ENV, prefill_default))


def _exchange(store, prefix, rank, world_size, payload):
    store.set(f"{prefix}/{rank}", json.dumps(payload))
    keys = [f"{prefix}/{peer}" for peer in range(world_size)]
    store.wait(keys, timedelta(seconds=120))
    return [json.loads(store.get(key)) for key in keys]


def _check(result, name):
    status, *values = result
    if int(status):
        raise RuntimeError(f"Engram peer shards: {name} returned {status}")
    return values[0] if values else None


def _map_allocation(driver, owner, handle, size, granularity, device):
    base = int(_check(driver.cuMemAddressReserve(size, granularity, 0, 0), "reserve"))
    owner.callback(lambda: _check(driver.cuMemAddressFree(base, size), "free address"))
    _check(driver.cuMemMap(base, size, 0, handle, 0), "map")
    owner.callback(lambda: _check(driver.cuMemUnmap(base, size), "unmap"))
    desc = driver.CUmemAccessDesc()
    desc.location.type = driver.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
    desc.location.id = device.index
    desc.flags = driver.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
    _check(driver.cuMemSetAccess(base, size, [desc], 1), "set access")
    return base


def _allocate_local(driver, owner, shard, device):
    fabric = driver.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC
    prop = driver.CUmemAllocationProp()
    prop.type = driver.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
    prop.location.type = driver.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
    prop.location.id = device.index
    prop.requestedHandleTypes = fabric
    granularity = int(_check(driver.cuMemGetAllocationGranularity(
        prop, driver.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_RECOMMENDED
    ), "allocation granularity"))
    size = -(-shard.bytes_estimate // granularity) * granularity
    handle = _check(driver.cuMemCreate(size, prop, 0), "create FABRIC allocation")
    owner.callback(lambda: _check(driver.cuMemRelease(handle), "release local handle"))
    base = _map_allocation(driver, owner, handle, size, granularity, device)
    storage = torch._C._construct_storage_from_data_pointer(base, device, size)
    raw = torch.empty(0, dtype=torch.uint8, device=device).set_(storage, 0, (size,))
    split = shard.payload.numel()
    try:
        raw[:split].copy_(shard.payload.view(torch.uint8).reshape(-1))
        raw[split : split + shard.scale.numel()].copy_(shard.scale.reshape(-1))
    finally:
        torch.cuda.current_stream(device).synchronize()
    exported = _check(driver.cuMemExportToShareableHandle(handle, fabric, 0), "export FABRIC handle")
    return base, {
        "handle": bytes(exported.data).hex(), "size": size, "granularity": granularity,
        "weight_bytes": split,
    }


def _import_peer(driver, owner, info, device):
    fabric = driver.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC
    handle = _check(driver.cuMemImportFromShareableHandle(bytes.fromhex(info["handle"]), fabric), "import FABRIC handle")
    try:
        return _map_allocation(driver, owner, handle, info["size"], info["granularity"], device)
    finally:
        _check(driver.cuMemRelease(handle), "release imported handle")


@dataclass(frozen=True)
class _PeerTable:
    weight_ptrs: torch.Tensor
    scale_ptrs: torch.Tensor
    table_rows: int
    rows_per_shard: int
    kernels: object
    host_keys: tuple
    decode: bool

    def validate(self, shard, layout):
        if (layout.num_embeddings, layout.num_per_part) != (self.table_rows, self.rows_per_shard) or (
            self.host_keys != tuple(_engram_host_tensor_key(t) for t in (shard.payload, shard.scale))
        ):
            raise RuntimeError("Engram peer shard changed after startup")

    def lookup(self, ids, shard, layout, *, out=None):
        self.validate(shard, layout)
        if ids.device != self.weight_ptrs.device:
            raise ValueError("Engram lookup IDs must be on the peer table's model device")
        return self.kernels.engram_gather_peer(
            ids, self.weight_ptrs, self.scale_ptrs, self.table_rows, self.rows_per_shard, out=out,
        )


def _errors(votes, phase):
    errors = [(rank, vote["error"]) for rank, vote in enumerate(votes) if vote["error"]]
    if errors:
        raise RuntimeError(f"Engram peer shards {phase} failed: {errors}")


def prepare_peer_shards(bindings, device, *, flag, eligible, decode=False, joint_control=False, host_control=False):
    """Publish both layer mappings together after all owners are ready.

    Every member of the model world calls this once, even when disabled.
    A requested but unsupported configuration fails collectively at startup.
    Host shards also serve the existing unadmitted lookup paths.
    """
    world = dist.group.WORLD
    rank, world_size = dist.get_rank(world), dist.get_world_size(world)
    store = dist.distributed_c10d._get_default_store()
    epoch = next(_STARTUP_EPOCH)

    def exchange(phase, payload):
        return _exchange(store, f"rtp_llm/ppu_engram_peer/{epoch}/{phase}", rank, world_size, payload)

    modes = exchange("flag", {"flag": flag, "decode": decode, "joint_control": joint_control,
                              "host_control": host_control})
    flags = [vote["flag"] for vote in modes]
    if any(vote["joint_control"] != joint_control for vote in modes):
        raise ValueError("Engram joint control must be uniform across the model world")
    if any(vote.get("host_control", False) != host_control for vote in modes):
        raise ValueError("Prefill host control must be uniform across the model world")
    if host_control and not joint_control:
        raise ValueError("Prefill host control requires joint control")
    if flags == ["0"] * world_size:
        if joint_control:
            raise ValueError("Engram joint control requires HBM peer shards")
        return False
    if flags != ["1"] * world_size:
        raise ValueError(f"{ENV} must be uniformly 0 or 1 across the model world")
    if any(vote["decode"] != decode for vote in modes):
        raise ValueError(f"{ENV} requires one consistent model role across the world")

    error = None
    geometry = None
    reuse = False
    try:
        from cuda.bindings import driver

        from ._quant import is_ppu

        captured, geometry, bad = _capture_local_engram_bindings(bindings, rank, world_size=world_size)
        if not eligible or bad or not is_ppu() or torch.cuda.get_device_capability(device) != (8, 9):
            raise RuntimeError(
                "requires PPU M890 TP1 Decode with DP/EP/ENP matching the role world, or non-speculative Prefill "
                "with DP8 local rounds or sharded CP8 YOCO compact140"
            )
        if any(not shard.pinned or shard.bytes_estimate == 0 for _, shard, *_ in captured):
            raise RuntimeError("requires pinned, nonempty Engram host shards on every rank")
        boot_id = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        properties = torch.cuda.get_device_properties(device)
        uuid = str(properties.uuid)
        kernels = _triton_kernels()
        if not boot_id or not uuid or kernels is None:
            raise RuntimeError("missing physical device identity or Triton Engram kernels")
        existing = [shard._peer_table for _, shard, *_ in captured]
        reuse = all(table is not None for table in existing)
        if any(table is not None for table in existing) != reuse:
            raise RuntimeError("Engram peer shards are only partially bound")
        if reuse:
            for (_, shard, layout, *_), table in zip(captured, existing):
                table.validate(shard, layout)
                if table.decode != decode or table.weight_ptrs.device != device:
                    raise RuntimeError("Engram peer shards changed model role or device")
        else:
            required = sum(shard.bytes_estimate for _, shard, *_ in captured)
            free, _ = torch.cuda.mem_get_info(device)
            if free < required:
                raise RuntimeError(f"needs {required} bytes of device memory for both tables, found {free}")
    except Exception as exc:
        error = repr(exc)
        boot_id = uuid = None
    votes = exchange("eligibility", {
        "geometry": geometry, "boot_id": boot_id, "uuid": uuid, "error": error, "reuse": reuse,
    })
    _errors(votes, "eligibility")
    if (len({tuple(v["geometry"]) for v in votes}) != 1
            or len({v["uuid"] for v in votes}) != world_size):
        raise RuntimeError("Engram peer shards require matching tables and a distinct device per rank")
    if not decode and len({v["boot_id"] for v in votes}) != 1:
        raise RuntimeError("Prefill Engram peer shards require one host")
    if any(v["reuse"] != reuse for v in votes):
        raise RuntimeError("Engram peer shards must be initialized consistently across ranks")
    if reuse:
        # PyWrappedModel initializes the same Python model for eager and Graph execution.
        logging.info("%s Engram peer shards reused for model reinitialization", "Decode" if decode else "Prefill")
        return joint_control

    with torch.cuda.device(device), ExitStack() as owner:
        tables = []
        total_bytes = 0
        for layer, shard, layout, _, _, host_keys, _ in captured:
            info = base = error = None
            try:
                base, info = _allocate_local(driver, owner, shard, device)
            except Exception as exc:
                error = repr(exc)
            votes = exchange(f"allocate/{layer}", {"allocation": info, "error": error})
            _errors(votes, f"layer {layer} allocation")

            error = None
            try:
                weights, scales = [], []
                for peer, vote in enumerate(votes):
                    allocation = vote["allocation"]
                    weight_bytes = layout.valid_rows(peer) * shard.dim
                    if (allocation["weight_bytes"] != weight_bytes
                            or allocation["size"] < weight_bytes + weight_bytes // FP8_BLOCK_SIZE):
                        raise RuntimeError(f"incompatible Engram allocation geometry from rank {peer}")
                    address = base if peer == rank else _import_peer(driver, owner, allocation, device)
                    weights.append(address)
                    scales.append(address + weight_bytes)
                tables.append((shard, _PeerTable(
                    torch.tensor(weights, dtype=torch.int64, device=device),
                    torch.tensor(scales, dtype=torch.int64, device=device),
                    layout.num_embeddings, layout.num_per_part, kernels, host_keys, decode,
                )))
                torch.cuda.current_stream(device).synchronize()
            except Exception as exc:
                error = repr(exc)
            _errors(exchange(f"mapped/{layer}", {"error": error}), f"layer {layer} mapping")
            total_bytes += info["size"]
        _LIVE_TABLES.append((owner.pop_all(), tuple(tables)))
        for shard, table in tables:
            shard._peer_table = table
        logging.info("%s Engram peer shards ready: layers 1/14, FABRIC, %d local bytes",
                     "Decode" if decode else "Prefill", total_bytes)
    return joint_control
