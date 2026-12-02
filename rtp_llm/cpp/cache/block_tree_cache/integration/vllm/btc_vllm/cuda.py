# SPDX-License-Identifier: Apache-2.0
"""Whole logical CUDA KV pages packed into per-rank slices of shared Host slots."""

from __future__ import annotations

import hashlib
import json

import torch

from block_tree_cache.device import RankResult


# If CUDA cannot prove that DMA stopped, keep its buffers alive until process exit.
_quarantined = []


def group_pages(kv_config):
    groups = []
    for group in kv_config.kv_cache_groups:
        spec = group.kv_cache_spec
        layers = getattr(spec, "kv_cache_specs", {})
        groups.append(tuple((name, layers.get(name, spec).page_size_bytes)
                            for name in sorted(group.layer_names)))
    if not groups or not all(groups):
        raise ValueError("CUDA requires named layers for every cache group")
    return groups


def open_platform(config, kv_config):
    from btc_vllm.device_platform import DevicePlatform
    from btc_vllm.host_region import HostGeometry, open_host_region

    pages = group_pages(kv_config)
    extra = config.kv_transfer_config.kv_connector_extra_config
    axis = extra.get("btc_cuda_block_axis", 0)
    if type(axis) is not int or axis not in (0, 1):
        raise ValueError("btc_cuda_block_axis must be 0 or 1")
    layout = extra.get("btc_cuda_layout_id", "")
    if not isinstance(layout, str) or (not layout and any(
        extra.get(key) is not None for key in ("btc_storage", "btc_pace")
    )):
        raise ValueError("Set btc_cuda_layout_id to identify the remote KV tensor format")
    signature = json.dumps(("cuda-v1", layout, axis, pages)).encode()
    geometry = HostGeometry.for_rank_bytes(
        config, kv_config, max(sum(size for _, size in group) for group in pages),
        "cuda-" + hashlib.sha256(signature).hexdigest(),
    )
    return DevicePlatform(geometry, CudaWorker, open_host_region)


class CudaPageCopies:
    """Keep the tensors, Host view and completion event alive through the last DMA."""

    def __init__(self, host, geometry, rank, num_blocks, groups, kv_caches, axis):
        self.host = host
        self.geometry = geometry
        self.rank = rank
        self.num_blocks = num_blocks
        self.groups = []
        self.pending = {}
        self.finished = {}
        devices = set()
        if not 0 <= rank < geometry.num_ranks or host.device.type != "cpu" or (
            host.dtype != torch.uint8 or host.ndim != 1 or not host.is_contiguous()
            or host.numel() != geometry.num_slots * geometry.row_bytes
        ):
            raise ValueError("Invalid CUDA Host row registration")
        for group in groups:
            parts = []
            offset = 0
            for name, reserved in group:
                cache = kv_caches[name]
                tensors = (cache,) if isinstance(cache, torch.Tensor) else cache
                if not isinstance(tensors, (list, tuple)) or not tensors:
                    raise ValueError(f"Expected CUDA page tensors for {name}")
                end = offset + reserved
                for tensor in tensors:
                    if not isinstance(tensor, torch.Tensor) or not tensor.is_cuda or (
                        axis >= tensor.ndim or tensor.shape[axis] != num_blocks
                    ):
                        raise ValueError(f"CUDA block axis or device mismatch for {name}")
                    # Logical pages can be strided. copy_ packs/unpacks their elements.
                    blocks = tensor.movedim(axis, 0)
                    size = blocks[0].numel() * tensor.element_size()
                    if size <= 0 or offset % tensor.element_size() or (
                        geometry.rank_bytes % tensor.element_size()
                    ):
                        raise ValueError(f"Unaligned CUDA Host wire layout for {name}")
                    parts.append((blocks, offset, size))
                    devices.add(tensor.device)
                    offset += size
                if offset > end:
                    raise ValueError(f"CUDA tensors exceed the configured page size for {name}")
                offset = end
            if offset > geometry.rank_bytes:
                raise ValueError("CUDA group does not fit in the registered Host row")
            self.groups.append(parts)
        if len(devices) != 1:
            raise ValueError("All CUDA KV tensors on a rank must use one device")
        self.device = devices.pop()
        self.stream = torch.cuda.Stream(device=self.device)

    def submit(self, job, load, pages):
        if not pages or job in self.pending or job in self.finished:
            raise ValueError(f"Empty or duplicate CUDA job {job}")
        geometry = self.geometry
        for group, block, slot in pages:
            if not (0 <= group < len(self.groups) and 0 < block < self.num_blocks
                    and 0 <= slot < geometry.num_slots):
                raise ValueError(f"Invalid CUDA page {(group, block, slot)}")
        # vLLM may have produced the page on more than one stream. Fence its
        # prior work before DMA. The runner waits for our event before reuse.
        torch.cuda.synchronize(self.device)
        event = torch.cuda.Event()
        self.pending[job] = event
        try:
            if not load:
                # Initialize padding before issuing any D2H writes to this batch.
                for _, _, slot in pages:
                    start = slot * geometry.row_bytes + self.rank * geometry.rank_bytes
                    self.host.narrow(0, start, geometry.rank_bytes).zero_()
            with torch.cuda.stream(self.stream):
                for group, block, slot in pages:
                    start = slot * geometry.row_bytes + self.rank * geometry.rank_bytes
                    row = self.host.narrow(0, start, geometry.rank_bytes)
                    for tensor, offset, size in self.groups[group]:
                        device_page = tensor[block]
                        host_page = row.narrow(0, offset, size).view(tensor.dtype).view(device_page.shape)
                        dst, src = (device_page, host_page) if load else (host_page, device_page)
                        dst.copy_(src, non_blocking=True)
                event.record(self.stream)
        except BaseException:
            # The event may not have been recorded. Only a *stream* drain can
            # prove that partially enqueued copies have stopped using the rows.
            self.pending[job] = None
            self.stream.synchronize()
            del self.pending[job]
            self.finished[job] = RankResult(False, True)

    def wait(self, jobs):
        ok = True
        for job in jobs:
            if job in self.pending:
                event = self.pending[job]
                if event is None:
                    self.stream.synchronize()
                else:
                    event.synchronize()
                self.finished[job] = RankResult(event is not None, True)
                del self.pending[job]
            ok &= self.finished[job].ok
        return ok

    def get_finished(self):
        for job, event in tuple(self.pending.items()):
            if event is not None and event.query():
                self.wait([job])
        results = list(self.finished.items())
        self.finished.clear()
        return results

    def close(self):
        self.stream.synchronize()
        self.pending.clear()
        self.finished.clear()
        self.groups.clear()
        self.host = None


class CudaWorker:
    def __init__(self, config, kv_config, geometry):
        from vllm.distributed.parallel_state import get_tensor_model_parallel_rank

        self.rank = get_tensor_model_parallel_rank()
        self.config = config
        self.kv_config = kv_config
        self.geometry = geometry
        self.region = self.copies = self.storage = None

    def register_kv_caches(self, kv_caches):
        from btc_vllm.host_region import attach_worker, open_host_region
        from vllm.v1.kv_offload.cpu.host_register import host_register

        if self.region is not None:
            raise RuntimeError("CUDA buffers already registered")
        self.region = open_host_region(self.geometry)
        try:
            host = self.region.base_tensor.view(torch.uint8).view(-1)
            self.region.is_pinned = host_register(host.data_ptr(), host.numel())
            axis = self.config.kv_transfer_config.get_from_extra_config("btc_cuda_block_axis", 0)
            self.copies = CudaPageCopies(host, self.geometry, self.rank, self.kv_config.num_blocks,
                                         group_pages(self.kv_config), kv_caches, axis)
            self.storage = attach_worker(self.region, self.geometry, self.config, self.rank,
                                         len(self.kv_config.kv_cache_groups))
        except BaseException:
            self.close()
            raise

    def host_backing_identity(self):
        return self.region.backing_identity()

    def handshake(self):
        from btc_vllm.connector import BtcHostHandshakeMetadata

        return BtcHostHandshakeMetadata(self.rank, self.host_backing_identity(), self.geometry,
                                        self.storage.endpoint if self.storage is not None else None)

    def submit(self, job_id, load, pages):
        self.copies.submit(job_id, load, pages)

    def wait(self, jobs):
        return self.copies.wait(jobs)

    def get_finished(self):
        return self.copies.get_finished()

    def close(self):
        if self.copies is not None:
            try:
                self.copies.close()
            except RuntimeError:
                _quarantined.append((self.copies, self.region, self.storage))
                raise
            self.copies = None
        safe = self.storage is None or self.storage.close()
        self.storage = None
        if self.region is not None and safe:
            self.region.cleanup()
        self.region = None
