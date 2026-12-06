import os
from dataclasses import dataclass

import torch

from rtp_llm.models_py.modules.offload.runtime import SparseOffloadRuntime


@dataclass(frozen=True)
class LayerOffloadPlan:
    runtime: SparseOffloadRuntime
    storage_index: int
    begin: bool
    drain: bool

    @property
    def storage(self):
        return self.runtime.storages[self.storage_index]


def _paced_fetch_enabled(default: bool) -> bool:
    try:
        raw = os.environ["RTP_LLM_SPARSE_KV_OFFLOAD_PACED_FETCH"].strip()
    except KeyError:
        raw = ""
    if raw:
        return raw.lower() in ("1", "true", "yes", "on")
    return bool(default)


def offload_plan_signature(
    kv_cache, layer_descs, *, paced_fetch: bool = False
) -> tuple:
    """Identify all storage/configuration captured by runtimes and writers."""

    def tensor_signature(tensor):
        if tensor is None:
            return None
        return (
            tensor.data_ptr(),
            tuple(tensor.shape),
            tuple(tensor.stride()),
            tensor.dtype,
            tensor.device,
        )

    result = []
    for layer, descs in enumerate(layer_descs):
        for desc in descs:
            storage = kv_cache.get_offload_storage(layer, desc.tag)
            enabled = desc.offload is not None and desc.offload.enabled
            if (storage is not None) != enabled:
                raise ValueError(
                    f"offload declaration/storage mismatch for {layer}:{desc.tag}"
                )
            if not enabled:
                continue
            result.append(
                (
                    layer,
                    desc.tag,
                    desc.offload.runtime_group,
                    desc.offload.max_selected_rows,
                    desc.offload.max_requests,
                    desc.offload.eviction_policy,
                    storage.hbm_blocks,
                    storage.rows_per_block,
                    _paced_fetch_enabled(paced_fetch),
                    tensor_signature(storage.generations),
                    tuple(tensor_signature(p) for p in storage.host_planes),
                    tuple(tensor_signature(p) for p in storage.resident_planes),
                )
            )
    return tuple(result)


def build_offload_plans(
    kv_cache, layer_descs, *, paced_fetch: bool = False
) -> dict[tuple[int, str], LayerOffloadPlan]:
    """Build one runtime per descriptor-declared selection group and cache tag."""
    if kv_cache is None:
        return {}
    groups = {}
    for layer, descs in enumerate(layer_descs):
        seen = set()
        for desc in descs:
            if desc.tag in seen:
                raise ValueError(f"duplicate cache tag {desc.tag} at layer {layer}")
            seen.add(desc.tag)
            storage = kv_cache.get_offload_storage(layer, desc.tag)
            enabled = desc.offload is not None and desc.offload.enabled
            if (storage is not None) != enabled:
                raise ValueError(
                    f"offload declaration/storage mismatch for {layer}:{desc.tag}"
                )
            if not enabled:
                continue
            shared = desc.offload.runtime_group
            key = (desc.tag, shared is not None, layer if shared is None else shared)
            groups.setdefault(key, []).append((layer, storage, desc.offload))

    plans = {}
    shared_errors: dict[torch.device, torch.Tensor] = {}
    shared_owners: dict[tuple[str, torch.device], torch.Tensor] = {}
    shared_streams: dict[tuple[str, torch.device], torch.cuda.Stream] = {}
    for (tag, _, _), entries in groups.items():
        storages = tuple(storage for _, storage, _ in entries)
        first = storages[0]
        policies = [
            (
                offload.max_selected_rows,
                offload.max_requests,
                offload.eviction_policy,
            )
            for _, _, offload in entries
        ]
        if len(set(policies)) != 1:
            raise ValueError("group descriptors must share offload policy settings")
        max_selected_rows, max_requests, eviction_policy = policies[0]
        if max_selected_rows == 0:
            max_selected_rows = None
        device = first.generations.device
        if device not in shared_errors:
            shared_errors[device] = torch.zeros((), dtype=torch.int32, device=device)
        error = shared_errors[device]
        tag_key = (tag, device)
        if tag_key not in shared_owners:
            total_blocks = int(first.generations.shape[0])
            host_rows = max(
                (total_blocks - int(first.hbm_blocks)) * int(first.rows_per_block), 1
            )
            shared_owners[tag_key] = torch.full(
                (host_rows,), 0x7FFFFFFF, dtype=torch.int32, device=device
            )
        owners = shared_owners[tag_key]
        if tag_key not in shared_streams:
            shared_streams[tag_key] = torch.cuda.Stream(device=device)
        stream = shared_streams[tag_key]
        runtime = SparseOffloadRuntime(
            storages,
            max_selected_rows=max_selected_rows,
            max_requests=max_requests,
            eviction_policy=eviction_policy,
            owners=owners,
            error=error,
            transfer_stream=stream,
            paced_fetch=_paced_fetch_enabled(paced_fetch),
        )
        for index, (layer, _, _) in enumerate(entries):
            plans[layer, tag] = LayerOffloadPlan(
                runtime, index, index == 0, index == len(entries) - 1
            )
    return plans
