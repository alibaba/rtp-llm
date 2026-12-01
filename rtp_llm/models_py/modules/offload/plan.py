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


def offload_plan_signature(kv_cache, layer_descs) -> tuple:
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
                    getattr(desc.offload, "runtime_group", None),
                    getattr(desc.offload, "max_selected_rows", None),
                    getattr(desc.offload, "max_requests", 1),
                    getattr(desc.offload, "eviction_policy", "rr"),
                    storage.hbm_blocks,
                    storage.rows_per_block,
                    tensor_signature(storage.generations),
                    tuple(tensor_signature(p) for p in storage.host_planes),
                    tuple(tensor_signature(p) for p in storage.resident_planes),
                )
            )
    return tuple(result)


def build_offload_plans(
    kv_cache, layer_descs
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
            shared = getattr(desc.offload, "runtime_group", None)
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
                getattr(offload, "max_selected_rows", None),
                getattr(offload, "max_requests", 1),
                getattr(offload, "eviction_policy", "rr"),
            )
            for _, _, offload in entries
        ]
        if len(set(policies)) != 1:
            raise ValueError("group descriptors must share offload policy settings")
        max_selected_rows, max_requests, eviction_policy = policies[0]
        if max_selected_rows == 0:
            max_selected_rows = None
        device = first.generations.device
        error = shared_errors.get(device)
        if error is None:
            error = torch.zeros((), dtype=torch.int32, device=device)
            shared_errors[device] = error
        tag_key = (tag, device)
        owners = shared_owners.get(tag_key)
        if owners is None:
            total_blocks = int(first.generations.shape[0])
            host_rows = max(
                (total_blocks - int(first.hbm_blocks)) * int(first.rows_per_block), 1
            )
            owners = torch.full(
                (host_rows,), 0x7FFFFFFF, dtype=torch.int32, device=device
            )
            shared_owners[tag_key] = owners
        stream = shared_streams.get(tag_key)
        if stream is None:
            stream = torch.cuda.Stream(device=device)
            shared_streams[tag_key] = stream
        runtime = SparseOffloadRuntime(
            storages,
            max_selected_rows=max_selected_rows,
            max_requests=max_requests,
            eviction_policy=eviction_policy,
            owners=owners,
            error=error,
            transfer_stream=stream,
        )
        for index, (layer, _, _) in enumerate(entries):
            plans[layer, tag] = LayerOffloadPlan(
                runtime, index, index == 0, index == len(entries) - 1
            )
    return plans
