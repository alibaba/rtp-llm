"""Model-agnostic CUDA VMM storage for co-located RL sleep/wake weights.

Reuses the CUDA VMM allocation primitive in :mod:`rtp_llm.resident_weights.vmm`
(with ``shareable=False`` local allocations that support ``unmap_for_sleep`` and
``remap``) and implements the same ``WeightDict`` init-time transform protocol
(``init_tensors``, ``init_scalar``, ``should_consume``) as
:class:`rtp_llm.resident_weights.weights.ResidentWeights`.

Sleep releases physical backing while retaining every virtual address; wake
remaps fresh physical pages onto the exact same virtual addresses, zeroes any
registered trailing padding slices, and verifies that every live model weight
and registered compute reader kept its startup layout and storage identity.
"""

from __future__ import annotations

import gc
import hashlib
import json
import logging
import weakref
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional, Sequence

import torch

from rtp_llm.model_loader.model_weight_info import (
    ensure_weight_dicts,
    normalize_scope_to_layer_id,
)
from rtp_llm.resident_weights import vmm as _vmm
from rtp_llm.resident_weights.vmm import VmmAllocation, _CudaArrayBridge

logger = logging.getLogger(__name__)

_DEDICATED_MIN_BYTES = 1 << 20
_PACK_CHUNK_BYTES = 16 << 20
_STORAGE_ALIGNMENT = 512
_MANAGERS: "weakref.WeakSet[RlVmmWeightManager]" = weakref.WeakSet()


def is_available(device: int) -> bool:
    """Whether ``device`` supports process-local CUDA VMM sleep/wake."""
    return _vmm.is_available(device, require_fd_export=False)


def allocation_granularity(device: int) -> int:
    return _vmm.allocation_granularity(device, shareable=False)


def round_up_to_granularity(nbytes: int, device: int) -> int:
    return _vmm.round_up_to_granularity(nbytes, device, shareable=False)


@dataclass(frozen=True)
class _StorageRange:
    ptr: int
    nbytes: int
    device: torch.device

    @classmethod
    def of(cls, storage: torch.UntypedStorage) -> "_StorageRange":
        return cls(int(storage.data_ptr()), int(storage.nbytes()), storage.device)


@dataclass(frozen=True)
class _StorageBinding:
    allocation: VmmAllocation
    offset_bytes: int
    nbytes: int
    tag: str


@dataclass(frozen=True)
class _ComputeReaderEntry:
    label: str
    owner_ref: weakref.ReferenceType
    reader: Callable[[Any], Optional[torch.Tensor]]


def _bytes_of(storage: torch.UntypedStorage) -> torch.Tensor:
    return torch.empty(0, dtype=torch.uint8, device=storage.device).set_(
        storage, 0, (storage.nbytes(),), (1,)
    )


def _view(
    storage: torch.UntypedStorage,
    dtype: torch.dtype,
    storage_offset: int,
    shape,
    strides,
) -> torch.Tensor:
    return torch.empty(0, dtype=dtype, device=storage.device).set_(
        storage, storage_offset, tuple(shape), tuple(strides)
    )


class _VmmPacker:
    """Places large storages in dedicated allocations (so consumed inputs reap)
    and packs small storages into 16 MiB chunks."""

    def __init__(self, manager: "RlVmmWeightManager", tag: str):
        self.manager = manager
        self.tag = tag
        self.chunk: Optional[VmmAllocation] = None
        self.used = 0

    def place(self, nbytes: int) -> tuple[VmmAllocation, int]:
        if nbytes <= 0:
            raise ValueError(f"cannot pack empty VMM storage of {nbytes} bytes")
        if nbytes >= _DEDICATED_MIN_BYTES:
            allocation = self.manager._new_allocation(self.tag, nbytes)
            return allocation, 0
        offset = (
            (self.used + _STORAGE_ALIGNMENT - 1)
            // _STORAGE_ALIGNMENT
            * _STORAGE_ALIGNMENT
        )
        if self.chunk is None or offset + nbytes > self.chunk.size_bytes:
            self.chunk = self.manager._new_allocation(self.tag, _PACK_CHUNK_BYTES)
            offset = 0
        self.used = offset + nbytes
        return self.chunk, offset


class RlVmmWeightManager:
    """Own process-local sleepable VMM weights for one RL rollout GPU process."""

    def __init__(self, device: str | torch.device):
        self.device = torch.device(device)
        if self.device.type != "cuda" or self.device.index is None:
            raise ValueError(
                f"RL VMM weights require an indexed CUDA device, got {device}"
            )
        if not is_available(int(self.device.index)):
            raise RuntimeError(f"CUDA VMM is unavailable on {self.device}")
        self.device_index = int(self.device.index)
        self._allocations: list[VmmAllocation] = []
        self._allocation_tags: dict[VmmAllocation, str] = {}
        self._packer = _VmmPacker(self, "weights")
        self._source_storage_map: dict[
            _StorageRange, tuple[torch.UntypedStorage, _StorageBinding]
        ] = {}
        self._storage_bindings: dict[_StorageRange, _StorageBinding] = {}
        self._allocation_owner_refs: dict[
            VmmAllocation, list[weakref.ReferenceType]
        ] = {}
        self._consumed_loaded_keys: set[tuple[Optional[int], str]] = set()
        self._init_storage_refs: dict[
            tuple[Optional[int], str], tuple[_StorageBinding, weakref.ReferenceType]
        ] = {}
        self._compute_readers: dict[str, _ComputeReaderEntry] = {}
        self._zero_on_remap: list[torch.Tensor] = []
        self._bound_dicts: list[Any] = []
        self._startup_tensor_addresses: Optional[dict[str, dict]] = None
        self._loader = None
        self._py_model_ref: Optional[weakref.ReferenceType] = None
        self._sealed = False
        self._reaped_allocations_total = 0
        self._reaped_bytes_total = 0
        _MANAGERS.add(self)

    def _new_allocation(self, tag: str, nbytes: int) -> VmmAllocation:
        if tag != "weights":
            raise ValueError(f"unsupported RL VMM allocation tag {tag!r}")
        size_bytes = round_up_to_granularity(nbytes, self.device_index)
        try:
            allocation = VmmAllocation.create(
                size_bytes, self.device_index, shareable=False
            )
        except RuntimeError as exc:
            if not _vmm.is_out_of_memory(exc):
                raise
            # Release freed PyTorch caching-allocator blocks back to the CUDA
            # driver so cuMemCreate can reclaim memory vacated by earlier layers.
            torch.cuda.empty_cache()
            allocation = VmmAllocation.create(
                size_bytes, self.device_index, shareable=False
            )
        self._allocations.append(allocation)
        self._allocation_tags[allocation] = tag
        self._allocation_owner_refs[allocation] = []
        return allocation

    def _storage_in_vmm(
        self, source: torch.UntypedStorage, tag: str
    ) -> tuple[torch.UntypedStorage, _StorageBinding, weakref.ReferenceType]:
        source_range = _StorageRange.of(source)
        previous = self._source_storage_map.get(source_range)
        if previous is not None:
            storage, binding = previous
            if binding.tag != tag:
                raise RuntimeError(
                    f"one source storage is assigned to both {binding.tag!r} and {tag!r} VMM tags"
                )
            refs = self._allocation_owner_refs[binding.allocation]
            return storage, binding, refs[-1]

        allocation, offset = self._packer.place(int(source.nbytes()))
        storage, bridge = allocation.as_torch_storage(offset, int(source.nbytes()))
        _bytes_of(storage).copy_(_bytes_of(source))
        binding = _StorageBinding(allocation, offset, int(source.nbytes()), tag)
        target_range = _StorageRange.of(storage)
        self._storage_bindings[target_range] = binding
        self._source_storage_map[source_range] = (storage, binding)
        bridge_ref = weakref.ref(bridge)
        self._allocation_owner_refs[allocation].append(bridge_ref)
        return storage, binding, bridge_ref

    def _bind_weight_dicts(self, weights) -> None:
        bound = ensure_weight_dicts(weights)
        for wd in bound:
            wd.bind(self)
        self._bound_dicts = bound

    def _unbind_weight_dicts(self) -> None:
        for wd in self._bound_dicts:
            if wd.manager is self:
                wd.unbind()
        self._bound_dicts = []

    def pack_model_weights(self, weights, loader) -> dict:
        """Rehome loader outputs into VMM before any Python model consumer is constructed.

        Streams per-tensor without keeping an extra list of strong tensor references so
        source CUDA blocks are released immediately as each weight moves into VMM.
        """
        if self._sealed:
            raise RuntimeError(
                "cannot pack model weights after VMM addresses were sealed"
            )
        self._loader = loader
        static_table_keys, static_meta_keys = loader.get_rl_static_target_keys(weights)
        static_keys = static_table_keys | static_meta_keys
        non_vmm_target_keys = loader.get_rl_non_vmm_target_keys()

        # Pass 1: count storage aliases using pure address-range keys (zero strong refs).
        remaining_by_storage: dict[_StorageRange, int] = {}
        scopes = [(None, weights.global_weights)] + list(enumerate(weights.weights))
        for layer_id, mapping in scopes:
            for name, tensor in mapping.items():
                key = (layer_id, name)
                if key in static_keys or tensor.device.type != "cuda":
                    continue
                if tensor.device.index != self.device_index:
                    raise ValueError(
                        f"RL VMM weight {key!r} is on {tensor.device}, expected {self.device}"
                    )
                if key in non_vmm_target_keys:
                    continue
                srange = _StorageRange.of(tensor.untyped_storage())
                remaining_by_storage[srange] = remaining_by_storage.get(srange, 0) + 1

        # Pass 2: migrate one weight at a time and release each source storage immediately.
        with torch.cuda.device(self.device):
            for layer_id, mapping in scopes:
                for name in list(mapping.keys()):
                    key = (layer_id, name)
                    tensor = mapping[name]
                    if (
                        key in static_keys
                        or tensor.device.type != "cuda"
                        or key in non_vmm_target_keys
                    ):
                        continue
                    source_storage = tensor.untyped_storage()
                    srange = _StorageRange.of(source_storage)
                    vmm_storage, _, _ = self._storage_in_vmm(source_storage, "weights")
                    view = _view(
                        vmm_storage,
                        tensor.dtype,
                        tensor.storage_offset(),
                        tensor.shape,
                        tensor.stride(),
                    )
                    with torch.inference_mode(tensor.is_inference()):
                        mapping[name] = view
                    del view, tensor, source_storage
                    left = remaining_by_storage[srange] - 1
                    remaining_by_storage[srange] = left
                    if left == 0:
                        self._source_storage_map.pop(srange, None)
                # Flush freed cudaMalloc blocks back to the driver per scope so
                # cuMemCreate does not double-hold all 78+ GiB weights during pack.
                torch.cuda.empty_cache()

        self._source_storage_map.clear()
        self._bind_weight_dicts(weights)
        torch.cuda.empty_cache()
        return self.inventory_summary()

    # ---- WeightDict init-time transform protocol (shared with ResidentWeights) ----

    def init_tensors(
        self,
        weight_dict: Mapping[str, torch.Tensor],
        scope: Any,
        transform_key: str,
        output_names: Sequence[str],
        consumed_names: Sequence[str],
        builder: Callable[[], Optional[Sequence[torch.Tensor]]],
    ) -> Optional[tuple[torch.Tensor, ...]]:
        """Pack initialization-time derived weights into VMM and reap consumed inputs."""
        if self._sealed:
            raise RuntimeError(
                f"RL VMM cannot run init_tensors({transform_key!r}) after sealing"
            )
        out = builder()
        if out is None:
            # Optional branch not taken: do not mark consumed_names as consumed.
            return None
        items = list(out)
        if len(items) != len(output_names) or not all(
            isinstance(item, torch.Tensor) for item in items
        ):
            raise RuntimeError(
                f"RL VMM transform {transform_key!r} for scope {scope} returned "
                f"{len(items)} values for {len(output_names)} output names"
            )
        del out
        layer_id = normalize_scope_to_layer_id(scope)
        for name in consumed_names:
            self._consumed_loaded_keys.add((layer_id, name))

        has_cuda = False
        with torch.cuda.device(self.device):
            for idx, (out_name, tensor) in enumerate(zip(output_names, items)):
                if tensor.device.type != "cuda":
                    continue
                has_cuda = True
                if tensor.device.index != self.device_index:
                    raise ValueError(
                        f"RL VMM transform {transform_key!r} output {out_name!r} is on "
                        f"{tensor.device}, expected {self.device}"
                    )
                existing = self.allocation_of(tensor)
                if existing is not None:
                    refs = self._allocation_owner_refs[existing.allocation]
                    bridge_ref = refs[-1] if refs else None
                    if bridge_ref is not None:
                        self._init_storage_refs[(layer_id, out_name)] = (
                            existing,
                            bridge_ref,
                        )
                    continue
                storage, binding, bridge_ref = self._storage_in_vmm(
                    tensor.untyped_storage(), "weights"
                )
                packed = _view(
                    storage,
                    tensor.dtype,
                    tensor.storage_offset(),
                    tensor.shape,
                    tensor.stride(),
                )
                with torch.inference_mode(tensor.is_inference()):
                    items[idx] = packed
                self._init_storage_refs[(layer_id, out_name)] = (binding, bridge_ref)
                del tensor
            self._source_storage_map.clear()

        if consumed_names:
            self._reap_unowned_allocations()
        if has_cuda:
            torch.cuda.empty_cache()
        return tuple(items)

    def init_scalar(
        self, scope: Any, scalar_key: str, builder: Callable[[], Any]
    ) -> Any:
        return builder()

    def should_consume(
        self,
        weight_dict: Mapping[str, torch.Tensor],
        scope: Any,
        consumed_names: Sequence[str],
    ) -> bool:
        layer_id = normalize_scope_to_layer_id(scope)
        for name in consumed_names:
            self._consumed_loaded_keys.add((layer_id, name))
        return True

    def register_compute_reader(
        self,
        scope: Any,
        name: str,
        *,
        owner: Any,
        reader: Callable[[Any], Optional[torch.Tensor]],
    ) -> None:
        """Register the live compute tensor read by a module's forward/CUDA graph.

        Uses a weak reference to ``owner`` plus a lightweight accessor so verification
        checks the actual compute tensor (including views/transposes like CudaF16Linear)
        without hardcoding model attribute paths inside ``rl_vmm``.
        """
        layer_id = normalize_scope_to_layer_id(scope)
        prefix = "global" if layer_id is None else f"layer.{layer_id}"
        label = f"{prefix}.{name}"
        if label in self._compute_readers:
            raise ValueError(
                f"duplicate RL VMM compute reader registration for {label!r}"
            )
        self._compute_readers[label] = _ComputeReaderEntry(
            label=label,
            owner_ref=weakref.ref(owner),
            reader=reader,
        )

    def bind_model(self, py_model) -> None:
        self._py_model_ref = weakref.ref(py_model)

    def pack_tensor(
        self, tensor: torch.Tensor, *, tag: str = "weights"
    ) -> torch.Tensor:
        """Pack one final model-local compute tensor before graph capture."""
        if tag != "weights":
            raise ValueError(f"unsupported RL VMM weight tag {tag!r}")
        if tensor.device.type != "cuda" or tensor.device.index != self.device_index:
            raise ValueError(f"cannot pack non-local CUDA tensor {tensor.device}")
        if self.allocation_of(tensor) is not None:
            return tensor
        with torch.cuda.device(self.device):
            storage, _, _ = self._storage_in_vmm(tensor.untyped_storage(), tag)
            view = _view(
                storage,
                tensor.dtype,
                tensor.storage_offset(),
                tensor.shape,
                tensor.stride(),
            )
            self._source_storage_map.clear()
        with torch.inference_mode(tensor.is_inference()):
            return view

    def register_zero_on_remap(self, tensor: torch.Tensor) -> None:
        binding = self.allocation_of(tensor)
        if binding is None or binding.tag != "weights":
            raise ValueError("remap zero ranges must be views of sleepable VMM weights")
        if tensor.numel() > 0:
            self._zero_on_remap.append(tensor)

    def allocation_of(self, tensor: torch.Tensor) -> Optional[_StorageBinding]:
        if not isinstance(tensor, torch.Tensor) or tensor.device.type != "cuda":
            return None
        try:
            return self._storage_bindings.get(
                _StorageRange.of(tensor.untyped_storage())
            )
        except Exception:
            return None

    def owns_tensor(self, tensor: torch.Tensor) -> bool:
        return self.allocation_of(tensor) is not None

    def seal_after_initialize(
        self,
        py_model,
        weights,
        on_sealed: Optional[Callable[[dict], None]] = None,
    ) -> None:
        """Wrap ``py_model.initialize`` so VMM seals once on its first successful call.

        Mirrors ``ResidentWeights._wrap_model_initialize``: a failed initialize() does
        not seal, and a subsequent initialize() call (e.g., graph capture re-entry) is
        a no-op without re-registering or failing.
        """
        original = py_model.initialize

        def initialize(*args, **kwargs):
            result = original(*args, **kwargs)
            if result and not self._sealed:
                inventory = self.finish_after_initialize(weights, py_model)
                if on_sealed is not None:
                    on_sealed(inventory)
            return result

        py_model.initialize = initialize

    def finish_after_initialize(self, weights, py_model) -> dict:
        """Reap cold-load temporaries and verify live owners before graph capture."""
        if self._sealed:
            return self.verify_live_owners(weights, py_model)
        torch.cuda.synchronize(self.device)
        gc.collect()
        reaped_count, reaped_bytes = self._reap_unowned_allocations()
        torch.cuda.empty_cache()
        self._unbind_weight_dicts()
        self._sealed = True
        self.bind_model(py_model)
        if self._reaped_bytes_total > 0 or reaped_bytes > 0:
            logger.info(
                "RL VMM reaped unowned cold-load allocations: seal_reaped=%d (%.2f MiB), "
                "total_reaped=%d (%.2f MiB)",
                reaped_count,
                reaped_bytes / (1 << 20),
                self._reaped_allocations_total,
                self._reaped_bytes_total / (1 << 20),
            )
        return self.verify_live_owners(weights, py_model)

    def _collect_live_records(
        self, weights, *, require_mapped: bool
    ) -> dict[str, dict]:
        if self._loader is None:
            raise RuntimeError(
                "RL VMM manager was not initialized from the model loader"
            )
        static_table_keys, static_meta_keys = self._loader.get_rl_static_target_keys(
            weights
        )
        static_keys = static_table_keys | static_meta_keys
        non_vmm_target_keys = self._loader.get_rl_non_vmm_target_keys()
        records: dict[str, dict] = {}

        for layer_id, mapping in [(None, weights.global_weights)] + list(
            enumerate(weights.weights)
        ):
            for name, tensor in mapping.items():
                binding = self.allocation_of(tensor)
                if (layer_id, name) in static_keys:
                    if binding is not None:
                        raise RuntimeError(
                            f"static target {(layer_id, name)!r} must remain outside sleepable VMM storage"
                        )
                    records[f"{layer_id}:{name}"] = self._tensor_address_record(
                        tensor,
                        None,
                        tag=(
                            "static_cpu"
                            if tensor.device.type == "cpu"
                            else "static_metadata"
                        ),
                    )
                    continue
                if (layer_id, name) in non_vmm_target_keys:
                    if binding is not None:
                        raise RuntimeError(
                            f"non-VMM target {(layer_id, name)!r} must remain in its original Torch storage"
                        )
                    records[f"{layer_id}:{name}"] = self._tensor_address_record(
                        tensor, None, tag="non_vmm_resident"
                    )
                    continue
                if tensor.device.type != "cuda":
                    raise RuntimeError(
                        f"mutable RL model weight {(layer_id, name)!r} is not on CUDA: {tensor.device}"
                    )
                if binding is None:
                    raise RuntimeError(
                        f"live CUDA model weight {(layer_id, name)!r} is not VMM-backed"
                    )
                if require_mapped and not binding.allocation.mapped:
                    raise RuntimeError(
                        f"live CUDA model weight {(layer_id, name)!r} is unmapped"
                    )
                records[f"{layer_id}:{name}"] = self._tensor_address_record(
                    tensor, binding
                )

        # Registered compute readers (generic across all models and derived layouts).
        for label, entry in sorted(self._compute_readers.items()):
            owner = entry.owner_ref()
            if owner is None:
                raise RuntimeError(
                    f"RL VMM registered compute reader {label!r} owner was garbage-collected"
                )
            tensor = entry.reader(owner)
            if tensor is None:
                continue
            if not isinstance(tensor, torch.Tensor):
                raise RuntimeError(
                    f"RL VMM compute reader {label!r} did not return a torch.Tensor"
                )
            binding = self.allocation_of(tensor)
            if binding is None or binding.tag != "weights":
                raise RuntimeError(f"RL VMM compute reader {label!r} is not VMM-backed")
            if require_mapped and not binding.allocation.mapped:
                raise RuntimeError(f"RL VMM compute reader {label!r} is unmapped")
            records[f"reader:{label}"] = self._tensor_address_record(tensor, binding)

        # Registered streaming Refit targets (guarantees refittable transformed targets are VMM-backed).
        registry = getattr(weights, "get_refit_registry", lambda: None)()
        if registry is not None:
            for key, resolved in sorted(
                registry.resolve_all().items(),
                key=lambda item: (-1 if item[0][0] is None else item[0][0], item[0][1]),
            ):
                tensor = resolved.tensor
                binding = self.allocation_of(tensor)
                if binding is None or binding.tag != "weights":
                    raise RuntimeError(
                        f"RL VMM refit target {key!r} compute tensor is not VMM-backed"
                    )
                if require_mapped and not binding.allocation.mapped:
                    raise RuntimeError(
                        f"RL VMM refit target {key!r} compute tensor is unmapped"
                    )
                records[f"refit:{key[0]}:{key[1]}"] = self._tensor_address_record(
                    tensor, binding
                )

        return records

    def _log_untracked_parameter_diagnostics(self, weights, py_model) -> None:
        """Diagnostic-only check for non-VMM nn.Parameters on py_model (never hard-fails)."""
        if py_model is None or not hasattr(py_model, "named_parameters"):
            return
        known_ptrs: set[int] = set()
        for mapping in [weights.global_weights] + list(weights.weights):
            for tensor in mapping.values():
                if isinstance(tensor, torch.Tensor) and tensor.device.type == "cuda":
                    known_ptrs.add(int(tensor.untyped_storage().data_ptr()))
        untracked = []
        for name, param in py_model.named_parameters():
            if not isinstance(param, torch.Tensor) or param.device.type != "cuda":
                continue
            if self.allocation_of(param) is not None:
                continue
            if int(param.untyped_storage().data_ptr()) in known_ptrs:
                continue
            untracked.append((name, param.numel() * param.element_size()))
        if untracked:
            total_bytes = sum(nbytes for _, nbytes in untracked)
            logger.warning(
                "RL VMM diagnostic: %d CUDA nn.Parameters (%.2f MiB) outside VMM: %s",
                len(untracked),
                total_bytes / (1 << 20),
                untracked[:8],
            )

    def verify_live_owners(self, weights, py_model) -> dict:
        """Validate all live loader targets, registered compute readers, and VMM owners."""
        if not self._sealed:
            raise RuntimeError(
                "RL VMM addresses must be sealed before owner verification"
            )
        records = self._collect_live_records(weights, require_mapped=True)

        # Verify every recorded init-transform output still has a live backing bridge.
        dead_outputs = [
            f"{scope}/{name}"
            for (scope, name), (_, bridge_ref) in sorted(
                self._init_storage_refs.items(),
                key=lambda item: (-1 if item[0][0] is None else item[0][0], item[0][1]),
            )
            if bridge_ref() is None
        ]
        if dead_outputs:
            raise RuntimeError(
                f"RL VMM init-transform outputs dropped before graph capture: {dead_outputs[:8]}"
            )

        orphaned = []
        for index, allocation in enumerate(self._allocations):
            if not any(
                ref() is not None for ref in self._allocation_owner_refs[allocation]
            ):
                orphaned.append(f"weights[{index}]@{allocation.ptr:#x}")
        if orphaned:
            raise RuntimeError(
                f"RL VMM allocations have no live torch storage owners: {orphaned[:8]}"
            )

        self._log_untracked_parameter_diagnostics(weights, py_model)
        self._startup_tensor_addresses = records
        return self.inventory_summary(records)

    def _reap_unowned_allocations(self) -> tuple[int, int]:
        """Release VMM allocations whose last Torch storage owner died during init."""
        keep = []
        to_reap = []
        for allocation in self._allocations:
            if any(
                ref() is not None for ref in self._allocation_owner_refs[allocation]
            ):
                keep.append(allocation)
            else:
                to_reap.append(allocation)
        reaped_count = 0
        reaped_bytes = 0
        if to_reap:
            # Cold-init transforms (MegaMoE W13 interleave, GDN copy_) queue async
            # GPU reads from source VMM tensors and drop the Python reference before
            # returning. Synchronize before unmapping so queued kernels finish first.
            if torch.cuda.is_available():
                torch.cuda.synchronize(self.device)
            for allocation in to_reap:
                reaped_count += 1
                reaped_bytes += allocation.size_bytes
                allocation.close()
                self._allocation_owner_refs.pop(allocation, None)
                self._allocation_tags.pop(allocation, None)
                for key, binding in list(self._storage_bindings.items()):
                    if binding.allocation is allocation:
                        del self._storage_bindings[key]
                if self._packer.chunk is allocation:
                    self._packer.chunk = None
                    self._packer.used = 0
        self._allocations = keep
        self._reaped_allocations_total += reaped_count
        self._reaped_bytes_total += reaped_bytes
        return reaped_count, reaped_bytes

    @staticmethod
    def _tensor_address_record(
        tensor: torch.Tensor,
        binding: Optional[_StorageBinding],
        *,
        tag: Optional[str] = None,
    ) -> dict:
        storage = tensor.untyped_storage()
        return {
            "data_ptr": int(tensor.data_ptr()),
            "storage_ptr": int(storage.data_ptr()),
            "storage_nbytes": int(storage.nbytes()),
            "storage_offset": int(tensor.storage_offset()),
            "shape": list(tensor.shape),
            "stride": list(tensor.stride()),
            "dtype": str(tensor.dtype),
            "tag": tag or (binding.tag if binding is not None else "ordinary"),
            "allocation_ptr": (
                int(binding.allocation.ptr)
                if binding is not None and binding.allocation.ptr is not None
                else None
            ),
            "allocation_bytes": (
                binding.allocation.size_bytes if binding is not None else None
            ),
        }

    def unmap_sleepable(self) -> int:
        released = 0
        with torch.cuda.device(self.device):
            for allocation in self._allocations:
                released += allocation.unmap_for_sleep()
        return released

    def remap_sleepable(self) -> None:
        with torch.cuda.device(self.device):
            for allocation in self._allocations:
                allocation.remap()
            for tensor in self._zero_on_remap:
                tensor.zero_()
            # The native control path publishes residency immediately after this
            # call, and any zeroed padding slices are read by captured GEMMs.
            torch.cuda.synchronize(self.device)

    def verify_remapped_weights(self, weights) -> dict:
        if self._startup_tensor_addresses is None:
            raise RuntimeError(
                "RL VMM startup tensor address manifest was not recorded"
            )
        current = self._collect_live_records(weights, require_mapped=True)
        expected = self._startup_tensor_addresses
        if current != expected:
            changed = [
                key
                for key in set(current) | set(expected)
                if current.get(key) != expected.get(key)
            ]
            raise RuntimeError(
                f"RL VMM live target addresses/layout changed during remap: {sorted(changed)[:8]}"
            )
        return self.inventory_summary(current)

    def inventory_summary(self, tensors: Optional[dict] = None) -> dict:
        allocations = []
        tag_bytes = {"weights": 0}
        mapped_tag_bytes = {"weights": 0}
        for allocation in self._allocations:
            tag = self._allocation_tags.get(allocation, "weights")
            tag_bytes[tag] = tag_bytes.get(tag, 0) + allocation.size_bytes
            if allocation.mapped:
                mapped_tag_bytes[tag] = (
                    mapped_tag_bytes.get(tag, 0) + allocation.size_bytes
                )
            allocations.append(
                {
                    "tag": tag,
                    "va": allocation.ptr,
                    "size_bytes": allocation.size_bytes,
                    "mapped": allocation.mapped,
                }
            )
        allocations.sort(key=lambda item: (item["tag"], item["va"] or 0))
        payload = {
            "device": str(self.device),
            "tag_bytes": tag_bytes,
            "mapped_tag_bytes": mapped_tag_bytes,
            "reaped_allocations": self._reaped_allocations_total,
            "reaped_bytes": self._reaped_bytes_total,
            "allocations": allocations,
            "tensors": tensors or {},
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        payload["inventory_sha256"] = hashlib.sha256(canonical.encode()).hexdigest()
        return payload


def manager_for_tensor(tensor: torch.Tensor) -> Optional[RlVmmWeightManager]:
    for manager in list(_MANAGERS):
        if manager.owns_tensor(tensor):
            return manager
    return None


def pack_if_rl_vmm(
    tensor: torch.Tensor, reference: torch.Tensor
) -> tuple[torch.Tensor, Optional[RlVmmWeightManager]]:
    manager = manager_for_tensor(reference)
    if manager is None:
        return tensor, None
    return manager.pack_tensor(tensor, tag="weights"), manager


def register_compute_reader(
    weight_dict: Mapping[str, torch.Tensor],
    name: str,
    *,
    owner: Any,
    reader: Callable[[Any], Optional[torch.Tensor]],
) -> bool:
    """Register a live compute reader when ``weight_dict`` is bound to an RL VMM manager."""
    manager = getattr(weight_dict, "manager", None)
    if not isinstance(manager, RlVmmWeightManager):
        return False
    scope = getattr(weight_dict, "scope", "global")
    manager.register_compute_reader(scope, name, owner=owner, reader=reader)
    return True


def register_zero_on_remap(tensor: torch.Tensor) -> bool:
    """Register a zero-padded slice to re-zero after VMM remap when owned by RL VMM."""
    manager = manager_for_tensor(tensor)
    if manager is None:
        return False
    manager.register_zero_on_remap(tensor)
    return True
