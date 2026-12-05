import logging
from types import MappingProxyType
from typing import (
    AbstractSet,
    Any,
    Callable,
    Dict,
    FrozenSet,
    Iterable,
    List,
    Mapping,
    NamedTuple,
    Optional,
    Tuple,
    Type,
)
from weakref import WeakKeyDictionary

import torch
import torch.nn as nn
from rtp_llm.models_py.read_spec import (
    LoadedCheckpointTensor,
    ReadSpec,
    unwrap_checkpoint_tensor,
)

_EMPTY_MAPPING: Mapping[str, Any] = MappingProxyType({})
_EMPTY_SET: FrozenSet[str] = frozenset()
_NON_RTP_LOADED_WEIGHT_NAMES: "WeakKeyDictionary[nn.Module, set[str]]" = (
    WeakKeyDictionary()
)
_NON_RTP_RESIDENT_RUNTIME_BUFFERS: "WeakKeyDictionary[nn.Module, Tuple[str, ...]]" = (
    WeakKeyDictionary()
)

logger = logging.getLogger(__name__)

_ALLOWED_DROPPED_WEIGHT_SUFFIXES = (
    "rotary_emb.inv_freq",
    "rotary_emb.cos_cached",
    "rotary_emb.sin_cached",
    "rope.inv_freq",
)


def _is_allowed_dropped_weight(name: str) -> bool:
    return any(
        name == suffix or name.endswith(f".{suffix}")
        for suffix in _ALLOWED_DROPPED_WEIGHT_SUFFIXES
    )


def _is_float8_dtype(dtype: torch.dtype) -> bool:
    return str(dtype).startswith("torch.float8_")


class CheckpointLoadTarget(NamedTuple):
    """Resolved destination for one mapped checkpoint tensor."""

    module: nn.Module
    name: str
    custom_loader: bool


def copy_weight_(target: torch.Tensor, source: torch.Tensor, label: str) -> None:
    """Copy a checkpoint tensor without hiding quantized layout mistakes."""
    if tuple(target.shape) != tuple(source.shape):
        raise ValueError(
            f"Shape mismatch for {label}: expected {tuple(target.shape)}, "
            f"got {tuple(source.shape)}"
        )
    if target.dtype != source.dtype:
        compatible_floats = target.is_floating_point() and source.is_floating_point()
        if (
            not compatible_floats
            or _is_float8_dtype(target.dtype)
            or _is_float8_dtype(source.dtype)
        ):
            raise TypeError(
                f"Dtype mismatch for {label}: expected {target.dtype}, "
                f"got {source.dtype}"
            )
    with torch.no_grad():
        target.copy_(source)


def checkpoint_byte_span(tensor):
    start = tensor.data_ptr()
    extent = 1 + sum((n - 1) * stride for n, stride in zip(tensor.shape, tensor.stride()))
    return start, start + extent * tensor.element_size()


def validate_checkpoint_storage(named_tensors, *, allow_tied=False):
    """Validate destinations before the first write or device migration."""
    seen, by_device = set(), {}
    for name, tensor in named_tensors:
        if tensor.is_meta or not tensor.numel() or (allow_tied and id(tensor) in seen):
            continue
        seen.add(id(tensor))
        if not tensor.is_contiguous():
            width = 1
            for stride, n in sorted((s, n) for s, n in zip(tensor.stride(), tensor.shape) if n > 1):
                if stride < width:
                    raise ValueError(f"Internally overlapping checkpoint storage: {name}")
                width += (n - 1) * stride
        by_device.setdefault(tensor.device, []).append((*checkpoint_byte_span(tensor), name))
    for spans in by_device.values():
        spans.sort()
        for (_, end, left), (start, _, right) in zip(spans, spans[1:]):
            if start < end:
                raise ValueError(
                    f"tied parameter bindings or overlapping storage require an explicit adapter: {left}, {right}"
                )


def get_loaded_weight_names(module: nn.Module) -> AbstractSet[str]:
    if issubclass(type(module), RtpModule):
        return module._rtp_loaded_weight_names
    return (
        _NON_RTP_LOADED_WEIGHT_NAMES[module]
        if module in _NON_RTP_LOADED_WEIGHT_NAMES
        else _EMPTY_SET
    )


def set_loaded_weight_names(module: nn.Module, names: Iterable[str]) -> None:
    loaded = set(names)
    if issubclass(type(module), RtpModule):
        module._rtp_loaded_weight_names = loaded
    else:
        _NON_RTP_LOADED_WEIGHT_NAMES[module] = loaded


def get_resident_runtime_buffers(module: nn.Module) -> Tuple[str, ...]:
    if issubclass(type(module), RtpModule):
        return module._resident_runtime_buffers
    return (
        _NON_RTP_RESIDENT_RUNTIME_BUFFERS[module]
        if module in _NON_RTP_RESIDENT_RUNTIME_BUFFERS
        else ()
    )


def set_resident_runtime_buffers(module: nn.Module, names: Iterable[str]) -> None:
    bufs = tuple(names)
    if issubclass(type(module), RtpModule):
        module._resident_runtime_buffers = bufs
    else:
        _NON_RTP_RESIDENT_RUNTIME_BUFFERS[module] = bufs


def _has_custom_load_weights(module: nn.Module) -> bool:
    if issubclass(type(module), RtpModule):
        return type(module).load_weights is not RtpModule.load_weights
    return False


def validate_hf_checkpoint_storage(model):
    from rtp_llm.models_py.borrowed_parameters import borrowed_parameter_bindings

    borrowed = borrowed_parameter_bindings(model)
    loan_ids = {id(model.get_parameter(name)) for name in borrowed}
    def destinations():
        for path, leaf in model.named_modules(remove_duplicate=False):
            for name, tensor in (*leaf._parameters.items(), *leaf._buffers.items()):
                if tensor is None or name in leaf._non_persistent_buffers_set:
                    continue
                target = f"{path}.{name}" if path else name
                if id(tensor) in loan_ids and target not in borrowed:
                    raise PermissionError(f"Cannot write an alias of a borrowed parameter: {target}")
                yield target, tensor

    validate_checkpoint_storage(destinations(), allow_tied=True)


def _mark_loaded(module: nn.Module, name: str) -> None:
    if issubclass(type(module), RtpModule):
        loaded = module._rtp_loaded_weight_names
        if type(loaded) is not set:
            loaded = set(loaded)
            module._rtp_loaded_weight_names = loaded
        loaded.add(name)
        return
    loaded = (
        _NON_RTP_LOADED_WEIGHT_NAMES[module]
        if module in _NON_RTP_LOADED_WEIGHT_NAMES
        else None
    )
    if loaded is None:
        loaded = set()
        _NON_RTP_LOADED_WEIGHT_NAMES[module] = loaded
    loaded.add(name)


def collect_loaded_tensor_ids(module: nn.Module) -> set:
    loaded_tensor_ids = set()
    for current in module.modules():
        loaded_names = get_loaded_weight_names(current)
        for name, param in current.named_parameters(
            recurse=False, remove_duplicate=False
        ):
            if name in loaded_names:
                loaded_tensor_ids.add(id(param))
        for name, buffer in current.named_buffers(
            recurse=False, remove_duplicate=False
        ):
            if name in loaded_names and buffer is not None:
                loaded_tensor_ids.add(id(buffer))
    return loaded_tensor_ids


def _collect_tensor_alias_groups(module: nn.Module, recurse: bool = True):
    aliases = {}
    modules = module.modules() if recurse else (module,)
    for current in modules:
        for name, tensor in current.named_parameters(
            recurse=False, remove_duplicate=False
        ):
            aliases.setdefault(id(tensor), []).append(("parameter", current, name))
        for name, tensor in current.named_buffers(
            recurse=False, remove_duplicate=False
        ):
            if tensor is not None:
                aliases.setdefault(id(tensor), []).append(("buffer", current, name))
    return [
        registrations for registrations in aliases.values() if len(registrations) > 1
    ]


def _restore_tensor_aliases(alias_groups) -> None:
    for registrations in alias_groups:
        parameter_registrations = [
            item for item in registrations if item[0] == "parameter"
        ]
        for _, module, name in parameter_registrations:
            if not issubclass(type(module._parameters[name]), nn.Parameter):
                raise RuntimeError(
                    f"Parameter alias {type(module).__name__}.{name} lost Parameter type"
                )
        master_kind, master_module, master_name = (
            parameter_registrations[0] if parameter_registrations else registrations[0]
        )
        master_storage = (
            master_module._parameters
            if master_kind == "parameter"
            else master_module._buffers
        )
        shared = master_storage[master_name]
        if shared is None:
            raise RuntimeError(
                f"Shared {master_kind} {master_name!r} disappeared during migration"
            )
        for kind, current, name in registrations:
            storage = current._parameters if kind == "parameter" else current._buffers
            storage[name] = shared


def _memoize_tensor_apply(
    fn: Callable[[torch.Tensor], torch.Tensor],
) -> Callable[[torch.Tensor], torch.Tensor]:
    converted: Dict[int, torch.Tensor] = {}

    def apply_once(tensor: torch.Tensor) -> torch.Tensor:
        tensor_id = id(tensor)
        if tensor_id not in converted:
            converted[tensor_id] = fn(tensor)
        return converted[tensor_id]

    return apply_once


class CheckpointModelMixin:
    """Model-level checkpoint loading capabilities and extension points."""

    fastsafetensors_load_isolated: bool = False
    supports_custom_weight_mappings: bool = False
    supports_rank_local_checkpoint: bool = False
    supports_handler_projection_layers: bool = False
    supports_load_time_w8a8: bool = False
    supports_scratch_moe_tp_preshard: bool = False
    supports_checkpoint_weight_updates: bool = False
    supports_pp_global_weight_aliases: bool = False
    _supports_newloader_eplb: bool = False
    eplb_attention_only: bool = False
    arm_cuda_streamed_scratch: bool = False
    ppu_dense_streamed_scratch: bool = False
    tie_word_embeddings: bool = False
    normalize_lm_head_weight: bool = False
    logit_scale: float = 1.0
    _pipeline_partitioned: bool = False
    runtime_parameter_paths: Mapping[str, Any] = _EMPTY_MAPPING
    _checkpoint_weight_loader: Any = None
    _rtp_borrowed_parameter_bindings: Mapping[str, Any] = _EMPTY_MAPPING
    _rtp_borrowed_parameter_snapshots: Mapping[str, Any] = _EMPTY_MAPPING

    @classmethod
    def resolve_runtime_class(cls, config: Any) -> Type[nn.Module]:
        return cls

    def set_checkpoint_source(self, source: Any) -> None:
        pass

    def is_fixed_host_checkpoint_key(self, name: str) -> bool:
        return False

    def checkpoint_to_runtime_expert_layer(self, layer_id: int) -> int:
        return layer_id


class ResidentOwnerMixin:
    """Model-level resident T1 weight snapshot & restore lifecycle."""

    resident_after_post_load: bool = False
    _resident_bank: Any = None

    def resident_constructor_state(self) -> Optional[Dict[str, Any]]:
        return None

    def prepare_resident_weights(self) -> None:
        pass

    def prepare_resident_checkpoint_restore(self, state: Any, values: Any) -> None:
        pass

    def finish_resident_checkpoint_restore(self) -> None:
        pass


class ResidentProjectionMixin:
    """Submodule interface for derived projections stored across resident restarts."""

    def prepare_resident_projection(self) -> None:
        pass

    def resident_projection_facts(self) -> Optional[Any]:
        return None

    def restore_resident_projection(self, spec: Any, values: Any, prefix: str) -> None:
        pass

    def finish_resident_projection_restore(self) -> None:
        pass


class ExecutorWeightOwnerMixin:
    """Leaf interface for weights handed off to an underlying fused executor."""

    resident_consumed_parameters: Tuple[str, ...] = ()
    _resident_expert_inputs: Any = None

    def take_executor_weight(self, name: str) -> torch.Tensor:
        raise NotImplementedError(
            f"{type(self).__name__} must implement take_executor_weight"
        )

    def finish_resident_checkpoint_restore(self) -> None:
        pass


class ResidentParameterBinderMixin:
    """Submodule interface for binding auxiliary parameters from a resident bank."""

    def bind_resident_parameters(
        self, global_weights: Mapping[str, Any], prefix: str
    ) -> None:
        pass


class OnlineUpdateMixin:
    """Model-level online weight update and LoRA checkpoint routing hooks."""

    _weight_update_lock: Any = None

    def expand_checkpoint_tensor(
        self, name: str, tensor: Any
    ) -> Iterable[Tuple[str, Any]]:
        return ((name, tensor),)

    def online_checkpoint_name(self, name: str) -> str:
        return name

    def is_nonlocal_online_weight(self, name: str) -> bool:
        return False

    def online_weight_name_filter(self) -> Optional[Callable[[str], bool]]:
        return None

    def validate_lora_checkpoint_target(self, target: str) -> None:
        pass

    def owns_lora_checkpoint_target(self, target: str) -> bool:
        return True

    def split_lora_checkpoint_outputs(
        self, name: str, b: torch.Tensor
    ) -> Optional[Any]:
        return None


class BorrowedParameterOwnerMixin:
    """Model-level opt-in contract for borrowing target-owned Parameters."""

    def prepare_borrowed_parameters(self, bindings: Mapping[str, Any]) -> None:
        raise NotImplementedError(
            f"{type(self).__name__} must implement prepare_borrowed_parameters"
        )


class MetaCheckpointOwnerMixin:
    """Model-level opt-in contract for legacy Meta checkpoint import."""

    def load_meta_checkpoint(self, checkpoint_path: Any) -> None:
        raise NotImplementedError(
            f"{type(self).__name__} must implement load_meta_checkpoint"
        )


class EplbStatsConsumerMixin:
    """MoE leaf interface for binding dynamic EPLB routing counters."""

    def bind_eplb_stats(
        self, log_stats: Any, gpu_loads: Any, live_rows: Any = None
    ) -> None:
        raise NotImplementedError(
            f"{type(self).__name__} must implement bind_eplb_stats"
        )


class LoraFactorLeafMixin:
    """Leaf interface for sharding rank-local LoRA A/B checkpoint factors."""

    def prepare_lora_factors(
        self, name: str, a: torch.Tensor, b: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError(
            f"{type(self).__name__} must implement prepare_lora_factors"
        )


class OnlineUpdateLeafMixin:
    """Optional leaf/container routing extensions for custom online updates."""

    def online_checkpoint_target(self, target: Any) -> Any:
        return target

    def prepare_child_weight_updates(
        self, module: nn.Module, incoming: Dict[str, Any]
    ) -> Optional[List[Any]]:
        return None

    def prepare_wire_weight_updates(
        self, weights: Dict[str, Any]
    ) -> Optional[List[Any]]:
        return None


class RtpModelMixin(CheckpointModelMixin, ResidentOwnerMixin, OnlineUpdateMixin):
    """Convenience combination of model-level checkpoint, resident, and update mixins."""


class RtpModule(nn.Module):
    """Minimal streaming checkpoint base class for newloader leaf and container modules.

    Container modules inherit ``load_weights``. Specialized leaf modules may
    override it to implement sharding or layout conversion and must then own
    their post-load completeness checks.
    """

    # Minimal leaf/container loading contract (no model-level or quant-private bloat)
    WEIGHTS_MAPPER: Any = None
    shard_names: Tuple[str, ...] = ()
    quantization_aliases: Tuple[str, ...] = ()
    quant_method: Optional[Any] = None
    quant_config: Optional[Any] = None
    prefix: str = ""
    layer_idx: Optional[int] = None
    supports_independent_weight_updates: bool = False
    _post_load_done: bool = False
    _checkpoint_update_buffers: Tuple[str, ...] = ()
    _resident_runtime_buffers: Tuple[str, ...] = ()

    # Per-instance loader bookkeeping (immutable defaults; rebound on write)
    _rtp_loaded_weight_names: AbstractSet[str] = _EMPTY_SET
    _rtp_staged_load_coordinator: Any = None
    _rtp_checkpoint_load_plan: Optional[Dict[str, CheckpointLoadTarget]] = None
    _rtp_borrowed_parameter_names: FrozenSet[str] = _EMPTY_SET

    def bind_resident_runtime(self) -> None:
        """Bind process-local execution helpers after resident weight restore."""

    def encode_lora_delta(self, name: str, delta: torch.Tensor) -> torch.Tensor:
        """Transform a LoRA delta before applying it to this leaf's storage."""
        return delta

    def prepare_weight_updates(self, weights: Any) -> Optional[List[Any]]:
        """Prepare transactional online weight updates, or return None if unsupported."""
        return None

    def validate_runtime_device(self, device: torch.device) -> None:
        """Validate device-specific runtime requirements before migration."""

    def checkpoint_weight_name_filter(
        self,
    ) -> Optional[Callable[[str], bool]]:
        """Return a pre-materialization checkpoint name filter, if needed."""
        return None

    def checkpoint_read_spec(
        self, name: str, shape: tuple[int, ...]
    ) -> Optional[ReadSpec]:
        """Return this leaf's pre-materialization slice, if it is safe.

        Container traversal is implemented by ``resolve_checkpoint_read_spec``.
        Leaves should return ``None`` for layouts that still require their
        existing full-tensor ``load_weights`` implementation.
        """
        return None

    def allow_checkpoint_read_spec(self, checkpoint_name: str) -> bool:
        """Whether backend slicing may run before this model's name transforms."""
        return True

    def _resolve_checkpoint_read_spec(
        self, module: nn.Module, name: str, shape: tuple[int, ...]
    ) -> Optional[ReadSpec]:
        _, read_spec = self._resolve_checkpoint_load_plan(module, name, shape)
        return read_spec

    @staticmethod
    def _direct_checkpoint_target(
        module: nn.Module, name: str
    ) -> Optional[CheckpointLoadTarget]:
        parameter = module._parameters[name] if name in module._parameters else None
        buffer = module._buffers[name] if name in module._buffers else None
        if issubclass(type(parameter), nn.Parameter):
            return CheckpointLoadTarget(module, name, False)
        if (
            issubclass(type(buffer), torch.Tensor)
            and name not in module._non_persistent_buffers_set
        ):
            return CheckpointLoadTarget(module, name, False)
        return None

    def _resolve_checkpoint_load_plan(
        self, module: nn.Module, name: str, shape: Optional[tuple[int, ...]], *, skip_local_spec=False
    ) -> Tuple[Optional[CheckpointLoadTarget], Optional[ReadSpec]]:
        """Resolve dispatch destination and ReadSpec in one tree traversal."""
        local_spec = None
        if shape is not None and not skip_local_spec and issubclass(type(module), RtpModule):
            local_spec = module.checkpoint_read_spec(name, shape)
        if "." not in name:
            return self._direct_checkpoint_target(module, name), local_spec

        prefix, rest = name.split(".", 1)
        child = module._modules[prefix] if prefix in module._modules else None
        if child is None:
            child = self._fused_shard_target(module, prefix)
            if child is not None:
                child_spec = (
                    child.checkpoint_read_spec(name, shape)
                    if shape is not None and issubclass(type(child), RtpModule)
                    else None
                )
                return (
                    CheckpointLoadTarget(child, name, True),
                    local_spec if local_spec is not None else child_spec,
                )

        if issubclass(type(child), nn.ModuleList):
            if "." not in rest:
                return None, local_spec
            index_text, child_name = rest.split(".", 1)
            try:
                index = int(index_text)
            except ValueError:
                return None, local_spec
            if not 0 <= index < len(child):
                return None, local_spec
            target = child[index]
            if _has_custom_load_weights(target):
                child_spec = (
                    target.checkpoint_read_spec(child_name, shape)
                    if shape is not None and issubclass(type(target), RtpModule)
                    else None
                )
                return (
                    CheckpointLoadTarget(target, child_name, True),
                    local_spec if local_spec is not None else child_spec,
                )
            target_plan, child_spec = self._resolve_checkpoint_load_plan(
                target, child_name, shape
            )
            return target_plan, local_spec if local_spec is not None else child_spec

        if not issubclass(type(child), nn.Module):
            return None, local_spec
        if _has_custom_load_weights(child):
            child_spec = (
                child.checkpoint_read_spec(rest, shape)
                if shape is not None and issubclass(type(child), RtpModule)
                else None
            )
            return (
                CheckpointLoadTarget(child, rest, True),
                local_spec if local_spec is not None else child_spec,
            )
        target_plan, child_spec = self._resolve_checkpoint_load_plan(child, rest, shape)
        return target_plan, local_spec if local_spec is not None else child_spec

    def mapped_child_read_spec(self, name, shape):
        """For a composite loader that maps its input then dispatches to children."""
        mapped = self.WEIGHTS_MAPPER.map_name(name)
        return self._resolve_checkpoint_load_plan(self, mapped, shape, skip_local_spec=True)[1]

    def resolve_checkpoint_load_plan(
        self, name: str, shape: tuple[int, ...]
    ) -> Tuple[Optional[CheckpointLoadTarget], Optional[ReadSpec]]:
        """Resolve a mapped name once for backend slicing and later dispatch."""
        if type(name) is not str or not name:
            raise ValueError("checkpoint name must be a non-empty string")
        return self._resolve_checkpoint_load_plan(self, name, tuple(shape))

    def resolve_checkpoint_read_spec(
        self, name: str, shape: tuple[int, ...]
    ) -> Optional[ReadSpec]:
        """Resolve a mapped checkpoint name to its consumer's ``ReadSpec``."""
        if type(name) is not str or not name:
            raise ValueError("checkpoint name must be a non-empty string")
        return self._resolve_checkpoint_read_spec(self, name, tuple(shape))

    def requires_staged_device_postprocess(self) -> bool:
        """Whether this leaf must postprocess immediately after device migration."""
        return False

    def checkpoint_load_complete(self) -> bool:
        """Whether this leaf has all tensors needed for staged postprocessing."""
        if self.requires_staged_device_postprocess():
            raise NotImplementedError(
                f"{type(self).__name__} must implement checkpoint_load_complete() "
                "for staged streaming"
            )
        return False

    def _apply(self, fn, recurse=True):
        from rtp_llm.models_py.borrowed_parameters import borrowed_parameter_names

        borrowed_ids = set()
        modules = self.modules() if recurse else (self,)
        for current in modules:
            names = borrowed_parameter_names(current)
            if not names:
                continue
            for name in names:
                param = (
                    current._parameters[name] if name in current._parameters else None
                )
                if param is not None:
                    borrowed_ids.add(id(param))
        alias_groups = _collect_tensor_alias_groups(self, recurse=recurse)
        if borrowed_ids:
            base_apply = _memoize_tensor_apply(fn)

            def apply_once(tensor: torch.Tensor) -> torch.Tensor:
                if id(tensor) in borrowed_ids:
                    return tensor
                return base_apply(tensor)
        else:
            apply_once = _memoize_tensor_apply(fn)
        result = super()._apply(apply_once, recurse=recurse)
        _restore_tensor_aliases(alias_groups)
        return result

    def _assign_weight(self, module: nn.Module, name: str, tensor: Any) -> bool:
        tensor, _ = unwrap_checkpoint_tensor(tensor)
        if "." in name:
            prefix, rest = name.split(".", 1)
            child = module._modules[prefix] if prefix in module._modules else None
            if not issubclass(type(child), nn.Module):
                return False
            return self._assign_weight(child, rest, tensor)
        parameter = module._parameters[name] if name in module._parameters else None
        buffer = module._buffers[name] if name in module._buffers else None
        is_parameter = name in module._parameters and issubclass(
            type(parameter), nn.Parameter
        )
        is_buffer = (
            name in module._buffers
            and name not in module._non_persistent_buffers_set
            and issubclass(type(buffer), torch.Tensor)
        )
        if not is_parameter and not is_buffer:
            return False
        target = parameter if is_parameter else buffer
        copy_weight_(target, tensor, f"{module.__class__.__name__}.{name}")
        _mark_loaded(module, name)
        return True

    def _mark_weight_loaded(self, name: str) -> None:
        parameter = self._parameters[name] if name in self._parameters else None
        buffer = self._buffers[name] if name in self._buffers else None
        is_parameter = issubclass(type(parameter), nn.Parameter)
        is_persistent_buffer = (
            issubclass(type(buffer), torch.Tensor)
            and name not in self._non_persistent_buffers_set
        )
        if not is_parameter and not is_persistent_buffer:
            raise KeyError(
                f"{type(self).__name__} has no loadable parameter or persistent "
                f"buffer named {name!r}"
            )
        _mark_loaded(self, name)

    @staticmethod
    def _fused_shard_target(module: nn.Module, shard_name: str):
        matches = []
        for child in module.children():
            shard_names = (
                child.shard_names if issubclass(type(child), RtpModule) else ()
            )
            if shard_name in shard_names:
                matches.append(child)
        if len(matches) > 1:
            raise RuntimeError(
                f"Ambiguous fused shard {shard_name!r} under "
                f"{type(module).__name__}"
            )
        return matches[0] if matches else None

    def _dispatch_to_module_list(
        self, module_list: nn.ModuleList, name: str, tensor: torch.Tensor
    ) -> bool:
        if "." not in name:
            return False
        index_text, rest = name.split(".", 1)
        try:
            index = int(index_text)
        except ValueError:
            return False
        if index < 0 or index >= len(module_list):
            return False
        child = module_list[index]
        coordinator = self._rtp_staged_load_coordinator
        if coordinator is not None and coordinator.handles(child):
            self._load_child_weights(child, {rest: tensor})
            return True
        if _has_custom_load_weights(child):
            self._load_child_weights(child, {rest: tensor})
            return True
        return self._dispatch(child, rest, tensor)

    def _load_child_weights(self, child: nn.Module, weights: Any) -> None:
        """Load one custom child through the active streaming coordinator."""
        coordinator = self._rtp_staged_load_coordinator
        if coordinator is None:
            child.load_weights(weights)
            return
        coordinator.load_child(child, weights)

    def _prepare_child_weight_loading(self, child: nn.Module) -> None:
        """Prepare a staged child before a custom loader writes its storage."""
        coordinator = self._rtp_staged_load_coordinator
        if coordinator is not None:
            coordinator.prepare_child(child)

    def _finalize_child_weight_loading(self, child: nn.Module) -> None:
        """Finalize a staged child after a custom loader updates completeness."""
        coordinator = self._rtp_staged_load_coordinator
        if coordinator is not None:
            coordinator.finalize_child_if_complete(child)

    def _dispatch(self, module: nn.Module, name: str, tensor: torch.Tensor) -> bool:
        if module is self:
            load_plan = self._rtp_checkpoint_load_plan
            if load_plan is not None:
                target = load_plan[name] if name in load_plan else None
                if target is not None:
                    if target.custom_loader:
                        self._load_child_weights(target.module, {target.name: tensor})
                        return True
                    return self._assign_weight(target.module, target.name, tensor)
        if "." not in name:
            return self._assign_weight(module, name, tensor)
        prefix, rest = name.split(".", 1)
        child = module._modules[prefix] if prefix in module._modules else None
        if child is None:
            child = self._fused_shard_target(module, prefix)
            if child is not None:
                self._load_child_weights(child, {name: tensor})
                return True
        if issubclass(type(child), nn.ModuleList):
            return self._dispatch_to_module_list(child, rest, tensor)
        if not issubclass(type(child), nn.Module):
            return False
        coordinator = self._rtp_staged_load_coordinator
        if coordinator is not None and coordinator.handles(child):
            self._load_child_weights(child, {rest: tensor})
            return True
        if _has_custom_load_weights(child):
            self._load_child_weights(child, {rest: tensor})
            return True
        return self._dispatch(child, rest, tensor)

    def load_weights(self, weights: Any) -> None:
        iterator = weights.items() if issubclass(type(weights), dict) else weights
        dropped: List[str] = []
        for name, tensor in iterator:
            if type(name) is not str or not issubclass(
                type(tensor), (torch.Tensor, LoadedCheckpointTensor)
            ):
                raise TypeError(
                    "Weights must be (str, torch.Tensor or "
                    "LoadedCheckpointTensor) pairs"
                )
            if not self._dispatch(self, name, tensor):
                dropped.append(name)

        unexpected = [name for name in dropped if not _is_allowed_dropped_weight(name)]
        if unexpected:
            sample = unexpected[:10]
            suffix = (
                f" (+{len(unexpected) - len(sample)} more)"
                if len(unexpected) > 10
                else ""
            )
            raise RuntimeError(
                f"{self.__class__.__name__} could not dispatch checkpoint tensors "
                f"{sample}{suffix}"
            )
        if dropped:
            logger.info(
                "%s ignored known non-persistent tensors: %s",
                self.__class__.__name__,
                dropped[:10],
            )

    def validate_weights_loaded(self, loaded_tensor_ids=None) -> None:
        missing: List[str] = []
        if loaded_tensor_ids is None:
            loaded_tensor_ids = collect_loaded_tensor_ids(self)

        def visit(module: nn.Module, prefix: str) -> None:
            for name, param in module.named_parameters(recurse=False):
                if id(param) not in loaded_tensor_ids:
                    missing.append(prefix + name)
            for name, buffer in module.named_buffers(recurse=False):
                if name in module._non_persistent_buffers_set or buffer is None:
                    continue
                if id(buffer) not in loaded_tensor_ids:
                    missing.append(prefix + name)
            for name, child in module.named_children():
                child_prefix = f"{prefix}{name}."
                if _has_custom_load_weights(child):
                    continue
                visit(child, child_prefix)

        visit(self, "")
        if missing:
            sample = missing[:10]
            suffix = (
                f" (+{len(missing) - len(sample)} more)" if len(missing) > 10 else ""
            )
            raise RuntimeError(
                f"{self.__class__.__name__} is missing required checkpoint parameters: "
                f"{sample}{suffix}"
            )

    def process_weights_after_loading(self) -> None:
        """Perform device-dependent layout conversion after integrity validation."""

    def process_weights_during_staged_load(self) -> None:
        """Release staging storage. The reader can still be communicating with peers.

        A staged leaf whose runtime construction uses collectives must defer that
        part to process_weights_after_loading, called again after reader closure.
        """
        self.process_weights_after_loading()
