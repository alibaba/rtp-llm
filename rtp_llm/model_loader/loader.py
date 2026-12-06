import dataclasses
import enum
import functools
import gc
import json
import logging
import operator
import os
import time
from collections import OrderedDict
from collections.abc import Iterable as AbcIterable, Mapping as AbcMapping
from typing import (
    Any,
    Dict,
    Iterable,
    List,
    Mapping,
    NamedTuple,
    Optional,
    Sequence,
    Tuple,
)

import safetensors
import torch
import torch.nn.functional as F
from rtp_llm.config.model_config import ModelConfig
from rtp_llm.config.quant_config import QuantizationConfig
from rtp_llm.lora.lora_weights import LoRAWeights
from rtp_llm.model_loader.ffn_weight import iter_stacked_moe_weights
from rtp_llm.model_loader.load_config import LoadConfig, LoadMethod
from rtp_llm.model_loader.load_quant_w8a8_int8_weight import (
    is_load_time_w8a8,
    validate_w8a8_source,
)
from rtp_llm.model_loader.model_weight_info import (
    ModelDeployWeightInfo,
    ModelWeightInfo,
    ModelWeights,
)
from rtp_llm.model_loader.tensor_source import DatabaseTensorSource, TensorCollector
from rtp_llm.model_loader.weight_module import CustomAtomicWeight, WeightModule
from rtp_llm.ops import EplbMode, TaskType, VitSeparation
from rtp_llm.resident_weights import GLOBAL_SCOPE, RestoredTensor
from rtp_llm.utils.database import BaseDatabase, CkptDatabase
from rtp_llm.utils.model_weight import W, WeightStyle, identity
from rtp_llm.utils.module_util import has_module
from rtp_llm.utils.time_util import timer_wrapper
from rtp_llm.utils.util import check_with_info

_INLINE_FP8_EMPTY_CACHE_INTERVAL = 16
_INLINE_FP8_GC_INTERVAL = 32
_INLINE_FP8_TENSOR_CHECK_INTERVAL = 512
_INLINE_FP8_MIN_FREE_BYTES = 48 * 1024**3


def _qualname_or_repr(value: Any) -> Any:
    return _callable_sig(value, set())


def _callable_sig(value: Any, _seen: set[int]) -> Any:
    try:
        qual = value.__qualname__
    except AttributeError:
        return repr(value)
    try:
        closure = value.__closure__
    except AttributeError:
        closure = None
    try:
        defaults = value.__defaults__
    except AttributeError:
        defaults = None
    try:
        kwdefaults = value.__kwdefaults__
    except AttributeError:
        kwdefaults = None
    try:
        bound_self = value.__self__
    except AttributeError:
        bound_self = None
    if (
        closure is None
        and defaults is None
        and kwdefaults is None
        and bound_self is None
    ):
        return qual
    closure_vals = (
        tuple(_normalize_sig_value(c.cell_contents, _seen) for c in closure)
        if closure
        else ()
    )
    return (
        qual,
        closure_vals,
        _normalize_sig_value(defaults, _seen) if defaults is not None else None,
        _normalize_sig_value(kwdefaults, _seen) if kwdefaults is not None else None,
        _normalize_sig_value(bound_self, _seen) if bound_self is not None else None,
    )


@functools.singledispatch
def _normalize_sig_value(value: Any, _seen: Optional[set[int]] = None) -> Any:
    if _seen is None:
        _seen = set()
    obj_id = id(value)
    if obj_id in _seen:
        return "<cycle>"
    _seen.add(obj_id)
    try:
        if callable(value):
            return _callable_sig(value, _seen)
        if dataclasses.is_dataclass(value):
            attrs = {
                f.name: operator.attrgetter(f.name)(value)
                for f in sorted(dataclasses.fields(value), key=lambda f: f.name)
            }
            return (type(value).__name__, _normalize_sig_value(attrs, _seen))
        try:
            model_fields = type(value).model_fields
        except AttributeError:
            model_fields = None
        if model_fields is not None:
            attrs = {}
            for name in sorted(model_fields):
                try:
                    attrs[name] = operator.attrgetter(name)(value)
                except AttributeError:
                    attrs[name] = None
            return (type(value).__name__, _normalize_sig_value(attrs, _seen))
        try:
            obj_dict = value.__dict__
        except AttributeError:
            obj_dict = None
        if obj_dict is not None:
            attrs = {
                k: v
                for k, v in obj_dict.items()
                if not k.startswith("_") and not callable(v)
            }
            return (type(value).__name__, _normalize_sig_value(attrs, _seen))
        return (type(value).__name__, repr(value))
    finally:
        _seen.discard(obj_id)


for _prim_type in (type(None), bool, int, float, str, bytes):

    @_normalize_sig_value.register(_prim_type)
    def _normalize_prim(value: Any, _seen: Optional[set[int]] = None) -> Any:
        return (type(value).__name__, value)


@_normalize_sig_value.register(torch.dtype)
def _normalize_dtype(value: torch.dtype, _seen: Optional[set[int]] = None) -> Any:
    return ("dtype", str(value))


@_normalize_sig_value.register(enum.Enum)
def _normalize_enum(value: enum.Enum, _seen: Optional[set[int]] = None) -> Any:
    return (type(value).__name__, _normalize_sig_value(value.value, _seen))


for _seq_type in (tuple, list):

    @_normalize_sig_value.register(_seq_type)
    def _normalize_seq(value: Any, _seen: Optional[set[int]] = None) -> Any:
        if _seen is None:
            _seen = set()
        obj_id = id(value)
        if obj_id in _seen:
            return "<cycle>"
        _seen.add(obj_id)
        try:
            return (
                type(value).__name__,
                tuple(_normalize_sig_value(v, _seen) for v in value),
            )
        finally:
            _seen.discard(obj_id)


for _set_type in (set, frozenset):

    @_normalize_sig_value.register(_set_type)
    def _normalize_set(value: Any, _seen: Optional[set[int]] = None) -> Any:
        if _seen is None:
            _seen = set()
        obj_id = id(value)
        if obj_id in _seen:
            return "<cycle>"
        _seen.add(obj_id)
        try:
            items = [_normalize_sig_value(v, _seen) for v in value]
            return (type(value).__name__, tuple(sorted(items, key=repr)))
        finally:
            _seen.discard(obj_id)


@_normalize_sig_value.register(AbcMapping)
def _normalize_mapping(value: AbcMapping, _seen: Optional[set[int]] = None) -> Any:
    if _seen is None:
        _seen = set()
    obj_id = id(value)
    if obj_id in _seen:
        return "<cycle>"
    _seen.add(obj_id)
    try:
        return (
            "dict",
            tuple(
                sorted(
                    (
                        (
                            _normalize_sig_value(k, _seen),
                            _normalize_sig_value(v, _seen),
                        )
                        for k, v in value.items()
                    ),
                    key=lambda kv: repr(kv[0]),
                )
            ),
        )
    finally:
        _seen.discard(obj_id)


@_normalize_sig_value.register(functools.partial)
def _normalize_partial(
    value: functools.partial, _seen: Optional[set[int]] = None
) -> Any:
    if _seen is None:
        _seen = set()
    obj_id = id(value)
    if obj_id in _seen:
        return "<cycle>"
    _seen.add(obj_id)
    try:
        return (
            "partial",
            _callable_sig(value.func, _seen),
            tuple(_normalize_sig_value(a, _seen) for a in value.args),
            _normalize_sig_value(value.keywords, _seen),
        )
    finally:
        _seen.discard(obj_id)


@functools.singledispatch
def _as_weight_modules(layer_weights: Any) -> Iterable[WeightModule]:
    return layer_weights


@_as_weight_modules.register(WeightModule)
def _as_single_weight_module(layer_weights: WeightModule) -> List[WeightModule]:
    return [layer_weights]


@functools.singledispatch
def _iter_sub_weights(sub_weights: Any) -> Tuple[bool, Iterable[Any]]:
    return False, ()


@_iter_sub_weights.register(AbcMapping)
def _iter_mapping_sub_weights(sub_weights: AbcMapping) -> Tuple[bool, Iterable[Any]]:
    return True, sorted(sub_weights.items())


for _sub_seq_type in (list, tuple):

    @_iter_sub_weights.register(_sub_seq_type)
    def _iter_seq_sub_weights(sub_weights: Any) -> Tuple[bool, Iterable[Any]]:
        return False, sub_weights


@functools.singledispatch
def _is_iterable_non_str(value: Any) -> bool:
    return False


@_is_iterable_non_str.register(AbcIterable)
def _is_iterable_yes(value: AbcIterable) -> bool:
    return True


_RAW_SHAPE_TYPES = (tuple, list, torch.Size)
_RAW_DTYPE_TYPES = (torch.dtype, str)


class ModelLoader:
    _weights_info: Optional[ModelDeployWeightInfo] = None

    WeightInfo = NamedTuple(
        "WeightInfo",
        [
            ("weight", WeightModule),
            ("layer_id", Optional[int]),
            ("collector", TensorCollector),
        ],
    )

    def __init__(
        self,
        model_config: ModelConfig,
        weights_info: ModelDeployWeightInfo,
        misc_weights_info: Optional[CustomAtomicWeight],
        database: BaseDatabase,
        load_method: LoadMethod = LoadMethod.AUTO,
        force_cpu_load_weights: bool = False,
        moe_pure_tp_preshard: bool = False,
        repeat_layer_weights: bool = False,
    ):
        self.model_config = model_config
        self._task_type = model_config.task_type
        self._load_method = load_method
        # Some callers construct partial configs (and unit-test loaders bypass
        # __init__ entirely); a missing quant_config simply disables the
        # load-time W8A8 path.
        self._load_time_w8a8 = is_load_time_w8a8(getattr(model_config, "quant_config", None))
        if self._load_time_w8a8:
            if load_method not in (LoadMethod.AUTO, LoadMethod.SCRATCH):
                raise ValueError(
                    "load-time W8A8 supports LOAD_METHOD=scratch or auto only"
                )
            if getattr(model_config, "lora_infos", None):
                raise ValueError("load-time W8A8 does not support LoRA")
            targets = validate_w8a8_source(database)
            self._load_method = LoadMethod.SCRATCH
            force_cpu_load_weights = True
            logging.info(
                "W8A8 quant_source=load_time targets=%d chunk_rows=%d device=cpu load_method=scratch",
                len(targets),
                model_config.quant_config.load_chunk_rows,
            )
        self._weights_info = weights_info
        self._misc_weights_info: Optional[CustomAtomicWeight] = misc_weights_info
        if self._misc_weights_info is None:
            self._misc_weights_info = []
        self._model_weights_info: Optional[ModelWeightInfo] = (
            self._weights_info.create_model_weight_info(database)
        )
        # Non-owning global tensors supplied by another live model. Descriptors
        # with these names are excluded before checkpoint iteration and the
        # resulting ModelWeights points directly at the owner's tensors.
        self._global_weight_aliases: Dict[str, torch.Tensor] = {}

        # Get compute_dtype from model_config
        compute_dtype = model_config.compute_dtype
        logging.info(f"load use type {compute_dtype}")

        from rtp_llm.device import get_current_device

        # Get is_attn_model flag from weights_info (calculated in ModelDeployWeightInfo constructor)
        self._is_attn_model = weights_info.is_attn_model
        self._load_config: LoadConfig = self._weights_info.create_load_config(
            compute_dtype=compute_dtype,
            database=database,
            phy2log=self._create_expert_placement(),
            exported_device=get_current_device(),
            force_cpu_load_weights=force_cpu_load_weights,
            moe_pure_tp_preshard=moe_pure_tp_preshard,
            repeat_layer_weights=repeat_layer_weights,
        )
        if self._load_time_w8a8 and self._load_config.merge_lora:
            raise ValueError("load-time W8A8 does not support merging LoRA")
        if self._load_time_w8a8 and self._load_config.tp_size > 1:
            logging.warning(
                "load-time W8A8 TP=%d is enabled but has not been validated on multiple devices; "
                "channel scales are computed before K-dimension sharding",
                self._load_config.tp_size,
            )

    def get_load_config(self) -> LoadConfig:
        return self._load_config

    @property
    def weights_info(self):
        return self._weights_info

    @timer_wrapper(description="load weights")
    @torch.inference_mode()
    def load_weights(
        self,
        device: str,
        global_weight_aliases: Optional[Mapping[str, torch.Tensor]] = None,
    ):
        self._global_weight_aliases = dict(global_weight_aliases or {})
        descriptors = {
            weight.name: weight for weight in self._model_weights_info.weights
        }
        descriptors.update(
            {
                name: weight
                for weight in self._model_weights_info.weights
                for name in getattr(weight, "additional_output_names", ())
            }
        )
        descriptor_names = set(descriptors)
        unknown_aliases = set(self._global_weight_aliases) - descriptor_names
        if unknown_aliases:
            raise KeyError(
                f"global weight aliases are not declared by this model: {sorted(unknown_aliases)}"
            )
        for name, tensor in self._global_weight_aliases.items():
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(f"global weight alias {name!r} is not a torch.Tensor")
            descriptor = descriptors[name]
            expected_device = torch.device(
                getattr(descriptor, "resident_output_devices", {}).get(
                    name, descriptor.resident_device or device
                )
            )
            if tensor.device != expected_device:
                raise ValueError(
                    f"global weight alias {name!r} is on {tensor.device}, expected {expected_device}"
                )
        if self._load_config.is_ft_style_weight:
            weights = self._load_from_ft_style(device)
        else:
            weights = self._load_weight(device)
            self.force_clean_cuda_memory()

        # load dynamic weight
        self._load_dynamic_weights(weights, device)
        # load eplb weight
        self._init_eplb_weight(weights, device)
        return weights

    def load_lora_weights(self, adapter_name: str, lora_path: str, device: str = "cpu"):
        lora_weights = LoRAWeights(self._load_config.num_layers)
        # set lora rank
        self._load_config.database.load_lora(adapter_name, lora_path)
        lora_config = self._load_config.database.get_lora_config(adapter_name)
        lora_alpha = lora_config.lora_alpha
        rank = lora_config.rank
        lora_weights.set_lora_rank(rank)
        logging.info(f"load lora weight for adapter {adapter_name}, lora_rank:{rank}")
        if self._weights_info.weight_style == WeightStyle.RTP_LLM_STYLE:
            raise ValueError("load_lora_weights only support non-ft-style weight")

        for id in self._load_config.layer_range:
            result = self._load_layer_lora_weights(adapter_name, id, device)
            for name, tensor in result.items():
                lora_weights.set_layer_weight(False, id, name, tensor)

        lora_weights.apply_scale(lora_alpha / rank)  # apply scale
        self._load_config.database.remove_lora(adapter_name)
        return lora_weights

    def _repeat_layer_weights_enabled(self) -> bool:
        try:
            return bool(self._load_config.repeat_layer_weights)
        except AttributeError:
            return False

    def dump_weight_as_ft_style(self, device: str, output_dir: str):
        check_with_info(
            not self._repeat_layer_weights_enabled(),
            "dump_weight_as_ft_style does not support repeat_layer_weights",
        )
        check_with_info(
            not self._load_config.is_ft_style_weight,
            "dump_weight_as_ft_style only support non-ft-style weight",
        )
        check_with_info(
            self._load_config.layer_range == range(self._load_config.num_layers),
            "dump_weight_as_ft_style does not support pipeline-parallel stage-local weights",
        )
        tp_rank = self._load_config.tp_rank
        dp_rank = self._load_config.dp_rank
        ep_rank = self._load_config.ep_rank
        weights = self._create_model_weights(device)

        filename_prefix = f"{output_dir}/model-{tp_rank:02d}-{dp_rank:02d}-"
        os.makedirs(output_dir, exist_ok=True)

        max_size = 6 * 1024**3  # 6GB
        part_idx = 0
        current_size = 0
        current_dict = OrderedDict()
        # safetensors cannot persist Python tensor attributes, so the AITER
        # preshuffle marker is recorded here and restored by
        # _load_from_ft_style from the merged index entry.
        preshuffled_keys: list[str] = []

        def maybe_save():
            nonlocal current_size, part_idx, current_dict
            if current_size >= max_size:
                filename = f"{filename_prefix}part-{part_idx:05d}.safetensors"
                save_max_retry_times = 2  # maybe fuse is unstable
                for i in range(save_max_retry_times):
                    try:
                        safetensors.torch.save_file(current_dict, filename)
                        logging.info(
                            f"Saved partition {part_idx} ({current_size/1024**3:.2f}GB)"
                        )
                        break
                    except Exception as e:
                        logging.error(f"Failed to save partition {part_idx}: {e}")
                        if i == save_max_retry_times - 1:
                            raise e
                        else:
                            logging.info(
                                f"Failed to save partition {part_idx}: {e}, Retrying..."
                            )
                            continue
                # release gpu memory
                del current_dict
                current_dict = OrderedDict()
                part_idx += 1
                current_size = 0

        for layer_id, name, tensor in self.prepare_weights(device):
            if layer_id is not None:
                tensor_name = f"{weights.layer_weight_prefix(tp_rank, dp_rank, ep_rank)}{layer_id}.{name}"
            else:
                tensor_name = (
                    f"{weights.global_weight_prefix(tp_rank,dp_rank, ep_rank)}{name}"
                )
            tensor_size = tensor.numel() * tensor.element_size()
            current_dict[tensor_name] = tensor.cpu().contiguous()
            if getattr(tensor, "is_shuffled", False):
                preshuffled_keys.append(tensor_name)
            current_size += tensor_size
            maybe_save()
            self.force_clean_cuda_memory()

        # save last partition
        if current_dict:
            filename = f"{filename_prefix}part-{part_idx:05d}.safetensors"
            safetensors.torch.save_file(current_dict, filename)
            logging.info(
                f"Saved final partition {part_idx} ({current_size/1024**3:.2f}GB)"
            )
            del current_dict

        # Per-rank sidecar; _generate_safetensor_meta_info merges every
        # sidecar into the shared index as moe_weights_preshuffled so the
        # ft-style replay path can restore the AITER preshuffle markers.
        sidecar_path = f"{filename_prefix}preshuffled.json"
        with open(sidecar_path, "w", encoding="utf-8") as sidecar:
            json.dump({"moe_weights_preshuffled": preshuffled_keys}, sidecar)
        logging.info(
            f"Recorded {len(preshuffled_keys)} preshuffled MoE tensors in {sidecar_path}"
        )
        return preshuffled_keys

    @timer_wrapper(description="load_from_ft_style")
    def _load_from_ft_style(self, device: str):
        if self._repeat_layer_weights_enabled():
            logging.warning(
                "repeat_layer_weights is not supported for pre-sharded ft_style checkpoints; "
                "loading all layers normally"
            )
        num_layers = self._load_config.num_layers
        tp_rank = self._load_config.tp_rank
        dp_rank = self._load_config.dp_rank
        ep_rank = self._load_config.ep_rank

        model_weights = ModelWeights(
            num_layers, device, self._load_config.compute_dtype
        )
        layer_weight_prefix = ModelWeights.layer_weight_prefix(
            tp_rank, dp_rank, ep_rank
        )
        global_weight_prefix = ModelWeights.global_weight_prefix(
            tp_rank, dp_rank, ep_rank
        )
        direct_io = self._load_config.exported_device.support_dio_load
        # 清空现有的权重
        weights = [{} for _ in range(num_layers)]
        global_weights = dict(self._global_weight_aliases)
        resident_devices = self._resident_weight_devices()
        source_device = "cpu" if resident_devices else device
        # 重新构建权重
        prefixes = tuple(
            f"{layer_weight_prefix}{layer_id}."
            for layer_id in self._load_config.layer_range
        ) + tuple(
            name
            for name in self._load_config.database.get_pretrain_tensor_names()
            if name.startswith(global_weight_prefix)
            and name[len(global_weight_prefix) :] not in self._global_weight_aliases
            and self.is_global_weight_local(name[len(global_weight_prefix) :])
        )
        all_tensors = self._load_config.database.load_tensors_by_prefix(
            prefixes,
            source_device,
            direct_io=direct_io and source_device == device,
        )
        # safetensors cannot persist the Python tensor attribute, so the AITER
        # preshuffle markers recorded at dump time are restored here.
        preshuffled_keys = self._load_config.database.preshuffled_keys
        for key, tensor in all_tensors.items():
            is_preshuffled = key in preshuffled_keys
            if key.startswith(layer_weight_prefix):
                # 解析键名，例如 "layers.0.weight"
                parts = key[len(layer_weight_prefix) :].split(".")
                layer_id = int(parts[0])
                name = ".".join(parts[1:])
                # 将张量移动到设备，并设置到对应的层
                check_with_info(len(tensor) == 1, f"{name} have {len(tensor)} tensor)")
                loaded = tensor[0].to(
                    self._resident_weight_device(
                        resident_devices, layer_id, name, device
                    )
                )
                if is_preshuffled:
                    loaded.is_shuffled = True
                weights[layer_id][name] = loaded
            elif key.startswith(global_weight_prefix):
                name = key[len(global_weight_prefix) :]
                if (
                    name in self._global_weight_aliases
                    or not self.is_global_weight_local(name)
                ):
                    continue
                check_with_info(len(tensor) == 1, f"{name} have {len(tensor)} tensor)")
                value = tensor[0].to(
                    self._resident_weight_device(resident_devices, None, name, device)
                )
                if is_preshuffled:
                    value.is_shuffled = True
                global_weights[name] = value
        model_weights.weights = weights
        model_weights.global_weights = global_weights
        return model_weights

    def _load_weight(self, device: str):
        load_method = self._load_method
        supports_fast_iteration = self._supports_fastsafetensors_iteration()
        if load_method == LoadMethod.AUTO:
            is_safetensor = self._load_config.database.is_safetensor
            convert_device = self._choose_weight_convert_device(device)
            tensors_name = self._load_config.database.get_pretrain_tensor_names()
            not_same_name_tensors = len(set(tensors_name)) == len(tensors_name)
            if (
                is_safetensor
                and convert_device != "cpu"
                and not_same_name_tensors
                and self._is_memory_enough_for_fastsafetensor()
                and has_module("fastsafetensors")
                and supports_fast_iteration
            ):
                load_method = LoadMethod.FASTSAFETENSORS
            else:
                load_method = LoadMethod.SCRATCH

        logging.info(
            f"load method: {load_method}, finally choose load method: {load_method}"
        )

        if load_method.lower() == LoadMethod.FASTSAFETENSORS:
            if not supports_fast_iteration:
                raise ValueError(
                    "fastsafetensors loading is unsafe for a weight descriptor "
                    "that requires checkpoint-key selection before tensor I/O; "
                    "use load_method=scratch"
                )
            return self._load_from_fastsafetensor(device)
        elif load_method.lower() == LoadMethod.SCRATCH:
            return self._load_from_scratch(device)
        else:
            raise ValueError(f"Unknown load method: {load_method}")

    def _supports_fastsafetensors_iteration(self) -> bool:
        """Whether every active descriptor permits unfiltered tensor iteration."""
        descriptors = list(self._model_weights_info.weights)
        for layer in self._model_weights_info.layer_weights:
            descriptors.extend(layer if isinstance(layer, list) else [layer])
        descriptors.extend(self._misc_weights_info)
        return all(
            getattr(component, "supports_fastsafetensors_iteration", True)
            for descriptor in descriptors
            for component in descriptor.get_components()
        )

    def _local_layer_counts(self) -> tuple[int, int]:
        local_layers = set(self._load_config.layer_range)
        local_moe_layers = local_layers & set(
            self._weights_info.model_config.moe_layer_index
        )
        return len(local_layers), len(local_moe_layers)

    def _eval_local_model_weight_size_parts(self) -> tuple[float, float]:
        model_config = self._weights_info.model_config
        layer_count, moe_layer_count = self._local_layer_counts()
        owns_embedding = self.is_global_weight_local(W.embedding)
        owns_lm_head = self.is_global_weight_local(W.lm_head)
        vocab_weight_count = int(owns_embedding) + int(owns_lm_head)
        return model_config.eval_model_weight_size_parts(
            layer_count, moe_layer_count, vocab_weight_count
        )

    def _eval_local_model_weight_memory(self) -> tuple[float, float]:
        non_expert_size, expert_size = self._eval_local_model_weight_size_parts()
        non_expert_parallel_size = max(
            1, min(self._load_config.tp_size, self._load_config.ffn_tp_size)
        )
        expert_parallel_size = (
            self._load_config.tp_size
            if self._load_config.ep_size == 1
            else self._load_config.ep_size
        )
        model_config = self._weights_info.model_config
        return (
            (non_expert_size - model_config._extra_weight_bytes)
            / non_expert_parallel_size
            + model_config._replicated_extra_weight_bytes,
            expert_size / expert_parallel_size,
        )

    def _is_memory_enough_for_fastsafetensor(self):
        non_expert_mem, expert_mem = self._eval_local_model_weight_memory()
        device_mem_info = self._load_config.exported_device.get_mem_info()
        max_file_size = self._load_config.database.get_max_file_size()
        if device_mem_info is None:
            return False
        else:
            free_mem = device_mem_info.free / (1024.0**2)
        if self._is_online_ptpc() or self._is_online_per_block_fp8():
            # Online PTPC / FP8_PER_BLOCK with inline FP8: MoE expert weights are quantized
            # per-expert during loading (no BF16 peak for MoE), but dense
            # weights (attention, embedding, shared experts) still load as
            # BF16 then quantize to FP8, requiring ~2x peak for that portion.
            model_mem_bytes = non_expert_mem * 2 + expert_mem
            logging.info(
                "online FP8 with inline quantization: non-expert weights use a 2x "
                "BF16 conversion peak; routed experts are quantized inline"
            )
        elif self._is_online_quant_without_inline():
            # Non-inline online quantization: BF16 checkpoint loaded then
            # quantized to FP8, so peak memory is roughly 2x FP8 model size.
            model_mem_bytes = (non_expert_mem + expert_mem) * 2
            logging.info(
                f"online quantization detected (BF16 checkpoint -> FP8), "
                f"doubling model_mem estimate for fastsafetensor memory check"
            )
        else:
            model_mem_bytes = non_expert_mem + expert_mem
        model_mem = model_mem_bytes / (1024.0**2)
        max_file_mem = max_file_size / (1024.0**2)
        # Empirical reserve for RTP TensorCollector inputs overlapping final
        # weight materialization. Revisit after model-level peak measurements.
        rtp_reserve_mem = 2 * 1024
        transient_mem = 3 * max_file_mem + rtp_reserve_mem
        logging.info(
            f"fastsafetensor memory check: free_mem={free_mem:.0f}MB, "
            f"model_mem={model_mem:.0f}MB, max_file_mem={max_file_mem:.0f}MB, "
            f"rtp_reserve_mem={rtp_reserve_mem:.0f}MB, "
            f"enough={(free_mem - model_mem) > transient_mem}"
        )
        return (free_mem - model_mem) > transient_mem

    @staticmethod
    def _normalize_sig_value(
        value: Any, _seen: Optional[set[int]] = None
    ) -> Any:
        return _normalize_sig_value(value, _seen)

    @staticmethod
    def _tensor_meta(database: Any, tensor_name: str) -> Optional[Tuple[Any, Any]]:
        if database is None:
            return None
        try:
            if database.has_tensor(tensor_name) is not True:
                return None
        except Exception:
            return None
        shape_meta: Optional[Tuple[int, ...]] = None
        try:
            raw_shape = database.get_tensor_shape(tensor_name)
        except Exception:
            raw_shape = None
        if type(raw_shape) in _RAW_SHAPE_TYPES:
            shape_meta = tuple(int(dim) for dim in raw_shape)
        dtype_meta: Any = None
        try:
            raw_dtype = database.get_tensor_type(tensor_name)
        except Exception:
            raw_dtype = None
        if type(raw_dtype) in _RAW_DTYPE_TYPES:
            dtype_meta = str(raw_dtype)
        return (shape_meta, dtype_meta)

    def _component_archetype_signature(
        self, component: WeightModule, layer_id: int
    ) -> Tuple[Any, ...]:
        database = self._load_config.database
        raw_weights = component.weights or ()
        ckpt_templates = []
        for ckpt_w in raw_weights:
            try:
                tmpl = ckpt_w.name
            except AttributeError:
                tmpl = None
            meta = None
            try:
                meta = self._tensor_meta(database, ckpt_w.tensor_name(layer_id))
            except Exception:
                meta = None
            try:
                merge_fun = ckpt_w.merge_fun
            except AttributeError:
                merge_fun = None
            ckpt_templates.append(
                (
                    tmpl,
                    _normalize_sig_value(merge_fun),
                    meta,
                )
            )

        expanded_meta: List[Any] = []
        try:
            tensor_names = component.get_tensor_names(layer_id, self._load_config)
            if _is_iterable_non_str(tensor_names):
                for tname in sorted(tensor_names):
                    expanded_meta.append(self._tensor_meta(database, tname))
        except Exception:
            expanded_meta = []

        is_map, sub_items = _iter_sub_weights(component.sub_weights)
        sub_sig: Any = None
        if is_map:
            sub_sig = tuple(
                (str(k), self._component_archetype_signature(v, layer_id))
                for k, v in sub_items
            )
        elif sub_items:
            sub_sig = tuple(
                self._component_archetype_signature(v, layer_id)
                for v in sub_items
            )

        resident_out = component.resident_output_devices or {}
        additional_out = component.additional_output_names or ()
        return (
            type(component).__name__,
            component.name,
            str(component.data_type),
            component.resident_device,
            tuple(sorted(resident_out.items())),
            tuple(additional_out),
            bool(component.is_moe_weight),
            component.inline_fp8_mode,
            component.group_size,
            bool(component.stacked_ckpt_keys),
            _normalize_sig_value(component.config),
            _normalize_sig_value(component.process_fun),
            _normalize_sig_value(component.split_func),
            tuple(ckpt_templates),
            tuple(expanded_meta),
            sub_sig,
        )

    def _layer_archetype_signature(self, layer_id: int) -> Tuple[Any, ...]:
        layer_weights = self._model_weights_info.layer_weights[layer_id]
        modules = _as_weight_modules(layer_weights)
        comp_sigs = tuple(
            self._component_archetype_signature(component, layer_id)
            for weight in modules
            for component in weight.get_components()
        )
        moe_layers = self._load_config.moe_layer_index or ()
        is_moe = layer_id in moe_layers
        selected_experts: Tuple[int, ...] = ()
        expert_num = int(self._load_config.expert_num or 0)
        if is_moe and expert_num > 0:
            try:
                selected_experts = tuple(
                    int(e)
                    for e in self._load_config.get_selected_experts(
                        layer_id, expert_num
                    )
                )
            except AttributeError:
                selected_experts = ()
        return (comp_sigs, is_moe, selected_experts)

    def _build_repeat_layer_plan(self) -> Tuple[List[int], Dict[int, int]]:
        load_config = self._load_config
        if load_config is None or not self._repeat_layer_weights_enabled():
            return (
                list(load_config.layer_range) if load_config is not None else [],
                {},
            )
        if (
            not self._model_weights_info
            or not self._model_weights_info.layer_weights
        ):
            return list(load_config.layer_range), {}

        loaded_layers: List[int] = []
        repeat_map: Dict[int, int] = {}
        seen: Dict[Tuple[Any, ...], int] = {}
        for layer_id in self._load_config.layer_range:
            sig = self._layer_archetype_signature(layer_id)
            if sig not in seen:
                seen[sig] = layer_id
                loaded_layers.append(layer_id)
            else:
                repeat_map[layer_id] = seen[sig]

        if repeat_map:
            logging.warning(
                "REPEAT_LAYER_WEIGHTS ENABLED (UNSAFE BENCHMARK MODE: outputs are invalid): "
                "loading %d/%d archetype layers %s from checkpoint and cloning into %d repeated layers",
                len(loaded_layers),
                len(loaded_layers) + len(repeat_map),
                loaded_layers,
                len(repeat_map),
            )
        return loaded_layers, repeat_map

    @staticmethod
    def _populate_repeated_layers(
        model_weights: ModelWeights, repeat_map: Dict[int, int]
    ) -> None:
        if not repeat_map:
            return
        for dst_layer_id, src_layer_id in sorted(repeat_map.items()):
            src_weights = model_weights.weights[src_layer_id]
            for name, src_tensor in src_weights.items():
                dst_tensor = src_tensor.clone()
                try:
                    was_shuffled = src_tensor.is_shuffled
                except AttributeError:
                    was_shuffled = None
                if was_shuffled is not None:
                    dst_tensor.is_shuffled = was_shuffled
                model_weights.set_layer_weight(dst_layer_id, name, dst_tensor)

    @staticmethod
    def _build_stacked_key_config(
        model_weights_info: ModelWeightInfo,
        misc_weights_info: Iterable[WeightModule] = (),
        layer_ids: Optional[Iterable[int]] = None,
    ) -> Dict[str, str]:
        """Use full-model descriptors so all PP stages share the same split rules."""
        stacked_key_config = {}
        allowed_layers = None if layer_ids is None else set(layer_ids)

        def add_weight(weight: WeightModule, layer_id: Optional[int]):
            for moe_weight in iter_stacked_moe_weights(weight):
                for idx, ckpt_weight in enumerate(moe_weight.weights):
                    if ckpt_weight.merge_fun is not identity:
                        continue
                    stacked_key = ckpt_weight.tensor_name(layer_id)
                    template = moe_weight._expert_key_pattern(idx).format(
                        i=str(layer_id),
                        expert_id="{expert_id}",
                    )
                    if stacked_key not in stacked_key_config:
                        stacked_key_config[stacked_key] = template

        for layer_id, layer_weights in enumerate(model_weights_info.layer_weights):
            if allowed_layers is not None and layer_id not in allowed_layers:
                continue
            if isinstance(layer_weights, WeightModule):
                layer_weights = [layer_weights]
            for weight in layer_weights:
                for component in weight.get_components():
                    add_weight(component, layer_id)
        for weight in model_weights_info.weights:
            add_weight(weight, None)
        for weight in misc_weights_info:
            add_weight(weight, None)
        return stacked_key_config

    def _quant_config_or_none(self) -> Optional[QuantizationConfig]:
        if self._weights_info is None:
            return None
        return self._weights_info._quant_config

    def _is_online_ptpc(self) -> bool:
        quant_config = self._quant_config_or_none()
        return (
            quant_config is not None
            and quant_config.is_per_channel_fp8_compressed()
            and not quant_config.is_quanted()
        )

    def _is_online_per_block_fp8(self) -> bool:
        quant_config = self._quant_config_or_none()
        return (
            quant_config is not None
            and quant_config.is_per_block_fp8()
            and not quant_config.is_quanted()
        )

    def _is_online_quant_without_inline(self) -> bool:
        """Check if online quantization is active but NOT an inline FP8 path."""
        quant_algo = self._weights_info.model_config.quant_algo
        quant_config = self._quant_config_or_none()
        return (
            quant_algo is not None
            and quant_algo.getWeightBits() == 8
            and quant_config is not None
            and not quant_config.is_quanted()
            and not self._is_online_ptpc()
            and not self._is_online_per_block_fp8()
        )

    def _should_inline_fp8_quantize(self, weight_info) -> bool:
        return weight_info.weight.supports_inline_fp8_moe()

    def _load_from_fastsafetensor(self, device: str):
        logging.info(f"load weight by device: {device}")
        model_weights = self._create_model_weights(device)

        loaded_layers, repeat_map = self._build_repeat_layer_plan()
        if self._repeat_layer_weights_enabled():
            layer_range = self._load_config.layer_range
            full_range = range(self._load_config.num_layers)
            if layer_range == full_range:
                stacked_layer_ids: Optional[Sequence[int]] = loaded_layers
            elif (
                torch.distributed.is_initialized()
                and torch.distributed.get_world_size() > 1
            ):
                # All PP ranks participate unconditionally so stages with empty repeat_map never deadlock.
                gathered_layers = [None] * torch.distributed.get_world_size()
                torch.distributed.all_gather_object(
                    gathered_layers, list(loaded_layers)
                )
                stacked_layer_ids = sorted(
                    {lid for row in gathered_layers if row for lid in row}
                )
            else:
                stacked_layer_ids = None
            # Restrict stacked split rules to archetype root layers so unused shards stay unread.
            stacked_key_config = self._build_stacked_key_config(
                self._model_weights_info,
                self._misc_weights_info,
                layer_ids=stacked_layer_ids,
            )
            tensor_to_weight_map, weight_info_list = self._generate_weight_info(
                layer_ids=loaded_layers if repeat_map else None
            )
        else:
            # All PP stages must use the same split rules for WORLD-wide broadcasts.
            stacked_key_config = self._build_stacked_key_config(
                self._model_weights_info, self._misc_weights_info
            )
            tensor_to_weight_map, weight_info_list = self._generate_weight_info()
        if stacked_key_config:
            logging.info(
                f"fastsafetensors per-expert split enabled for {len(stacked_key_config)} stacked keys"
            )

        is_ptpc = self._is_online_ptpc()
        is_per_block = self._is_online_per_block_fp8()
        inline_fp8 = is_ptpc or is_per_block
        if is_ptpc:
            from rtp_llm.model_loader.per_channel_fp8_quant_weight import (
                per_channel_cast_to_fp8_expert,
            )
        if is_per_block:
            from rtp_llm.model_loader.per_block_fp8_quant_weight import (
                per_block_cast_to_fp8_expert,
            )
        if inline_fp8:
            logging.info(
                "online FP8 detected: enabling inline per-expert quantization "
                "during fastsafetensors loading to reduce peak GPU memory"
            )

        all_tensors = self._load_config.database.fastsafetensors_weights_iterator(
            device,
            True,
            stacked_key_config=stacked_key_config,
            local_copyout_filter=tensor_to_weight_map.__contains__,
        )

        load_start = time.monotonic()
        completed_load_units = set()
        inline_fp8_units: set[int] = set()
        iterator_tensor_count = 0
        collector_delivery_count = 0
        materialized_count = 0
        inline_fp8_materialized = 0
        inline_fp8_quantized_tensors = 0

        def maybe_trim_cuda_cache(force_interval: bool) -> None:
            if not torch.cuda.is_available():
                return
            free_bytes, _ = torch.cuda.mem_get_info()
            if force_interval or free_bytes < _INLINE_FP8_MIN_FREE_BYTES:
                torch.cuda.empty_cache()

        def materialize(weight_info, tensor_source):
            tensors = weight_info.weight.load(
                tensor_source=tensor_source,
                layer_id=weight_info.layer_id,
                device=device,
                load_config=self._load_config,
            )
            for name, tensor in tensors.items():
                if weight_info.layer_id is not None:
                    model_weights.set_layer_weight(weight_info.layer_id, name, tensor)
                else:
                    model_weights.set_global_weight(name, tensor)

        for key, loaded_tensor in all_tensors:
            if key not in tensor_to_weight_map:
                continue
            iterator_tensor_count += 1
            for weight_info in tensor_to_weight_map[key]:
                load_unit_id = id(weight_info)
                if load_unit_id in completed_load_units:
                    continue
                collector_delivery_count += 1
                quantized_expert_tensor = False
                if (
                    inline_fp8
                    and self._should_inline_fp8_quantize(weight_info)
                    and loaded_tensor.dtype != torch.float8_e4m3fn
                    and loaded_tensor.dim() == 2
                ):
                    w_mod = weight_info.weight
                    if is_ptpc and w_mod.inline_fp8_mode == "per_channel":
                        fp8_tensor, scale = per_channel_cast_to_fp8_expert(
                            loaded_tensor
                        )
                        complete = weight_info.collector.store_fp8_quantized(
                            key, fp8_tensor, scale
                        )
                        inline_fp8_units.add(load_unit_id)
                        quantized_expert_tensor = True
                        del fp8_tensor, scale
                    elif (
                        is_per_block
                        and w_mod.inline_fp8_mode == "per_block"
                        # Mirror _load_moe_inline_quant's accepted process set
                        # so other MoE kernels are not double-quantized.
                        and w_mod.kernel._process_fun_name
                        in ("stack_moe_w1", "transpose_stack_moe_w1", "stack_")
                        and (
                            w_mod.kernel._process_fun_name != "stack_moe_w1"
                            or loaded_tensor.shape[0] % w_mod.group_size == 0
                        )
                        and (
                            w_mod.kernel._process_fun_name != "transpose_stack_moe_w1"
                            or (loaded_tensor.shape[0] // 2) % w_mod.group_size == 0
                        )
                    ):
                        fp8_tensor, scale = per_block_cast_to_fp8_expert(
                            loaded_tensor, group_size=w_mod.group_size
                        )
                        complete = weight_info.collector.store_fp8_quantized(
                            key, fp8_tensor, scale
                        )
                        inline_fp8_units.add(load_unit_id)
                        quantized_expert_tensor = True
                        del fp8_tensor, scale
                    else:
                        complete = weight_info.collector.store_tensor(
                            key, loaded_tensor
                        )
                else:
                    complete = weight_info.collector.store_tensor(key, loaded_tensor)
                if quantized_expert_tensor:
                    inline_fp8_quantized_tensors += 1
                    if (
                        inline_fp8_quantized_tensors
                        % _INLINE_FP8_TENSOR_CHECK_INTERVAL
                        == 0
                    ):
                        maybe_trim_cuda_cache(force_interval=False)
                if complete:
                    is_inline_fp8_unit = load_unit_id in inline_fp8_units
                    inline_fp8_units.discard(load_unit_id)
                    materialize(weight_info, weight_info.collector)
                    completed_load_units.add(load_unit_id)
                    materialized_count += 1
                    weight_info.collector.clear()
                    if inline_fp8:
                        if is_inline_fp8_unit:
                            inline_fp8_materialized += 1
                        if (
                            materialized_count % _INLINE_FP8_EMPTY_CACHE_INTERVAL
                            == 0
                        ):
                            maybe_trim_cuda_cache(force_interval=False)
                        if (
                            materialized_count % _INLINE_FP8_GC_INTERVAL == 0
                            and torch.cuda.is_available()
                            and torch.cuda.mem_get_info()[0]
                            < _INLINE_FP8_MIN_FREE_BYTES
                        ):
                            gc.collect()

        if inline_fp8 and (
            inline_fp8_materialized > 0 or inline_fp8_quantized_tensors > 0
        ):
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()

        fallback_count = 0
        for weight_info in weight_info_list:
            if id(weight_info) in completed_load_units:
                continue
            # Drop any partial AutoLoader tensors before the database fallback
            # so large shared tensors do not overlap a second shard read.
            weight_info.collector.clear()
            materialize(weight_info, DatabaseTensorSource(self._load_config.database))
            fallback_count += 1
        del all_tensors
        if repeat_map:
            self._populate_repeated_layers(model_weights, repeat_map)
        logging.info(
            "fastsafetensors materialization: iterator_tensors=%d, "
            "collector_deliveries=%d, loaded_units=%d, fallback_units=%d, "
            "elapsed=%.3fs",
            iterator_tensor_count,
            collector_delivery_count,
            materialized_count,
            fallback_count,
            time.monotonic() - load_start,
        )
        return model_weights

    def prepare_weights(
        self, device: str, layer_ids: Optional[Sequence[int]] = None
    ):
        target_layers = (
            self._load_config.layer_range if layer_ids is None else layer_ids
        )
        if not self._is_attn_model:
            for id in target_layers:
                results = self._load_layer_weights(id, device)
                for name, tensor in results.items():
                    yield (id, name, tensor)
                del results

        for weight in self._model_weights_info.weights:
            if self._maybe_skip_weight(weight):
                continue
            weights = weight.load(
                DatabaseTensorSource(self._load_config.database),
                None,
                device,
                self._load_config,
            )
            for name, tensor in weights.items():
                yield (None, name, tensor)

        for weight in self._misc_weights_info:
            weights = weight.load(
                DatabaseTensorSource(self._load_config.database),
                None,
                device,
                self._load_config,
            )
            for name, tensor in weights.items():
                yield (None, name, tensor)

    def _generate_weight_info(
        self,
        layer_ids: Optional[Sequence[int]] = None,
    ) -> Tuple[Dict[str, List[WeightInfo]], List[WeightInfo]]:
        # WeightInfo = namedtuple("WeightInfo", ["weight", "layer_id", "collector"])
        WeightInfo = ModelLoader.WeightInfo
        tensor_to_weight_map: Dict[str, List[WeightInfo]] = {}
        weight_info_list: List[WeightInfo] = []

        def register(weight: WeightModule, layer_id: Optional[int]):
            names = weight.get_tensor_names(layer_id, self._load_config)
            collector = TensorCollector(names, self._load_config.database)
            weight_info = WeightInfo(
                weight=weight, layer_id=layer_id, collector=collector
            )
            for name in names:
                tensor_to_weight_map.setdefault(name, []).append(weight_info)
            weight_info_list.append(weight_info)

        if self._model_weights_info.layer_weights != []:
            target_layers = (
                self._load_config.layer_range if layer_ids is None else layer_ids
            )
            for layer_id in target_layers:
                layer_weights = self._model_weights_info.layer_weights[layer_id]
                if isinstance(layer_weights, WeightModule):
                    for component in layer_weights.get_components():
                        register(component, layer_id)
                else:
                    for weight in layer_weights:
                        for component in weight.get_components():
                            register(component, layer_id)
        for weight in self._model_weights_info.weights:
            if self._maybe_skip_weight(weight):
                continue
            register(weight, None)
        for weight in self._misc_weights_info:
            register(weight, None)
        return tensor_to_weight_map, weight_info_list

    def _maybe_skip_weight(self, weight: WeightModule):
        if weight.name in self._global_weight_aliases:
            return True
        if self._task_type != TaskType.LANGUAGE_MODEL and weight.name in [W.lm_head]:
            return True
        return not self.is_global_weight_local(weight.name)

    def is_global_weight_local(self, name: str) -> bool:
        """Place boundary globals by layer range so full-range drafts keep both ends."""
        if name in (W.embedding, W.positional_embedding):
            return 0 in self._load_config.layer_range
        if name in (W.lm_head, W.lm_head_b) or name.startswith("final_layernorm."):
            return self._load_config.num_layers - 1 in self._load_config.layer_range
        return True

    @staticmethod
    def force_clean_cuda_memory():
        """安全清理显存，避免残留引用"""
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

    @staticmethod
    def force_clean_host_memory():
        """清理host内存，包括Python垃圾回收和glibc malloc缓存"""
        gc.collect()
        # 尝试释放glibc的内存缓存（malloc arena）
        # 这对于释放已经被Python释放但仍被glibc缓存的内存很重要
        try:
            import ctypes

            libc = ctypes.CDLL("libc.so.6")
            # malloc_trim(0) 会释放所有可以释放的内存回操作系统
            libc.malloc_trim(0)
        except Exception:
            pass  # 某些系统（如macOS）可能不支持

    @staticmethod
    def force_clean_all_memory():
        """清理所有内存（GPU显存和Host内存）"""
        ModelLoader.force_clean_cuda_memory()
        ModelLoader.force_clean_host_memory()

    def cleanup_database(self):
        """清理数据库资源，释放checkpoint加载过程中使用的host内存

        在模型权重加载完成后调用此方法，可以释放以下资源：
        1. CkptFileInfo 中的 metadata 字典（可能包含大量元信息）
        2. pretrain_file_list 和 finetune_file_list 列表
        3. LoRA 相关的缓存数据

        注意：调用此方法后，将无法再从checkpoint加载新的权重，
        但不影响已加载权重的使用和动态LoRA加载功能。
        """
        if self._load_config is None:
            return

        database = self._load_config.database
        if database is None:
            return

        # 清理 CkptFileInfo 的元数据和缓存的 safetensors 句柄
        if database.pretrain_file_list is not None:
            for ckpt_file in database.pretrain_file_list:
                ckpt_file.close_safetensor_handle()
                if ckpt_file.metadata is not None:
                    ckpt_file.metadata = None
            database.pretrain_file_list.clear()

        if database.finetune_file_list is not None:
            for ckpt_file in database.finetune_file_list:
                ckpt_file.close_safetensor_handle()
                if ckpt_file.metadata is not None:
                    ckpt_file.metadata = None
            database.finetune_file_list.clear()

        # 清理 tensor 索引
        if hasattr(database, "_tensor_index"):
            database._tensor_index.clear()

        # 清理 LoRA 缓存
        if database.lora_ckpt is not None:
            database.lora_ckpt = None

        logging.info("Cleaned up database resources to release host memory")

    def _create_model_weights(self, device):
        weights = ModelWeights(
            self._load_config.num_layers, device, self._load_config.compute_dtype
        )
        weights.global_weights.update(self._global_weight_aliases)
        return weights

    def _choose_weight_convert_device(self, current_device):
        if self._load_config.force_cpu_load_weights:
            logging.warning("force_cpu_load_weights is enabled, load weights to cpu")
            return "cpu"
        non_expert_mem, expert_mem = self._eval_local_model_weight_memory()
        device_mem_info = self._load_config.exported_device.get_mem_info()
        if device_mem_info is None:
            logging.warning("device_mem_info is None, load weights to cpu")
            return "cpu"
        else:
            free_mem = device_mem_info.free / (1024.0**3)
        model_mem = (non_expert_mem + expert_mem) / (1024.0**3)
        device = current_device if free_mem * 0.9 > model_mem else "cpu"
        logging.info(
            f"free_mem: {free_mem:.2f}GB, estimated model_mem: {model_mem:.2f}GB, use device: {device}"
        )
        return device

    def _resident_weight_devices(self) -> Dict[Tuple[Optional[int], str], str]:
        """Collect descriptor storage overrides, including named shard outputs."""
        result = {}
        groups = [(None, self._model_weights_info.weights + self._misc_weights_info)]
        groups.extend(enumerate(self._model_weights_info.layer_weights))
        for layer_id, modules in groups:
            if isinstance(modules, WeightModule):
                modules = [modules]
            for module in modules:
                for component in module.get_components():
                    if component.resident_device is not None:
                        result[(layer_id, component.name)] = component.resident_device
                    for (
                        name,
                        resident_device,
                    ) in component.resident_output_devices.items():
                        result[(layer_id, name)] = resident_device
        return result

    @staticmethod
    def _resident_weight_device(
        resident_devices: Dict[Tuple[Optional[int], str], str],
        layer_id: Optional[int],
        name: str,
        device: str,
    ) -> str:
        for (weight_layer, prefix), resident_device in resident_devices.items():
            if weight_layer == layer_id and (
                name == prefix or name.startswith(prefix + ".")
            ):
                return resident_device
        return device

    def _load_from_scratch(self, device: str):
        started = time.perf_counter()
        weights = self._create_model_weights(device)
        convert_device = self._choose_weight_convert_device(
            device
        )  # choose convert device to avoid out of mem
        logging.info(f"load weight by device: {convert_device}")
        resident_devices = self._resident_weight_devices()

        loaded_layers, repeat_map = self._build_repeat_layer_plan()
        weight_iter = (
            self.prepare_weights(convert_device, layer_ids=loaded_layers)
            if repeat_map
            else self.prepare_weights(convert_device)
        )
        for layer_id, name, tensor in weight_iter:
            if convert_device != device:
                # .to(device) returns a new tensor object and silently drops
                # python tensor attributes (e.g. AITER's is_shuffled marker
                # on preshuffled MoE kernels, which the deterministic FP8 MoE
                # executor dispatches on); carry the marker across the move.
                was_shuffled = getattr(tensor, "is_shuffled", None)
                tensor = tensor.to(
                    self._resident_weight_device(
                        resident_devices, layer_id, name, device
                    )
                )
                if (
                    was_shuffled is not None
                    and getattr(tensor, "is_shuffled", None) is None
                ):
                    tensor.is_shuffled = was_shuffled
            if layer_id is not None:
                weights.set_layer_weight(layer_id, name, tensor)
            else:
                weights.set_global_weight(name, tensor)
        if repeat_map:
            self._populate_repeated_layers(weights, repeat_map)
        if getattr(self, "_load_time_w8a8", False):
            logging.info(
                "w8a8_load_quant_complete seconds=%.3f tp=%d rank=%d",
                time.perf_counter() - started,
                self._load_config.tp_size,
                self._load_config.tp_rank,
            )
        return weights

    def _load_layer_weights(self, layer_id: int, device: str):
        if self._model_weights_info.layer_weights == []:
            return {}
        assert isinstance(self._model_weights_info.layer_weights[0], list)
        layer_weights = self._model_weights_info.layer_weights[layer_id]
        weights = {}
        for weight in layer_weights:
            res = weight.load(
                DatabaseTensorSource(self._load_config.database),
                layer_id,
                device,
                self._load_config,
            )
            weights.update(res)
        return weights

    def _load_layer_lora_weights(self, lora_name: str, layer_id: int, device: str):
        if self._model_weights_info.layer_weights == []:
            return {}
        assert isinstance(self._model_weights_info.layer_weights[0], list)
        layer_weights = self._model_weights_info.layer_weights[layer_id]
        weights = {}
        for weight in layer_weights:
            res = weight.load_lora(
                self._load_config.database,
                layer_id,
                device,
                self._load_config,
                lora_name,
            )
            weights.update(res)
        return weights

    def assemble_weights(
        self,
        device: str,
        global_weight_aliases: Mapping[str, torch.Tensor],
        restored: Sequence[RestoredTensor],
    ) -> ModelWeights:
        """ModelWeights from tensors resident weights mapped back, instead of the checkpoint."""
        self._global_weight_aliases = dict(global_weight_aliases or {})
        weights = self._create_model_weights(device)
        for item in restored:
            if item.scope == GLOBAL_SCOPE:
                weights.set_global_weight(item.name, item.tensor)
            else:
                weights.set_layer_weight(item.scope, item.name, item.tensor)
        self._apply_loaded_shapes(weights)
        self._init_eplb_weight(weights, device)
        return weights

    def _apply_loaded_shapes(self, weight: ModelWeights):
        embedding_weight = weight.global_weights.get(W.embedding, None)
        if embedding_weight != None:
            self._weights_info.model_config.embedding_size = embedding_weight.shape[0]
            logging.info(
                f"embedding_size is {self._weights_info.model_config.embedding_size}, vocab size is {self._weights_info.model_config.vocab_size}"
            )

    def _load_dynamic_weights(self, weight: ModelWeights, device: str):
        assert weight is not None, "weight is None"

        self._apply_loaded_shapes(weight)

        if self._task_type == TaskType.LANGUAGE_MODEL:
            if self.is_global_weight_local(W.lm_head):
                lm_head_w = weight.steal_global_weight(W.lm_head)
                if lm_head_w == None:
                    lm_head_w = weight.global_weights[W.embedding]
                if self._weights_info.model_config.normalize_lm_head_weight:
                    lm_head_w = F.normalize(lm_head_w)
                logit_scale = self._weights_info.model_config.logit_scale
                if logit_scale != 1.0:
                    lm_head_w = logit_scale * lm_head_w
                weight.set_global_weight(W.lm_head, lm_head_w)
        else:
            # Some LLM can be used for other tasks, e.g. classification, in which case lm_head is not needed
            weight.steal_global_weight(W.lm_head)

        pos_weight = weight.global_weights.get(W.positional_embedding, None)
        if pos_weight != None:
            max_seq_len = self._weights_info.model_config.max_seq_len
            if pos_weight.shape[0] < max_seq_len:
                raise Exception(
                    f"positon_weight has shape: {pos_weight.shape}, but max_seq_len is: {max_seq_len} > {pos_weight.shape[0]}"
                )
            pos_weight = pos_weight[:max_seq_len].to(device)
            weight.set_global_weight(W.positional_embedding, pos_weight)

        dynamic_weights = self._weights_info.create_dynamic_weights()
        if dynamic_weights:
            for dynamic_weight in dynamic_weights:
                dynamic_w = dynamic_weight.load(
                    DatabaseTensorSource(self._load_config.database),
                    None,
                    device,
                    self._load_config,
                )
                weight.set_global_weight(
                    dynamic_weight.name, dynamic_w.get(dynamic_weight.name)
                )

    def _create_expert_placement(self):
        weights_info = self._weights_info

        logging.info(
            "create expert placement: expert_num: %d, phy_exp_num: %d",
            weights_info.expert_num_,
            weights_info.phy_exp_num_,
        )

        # static expert placement info
        phy2log_path = self.model_config.phy2log_path
        return LoadConfig.create_redundant_expert(
            layer_num=self.model_config.num_layers,
            expert_num=self.model_config.expert_num,
            ep_size=weights_info.ep_size,
            num_nodes=weights_info.num_nodes,
            phy_exp_num=weights_info.phy_exp_num_,
            phy2log_path=phy2log_path,
        )

    def _init_eplb_weight(self, weight: ModelWeights, device: str):
        weights_info = self._weights_info
        expert_num = self._load_config.expert_num
        redundant_expert = self._load_config.phy_exp_num - expert_num
        phy2log = self._load_config.phy2log

        balance_enabled = self.model_config.eplb_config.eplb_mode != EplbMode.NONE
        if expert_num == 0 or (not balance_enabled and redundant_expert == 0):
            logging.info("don't need to init eplb weight, skip...")
            return

        moe_layer_index = [
            layer_id
            for layer_id in weights_info.moe_layer_index_
            if layer_id in self._load_config.layer_range
        ]
        # init logic_expert_cnt and log2phy
        for layer_id in moe_layer_index:
            logic_expert_cnt = torch.zeros((expert_num,), dtype=torch.int32)
            log2phy = torch.empty(
                (expert_num, redundant_expert + 1), dtype=torch.int32
            ).fill_(-1)
            layer_phy2log = phy2log[layer_id]

            for phy_exp_id, expert_id in enumerate(layer_phy2log):
                cnt = logic_expert_cnt[expert_id]
                log2phy[expert_id, cnt] = phy_exp_id
                logic_expert_cnt[expert_id] += 1

            weight.weights[layer_id][
                W.logic_expert_cnt
            ] = logic_expert_cnt.contiguous().to(device)
            weight.weights[layer_id][W.log2phy] = log2phy.contiguous().to(device)


def get_model_loader(
    model_config: ModelConfig,
    weights_info: ModelDeployWeightInfo,
    misc_weights_info: Optional[CustomAtomicWeight],
    database: BaseDatabase,
    load_method: LoadMethod = LoadMethod.AUTO,
    force_cpu_load_weights: bool = False,
    moe_pure_tp_preshard: bool = False,
    repeat_layer_weights: bool = False,
) -> ModelLoader:
    if weights_info._head_num % weights_info.tp_size != 0:
        raise Exception(
            "invalid tp_size %d for config.head_num %d"
            % (weights_info.tp_size, weights_info._head_num)
        )
    return ModelLoader(
        model_config,
        weights_info,
        misc_weights_info,
        database,
        load_method=load_method,
        force_cpu_load_weights=force_cpu_load_weights,
        moe_pure_tp_preshard=moe_pure_tp_preshard,
        repeat_layer_weights=repeat_layer_weights,
    )
