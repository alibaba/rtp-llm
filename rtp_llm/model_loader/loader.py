import gc
import logging
import os
from collections import OrderedDict
from typing import Collection, Dict, Iterable, Iterator, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import safetensors
import torch
import torch.nn.functional as F

from rtp_llm.config.model_config import ModelConfig
from rtp_llm.config.quant_config import Fp8PerChannelCompressedQuantConfig
from rtp_llm.lora.lora_weights import LoRAWeights
from rtp_llm.model_loader.ffn_weight import iter_stacked_moe_weights
from rtp_llm.model_loader.load_config import LoadConfig, LoadMethod
from rtp_llm.model_loader.model_weight_info import (
    ModelDeployWeightInfo,
    ModelWeightInfo,
    ModelWeights,
)
from rtp_llm.model_loader.tensor_source import DatabaseTensorSource, TensorCollector
from rtp_llm.model_loader.weight_module import CustomAtomicWeight, WeightModule
from rtp_llm.ops import TaskType, VitSeparation
from rtp_llm.resident_weights import GLOBAL_SCOPE, RestoredTensor
from rtp_llm.utils.database import BaseDatabase, CkptDatabase
from rtp_llm.utils.model_weight import W, WeightStyle, identity
from rtp_llm.utils.module_util import has_module
from rtp_llm.utils.time_util import timer_wrapper
from rtp_llm.utils.util import check_with_info


class ModelLoader:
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
    ):
        self.model_config = model_config
        self._task_type = model_config.task_type
        self._load_method = load_method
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
        # Initial expert placement is needed to construct LoadConfig.
        self._py_eplb, self._phy2log = self.create_eplb()
        self._load_config: LoadConfig = self._weights_info.create_load_config(
            compute_dtype=compute_dtype,
            database=database,
            phy2log=self._phy2log,
            exported_device=get_current_device(),
            force_cpu_load_weights=force_cpu_load_weights,
            moe_pure_tp_preshard=moe_pure_tp_preshard,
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

    def dump_weight_as_ft_style(self, device: str, output_dir: str):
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

    @timer_wrapper(description="load_from_ft_style")
    def _load_from_ft_style(self, device: str):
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
        for key, tensor in all_tensors.items():
            if key.startswith(layer_weight_prefix):
                # 解析键名，例如 "layers.0.weight"
                parts = key[len(layer_weight_prefix) :].split(".")
                layer_id = int(parts[0])
                name = ".".join(parts[1:])
                # 将张量移动到设备，并设置到对应的层
                check_with_info(len(tensor) == 1, f"{name} have {len(tensor)} tensor)")
                weights[layer_id][name] = tensor[0].to(
                    self._resident_weight_device(
                        resident_devices, layer_id, name, device
                    )
                )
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
            use_fast = (
                is_safetensor
                and convert_device != "cpu"
                and not_same_name_tensors
                and self._is_memory_enough_for_fastsafetensor()
                and has_module("fastsafetensors")
                and supports_fast_iteration
            )
            use_fast = self._agree_world_fastsafetensors(use_fast, device)
            if use_fast:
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

    @staticmethod
    def _agree_world_fastsafetensors(local_eligible: bool, device: str) -> bool:
        """Agree across WORLD so AUTO never mixes fastsafetensors and scratch ranks."""
        if (
            not torch.distributed.is_initialized()
            or torch.distributed.get_world_size() <= 1
        ):
            return bool(local_eligible)
        backend = torch.distributed.get_backend(torch.distributed.group.WORLD)
        if backend == "nccl":
            reduce_device = (
                device
                if str(device).startswith("cuda")
                else f"cuda:{torch.cuda.current_device()}"
            )
        else:
            reduce_device = "cpu"
        flag = torch.tensor(
            [1 if local_eligible else 0], dtype=torch.int32, device=reduce_device
        )
        torch.distributed.all_reduce(
            flag, op=torch.distributed.ReduceOp.MIN, group=torch.distributed.group.WORLD
        )
        agreed = bool(flag.item())
        if local_eligible and not agreed:
            logging.info(
                "fastsafetensors AUTO downgraded to scratch because another WORLD rank was ineligible"
            )
        return agreed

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
        expert_num = getattr(self._load_config, "expert_num", 0) or 0
        phy_exp_num = getattr(self._load_config, "phy_exp_num", 0) or 0
        replica_scale = (
            phy_exp_num / expert_num
            if expert_num > 0 and phy_exp_num > expert_num
            else 1.0
        )
        return (
            (non_expert_size - model_config._extra_weight_bytes)
            / non_expert_parallel_size
            + model_config._replicated_extra_weight_bytes,
            (expert_size * replica_scale) / expert_parallel_size,
        )

    def _is_memory_enough_for_fastsafetensor(self):
        non_expert_mem, expert_mem = self._eval_local_model_weight_memory()
        device_mem_info = self._load_config.exported_device.get_mem_info()
        database = self._load_config.database
        if (
            isinstance(database, CkptDatabase)
            and getattr(self, "_model_weights_info", None) is not None
        ):
            excluded_keys = self._build_fastsafetensors_excluded_keys(
                self._model_weights_info, getattr(self, "_misc_weights_info", ())
            )
            max_file_size = database.get_max_file_size(excluded_keys=excluded_keys)
        else:
            max_file_size = database.get_max_file_size()
        if device_mem_info is None:
            return False
        else:
            free_mem = device_mem_info.free / (1024.0**2)
        if self._is_online_ptpc():
            # Online PTPC with inline FP8: MoE expert weights are quantized
            # per-expert during loading (no BF16 peak for MoE), but dense
            # weights (attention, embedding, shared experts) still load as
            # BF16 then quantize to FP8, requiring ~2x peak for that portion.
            model_mem_bytes = non_expert_mem * 2 + expert_mem
            logging.info(
                "online PTPC with inline FP8: non-expert weights use a 2x "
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
        logging.info(
            f"fastsafetensor memory check: free_mem={free_mem:.0f}MB, "
            f"model_mem={model_mem:.0f}MB, max_file_mem={max_file_mem:.0f}MB, "
            f"enough={(free_mem - model_mem) > (3 * max_file_mem)}"
        )
        return (free_mem - model_mem) > (3 * max_file_mem)

    @staticmethod
    def _build_stacked_key_config(
        model_weights_info: ModelWeightInfo,
        misc_weights_info: Iterable[WeightModule] = (),
    ) -> Dict[str, str]:
        """Use full-model descriptors so all PP stages share the same split rules."""
        stacked_key_config = {}

        def add_weight(weight: WeightModule, layer_id: Optional[int]):
            if getattr(weight, "bypass_fastsafetensors_iteration", False):
                return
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

    @staticmethod
    def _build_fastsafetensors_excluded_keys(
        model_weights_info: ModelWeightInfo,
        misc_weights_info: Iterable[WeightModule] = (),
    ) -> set[str]:
        """Collect all checkpoint keys owned by bypass descriptors across the full model.

        Uses full-model descriptors (independent of tp/ep/pp rank) so every WORLD
        rank excludes the exact same files and keys during fastsafetensors collectives.
        """
        excluded_keys: set[str] = set()

        def add_weight(weight: WeightModule, layer_id: Optional[int]):
            for component in weight.get_components():
                if getattr(component, "bypass_fastsafetensors_iteration", False):
                    excluded_keys.update(
                        component.get_fastsafetensors_excluded_tensor_names(layer_id)
                    )

        for layer_id, layer_weights in enumerate(model_weights_info.layer_weights):
            if isinstance(layer_weights, WeightModule):
                layer_weights = [layer_weights]
            for weight in layer_weights:
                add_weight(weight, layer_id)
        for weight in model_weights_info.weights:
            add_weight(weight, None)
        for weight in misc_weights_info:
            add_weight(weight, None)
        return excluded_keys

    def _is_online_ptpc(self) -> bool:
        quant_config = getattr(self._weights_info, "_quant_config", None)
        return (
            quant_config is not None
            and isinstance(quant_config, Fp8PerChannelCompressedQuantConfig)
            and not quant_config.is_quanted()
        )

    def _is_online_quant_without_inline(self) -> bool:
        """Check if online quantization is active but NOT the inline PTPC path."""
        quant_algo = self._weights_info.model_config.quant_algo
        quant_config = getattr(self._weights_info, "_quant_config", None)
        return (
            quant_algo is not None
            and quant_algo.getWeightBits() == 8
            and quant_config is not None
            and not quant_config.is_quanted()
            and not self._is_online_ptpc()
        )

    def _should_inline_fp8_quantize(self, weight_info) -> bool:
        from rtp_llm.model_loader.ffn_weight import MoeAtomicWeight
        from rtp_llm.model_loader.per_channel_fp8_quant_weight import (
            LoadQuantPerChannelFp8Weight,
        )

        weight = weight_info.weight
        if not isinstance(weight, LoadQuantPerChannelFp8Weight):
            return False
        return isinstance(weight.kernel, MoeAtomicWeight) and weight.scale is not None

    def _load_from_fastsafetensor(self, device: str):
        logging.info(f"load weight by device: {device}")
        model_weights = self._create_model_weights(device)

        # All PP stages must use the same split/exclusion rules for WORLD-wide broadcasts.
        stacked_key_config = self._build_stacked_key_config(
            self._model_weights_info, self._misc_weights_info
        )
        if stacked_key_config:
            logging.info(
                f"fastsafetensors per-expert split enabled for {len(stacked_key_config)} stacked keys"
            )
        excluded_keys = self._build_fastsafetensors_excluded_keys(
            self._model_weights_info, self._misc_weights_info
        )
        if excluded_keys:
            logging.info(
                f"fastsafetensors bypass enabled: excluding {len(excluded_keys)} checkpoint keys from GPU iteration"
            )

        # Collect and load only the weights needed by this PP stage.
        tensor_to_local_weight_map, local_weight_info_list = (
            self._generate_weight_info()
        )
        bypass_weight_infos = []
        fast_weight_infos = []
        for weight_info in local_weight_info_list:
            if getattr(weight_info.weight, "bypass_fastsafetensors_iteration", False):
                weight_info.collector.clear()
                bypass_weight_infos.append(weight_info)
            else:
                fast_weight_infos.append(weight_info)
        if bypass_weight_infos:
            bypass_ids = {id(w) for w in bypass_weight_infos}
            tensor_to_local_weight_map = {
                k: v
                for k, v in tensor_to_local_weight_map.items()
                if id(v) not in bypass_ids
            }

        inline_fp8 = self._is_online_ptpc()
        if inline_fp8:
            from rtp_llm.model_loader.per_channel_fp8_quant_weight import (
                per_channel_cast_to_fp8,
                per_channel_cast_to_fp8_expert,
            )

            logging.info(
                "online PTPC detected: enabling inline FP8 quantization "
                "during fastsafetensors loading to reduce peak GPU memory"
            )

        iter_kwargs = {"stacked_key_config": stacked_key_config}
        if excluded_keys:
            iter_kwargs["excluded_keys"] = excluded_keys
        all_tensors = self._load_config.database.fastsafetensors_weights_iterator(
            device,
            True,
            **iter_kwargs,
        )

        _inline_count = 0
        _total_count = 0
        for key, loaded_tensor in all_tensors:
            if key not in tensor_to_local_weight_map:
                continue
            weight_info = tensor_to_local_weight_map[key]
            _total_count += 1

            if inline_fp8 and self._should_inline_fp8_quantize(weight_info):
                if (
                    loaded_tensor.dtype != torch.float8_e4m3fn
                    and loaded_tensor.dim() == 2
                ):
                    fp8_tensor, scale = per_channel_cast_to_fp8_expert(loaded_tensor)
                    complete = weight_info.collector.store_fp8_quantized(
                        key, fp8_tensor, scale
                    )
                    del loaded_tensor, fp8_tensor, scale
                    _inline_count += 1
                else:
                    complete = weight_info.collector.store_tensor(key, loaded_tensor)
            else:
                complete = weight_info.collector.store_tensor(key, loaded_tensor)

            if inline_fp8 and _total_count % 500 == 0 and torch.cuda.is_available():
                torch.cuda.empty_cache()
            if _total_count % 5000 == 0 and torch.cuda.is_available():
                alloc_gb = torch.cuda.memory_allocated() / (1024**3)
                reserved_gb = torch.cuda.memory_reserved() / (1024**3)
                logging.info(
                    f"fastsafetensor loading progress: {_total_count} tensors, "
                    f"{_inline_count} inline-fp8, "
                    f"GPU alloc={alloc_gb:.1f}GiB reserved={reserved_gb:.1f}GiB"
                )
            if complete:
                tensors = weight_info.weight.load(
                    tensor_source=weight_info.collector,
                    layer_id=weight_info.layer_id,
                    device=device,
                    load_config=self._load_config,
                )
                for name, tensor in tensors.items():
                    if weight_info.layer_id is not None:
                        model_weights.set_layer_weight(
                            weight_info.layer_id, name, tensor
                        )
                    else:
                        model_weights.set_global_weight(name, tensor)
                weight_info.collector.clear()
                if inline_fp8:
                    torch.cuda.empty_cache()
                    gc.collect()
        loaded_tensor = None

        _fallback_count = 0
        for weight_info in fast_weight_infos:
            weight_info.collector.clear()
            if weight_info.collector.is_collection_complete():
                continue
            _fallback_count += 1
            weight_name = getattr(weight_info.weight, "name", "") or str(
                type(weight_info.weight).__name__
            )
            logging.info(
                f"fastsafetensor fallback: loading {weight_name} "
                f"layer={weight_info.layer_id} from database (collector incomplete)"
            )
            tensors = weight_info.weight.load(
                tensor_source=DatabaseTensorSource(self._load_config.database),
                layer_id=weight_info.layer_id,
                device=device,
                load_config=self._load_config,
            )
            for name, tensor in tensors.items():
                if weight_info.layer_id is not None:
                    model_weights.set_layer_weight(weight_info.layer_id, name, tensor)
                else:
                    model_weights.set_global_weight(name, tensor)

        if bypass_weight_infos:
            db_source = DatabaseTensorSource(self._load_config.database)
            for weight_info in bypass_weight_infos:
                weight_name = getattr(weight_info.weight, "name", "") or str(
                    type(weight_info.weight).__name__
                )
                logging.info(
                    f"fastsafetensor bypass: loading {weight_name} "
                    f"layer={weight_info.layer_id} directly from database"
                )
                tensors = weight_info.weight.load(
                    tensor_source=db_source,
                    layer_id=weight_info.layer_id,
                    device=device,
                    load_config=self._load_config,
                )
                for name, tensor in tensors.items():
                    if weight_info.layer_id is not None:
                        model_weights.set_layer_weight(
                            weight_info.layer_id, name, tensor
                        )
                    else:
                        model_weights.set_global_weight(name, tensor)
                self._load_config.database.finish_loading_layer()
        if torch.cuda.is_available():
            gc.collect()
            torch.cuda.empty_cache()
        return model_weights

    def prepare_weights(self, device: str):
        if not self._is_attn_model:
            for id in self._load_config.layer_range:
                results = self._load_layer_weights(id, device)
                for name, tensor in results.items():
                    yield (id, name, tensor)
                self._load_config.database.finish_loading_layer()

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

    @staticmethod
    def _is_rl_static_component(weight: WeightModule) -> bool:
        """Frozen host PLE lookup shards, INT64 hash metadata and model-declared static components are never refit in-place."""
        name = getattr(weight, "name", None)
        if name in (
            W.qwen4_ple_ngram_shards,
            W.qwen4_ple_multipliers,
            W.qwen4_ple_ngram_offsets,
            W.qwen4_ple_ngram_vocab_sizes,
        ):
            return True
        if getattr(weight, "resident_device", None) == "cpu":
            return True
        if getattr(weight, "rl_static_component", False):
            return True
        return False

    def _get_rl_group_source_names(self, group) -> set[str]:
        """Expose physical HF inputs rather than fast-loader per-expert aliases."""
        names = set(group.weight.get_tensor_names(group.layer_id, self._load_config))
        for weight in iter_stacked_moe_weights(group.weight):
            names.difference_update(
                weight.get_tensor_names(group.layer_id, self._load_config)
            )
            names.update(info.tensor_name(group.layer_id) for info in weight.weights)
        return names

    def _rl_mutable_groups(self):
        _, all_groups = self._generate_weight_info()
        mutable = []
        static = []
        for group in all_groups:
            if self._is_rl_static_component(group.weight):
                group.collector.clear()
                static.append(group)
            else:
                mutable.append(group)
        return mutable, static

    def validate_rl_bf16_refit(self) -> None:
        """Run model-specific RL BF16 in-place refit eligibility checks."""
        self._weights_info.validate_rl_bf16_refit()

    def get_rl_hf_source_names(self) -> Tuple[str, ...]:
        """Return mutable checkpoint-loader HF inputs, excluding frozen CPU PLE shards/metadata."""
        mutable_groups, _ = self._rl_mutable_groups()
        try:
            return tuple(
                sorted(
                    {
                        name
                        for group in mutable_groups
                        for name in self._get_rl_group_source_names(group)
                    }
                )
            )
        finally:
            for group in mutable_groups:
                group.collector.clear()

    def get_rl_static_target_keys(
        self, model_weights: ModelWeights
    ) -> Tuple[set[Tuple[Optional[int], str]], set[Tuple[Optional[int], str]]]:
        """Return (frozen_table_keys, frozen_metadata_keys) owned by static components."""
        _, static_groups = self._rl_mutable_groups()
        frozen_table_keys: set[Tuple[Optional[int], str]] = set()
        frozen_meta_keys: set[Tuple[Optional[int], str]] = set()
        for group in static_groups:
            layer_id = group.layer_id
            wname = getattr(group.weight, "name", "")
            entries = (
                model_weights.global_weights
                if layer_id is None
                else model_weights.weights[layer_id]
            )
            table_names, meta_names = self._weights_info.rl_expand_static_target_keys(
                wname, entries
            )
            for key in table_names:
                frozen_table_keys.add((layer_id, key))
            for key in meta_names:
                frozen_meta_keys.add((layer_id, key))
        for layer_id, entries in enumerate(model_weights.weights):
            for key in (W.log2phy, W.logic_expert_cnt):
                if key in entries:
                    frozen_meta_keys.add((layer_id, key))
        return frozen_table_keys, frozen_meta_keys

    class _FrozenSourceGroup(NamedTuple):
        source_names: frozenset[str]
        target_keys: frozenset[Tuple[int, str]]

    def _rl_frozen_source_groups(self) -> Dict[int, "_FrozenSourceGroup"]:
        """Build each layer's closed optionally-frozen RL source group declared by the model."""
        expected_targets = frozenset(
            self._weights_info.rl_frozen_source_group_target_names()
        )
        if not expected_targets:
            return {}
        groups: Dict[int, Dict[str, str]] = {}
        for layer_id in self._load_config.layer_range:
            layer_weights = self._model_weights_info.layer_weights[layer_id]
            modules = layer_weights if isinstance(layer_weights, list) else [layer_weights]
            for module in modules:
                for weight in module.get_components():
                    if weight.name not in expected_targets:
                        continue
                    source_names = set(weight.get_tensor_names(layer_id, self._load_config))
                    if len(source_names) != 1:
                        raise ValueError(
                            f"Frozen RL source-group target {weight.name!r} must have exactly one HF source, "
                            f"got {sorted(source_names)}"
                        )
                    layer_group = groups.setdefault(layer_id, {})
                    if weight.name in layer_group:
                        raise ValueError(
                            f"duplicate frozen RL source-group target {weight.name!r} in layer {layer_id}"
                        )
                    layer_group[weight.name] = next(iter(source_names))

        result: Dict[int, ModelLoader._FrozenSourceGroup] = {}
        for layer_id, targets in groups.items():
            if set(targets) != expected_targets:
                raise ValueError(
                    f"Layer {layer_id} must contain the complete frozen RL source group; "
                    f"got {sorted(targets)}"
                )
            source_names = frozenset(targets.values())
            if len(source_names) != len(expected_targets):
                raise ValueError(
                    f"Layer {layer_id} must map {len(expected_targets)} distinct HF sources, "
                    f"got {sorted(source_names)}"
                )
            result[layer_id] = self._FrozenSourceGroup(
                source_names=source_names,
                target_keys=frozenset((layer_id, name) for name in targets),
            )
        return result

    def get_rl_non_vmm_target_keys(self) -> set[Tuple[int, str]]:
        """Return per-layer target keys that stay in original Torch storage outside VMM."""
        non_vmm_names = frozenset(self._weights_info.rl_non_vmm_target_names())
        if not non_vmm_names:
            return set()
        result: set[Tuple[int, str]] = set()
        for layer_id in self._load_config.layer_range:
            layer_weights = self._model_weights_info.layer_weights[layer_id]
            modules = layer_weights if isinstance(layer_weights, list) else [layer_weights]
            for module in modules:
                for weight in module.get_components():
                    if weight.name in non_vmm_names:
                        result.add((layer_id, weight.name))
        return result

    def resolve_rl_source_omissions(
        self,
        required_source_names: Collection[str],
        expected_source_names: Collection[str],
    ) -> Tuple[frozenset[str], set[Tuple[int, str]]]:
        """Validate producer expected sources and resolve omitted frozen groups once.

        Returns ``(frozen_source_names, frozen_target_keys)`` for all omitted declared groups.
        """
        required = set(required_source_names)
        expected_list = list(expected_source_names)
        expected = set(expected_list)
        if len(expected_list) != len(expected):
            raise ValueError("expected_source_names contains duplicates")
        extra = expected - required
        if extra:
            raise ValueError(
                f"expected_source_names has unknown sources: {sorted(extra)[:8]}"
            )
        missing = required - expected
        if not missing:
            return frozenset(), set()

        frozen_sources: set[str] = set()
        frozen_targets: set[Tuple[int, str]] = set()
        for layer_id, group in self._rl_frozen_source_groups().items():
            overlap = group.source_names & missing
            if overlap and overlap != group.source_names:
                raise ValueError(
                    f"layer {layer_id}: frozen RL source group must be omitted whole; "
                    f"partial omission={sorted(overlap)}"
                )
            if overlap:
                frozen_sources.update(group.source_names)
                frozen_targets.update(group.target_keys)
        unsupported = missing - frozen_sources
        if unsupported:
            raise ValueError(
                "may omit only complete declared frozen RL source groups; "
                f"unsupported missing sources={sorted(unsupported)[:8]}"
            )
        return frozenset(frozen_sources), frozen_targets

    def prepare_weights_from_tensors(
        self,
        named_tensors: Iterable[Tuple[str, torch.Tensor]],
        device: str,
        *,
        max_buffer_bytes: int,
        borrow_singleton_sources: bool = True,
        stacked_experts: Optional[dict[str, range]] = None,
        frozen_source_names: Collection[str] = (),
    ) -> Iterator[Tuple[Optional[int], str, torch.Tensor]]:
        """Stream mutable HF inputs through the normal loader, skipping static and frozen descriptors."""
        if max_buffer_bytes <= 0:
            raise ValueError("max_buffer_bytes must be positive")
        if self._load_config.is_ft_style_weight or self._load_config.merge_lora:
            raise NotImplementedError("tensor streaming requires unmerged HF weights")
        all_groups, _ = self._rl_mutable_groups()
        all_group_names = [self._get_rl_group_source_names(group) for group in all_groups]
        frozen_sources = set(frozen_source_names)
        groups, group_names = [], []
        for group, names in zip(all_groups, all_group_names, strict=True):
            overlap = names & frozen_sources
            if overlap and overlap != names:
                raise ValueError(
                    f"a loader weight group cannot be partially frozen: group={sorted(names)}, "
                    f"frozen={sorted(overlap)}"
                )
            if overlap:
                continue
            groups.append(group)
            group_names.append(names)
        groups = [
            group._replace(
                collector=TensorCollector(
                    names, self._load_config.database, stacked_experts=stacked_experts
                )
            )
            for group, names in zip(groups, group_names)
        ]
        consumers: Dict[str, List[int]] = {}
        for index, names in enumerate(group_names):
            for name in names:
                consumers.setdefault(name, []).append(index)
        expected = set(consumers)
        seen: set[str] = set()
        emitted: set[int] = set()
        remaining = {name: len(indices) for name, indices in consumers.items()}
        pending_bytes = 0
        sizes: Dict[str, int] = {}
        try:
            for name, tensor in named_tensors:
                if name not in expected:
                    raise KeyError(f"unexpected HF tensor: {name}")
                if name in seen:
                    raise ValueError(f"duplicate HF tensor: {name}")
                if not isinstance(tensor, torch.Tensor):
                    raise TypeError(f"HF tensor {name!r} is not a torch.Tensor")
                selected = (stacked_experts or {}).get(name)
                if selected is not None and (
                    tensor.ndim != 3
                    or tensor.shape[0] != len(selected)
                    or tensor.dtype != torch.bfloat16
                    or not tensor.is_contiguous()
                ):
                    raise ValueError(
                        f"Invalid rank-local BF16 packed expert tensor for {name}"
                    )
                size = tensor.numel() * tensor.element_size()
                if pending_bytes + size > max_buffer_bytes:
                    raise ValueError(
                        f"HF tensor buffer exceeds {max_buffer_bytes} bytes at {name}; "
                        "send complete weight groups together or increase the limit"
                    )
                # Borrow only single-source, single-consumer BF16 packed experts so
                # multi-input/shared groups still receive owned clones.
                singleton = (
                    borrow_singleton_sources
                    and name.endswith(
                        (".mlp.experts.gate_up_proj", ".mlp.experts.down_proj")
                    )
                    and len(consumers[name]) == 1
                    and group_names[consumers[name][0]] == {name}
                )
                if singleton and tensor.dtype != torch.bfloat16:
                    raise ValueError("Borrowed packed expert inputs must be BF16")
                owned_tensor = tensor.detach() if singleton else tensor.detach().clone()
                ready = []
                for index in consumers[name]:
                    if groups[index].collector.store_tensor(name, owned_tensor):
                        ready.append(index)
                del owned_tensor
                seen.add(name)
                sizes[name] = size
                pending_bytes += size
                for index in ready:
                    if index in emitted:
                        raise RuntimeError("repeated completed weight group")
                    group = groups[index]
                    converted = group.weight.load(
                        group.collector, group.layer_id, device, self._load_config
                    )
                    for key in group_names[index]:
                        remaining[key] -= 1
                        if remaining[key] == 0:
                            pending_bytes -= sizes.pop(key)
                    group.collector.clear()
                    emitted.add(index)
                    # Hand each tensor over and drop our own reference before the next
                    # one, so a layer's converted tensors are not all held at once.
                    # Keyed pops keep the producer's order; popitem() would reverse it.
                    for key in list(converted):
                        yield group.layer_id, key, converted.pop(key)
                    del converted
                del tensor
            missing = expected - seen
            if missing:
                raise ValueError(f"missing HF tensors: {sorted(missing)}")
            for index, names in enumerate(group_names):
                if names:
                    continue
                group = groups[index]
                converted = group.weight.load(
                    group.collector, group.layer_id, device, self._load_config
                )
                emitted.add(index)
                for key in list(converted):
                    yield group.layer_id, key, converted.pop(key)
                del converted
            if len(emitted) != len(groups) or pending_bytes or sizes:
                raise RuntimeError("incomplete or unbalanced HF weight conversion")
        finally:
            for group in groups:
                group.collector.clear()

    def _generate_weight_info(self) -> Tuple[Dict[str, WeightInfo], List[WeightInfo]]:
        # WeightInfo = namedtuple("WeightInfo", ["weight", "layer_id", "collector"])
        WeightInfo = ModelLoader.WeightInfo
        tensor_to_weight_map: Dict[str, WeightInfo] = {}
        weight_info_list: List[WeightInfo] = []
        if self._model_weights_info.layer_weights != []:
            for layer_id in self._load_config.layer_range:
                layer_weights = self._model_weights_info.layer_weights[layer_id]
                if isinstance(layer_weights, WeightModule):
                    # For CompositeWeight (e.g. MoeWithSharedWeight), split into
                    # sub-components so each gets its own collector. This prevents
                    # large stacked MoE tensors from accumulating in a single
                    # collector waiting for all sub-weights to arrive.
                    for component in layer_weights.get_components():
                        names = component.get_tensor_names(layer_id, self._load_config)
                        collector = TensorCollector(names, self._load_config.database)
                        weight_info = WeightInfo(
                            weight=component, layer_id=layer_id, collector=collector
                        )
                        tensor_to_weight_map.update({k: weight_info for k in names})
                        weight_info_list.append(weight_info)
                else:
                    for weight in layer_weights:
                        for component in weight.get_components():
                            names = component.get_tensor_names(
                                layer_id, self._load_config
                            )
                            collector = TensorCollector(
                                names, self._load_config.database
                            )
                            weight_info = WeightInfo(
                                weight=component, layer_id=layer_id, collector=collector
                            )
                            tensor_to_weight_map.update({k: weight_info for k in names})
                            weight_info_list.append(weight_info)
        for weight in self._model_weights_info.weights:
            if self._maybe_skip_weight(weight):
                continue
            names = weight.get_tensor_names(None, self._load_config)
            collector = TensorCollector(names, self._load_config.database)
            weight_info = WeightInfo(weight=weight, layer_id=None, collector=collector)
            tensor_to_weight_map.update({k: weight_info for k in names})
            weight_info_list.append(weight_info)
        for weight in self._misc_weights_info:
            names = weight.get_tensor_names(None, self._load_config)
            collector = TensorCollector(names, self._load_config.database)
            weight_info = WeightInfo(weight=weight, layer_id=None, collector=collector)
            tensor_to_weight_map.update({k: weight_info for k in names})
            weight_info_list.append(weight_info)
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
        weights = self._create_model_weights(device)
        convert_device = self._choose_weight_convert_device(
            device
        )  # choose convert device to avoid out of mem
        logging.info(f"load weight by device: {convert_device}")
        resident_devices = self._resident_weight_devices()

        for layer_id, name, tensor in self.prepare_weights(convert_device):
            if convert_device != device:
                tensor = tensor.to(
                    self._resident_weight_device(
                        resident_devices, layer_id, name, device
                    )
                )
            if layer_id is not None:
                weights.set_layer_weight(layer_id, name, tensor)
            else:
                weights.set_global_weight(name, tensor)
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

    def create_eplb(self):
        weights_info = self._weights_info

        logging.info(
            "create eplb: expert_num: %d, phy_exp_num: %d",
            weights_info.expert_num_,
            weights_info.phy_exp_num_,
        )

        # static expert placement info
        phy2log_path = self.model_config.phy2log_path
        phy2log = LoadConfig.create_redundant_expert(
            layer_num=self.model_config.num_layers,
            expert_num=self.model_config.expert_num,
            ep_size=weights_info.ep_size,
            num_nodes=weights_info.num_nodes,
            phy_exp_num=weights_info.phy_exp_num_,
            phy2log_path=phy2log_path,
        )

        moe_layer_index = [
            layer_id
            for layer_id in weights_info.moe_layer_index_
            if layer_id in weights_info.layer_range
        ]
        py_eplb = None
        if (
            weights_info.enable_eplb_
            and weights_info.moe_style_ != 0
            and moe_layer_index
        ):
            from rtp_llm.eplb.ep_balancer import ExpertBalancer

            py_eplb = ExpertBalancer(
                weights_info=weights_info,
                compute_dtype=self.model_config.compute_dtype,
                phy2log=phy2log,
                database=CkptDatabase(self.model_config.ckpt_path),
                model_config=self.model_config,
            )
        return py_eplb, phy2log

    def _init_eplb_weight(self, weight: ModelWeights, device: str):
        weights_info = self._weights_info
        expert_num = self._load_config.expert_num
        redundant_expert = self._load_config.phy_exp_num - expert_num
        phy2log = self._load_config.phy2log

        if (
            weights_info.moe_style_ == 0
            or expert_num == 0
            or (
                not weights_info.enable_eplb_
                and redundant_expert == 0
                and not getattr(self.model_config, "phy2log_path", "")
            )
        ):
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
    )
