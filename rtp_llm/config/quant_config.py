import json
import logging
import os
import re
import weakref
from abc import ABC, abstractmethod
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

QWEN4_FP8_NVFP4_RECIPE = "qwen4_fp8_nvfp4"
HY4_NVFP4_FP8_RECIPE = "hy4_nvfp4_fp8"


def _parse_block_structure(raw_block_structure: Any, group_name: str) -> Tuple[int, int]:
    if str(raw_block_structure) == raw_block_structure:
        raise ValueError(
            f"compressed-tensors group {group_name} requires square block_structure, "
            f"got {raw_block_structure}"
        )
    try:
        b0, b1 = raw_block_structure
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"compressed-tensors group {group_name} requires square block_structure, "
            f"got {raw_block_structure}"
        ) from exc
    if b0 is True or b0 is False or b1 is True or b1 is False:
        raise ValueError(
            f"compressed-tensors group {group_name} requires square block_structure, "
            f"got {raw_block_structure}"
        )
    try:
        i0, i1 = int(b0), int(b1)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"compressed-tensors group {group_name} requires square block_structure, "
            f"got {raw_block_structure}"
        ) from exc
    if i0 != b0 or i1 != b1 or i0 != i1:
        raise ValueError(
            f"compressed-tensors group {group_name} requires square block_structure, "
            f"got {[b0, b1]}"
        )
    return i0, i1


def _validate_compressed_targets(group_name: str, group_config: Dict[str, Any]) -> None:
    targets = group_config.get("targets")
    if targets is None:
        return
    if not isinstance(targets, (list, tuple)) or sorted(targets) != ["Linear"]:
        raise ValueError(
            f"compressed-tensors group {group_name} limits quantization to "
            f"targets={targets}, which is not supported; only a whole-model "
            '["Linear"] scope can be applied'
        )


def _pick_config_group(config_groups: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    """Resolve the config group a compressed-tensors checkpoint describes.

    ``group_0`` still wins whenever it is present, so every checkpoint that loads
    today keeps loading identically. The fallback only covers what the previous
    hardcoded ``config_groups["group_0"]`` lookup could not read at all: a single
    group under a checkpoint-defined name, which is how Qwen3.5 ships W8A8.
    """
    if "group_0" in config_groups:
        if len(config_groups) > 1:
            # Only group_0 is read, exactly as before. Say so, because a
            # multi-scheme checkpoint would otherwise load as if the other
            # groups did not exist.
            logging.getLogger(__name__).warning(
                "compressed-tensors config_groups %s: only group_0 is applied, "
                "the rest are ignored",
                sorted(config_groups),
            )
        group_name = "group_0"
        group_config = config_groups[group_name]
        return group_name, group_config
    if len(config_groups) != 1:
        raise ValueError(
            "compressed-tensors needs a group_0 entry or exactly one named group, "
            f"got {sorted(config_groups)}"
        )
    group_name, group_config = next(iter(config_groups.items()))
    weights_cfg = (group_config["weights"] if "weights" in group_config else None) or {}
    is_block_fp8 = (
        ("type" in weights_cfg and weights_cfg["type"] == "float")
        and ("num_bits" in weights_cfg and weights_cfg["num_bits"] == 8)
        and ("strategy" in weights_cfg and weights_cfg["strategy"] == "block")
    )
    # Block-FP8 checkpoints (e.g. Hy4-FP8) scope per-module quantization via
    # regex targets and per-tensor scale presence in WeightInfo. Other schemes
    # apply whole-model quantization and require targets == ["Linear"].
    if not is_block_fp8:
        _validate_compressed_targets(group_name, group_config)
    return group_name, group_config


_HYBRID_ATTN_TARGET_TOKENS = (
    "attn",
    "linear",
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "qkv_proj",
)


def _is_block_fp8_attn_config_group(group_cfg: Any) -> bool:
    """Match ModelOpt config_groups entries for blockwise FP8 attention/linear layers."""
    if type(group_cfg) is not dict:
        return False
    weights_cfg = group_cfg["weights"] if "weights" in group_cfg else None
    if type(weights_cfg) is not dict:
        return False
    w_type = weights_cfg["type"] if "type" in weights_cfg else None
    w_bits = weights_cfg["num_bits"] if "num_bits" in weights_cfg else None
    if w_type != "float" or w_bits != 8:
        return False
    strategy = weights_cfg["strategy"] if "strategy" in weights_cfg else None
    has_block_struct = (
        "block_structure" in weights_cfg
        and weights_cfg["block_structure"] is not None
    )
    if strategy != "block" and not has_block_struct:
        return False
    targets = group_cfg["targets"] if "targets" in group_cfg else None
    if type(targets) not in (list, tuple) or not targets:
        return False
    non_lm_targets = [
        str(t).lower()
        for t in targets
        if "lm_head" not in str(t).lower()
    ]
    if not non_lm_targets or all("shared_expert" in t for t in non_lm_targets):
        return False
    return any(
        tok in target
        for target in non_lm_targets
        for tok in _HYBRID_ATTN_TARGET_TOKENS
    )


class QuantizationType(str, Enum):
    """
    Enum storing quantization type options
    """

    INT = "int"
    FLOAT = "float"


class QuantizationConfig(ABC):
    """Base class for quantization configs."""

    _registry = weakref.WeakValueDictionary()
    is_modelopt_fp4: bool = False
    hybrid_attn_quant_method: Optional[str] = None
    kv_cache_quant_method: Optional[str] = None
    kv_cache_quant_algo: Optional[str] = None
    activation_amax: Optional[float] = None
    online_cache_dir: Optional[str] = None

    def __init__(self, bits: int, group_size: int, is_quanted: bool, **kwargs: Any):
        super().__init__()
        # mapping is updated by models as they initialize
        self.packed_modules_mapping: Dict[str, List[str]] = dict()
        self._bits = bits
        self._group_size = group_size
        self._is_quanted = is_quanted
        self.exclude_modules: set = set()

    @property
    def bits(self):
        return self._bits

    @classmethod
    @abstractmethod
    def get_method(cls) -> str:
        """Name of the quantization method."""
        raise NotImplementedError

    @classmethod
    @abstractmethod
    def get_algo(cls) -> str:
        """Name of quant_algo in c++"""
        raise NotImplementedError

    @abstractmethod
    def get_supported_compute_dtypes(self) -> List[torch.dtype]:
        """List of supported activation dtypes."""
        raise NotImplementedError

    @abstractmethod
    def get_supported_kv_cache_dtypes(self) -> List[torch.dtype]:
        """List of supported kv cache dtypes."""
        raise NotImplementedError

    def verify_compute_dtype_and_kv_cache_dtype(self, compute_dtype, kv_cache_dtype):
        if compute_dtype not in self.get_supported_compute_dtypes():
            raise ValueError(
                f"compute_dtype: {compute_dtype} must in {self.__class__}'s {self.get_supported_compute_dtypes()}"
            )
        if kv_cache_dtype not in self.get_supported_kv_cache_dtypes():
            raise ValueError(
                f"kv_cache_dtype: {kv_cache_dtype} must in {self.__class__}'s {self.get_supported_kv_cache_dtypes()}"
            )

    @classmethod
    @abstractmethod
    def _from_config(cls, config: Dict[str, Any]) -> "QuantizationConfig":
        """Create a config class from the model's quantization config."""
        raise NotImplementedError

    def __init_subclass__(cls, **kwargs: Any):
        super().__init_subclass__(**kwargs)
        cls._registry[cls.__name__] = cls

    @classmethod
    def from_config(cls, config: Dict[str, Any]):
        for _, c in cls._registry.items():
            if (
                c.get_method().upper()
                == config.get("method", config.get("quant_algo")).upper()
            ):
                return c._from_config(config)
        raise ValueError(
            f"config: {config}'s method is not support in {cls._registry.keys()}"
        )

    def is_quanted(self) -> bool:
        return self._is_quanted

    def group_size(self) -> int:
        return self._group_size

    def is_per_channel_fp8_compressed(self) -> bool:
        return False

    def is_per_block_fp8(self) -> bool:
        return False

    def apply_pricing_scope(self, model_config: Any) -> None:
        return None

    @classmethod
    def load_from_ckpt(cls, ckpt_path: str) -> Optional["QuantizationConfig"]:
        """
        Load quantization config from checkpoint directory.

        Args:
            ckpt_path: Path to checkpoint directory

        Returns:
            QuantizationConfig instance if found, None otherwise
        """
        quant_config_path = os.path.join(ckpt_path, "smoothquant.ini")
        if os.path.exists(quant_config_path):
            return cls.from_config(
                {
                    "bits": 0,
                    "method": "smooth_quant",
                    "group_size": 0,
                    "is_quanted": True,
                }
            )

        per_tensor_config_path = os.path.join(ckpt_path, "pertensorquant.ini")

        if os.path.exists(per_tensor_config_path):
            return cls.from_config(
                {
                    "bits": 0,
                    "method": "pertensor_quant",
                    "group_size": 0,
                    "is_quanted": True,
                }
            )

        # Inkling-2 checkpoints ship a detailed per-layer NVFP4/MXFP8/BF16/FP32
        # manifest in hf_quant_config.json alongside a minimal modelopt stub in
        # config.json; honor hf_quant_config.json first when quant_method is inkling2.
        ckpt_root = os.path.normpath(os.path.abspath(ckpt_path))
        hf_quant_config_path = os.path.normpath(
            os.path.join(ckpt_root, "hf_quant_config.json")
        )
        prefix = ckpt_root if ckpt_root.endswith(os.sep) else ckpt_root + os.sep
        if hf_quant_config_path.startswith(prefix) and os.path.exists(
            hf_quant_config_path
        ):
            with open(hf_quant_config_path, "r") as f:
                hf_quant_json = json.load(f)
            try:
                raw_method = hf_quant_json["quant_method"]
            except (KeyError, TypeError):
                raw_method = ""
            hf_quant_method = raw_method.lower() if type(raw_method) is str else ""
            if hf_quant_method == "inkling2":
                nvfp4_layers, mxfp8_layers = Inkling2QuantConfig.parse_layer_schemes(
                    hf_quant_json
                )
                return Inkling2QuantConfig.from_config(
                    {
                        "bits": 4,
                        "method": Inkling2QuantConfig.get_method(),
                        "group_size": 16,
                        "is_quanted": True,
                        "nvfp4_layers": nvfp4_layers,
                        "mxfp8_layers": mxfp8_layers,
                    }
                )

        config_path = os.path.join(ckpt_path, "config.json")
        if not os.path.exists(config_path):
            return None

        with open(config_path, "r") as f:
            config_json = json.load(f)
        quant_config = None
        quant_method = None
        if config_json.get("quantization_config", None):
            quant_config = config_json["quantization_config"]
            quant_method_value = quant_config.get("quant_method")
            if not isinstance(quant_method_value, str):
                raise ValueError(
                    "quantization_config.quant_method must be a string, "
                    f"got {quant_method_value!r}"
                )
            quant_method = quant_method_value.lower()

        if config_json.get("quantization", None):
            quant_config = config_json["quantization"]
            quant_method = quant_config["quant_algo"].lower()

        # Kimi-K2.5 nests `text_config.quantization_config` (compressed-tensors).
        # Promote it so the unified parsing path below applies.
        if quant_config is None:
            text_config = config_json.get("text_config")
            if isinstance(text_config, dict) and text_config.get(
                "quantization_config", None
            ):
                quant_config = text_config["quantization_config"]
                quant_method_value = quant_config.get("quant_method")
                if not isinstance(quant_method_value, str):
                    raise ValueError(
                        "text_config.quantization_config.quant_method must be a string, "
                        f"got {quant_method_value!r}"
                    )
                quant_method = quant_method_value.lower()

        if quant_config is None:
            return None
        group_size = quant_config["group_size"] if "group_size" in quant_config else 0
        bits = quant_config["bits"] if "bits" in quant_config else 0
        if quant_method == "fp8":
            bits = 8
            if "weight_block_size" in quant_config:
                weight_block = quant_config.get("weight_block_size")
                assert isinstance(weight_block, list) and all(
                    element == weight_block[0] for element in weight_block
                ), f"weight_block_size: {weight_block} must be same"
                group_size = weight_block[0]
                quant_method = Fp8BlockWiseQuantConfig.get_method()
        if quant_method == "compressed-tensors":
            group_name, group_config = _pick_config_group(quant_config["config_groups"])
            weights_config = group_config["weights"]
            # Absent or explicitly null when the checkpoint quantizes weights
            # only. Legacy FP8 per-channel checkpoints accept that shape, while
            # activation-dependent schemes below require a dict.
            activation_config = group_config.get("input_activations")
            bits = weights_config.get("num_bits")
            weight_type = weights_config.get("type")
            weight_strategy = weights_config.get("strategy")
            weight_dynamic = weights_config.get("dynamic", False)
            if weight_type == "float" and bits == 8 and weight_strategy == "channel":
                if activation_config is None:
                    logging.getLogger(__name__).warning(
                        "compressed-tensors group %s has no input_activations; "
                        "preserving legacy FP8 per-channel weight-only loading",
                        group_name,
                    )
                quant_method = Fp8PerChannelCompressedQuantConfig.get_method()
            elif (
                weight_type == "float"
                and bits == 8
                and weight_strategy == "block"
            ):
                raw_block_structure = (
                    weights_config["block_structure"]
                    if "block_structure" in weights_config
                    and weights_config["block_structure"]
                    else [128, 128]
                )
                block_structure = _parse_block_structure(
                    raw_block_structure, group_name
                )
                group_size = block_structure[0]
                quant_method = Fp8BlockWiseQuantConfig.get_method()
            elif (
                weight_type == "float"
                and bits == 8
                and weight_strategy == "tensor"
                and isinstance(activation_config, dict)
            ):
                quant_method = Fp8PerTensorCompressedQuantConfig.get_method()
                return Fp8PerTensorCompressedQuantConfig.from_config(
                    {
                        "bits": bits,
                        "method": quant_method,
                        "group_size": group_size,
                        "is_quanted": True,
                        "dynamic": activation_config.get("dynamic", False),
                        "act_scale_suffix": ".input_scale",
                        "weight_scale_suffix": ".weight_scale",
                    }
                )
            elif (
                weight_type == "int"
                and bits == 8
                and weight_strategy == "channel"
                and not weight_dynamic
                # Weight-only INT8 checkpoints leave input_activations null; they
                # fall through to the generic paths below instead of subscripting
                # a None here.
                and isinstance(activation_config, dict)
                and activation_config.get("type") == "int"
                and activation_config.get("num_bits") == 8
                and activation_config.get("strategy") == "token"
                and activation_config.get("dynamic", False)
            ):
                _validate_compressed_targets(group_name, group_config)
                if not weights_config.get(
                    "symmetric", True
                ) or not activation_config.get("symmetric", True):
                    raise ValueError(
                        f"compressed-tensors group {group_name} uses asymmetric INT8, "
                        "but only symmetric W8A8 is supported"
                    )
                ignore_patterns = quant_config.get("ignore") or []
                quant_method = CompressedW8A8Int8PerChannelQuantConfig.get_method()
                return CompressedW8A8Int8PerChannelQuantConfig.from_config(
                    {
                        "bits": bits,
                        "method": quant_method,
                        "group_size": 0,
                        "is_quanted": True,
                        "ignore_patterns": ignore_patterns,
                    }
                )
            elif weight_type == "int" and bits == 4 and weight_strategy == "group":
                # Kimi-K2.5 routed-expert MoE: int4 g32 symmetric, dyn fp8 act.
                group_size = int(weights_config.get("group_size", 32))
                ignore_patterns = quant_config.get("ignore", [])
                quant_method = CompressedW4A8Int4PerChannelQuantConfig.get_method()
                return CompressedW4A8Int4PerChannelQuantConfig.from_config(
                    {
                        "bits": bits,
                        "method": quant_method,
                        "group_size": group_size,
                        "is_quanted": True,
                        "ignore_patterns": ignore_patterns,
                    }
                )
            if quant_method == "compressed-tensors":
                # Nothing above recognised the scheme. The generic tail would
                # otherwise try to instantiate the abstract
                # CompressedTensorsQuantConfig and surface a TypeError, so name
                # the unsupported combination instead.
                raise ValueError(
                    f"unsupported compressed-tensors scheme in group {group_name}: "
                    f"weights={weights_config}, input_activations={activation_config}"
                )

        if quant_method == "quark":
            quark_weights_config = quant_config["global_quant_config"]["weight"]
            if quark_weights_config["dtype"] == "fp8_e4m3":
                bits = 8
            elif quark_weights_config["dtype"] == "fp4":
                bits = 4
            if (
                quark_weights_config["dtype"] == "fp8_e4m3"
                and quark_weights_config["qscheme"] == "per_channel"
            ):
                quant_method = Fp8PerChannelQuarkQuantConfig.get_method()
            if (
                quark_weights_config["dtype"] == "fp4"
                and quark_weights_config["qscheme"] == "per_group"
            ):
                quant_method = MXFp4QuarkQuantConfig.get_method()
                group_size = quark_weights_config["group_size"]

        if quant_method in ("modelopt", "modelopt_fp4", "modelopt_nvfp4") or (
            quant_method == "nvfp4"
            and "quantization" in config_json
            and config_json["quantization"] is not None
        ):
            exclude_modules = set(quant_config.get("ignore", []) or [])
            exclude_modules.update(quant_config.get("exclude", []) or [])
            hybrid_attn_quant = (
                quant_config["hybrid_attn_quant_method"]
                if "hybrid_attn_quant_method" in quant_config
                else None
            )
            if "kv_cache_quant_method" in quant_config:
                kv_cache_quant = quant_config["kv_cache_quant_method"]
            elif "kv_cache_quant_algo" in quant_config:
                kv_cache_quant = quant_config["kv_cache_quant_algo"]
            else:
                kv_cache_quant = None

            text_config = config_json.get("text_config")
            if (
                isinstance(text_config, dict)
                and "full_attention_interval" in text_config
            ):
                full_attention_interval = text_config["full_attention_interval"]
            else:
                full_attention_interval = config_json.get("full_attention_interval", 0)
            mixed_attention = full_attention_interval != 0

            if "config_groups" in quant_config:
                config_groups = quant_config["config_groups"]
                weights_config = config_groups["group_0"]["weights"]
                activation_config = config_groups["group_0"]["input_activations"]
                bits = weights_config["num_bits"]
                activation_bits = activation_config["num_bits"]
                group_size = weights_config["group_size"]
                if hybrid_attn_quant is None and any(
                    _is_block_fp8_attn_config_group(grp)
                    for grp in config_groups.values()
                ):
                    hybrid_attn_quant = "FP8_PER_BLOCK"
                if (
                    weights_config["type"] == "float"
                    and bits == 4
                    and activation_bits == 4
                    and group_size == 16
                ):
                    quant_method = ModelOptFp4Config.get_method()
                    return ModelOptFp4Config.from_config(
                        {
                            "bits": bits,
                            "method": quant_method,
                            "group_size": group_size,
                            "is_quanted": True,
                            "mixed_attention": mixed_attention,
                            "hybrid_attn_quant_method": hybrid_attn_quant,
                            "kv_cache_quant_method": kv_cache_quant,
                            "exclude_modules": exclude_modules,
                            "scale_fmt": quant_config.get("scale_fmt", None),
                        }
                    )
            else:
                quant_algo = quant_config.get("quant_algo")
                if not isinstance(quant_algo, str) or quant_algo.lower() != "nvfp4":
                    raise ValueError(
                        "invalid flat ModelOpt quantization config: "
                        f"quant_algo must be 'NVFP4' (case-insensitive), got {quant_algo!r}"
                    )
                if type(group_size) is not int or group_size != 16:
                    raise ValueError(
                        "invalid flat ModelOpt quantization config: "
                        f"group_size must be integer 16, got {group_size!r}"
                    )
                with_input_scale = quant_config.get("with_input_scale")
                if with_input_scale is not True:
                    raise ValueError(
                        "invalid flat ModelOpt quantization config: "
                        f"with_input_scale must be true, got {with_input_scale!r}"
                    )
                flat_cfg: Dict[str, Any] = {
                    "bits": 4,
                    "method": ModelOptFp4Config.get_method(),
                    "group_size": group_size,
                    "is_quanted": True,
                    "mixed_attention": mixed_attention,
                    "exclude_modules": exclude_modules,
                    "scale_fmt": quant_config["scale_fmt"] if "scale_fmt" in quant_config else None,
                }
                if hybrid_attn_quant is not None:
                    flat_cfg["hybrid_attn_quant_method"] = hybrid_attn_quant
                if kv_cache_quant is not None:
                    flat_cfg["kv_cache_quant_method"] = kv_cache_quant
                    flat_cfg["kv_cache_quant_algo"] = kv_cache_quant
                if "model_recipe" in quant_config and quant_config["model_recipe"] is not None:
                    flat_cfg["model_recipe"] = quant_config["model_recipe"]
                return ModelOptFp4Config.from_config(flat_cfg)

        normalized_config = {
            "bits": bits,
            "method": quant_method,
            "group_size": group_size,
            "is_quanted": True,
        }
        if quant_config.get("scale_fmt") is not None:
            normalized_config["scale_fmt"] = quant_config["scale_fmt"]
        result = cls.from_config(normalized_config)
        if quant_config and "exclude" in quant_config:
            result.exclude_modules = set(quant_config["exclude"])
        return result


class WeightOnlyInt8PerChannelQuantConfig(QuantizationConfig):
    def __init__(self):
        super().__init__(bits=8, group_size=0, is_quanted=False)

    @classmethod
    def get_method(cls) -> str:
        return "INT8"

    @classmethod
    def get_algo(cls) -> str:
        return "weight_only_per_col"

    def get_supported_compute_dtypes(self) -> List[torch.dtype]:
        return [torch.float32, torch.float16, torch.bfloat16]

    def get_supported_kv_cache_dtypes(self) -> List[torch.dtype]:
        return [torch.float32, torch.float16, torch.bfloat16, torch.int8]

    @classmethod
    def _from_config(cls, config: Dict[str, Any]) -> "QuantizationConfig":
        return WeightOnlyInt8PerChannelQuantConfig()


DEFAULT_WEIGHT_ONLY_INT8_PER_CHANNEL_QUANT_CONFIG = (
    WeightOnlyInt8PerChannelQuantConfig()
)


class Fp8PerTensorQuantConfig(QuantizationConfig):
    def __init__(
        self,
        bits: int = 8,
        group_size: int = 0,
        is_quanted: bool = False,
        **kwargs: Any,
    ):
        assert (
            bits == 8 and group_size == 0
        ), f"invalid params {bits} != 8 or {group_size} != 0"
        super().__init__(bits=8, group_size=0, is_quanted=is_quanted)

    @classmethod
    def get_method(cls) -> str:
        return "FP8"

    @classmethod
    def get_algo(cls) -> str:
        return "fp8"

    def get_supported_compute_dtypes(self) -> List[torch.dtype]:
        return [torch.float16, torch.bfloat16]

    def get_supported_kv_cache_dtypes(self) -> List[torch.dtype]:
        return [torch.float8_e4m3fn]

    @classmethod
    def _from_config(cls, config: Dict[str, Any]) -> "QuantizationConfig":
        return Fp8PerTensorQuantConfig(**config)


DEFAULT_FP8_PER_TENSOR_QUANT_CONFIG = Fp8PerTensorQuantConfig(is_quanted=False)


class Fp8DynamicPerTensorQuantConfig(QuantizationConfig):
    def __init__(
        self,
        bits: int = 8,
        group_size: int = 0,
        is_quanted: bool = False,
        **kwargs: Any,
    ):
        assert (
            bits == 8 and group_size == 0
        ), f"invalid params {bits} != 8 or {group_size} != 0"
        super().__init__(bits=8, group_size=0, is_quanted=is_quanted)

    @classmethod
    def get_method(cls) -> str:
        return "FP8_DYNAMIC_PER_TENSOR"

    @classmethod
    def get_algo(cls) -> str:
        return "fp8_dynamic_per_tensor"

    def get_supported_compute_dtypes(self) -> List[torch.dtype]:
        return [torch.float16, torch.bfloat16]

    def get_supported_kv_cache_dtypes(self) -> List[torch.dtype]:
        return [torch.float8_e4m3fn, torch.float16, torch.bfloat16]

    @classmethod
    def _from_config(cls, config: Dict[str, Any]) -> "QuantizationConfig":
        return Fp8DynamicPerTensorQuantConfig(**config)


DEFAULT_FP8_DYNAMIC_PER_TENSOR_QUANT_CONFIG = Fp8DynamicPerTensorQuantConfig(
    is_quanted=False
)


class Fp8BlockWiseQuantConfig(QuantizationConfig):
    DEFAULT_FP8_QUANT_BLOCK_SIZE = 128

    def __init__(
        self,
        bits: int = 8,
        group_size: int = 128,
        is_quanted: bool = False,
        **kwargs: Any,
    ):
        super().__init__(bits=bits, group_size=group_size, is_quanted=is_quanted)
        self.scale_fmt = kwargs.get("scale_fmt", None)

    @classmethod
    def get_method(cls) -> str:
        return "FP8_PER_BLOCK"

    @classmethod
    def get_algo(cls) -> str:
        return "fp8"

    def is_per_block_fp8(self) -> bool:
        return True

    def get_supported_compute_dtypes(self) -> List[torch.dtype]:
        return [torch.bfloat16]

    def get_supported_kv_cache_dtypes(self) -> List[torch.dtype]:
        return [torch.float16, torch.bfloat16, torch.float8_e4m3fn]

    @classmethod
    def _from_config(cls, config: Dict[str, Any]) -> "QuantizationConfig":
        return Fp8BlockWiseQuantConfig(**config)


class CompressedTensorsQuantConfig(QuantizationConfig):
    def __init__(self, bits: int = 0, is_quanted: bool = False):
        super().__init__(bits=bits, group_size=0, is_quanted=is_quanted)

    @classmethod
    def get_method(cls) -> str:
        return "compressed-tensors"

    @classmethod
    def get_algo(cls) -> str:
        return "compressed-tensors"

    def get_supported_act_dtypes(self) -> List[torch.dtype]:
        return [torch.float16, torch.bfloat16]

    @classmethod
    def _from_config(cls, config: Dict[str, Any]) -> "QuantizationConfig":
        return CompressedTensorsQuantConfig()


class Fp8PerTensorCompressedQuantConfig(CompressedTensorsQuantConfig):
    def __init__(self, bits: int = 8, is_quanted: bool = False, **kwargs: Any):
        super().__init__(bits=bits, is_quanted=is_quanted)
        self._dynamic = kwargs.get("dynamic", False)
        self._weight_s_suffix = kwargs.get("weight_scale_suffix", None)
        self._act_s_suffix = kwargs.get("act_scale_suffix", None)

    @classmethod
    def get_method(cls) -> str:
        return "FP8_PER_TENSOR_COMPRESSED"

    @classmethod
    def get_algo(cls) -> str:
        return "fp8"

    def get_supported_act_dtypes(self) -> List[torch.dtype]:
        return [torch.float16, torch.bfloat16]

    def get_supported_compute_dtypes(self) -> List[torch.dtype]:
        return [torch.float16, torch.bfloat16]

    def get_supported_kv_cache_dtypes(self) -> List[torch.dtype]:
        return [torch.float16, torch.bfloat16, torch.float8_e4m3fn]

    def is_dynamic(self) -> bool:
        return self._dynamic

    @classmethod
    def _from_config(cls, config: Dict[str, Any]) -> "QuantizationConfig":
        return Fp8PerTensorCompressedQuantConfig(**config)


class Fp8PerChannelCompressedQuantConfig(CompressedTensorsQuantConfig):
    def __init__(self, bits: int = 8, is_quanted: bool = False, **kwargs: Any):
        super().__init__(bits=bits, is_quanted=is_quanted)

    @classmethod
    def get_method(cls) -> str:
        return "FP8_PER_CHANNEL_COMPRESSED"

    @classmethod
    def get_algo(cls) -> str:
        return "fp8-perchannel-compressed-tensors"

    def is_per_channel_fp8_compressed(self) -> bool:
        return True

    def get_supported_act_dtypes(self) -> List[torch.dtype]:
        return [torch.float16, torch.bfloat16]

    def get_supported_compute_dtypes(self) -> List[torch.dtype]:
        return [torch.float16, torch.bfloat16]

    def get_supported_kv_cache_dtypes(self) -> List[torch.dtype]:
        return [torch.float16, torch.bfloat16, torch.float8_e4m3fn]

    @classmethod
    def _from_config(cls, config: Dict[str, Any]) -> "QuantizationConfig":
        return Fp8PerChannelCompressedQuantConfig(**config)


class QuarkQuantConfig(QuantizationConfig):
    def __init__(
        self,
        bits: int = 0,
        group_size: int = 0,
        is_quanted: bool = False,
        **kwargs: Any,
    ):
        super().__init__(bits=bits, group_size=group_size, is_quanted=is_quanted)

    @classmethod
    def get_method(cls) -> str:
        return "quark"

    @classmethod
    def get_algo(cls) -> str:
        return "quark"

    def get_supported_act_dtypes(self) -> List[torch.dtype]:
        return [torch.float16, torch.bfloat16]

    @classmethod
    def _from_config(cls, config: Dict[str, Any]) -> "QuantizationConfig":
        return QuarkQuantConfig(**config)


class Fp8PerChannelQuarkQuantConfig(QuarkQuantConfig):
    def __init__(self, bits: int = 8, is_quanted: bool = False, **kwargs: Any):
        super().__init__(bits=bits, is_quanted=is_quanted)

    @classmethod
    def get_method(cls) -> str:
        return "FP8_PER_CHANNEL_QUARK"

    @classmethod
    def get_algo(cls) -> str:
        return "fp8-perchannel-quark"

    def get_supported_act_dtypes(self) -> List[torch.dtype]:
        return [torch.float16, torch.bfloat16]

    def get_supported_compute_dtypes(self) -> List[torch.dtype]:
        return [torch.float16, torch.bfloat16]

    def get_supported_kv_cache_dtypes(self) -> List[torch.dtype]:
        return [torch.float16, torch.bfloat16, torch.float8_e4m3fn]

    @classmethod
    def _from_config(cls, config: Dict[str, Any]) -> "QuantizationConfig":
        return Fp8PerChannelQuarkQuantConfig(**config)


class MXFp4QuarkQuantConfig(QuarkQuantConfig):
    def __init__(
        self,
        bits: int = 4,
        group_size: int = 0,
        is_quanted: bool = False,
        **kwargs: Any,
    ):
        super().__init__(bits=bits, group_size=group_size, is_quanted=is_quanted)

    @classmethod
    def get_method(cls) -> str:
        return "QuarkMXFP4"

    @classmethod
    def get_algo(cls) -> str:
        return "mxfp4-quark"

    def get_supported_act_dtypes(self) -> List[torch.dtype]:
        return [torch.float16, torch.bfloat16]

    def get_supported_compute_dtypes(self) -> List[torch.dtype]:
        return [torch.float16, torch.bfloat16]

    def get_supported_kv_cache_dtypes(self) -> List[torch.dtype]:
        return [torch.float16, torch.bfloat16, torch.float8_e4m3fn]

    @classmethod
    def _from_config(cls, config: Dict[str, Any]) -> "QuantizationConfig":
        return MXFp4QuarkQuantConfig(**config)


class SmoothQuantConfig(QuantizationConfig):
    def __init__(self):
        super().__init__(bits=0, group_size=0, is_quanted=True)

    @classmethod
    def get_method(cls) -> str:
        return "smooth_quant"

    @classmethod
    def get_algo(cls) -> str:
        return "smooth_quant"

    def get_supported_compute_dtypes(self) -> List[torch.dtype]:
        return [torch.float16, torch.bfloat16]

    def get_supported_kv_cache_dtypes(self) -> List[torch.dtype]:
        return [torch.float16, torch.bfloat16, torch.int8]

    @classmethod
    def _from_config(cls, config: Dict[str, Any]) -> "QuantizationConfig":
        return SmoothQuantConfig()


class OmniQuantConfig(QuantizationConfig):
    def __init__(self):
        super().__init__(bits=0, group_size=0, is_quanted=True)

    @classmethod
    def get_method(cls) -> str:
        return "omni_quant"

    @classmethod
    def get_algo(cls) -> str:
        return "omni_quant"

    def type(self) -> str:
        return "int"

    def get_supported_compute_dtypes(self) -> List[torch.dtype]:
        return [torch.float16, torch.bfloat16]

    def get_supported_kv_cache_dtypes(self) -> List[torch.dtype]:
        return [torch.float16, torch.bfloat16, torch.int8]

    @classmethod
    def _from_config(cls, config: Dict[str, Any]) -> "QuantizationConfig":
        return OmniQuantConfig()


class Int8PerTensorQuantConfig(QuantizationConfig):
    def __init__(self):
        super().__init__(bits=0, group_size=0, is_quanted=True)

    @classmethod
    def get_method(cls) -> str:
        return "pertensor_quant"

    @classmethod
    def get_algo(cls) -> str:
        return "pertensor_quant"

    def get_supported_compute_dtypes(self) -> List[torch.dtype]:
        return [torch.float16, torch.bfloat16, torch.float32]

    def get_supported_kv_cache_dtypes(self) -> List[torch.dtype]:
        return [torch.float16, torch.bfloat16, torch.int8, torch.float32]

    @classmethod
    def _from_config(cls, config: Dict[str, Any]) -> "QuantizationConfig":
        return Int8PerTensorQuantConfig()


class AWQConfig(QuantizationConfig):
    def __init__(self, bits: int, group_size: int, is_quanted: bool, **kwargs: Any):
        super().__init__(bits=bits, group_size=group_size, is_quanted=is_quanted)

    @classmethod
    def get_method(cls) -> str:
        return "awq"

    @classmethod
    def get_algo(cls) -> str:
        return "awq"

    def get_supported_compute_dtypes(self) -> List[torch.dtype]:
        return [torch.float16, torch.bfloat16]

    def get_supported_kv_cache_dtypes(self) -> List[torch.dtype]:
        return [torch.float16, torch.bfloat16, torch.int8]

    @classmethod
    def _from_config(cls, config: Dict[str, Any]) -> "QuantizationConfig":
        return AWQConfig(**config)


class GPTQConfig(QuantizationConfig):
    def __init__(self, bits: int, group_size: int, is_quanted: bool, **kwargs: Any):
        super().__init__(bits=bits, group_size=group_size, is_quanted=is_quanted)

    @classmethod
    def get_method(cls) -> str:
        return "gptq"

    @classmethod
    def get_algo(cls) -> str:
        return "gptq"

    def get_supported_compute_dtypes(self) -> List[torch.dtype]:
        return [torch.float16, torch.bfloat16]

    def get_supported_kv_cache_dtypes(self) -> List[torch.dtype]:
        return [torch.float16, torch.bfloat16, torch.int8]

    @classmethod
    def _from_config(cls, config: Dict[str, Any]) -> "QuantizationConfig":
        return GPTQConfig(**config)


class ModelOptFp4Config(QuantizationConfig):
    """Config class for FP4.

    ``hybrid_attn_quant_method`` (default ``None``) lets the user request a
    secondary quantization scheme for the *non-MoE* atomic weights (attention,
    norms, etc.) while MoE w1/w2 still go through NVFP4 online quantization.
    Supported values:
      - ``None``                : default, non-MoE weights stay in compute dtype
      - ``"FP8_PER_BLOCK"``     : online FP8 per-block (group_size=128) for
                                  attention/non-MoE weights, like
                                  ``--quantization FP8_PER_BLOCK``
    """

    SUPPORTED_HYBRID_ATTN_METHODS = ("FP8_PER_BLOCK",)
    is_modelopt_fp4: bool = True

    def __init__(self, bits: int, group_size: int, is_quanted: bool, **kwargs: Any):
        super().__init__(bits=bits, group_size=group_size, is_quanted=is_quanted)
        self.model_recipe = kwargs.get("model_recipe", None)
        self.dense_storage = kwargs.get("dense_storage", "fp8")
        self.mtp_dense_storage = kwargs.get("mtp_dense_storage", "inherit")
        qwen4_recipe = self.model_recipe == QWEN4_FP8_NVFP4_RECIPE
        hy4_recipe = self.model_recipe == HY4_NVFP4_FP8_RECIPE
        if self.model_recipe is not None and not (qwen4_recipe or hy4_recipe):
            raise ValueError(f"Unsupported modelopt_fp4 recipe: {self.model_recipe}")
        if qwen4_recipe:
            self.supported_model_types = ("qwen4_exp", "qwen4_exp_mtp")
        elif hy4_recipe:
            self.supported_model_types = (
                "hy_v4_flash",
                "hy_v4_flash_dfly",
                "hy_v4",
                "hy_v4_vl",
                "hy_v4_dfly",
            )
        else:
            self.supported_model_types = None
        self.mixed_attention = kwargs.get("mixed_attention", False)
        self.activation_amax = kwargs.get(
            "activation_amax", 32.0 if qwen4_recipe else None
        )
        self.online_cache_dir = kwargs.get("online_cache_dir", None)
        self.source_fp8_block_size = kwargs.get(
            "source_fp8_block_size", 128 if qwen4_recipe else None
        )
        self.require_contiguous_experts = kwargs.get(
            "require_contiguous_experts", qwen4_recipe
        )
        self.scale_fmt = kwargs.get("scale_fmt", None)
        if "kv_cache_quant_algo" in kwargs and kwargs["kv_cache_quant_algo"] is not None:
            raw_kv_cache_quant = kwargs["kv_cache_quant_algo"]
        elif (
            "kv_cache_quant_method" in kwargs
            and kwargs["kv_cache_quant_method"] is not None
        ):
            raw_kv_cache_quant = kwargs["kv_cache_quant_method"]
        elif hy4_recipe and (
            "kv_cache_quant_algo" not in kwargs
            and "kv_cache_quant_method" not in kwargs
        ):
            raw_kv_cache_quant = "NVFP4"
        else:
            raw_kv_cache_quant = None
        if raw_kv_cache_quant is not None:
            kv_norm = str(raw_kv_cache_quant).strip().upper()
            if kv_norm in ("", "NONE"):
                self.kv_cache_quant_algo = None
                self.kv_cache_quant_method = None
            else:
                self.kv_cache_quant_algo = kv_norm
                self.kv_cache_quant_method = kv_norm.lower()
        else:
            self.kv_cache_quant_algo = None
            self.kv_cache_quant_method = None
        hybrid_attn_quant_method = (
            kwargs["hybrid_attn_quant_method"]
            if "hybrid_attn_quant_method" in kwargs
            else None
        )
        if hybrid_attn_quant_method is None and hy4_recipe:
            hybrid_attn_quant_method = "FP8_PER_BLOCK"
        if hybrid_attn_quant_method is not None:
            method_norm = str(hybrid_attn_quant_method).upper()
            if method_norm not in self.SUPPORTED_HYBRID_ATTN_METHODS:
                raise ValueError(
                    f"hybrid_attn_quant_method={hybrid_attn_quant_method} is not "
                    f"supported. Supported: {self.SUPPORTED_HYBRID_ATTN_METHODS}"
                )
            self.hybrid_attn_quant_method = method_norm
        else:
            self.hybrid_attn_quant_method = None
        self.exclude_modules = set(kwargs.get("exclude_modules", []))

    @classmethod
    def get_method(cls) -> str:
        return "modelopt_fp4"

    @classmethod
    def get_algo(cls) -> str:
        return "modelopt_fp4"

    def get_supported_compute_dtypes(self) -> List[torch.dtype]:
        return [torch.float16, torch.bfloat16]

    def get_supported_kv_cache_dtypes(self) -> List[torch.dtype]:
        return [torch.float16, torch.bfloat16, torch.float8_e4m3fn]

    @classmethod
    def _from_config(cls, config: Dict[str, Any]) -> "QuantizationConfig":
        return ModelOptFp4Config(**config)


class W4a8Int4PerChannelQuantConfig(QuantizationConfig):
    def __init__(
        self,
        bits: int = 4,
        group_size: int = 128,
        is_quanted: bool = False,
        **kwargs: Any,
    ):
        assert (
            bits == 4 and group_size > 0
        ), f"invalid params {bits} != 4 or {group_size} <= 0"
        super().__init__(bits=bits, group_size=group_size, is_quanted=is_quanted)

    @classmethod
    def get_method(cls) -> str:
        return "W4A8_INT4_PER_CHANNEL"

    @classmethod
    def get_algo(cls) -> str:
        return "w4a8_int4_per_channel"

    def get_supported_compute_dtypes(self) -> List[torch.dtype]:
        return [torch.float16, torch.bfloat16]

    def get_supported_kv_cache_dtypes(self) -> List[torch.dtype]:
        return [torch.float8_e4m3fn, torch.float16, torch.bfloat16]

    @classmethod
    def _from_config(cls, config: Dict[str, Any]) -> "QuantizationConfig":
        return W4a8Int4PerChannelQuantConfig(**config)


class CompressedW4A8Int4PerChannelQuantConfig(QuantizationConfig):
    """compressed-tensors INT4 (group=32) symmetric pre-quantized weights.

    Used by Kimi-K2.5 routed-expert MoE:
      - weights: int4 packed (`weight_packed`) + bf16 scales (`weight_scale`)
      - input_activations: dynamic on-line per-token fp8 quant
      - ignore: lm_head / self_attn / shared_experts / dense FFN keep BF16
    """

    DEFAULT_WEIGHT_PACK_SUFFIX = ".weight_packed"
    DEFAULT_SCALE_SUFFIX = ".weight_scale"

    def __init__(
        self,
        bits: int = 4,
        group_size: int = 32,
        is_quanted: bool = True,
        **kwargs: Any,
    ):
        assert (
            bits == 4 and group_size > 0
        ), f"invalid params {bits} != 4 or {group_size} <= 0"
        super().__init__(bits=bits, group_size=group_size, is_quanted=is_quanted)
        self._weight_pack_suffix = kwargs.get(
            "weight_pack_suffix", self.DEFAULT_WEIGHT_PACK_SUFFIX
        )
        self._scale_suffix = kwargs.get("scale_suffix", self.DEFAULT_SCALE_SUFFIX)
        self._ignore_patterns: List[str] = list(kwargs.get("ignore_patterns", []))

    @classmethod
    def get_method(cls) -> str:
        return "W4A8_INT4_PER_CHANNEL_COMPRESSED"

    @classmethod
    def get_algo(cls) -> str:
        # C++ reuses the existing W4A8 INT4 algo enum; group_size discriminates.
        return "w4a8_int4_per_channel"

    @property
    def weight_pack_suffix(self) -> str:
        return self._weight_pack_suffix

    @property
    def scale_suffix(self) -> str:
        return self._scale_suffix

    @property
    def ignore_patterns(self) -> List[str]:
        return self._ignore_patterns

    def get_supported_compute_dtypes(self) -> List[torch.dtype]:
        return [torch.float16, torch.bfloat16]

    def get_supported_kv_cache_dtypes(self) -> List[torch.dtype]:
        return [torch.float8_e4m3fn, torch.float16, torch.bfloat16]

    @classmethod
    def _from_config(cls, config: Dict[str, Any]) -> "QuantizationConfig":
        return CompressedW4A8Int4PerChannelQuantConfig(**config)


class CompressedW8A8Int8PerChannelQuantConfig(QuantizationConfig):
    """Compressed-tensors W8A8 INT8 configuration.

    Weights are static symmetric INT8 per output channel and activations are
    dynamically quantized to symmetric INT8 per token.
    """

    def __init__(
        self,
        bits: int = 8,
        group_size: int = 0,
        is_quanted: bool = True,
        ignore_patterns: Optional[Sequence[str]] = None,
        load_chunk_rows: int = 1024,
    ):
        assert (
            bits == 8 and group_size == 0
        ), f"invalid params {bits} != 8 or {group_size} != 0"
        super().__init__(bits=bits, group_size=group_size, is_quanted=is_quanted)
        # Every parameter is named and there is no kwargs sink, so a misspelled
        # key raises instead of silently leaving the exclude set empty.
        self._ignore_patterns: List[str] = list(ignore_patterns or [])
        self.load_chunk_rows = load_chunk_rows
        # WeightModule support checks use exclude_modules for checkpoint paths and
        # {i}-templated model weight definitions. Concrete layer entries are
        # allowed here because compressed-tensors checkpoints also list ignored
        # non-quantized parameters. Regex entries are interpreted against the
        # template by the loader; a concrete partial-layer entry still fails
        # fast when it intersects a quantizable template.
        self.exclude_modules = set(self._ignore_patterns)

    @property
    def load_chunk_rows(self) -> int:
        return self._load_chunk_rows

    @load_chunk_rows.setter
    def load_chunk_rows(self, value: int) -> None:
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(
                f"load_chunk_rows must be a positive integer, got {value!r}"
            )
        self._load_chunk_rows = value

    @classmethod
    def get_method(cls) -> str:
        # Keep the runtime identifier shared by checkpoint and load-time
        # weights. W8A8_INT8_PER_CHANNEL is the user-facing online alias.
        return "W8A8_INT8_PER_CHANNEL_COMPRESSED"

    @classmethod
    def get_algo(cls) -> str:
        return "w8a8_int8_per_channel"

    @property
    def ignore_patterns(self) -> List[str]:
        return self._ignore_patterns

    def get_supported_compute_dtypes(self) -> List[torch.dtype]:
        return [torch.float16, torch.bfloat16]

    def get_supported_kv_cache_dtypes(self) -> List[torch.dtype]:
        # Narrower than the sibling per-channel schemes, which also accept
        # float8_e4m3fn: linear-layer INT8 and attention KV cache dtype are
        # independent, but this combination has not been verified here, so a
        # deployment carrying --fp8_kv_cache is failed at startup rather than
        # served on an unvalidated path. Widen it with evidence, not by default.
        return [torch.float16, torch.bfloat16]

    @classmethod
    def _from_config(cls, config: Dict[str, Any]) -> "QuantizationConfig":
        allowed_keys = {
            "bits",
            "method",
            "group_size",
            "is_quanted",
            "ignore_patterns",
            "load_chunk_rows",
        }
        unknown_keys = set(config) - allowed_keys
        if unknown_keys:
            raise TypeError(
                f"unexpected W8A8 quantization config keys: {sorted(unknown_keys)}"
            )
        return cls(
            bits=config.get("bits", 8),
            group_size=config.get("group_size", 0),
            is_quanted=config.get("is_quanted", True),
            ignore_patterns=config.get("ignore_patterns"),
            load_chunk_rows=config.get("load_chunk_rows", 1024),
        )


class Inkling2QuantConfig(QuantizationConfig):
    """Per-layer mixed NVFP4 + MXFP8 quantization config for Inkling-2 models.

    Early MoE layers use dynamic per-token NVFP4 (block-16, E2M1 weights with
    F8_E4M3 scales and per-expert ``amax / outer_scale_denominator``), while the
    final MoE layers use MXFP8 (block-32, E4M3 weights with U8 UE8M0 scales).
    Attention, sconv, embeddings, vision, and lm_head remain BF16/FP32.
    """

    _LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.mlp\.experts\.")

    def __init__(
        self,
        bits: int = 4,
        group_size: int = 16,
        is_quanted: bool = True,
        nvfp4_layers: Optional[Sequence[int]] = None,
        mxfp8_layers: Optional[Sequence[int]] = None,
        **kwargs: Any,
    ):
        super().__init__(bits=bits, group_size=group_size, is_quanted=is_quanted)
        self._nvfp4_layers = sorted(set(int(x) for x in (nvfp4_layers or ())))
        self._mxfp8_layers = sorted(set(int(x) for x in (mxfp8_layers or ())))
        self._nvfp4_set = set(self._nvfp4_layers)
        self._mxfp8_set = set(self._mxfp8_layers)

    @classmethod
    def get_method(cls) -> str:
        return "inkling2"

    @classmethod
    def get_algo(cls) -> str:
        return "modelopt_fp4"

    @property
    def nvfp4_layers(self) -> List[int]:
        return list(self._nvfp4_layers)

    @property
    def mxfp8_layers(self) -> List[int]:
        return list(self._mxfp8_layers)

    def layer_quant_scheme(self, layer_id: int) -> str:
        if layer_id in self._mxfp8_set:
            return "mxfp8"
        if layer_id in self._nvfp4_set:
            return "nvfp4"
        return "nvfp4"

    def is_mxfp8_layer(self, layer_id: int) -> bool:
        return layer_id in self._mxfp8_set

    def is_nvfp4_layer(self, layer_id: int) -> bool:
        return not self.is_mxfp8_layer(layer_id)

    @classmethod
    def parse_layer_schemes(
        cls, hf_quant_json: Dict[str, Any]
    ) -> Tuple[List[int], List[int]]:
        nvfp4_set = set()
        mxfp8_set = set()
        model_block = hf_quant_json["model"] if "model" in hf_quant_json else {}
        groups = (
            model_block["parameter_groups"]
            if "parameter_groups" in model_block
            else []
        )
        for group in groups:
            compute_dtype = str(
                group["compute_dtype"] if "compute_dtype" in group else ""
            ).lower()
            if compute_dtype not in ("nvfp4", "mxfp8"):
                continue
            target_set = nvfp4_set if compute_dtype == "nvfp4" else mxfp8_set
            tensors = group["tensors"] if "tensors" in group else []
            for tensor_name in tensors:
                m = cls._LAYER_RE.search(tensor_name)
                if m:
                    target_set.add(int(m.group(1)))
        return sorted(nvfp4_set), sorted(mxfp8_set)

    def get_supported_compute_dtypes(self) -> List[torch.dtype]:
        return [torch.bfloat16]

    def get_supported_kv_cache_dtypes(self) -> List[torch.dtype]:
        return [torch.bfloat16, torch.float8_e4m3fn]

    def apply_pricing_scope(self, model_config: Any) -> None:
        # Inkling-2 checkpoints keep dense/attention/vision/lm_head weights BF16
        # while routed MoE experts use NVFP4 (early layers) or MXFP8 (final layers).
        model_config.dense_weight_dtype = "bf16"
        if not (model_config.expert_weight_dtype or "").strip():
            model_config.expert_weight_dtype = "fp4"

    @classmethod
    def _from_config(cls, config: Dict[str, Any]) -> "QuantizationConfig":
        return cls(
            bits=config["bits"] if "bits" in config else 4,
            group_size=config["group_size"] if "group_size" in config else 16,
            is_quanted=config["is_quanted"] if "is_quanted" in config else True,
            nvfp4_layers=config["nvfp4_layers"] if "nvfp4_layers" in config else None,
            mxfp8_layers=config["mxfp8_layers"] if "mxfp8_layers" in config else None,
        )


DEFAULT_INKLING2_QUANT_CONFIG = Inkling2QuantConfig(
    bits=4, group_size=16, is_quanted=True
)


DEFAULT_FP8_BLOCK_WISE_QUANT_CONFIG = Fp8BlockWiseQuantConfig(
    bits=8,
    group_size=Fp8BlockWiseQuantConfig.DEFAULT_FP8_QUANT_BLOCK_SIZE,
    is_quanted=False,
)
DEFAULT_FP8_PER_CHANNEL_COMPRESSED_QUANT_CONFIG = Fp8PerChannelCompressedQuantConfig(
    bits=8, is_quanted=False
)
DEFAULT_FP8_PER_CHANNEL_QUARK_QUANT_CONFIG = Fp8PerChannelQuarkQuantConfig(
    bits=8, is_quanted=False
)
DEFAULT_QUARK_MXFP4_QUANT_CONFIG = MXFp4QuarkQuantConfig(
    bits=4, group_size=32, is_quanted=False
)
DEFAULT_MODELOPT_FP4_QUANT_CONFIG = ModelOptFp4Config(
    bits=4, group_size=16, is_quanted=False
)
DEFAULT_MODELOPT_FP4_HYBRID_FP8_PER_BLOCK_QUANT_CONFIG = ModelOptFp4Config(
    bits=4,
    group_size=16,
    is_quanted=False,
    hybrid_attn_quant_method="FP8_PER_BLOCK",
)

DEFAULT_W4A8_INT4_PER_CHANNEL_QUANT_CONFIG = W4a8Int4PerChannelQuantConfig(
    bits=4, group_size=128, is_quanted=False
)

DEFAULT_COMPRESSED_W4A8_INT4_PER_CHANNEL_QUANT_CONFIG = (
    CompressedW4A8Int4PerChannelQuantConfig(bits=4, group_size=32, is_quanted=True)
)

# Complete Qwen4 recipe: official FP8 source, dense FP8 and routed NVFP4.
# Resource overrides use the same ModelOptFp4Config JSON entry (online_cache_dir).
DEFAULT_QWEN4_FP8_NVFP4_QUANT_CONFIG = ModelOptFp4Config(
    bits=4,
    group_size=16,
    is_quanted=False,
    activation_amax=32.0,
    source_fp8_block_size=128,
    require_contiguous_experts=True,
    model_recipe=QWEN4_FP8_NVFP4_RECIPE,
)

# Hy4-Flash mixed precision: NVFP4 routed MoE + FP8 W8A8 block-128 attention/dense/shared + NVFP4 KV.
DEFAULT_HY4_NVFP4_FP8_QUANT_CONFIG = ModelOptFp4Config(
    bits=4,
    group_size=16,
    is_quanted=False,
    hybrid_attn_quant_method="FP8_PER_BLOCK",
    model_recipe=HY4_NVFP4_FP8_RECIPE,
    kv_cache_quant_algo="NVFP4",
)

preset_quant_config = {
    "INT8": DEFAULT_WEIGHT_ONLY_INT8_PER_CHANNEL_QUANT_CONFIG,
    "FP8": DEFAULT_FP8_PER_TENSOR_QUANT_CONFIG,
    "FP8_DYNAMIC_PER_TENSOR": DEFAULT_FP8_DYNAMIC_PER_TENSOR_QUANT_CONFIG,
    "FP8_PER_BLOCK": DEFAULT_FP8_BLOCK_WISE_QUANT_CONFIG,
    "FP8_PER_CHANNEL_COMPRESSED": DEFAULT_FP8_PER_CHANNEL_COMPRESSED_QUANT_CONFIG,
    "FP8_PER_CHANNEL_QUARK": DEFAULT_FP8_PER_CHANNEL_QUARK_QUANT_CONFIG,
    "QUARKMXFP4": DEFAULT_QUARK_MXFP4_QUANT_CONFIG,
    "MODELOPT_FP4": DEFAULT_MODELOPT_FP4_QUANT_CONFIG,
    "MODELOPT_NVFP4": DEFAULT_MODELOPT_FP4_HYBRID_FP8_PER_BLOCK_QUANT_CONFIG,
    "QWEN4_FP8_NVFP4": DEFAULT_QWEN4_FP8_NVFP4_QUANT_CONFIG,
    "HY4_NVFP4_FP8": DEFAULT_HY4_NVFP4_FP8_QUANT_CONFIG,
    "HY4_NVFP4": DEFAULT_HY4_NVFP4_FP8_QUANT_CONFIG,
    "MODELOPT_FP4_HYBRID_FP8_PER_BLOCK": (
        DEFAULT_MODELOPT_FP4_HYBRID_FP8_PER_BLOCK_QUANT_CONFIG
    ),
    "W4A8_INT4_PER_CHANNEL": DEFAULT_W4A8_INT4_PER_CHANNEL_QUANT_CONFIG,
    "W4A8_INT4_PER_CHANNEL_COMPRESSED": (
        DEFAULT_COMPRESSED_W4A8_INT4_PER_CHANNEL_QUANT_CONFIG
    ),
    "INKLING2": DEFAULT_INKLING2_QUANT_CONFIG,
}


def init_quant_config(quantization: str):
    if quantization.upper() == "W8A8_INT8_PER_CHANNEL":
        # This is deliberately constructed per request. Quantization configs
        # carry mutable loader state, so an online preset must not share a
        # process-wide instance with another model startup.
        return CompressedW8A8Int8PerChannelQuantConfig(is_quanted=False)
    try:
        quant_config_dict = json.loads(quantization)
        quant_config: QuantizationConfig = QuantizationConfig.from_config(
            quant_config_dict
        )
    except Exception:
        quant_config = preset_quant_config.get(quantization.upper(), None)
        if quant_config is None:
            raise ValueError(
                f"{quantization.upper()} is not support now, quantization must in {list(preset_quant_config.keys())}"
            )
    return quant_config
