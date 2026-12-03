import fnmatch
import json
import os
import weakref
from abc import ABC, abstractmethod
from contextlib import contextmanager
from contextvars import ContextVar
from enum import Enum
from typing import Any, Dict, List, Optional

import torch

FP8_BLOCK_ALGOS = frozenset({"FP8_PER_BLOCK", "FP8_BLOCK_SCALES"})

_QUANT_LAYER_ID: ContextVar[Optional[int]] = ContextVar("_QUANT_LAYER_ID", default=None)


@contextmanager
def quant_layer_context(layer_id: Optional[int]):
    """Bind the active layer id during quantization weight-info construction."""
    token = _QUANT_LAYER_ID.set(layer_id)
    try:
        yield
    finally:
        _QUANT_LAYER_ID.reset(token)


def get_weight_layer_id(src_weight_info: Any) -> Optional[int]:
    layer_id = getattr(src_weight_info, "layer_id", None)
    if layer_id is not None:
        return layer_id
    return _QUANT_LAYER_ID.get()


def _normalize_scale_fmt(scale_fmt: Any) -> Optional[str]:
    if isinstance(scale_fmt, str):
        return scale_fmt.lower()
    return scale_fmt


class QuantizationType(str, Enum):
    """
    Enum storing quantization type options
    """

    INT = "int"
    FLOAT = "float"


class QuantizationConfig(ABC):
    """Base class for quantization configs."""

    _registry = weakref.WeakValueDictionary()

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

    def is_hybrid_fp8_per_block(self) -> bool:
        return False

    def is_module_quantized(
        self, src_weight_info: Any, allowed_algos: Optional[set[str]] = None
    ) -> bool:
        quantized_layers = getattr(self, "quantized_layers", None) or {}
        if not self.exclude_modules and not quantized_layers:
            return True
        ckpt_weights = getattr(src_weight_info, "weights", ()) or ()
        if not ckpt_weights:
            return False
        layer_id = get_weight_layer_id(src_weight_info)
        algos = {a.upper() for a in allowed_algos} if allowed_algos is not None else None
        matched: List[str] = []
        unmatched: List[str] = []
        for ckpt in ckpt_weights:
            source_name = (
                ckpt.name.format(i=layer_id, i_1=layer_id + 1, expert_id=0)
                if layer_id is not None
                else ckpt.name
            )
            module_name = source_name.removesuffix(".weight")
            is_quantized = not any(
                fnmatch.fnmatchcase(name, pattern)
                for pattern in self.exclude_modules
                for name in (source_name, module_name)
            )
            if is_quantized and quantized_layers:
                info = None
                prefix = module_name
                while prefix:
                    info = quantized_layers.get(prefix)
                    if info is not None:
                        break
                    prefix, _, _ = prefix.rpartition(".")
                if info is None or (
                    algos is not None
                    and str(info.get("quant_algo", "")).upper() not in algos
                ):
                    is_quantized = False
            if is_quantized:
                matched.append(source_name)
            else:
                unmatched.append(source_name)
        if matched and unmatched:
            raise ValueError(
                f"Partially quantized fused weight {getattr(src_weight_info, 'name', '')}: "
                f"matched={matched}, unmatched={unmatched}"
            )
        return bool(matched)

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

        config_path = os.path.join(ckpt_path, "config.json")
        if not os.path.exists(config_path):
            return None

        with open(config_path, "r") as f:
            config_json = json.load(f)
        quant_config = None
        quant_method = None
        if config_json.get("quantization_config", None):
            quant_config = config_json["quantization_config"]
            quant_method = quant_config["quant_method"].lower()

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
                quant_method = quant_config["quant_method"].lower()

        if quant_config is None:
            hf_quant_config_path = os.path.join(ckpt_path, "hf_quant_config.json")
            if os.path.exists(hf_quant_config_path):
                with open(hf_quant_config_path, "r") as f:
                    hf_quant_json = json.load(f)
                if (
                    str((hf_quant_json.get("producer") or {}).get("name", "")).lower()
                    == "modelopt"
                ):
                    quant_config = hf_quant_json
                    quant_method = "modelopt"

        if quant_config is None:
            return None

        group_size = quant_config["group_size"] if "group_size" in quant_config else 0
        bits = quant_config["bits"] if "bits" in quant_config else 0
        if quant_method == "mxfp8":
            result = Fp8MxBlockWiseQuantConfig.from_config(
                {
                    "bits": 8,
                    "method": Fp8MxBlockWiseQuantConfig.get_method(),
                    # C++ QuantAlgo currently validates group size against
                    # {16, 64, 128}; the actual MX micro-block remains 1x32.
                    "group_size": 128,
                    "is_quanted": True,
                    "checkpoint_scale_suffix": ".weight_scale_inv",
                    "packed_scale_suffix": "_scale_inv",
                }
            )
            weight_block_size = list(quant_config.get("weight_block_size", [1, 32]))
            if weight_block_size != [1, Fp8MxBlockWiseQuantConfig.MX_BLOCK]:
                raise ValueError(
                    "MXFP8 weight_block_size must be [1, 32], got "
                    f"{weight_block_size}"
                )
            result.weight_block_size = weight_block_size
            result.activation_scheme = quant_config.get("activation_scheme", "dynamic")
            ignored = (
                quant_config.get("ignored_layers")
                or quant_config.get("modules_to_not_convert")
                or []
            )
            result.exclude_modules = set(ignored)
            return result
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
            config_groups = quant_config["config_groups"]
            weights_config = config_groups["group_0"]["weights"]
            activation_config = config_groups["group_0"]["input_activations"]
            bits = weights_config["num_bits"]
            if (
                weights_config["type"] == "float"
                and bits == 8
                and weights_config["strategy"] == "channel"
            ):
                quant_method = Fp8PerChannelCompressedQuantConfig.get_method()
            elif (
                weights_config["type"] == "float"
                and bits == 8
                and weights_config["strategy"] == "tensor"
            ):
                quant_method = Fp8PerTensorCompressedQuantConfig.get_method()
                return Fp8PerTensorCompressedQuantConfig.from_config(
                    {
                        "bits": bits,
                        "method": quant_method,
                        "group_size": group_size,
                        "is_quanted": True,
                        "dynamic": activation_config["dynamic"],
                        "act_scale_suffix": ".input_scale",
                        "weight_scale_suffix": ".weight_scale",
                    }
                )
            elif (
                weights_config["type"] == "int"
                and bits == 4
                and weights_config["strategy"] == "group"
            ):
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

        if quant_method == "quark":
            quark_weights_config = quant_config["global_quant_config"]["weight"]
            if quark_weights_config["dtype"] == "fp8_e4m3":
                bits = 8
            if (
                quark_weights_config["dtype"] == "fp8_e4m3"
                and quark_weights_config["qscheme"] == "per_channel"
            ):
                quant_method = Fp8PerChannelQuarkQuantConfig.get_method()

        if quant_method == "modelopt":
            return cls._load_modelopt_config(config_json, quant_config)

        result = cls.from_config(
            {
                "bits": bits,
                "method": quant_method,
                "group_size": group_size,
                "is_quanted": True,
                "scale_fmt": quant_config.get("scale_fmt", None),
            }
        )
        if quant_config and "exclude" in quant_config:
            result.exclude_modules = set(quant_config["exclude"])
        return result

    @staticmethod
    def _load_modelopt_config(
        config_json: Dict[str, Any], quant_config: Dict[str, Any]
    ) -> "QuantizationConfig":
        modelopt_quant = quant_config.get("quantization") or quant_config
        modelopt_algo = str(modelopt_quant.get("quant_algo", "")).upper()
        mixed_attention = bool(
            (config_json.get("text_config") or {}).get("full_attention_interval", 0)
        )
        excluded = (
            modelopt_quant.get("exclude_modules")
            or quant_config.get("exclude_modules")
            or quant_config.get("ignore")
            or []
        )
        raw_scale_fmt = modelopt_quant.get("scale_fmt")
        if raw_scale_fmt is None:
            raw_scale_fmt = quant_config.get("scale_fmt")
        scale_fmt = _normalize_scale_fmt(raw_scale_fmt)
        hybrid_method = None

        if modelopt_algo in ("MXFP8", "NVFP4", "MIXED_PRECISION"):
            quantized_layers = modelopt_quant.get("quantized_layers", {}) or {}
            layer_algos: set[str] = set()
            if modelopt_algo == "MIXED_PRECISION":
                if not isinstance(quantized_layers, dict) or not quantized_layers:
                    raise ValueError(
                        "ModelOpt MIXED_PRECISION requires a non-empty "
                        "quantized_layers mapping"
                    )
                invalid_entries = [
                    name
                    for name, info in quantized_layers.items()
                    if not isinstance(info, dict) or not info.get("quant_algo")
                ]
                if invalid_entries:
                    raise ValueError(
                        "ModelOpt MIXED_PRECISION quantized_layers entries must "
                        "contain quant_algo, invalid entries: "
                        f"{invalid_entries[:8]}"
                    )
                layer_algos = {
                    str(info["quant_algo"]).upper()
                    for info in quantized_layers.values()
                }
                if "NVFP4" in layer_algos:
                    unsupported = layer_algos - ({"NVFP4"} | set(FP8_BLOCK_ALGOS))
                    if unsupported:
                        raise ValueError(
                            "RTP-LLM ModelOpt NVFP4 MIXED_PRECISION only supports "
                            f"FP8 block-wise linears with NVFP4 routed experts, got {sorted(unsupported)}"
                        )
                    invalid_nvfp4 = [
                        name
                        for name, info in quantized_layers.items()
                        if str(info["quant_algo"]).upper() == "NVFP4"
                        and not (
                            name.endswith(".mlp.experts") or ".mlp.experts." in name
                        )
                    ]
                    if invalid_nvfp4:
                        raise ValueError(
                            "ModelOpt MIXED_PRECISION only supports NVFP4 on routed "
                            f"expert modules, got {invalid_nvfp4[:8]}"
                        )
                    invalid_fp8_routed = [
                        name
                        for name, info in quantized_layers.items()
                        if str(info["quant_algo"]).upper() in FP8_BLOCK_ALGOS
                        and (name.endswith(".mlp.experts") or ".mlp.experts." in name)
                    ]
                    if invalid_fp8_routed:
                        raise ValueError(
                            "ModelOpt MIXED_PRECISION does not support FP8 block-wise "
                            f"on routed expert modules, got {invalid_fp8_routed[:8]}"
                        )
                    if layer_algos & FP8_BLOCK_ALGOS:
                        layer_scale_fmts = {
                            (
                                _normalize_scale_fmt(info["scale_fmt"])
                                if info.get("scale_fmt") is not None
                                else scale_fmt
                            )
                            or "float32"
                            for info in quantized_layers.values()
                            if str(info["quant_algo"]).upper() in FP8_BLOCK_ALGOS
                        }
                        if len(layer_scale_fmts) > 1:
                            raise ValueError(
                                "ModelOpt MIXED_PRECISION FP8 block layers disagree "
                                f"on scale_fmt: {sorted(repr(f) for f in layer_scale_fmts)}"
                            )
                        resolved_fmt = next(iter(layer_scale_fmts))
                        scale_fmt = (
                            None
                            if resolved_fmt == "float32" and raw_scale_fmt is None
                            else resolved_fmt
                        )
                        hybrid_method = "FP8_PER_BLOCK"
                else:
                    unsupported = layer_algos - {"MXFP8", "MXFP4"}
                    if unsupported:
                        raise ValueError(
                            "RTP-LLM ModelOpt MIXED_PRECISION currently supports "
                            "MXFP8+MXFP4 or FP8_PER_BLOCK+NVFP4 routed experts, got "
                            f"{sorted(unsupported)}"
                        )
                    invalid_fp4_modules = [
                        name
                        for name, info in quantized_layers.items()
                        if str(info["quant_algo"]).upper() == "MXFP4"
                        and not name.endswith(".mlp.experts")
                    ]
                    if invalid_fp4_modules:
                        raise ValueError(
                            "ModelOpt MIXED_PRECISION only supports MXFP4 on routed "
                            "expert modules, got "
                            f"{invalid_fp4_modules[:8]}"
                        )

            if modelopt_algo == "NVFP4" or "NVFP4" in layer_algos:
                return ModelOptFp4Config.from_config(
                    {
                        "bits": 4,
                        "method": ModelOptFp4Config.get_method(),
                        "group_size": int(modelopt_quant.get("group_size") or 16),
                        "is_quanted": True,
                        "mixed_attention": mixed_attention,
                        "hybrid_attn_quant_method": hybrid_method,
                        "scale_fmt": scale_fmt,
                        "exclude_modules": excluded,
                        "quantized_layers": quantized_layers,
                    }
                )

            result = Fp8MxBlockWiseQuantConfig.from_config(
                {
                    "bits": 8,
                    "method": Fp8MxBlockWiseQuantConfig.get_method(),
                    "group_size": 128,
                    "is_quanted": True,
                    # HY4 ModelOpt tensors use ``foo.weight_scale`` and
                    # packed expert tensors use ``foo_scale``.
                    "checkpoint_scale_suffix": ".weight_scale",
                    "packed_scale_suffix": "_scale",
                    # ModelOpt stores MX scale factors as raw UE8M0 bytes.
                    # The MXFP8 loader materializes fp32 powers of two;
                    # the offline MXFP4 MoE loader preserves the bit pattern.
                    "scale_fmt": "ue8m0",
                }
            )
            result.exclude_modules = set(excluded)
            # MIXED_PRECISION is an authoritative per-module allowlist.
            # The legacy all-MXFP8 format omits it or leaves it empty.
            result.quantized_layers = dict(quantized_layers)
            result.modelopt_quant_algo = modelopt_algo
            return result

        config_groups = quant_config.get("config_groups")
        if (
            isinstance(config_groups, dict)
            and len(config_groups) == 1
            and isinstance(config_groups.get("group_0"), dict)
        ):
            weights_config = config_groups["group_0"].get("weights") or {}
            activation_config = (
                config_groups["group_0"].get("input_activations") or {}
            )
            if (
                weights_config.get("type") == "float"
                and weights_config.get("num_bits") == 4
                and activation_config.get("num_bits") == 4
                and weights_config.get("group_size") == 16
            ):
                return ModelOptFp4Config.from_config(
                    {
                        "bits": 4,
                        "method": ModelOptFp4Config.get_method(),
                        "group_size": 16,
                        "is_quanted": True,
                        "mixed_attention": mixed_attention,
                        "hybrid_attn_quant_method": hybrid_method,
                        "scale_fmt": scale_fmt,
                        "exclude_modules": excluded,
                    }
                )

        raise ValueError(f"Unsupported ModelOpt quantization_config: {quant_config}")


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
        # When True, the MoE atomic weights (moe_w1, moe_w2) skip FP8_PER_BLOCK
        # quantization in the loader and stay in compute dtype (BF16). This is
        # used by the mega_moe path which performs its own internal BF16->FP4
        # conversion in MegaMoeWrapper.
        self.skip_moe = kwargs.get("skip_moe", False)
        self.scale_fmt = _normalize_scale_fmt(kwargs.get("scale_fmt", None))

    @classmethod
    def get_method(cls) -> str:
        return "FP8_PER_BLOCK"

    @classmethod
    def get_algo(cls) -> str:
        return "fp8"

    def get_supported_compute_dtypes(self) -> List[torch.dtype]:
        return [torch.bfloat16]

    def get_supported_kv_cache_dtypes(self) -> List[torch.dtype]:
        return [torch.float16, torch.bfloat16, torch.float8_e4m3fn, torch.uint8]

    @classmethod
    def _from_config(cls, config: Dict[str, Any]) -> "QuantizationConfig":
        return Fp8BlockWiseQuantConfig(**config)


class Fp8MxBlockWiseQuantConfig(Fp8BlockWiseQuantConfig):
    """OCP MXFP8: E4M3 values with one UE8M0 scale per row and 32 K values."""

    MX_BLOCK = 32

    def __init__(
        self,
        bits: int = 8,
        group_size: int = 128,
        is_quanted: bool = True,
        **kwargs: Any,
    ):
        super().__init__(bits=bits, group_size=128, is_quanted=is_quanted, **kwargs)
        self.mx_block_size = self.MX_BLOCK
        self.weight_block_size = [1, self.MX_BLOCK]
        self.activation_scheme = "dynamic"
        self.use_mxfp8 = True
        self.checkpoint_scale_suffix = kwargs.get(
            "checkpoint_scale_suffix", ".weight_scale_inv"
        )
        self.packed_scale_suffix = kwargs.get("packed_scale_suffix", "_scale_inv")
        self.quantized_layers = dict(kwargs.get("quantized_layers", {}) or {})
        self.modelopt_quant_algo = kwargs.get("modelopt_quant_algo", "MXFP8")

    @classmethod
    def get_method(cls) -> str:
        return "MXFP8"

    @classmethod
    def get_algo(cls) -> str:
        return "fp8"

    @classmethod
    def _from_config(cls, config: Dict[str, Any]) -> "QuantizationConfig":
        return Fp8MxBlockWiseQuantConfig(**config)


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
    def __init__(self, bits: int = 0, is_quanted: bool = False):
        super().__init__(bits=bits, group_size=0, is_quanted=is_quanted)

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
        return QuarkQuantConfig()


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
    """Config class for ModelOpt NVFP4 (pre-quantized or online).

    ``hybrid_attn_quant_method`` (default ``None``) selects a secondary
    quantization scheme for non-MoE weights while routed MoE experts use NVFP4:
      - ``None``            : non-MoE weights stay in compute dtype or NVFP4
      - ``"FP8_PER_BLOCK"`` : FP8 per-block (128x128) for non-MoE linears
    """

    SUPPORTED_HYBRID_ATTN_METHODS = ("FP8_PER_BLOCK",)
    checkpoint_scale_suffix = ".weight_scale"

    def __init__(self, bits: int, group_size: int, is_quanted: bool, **kwargs: Any):
        super().__init__(bits=bits, group_size=group_size, is_quanted=is_quanted)
        self.mixed_attention = kwargs.get("mixed_attention", False)
        self.scale_fmt = _normalize_scale_fmt(kwargs.get("scale_fmt", None))
        self.quantized_layers = dict(kwargs.get("quantized_layers", {}) or {})
        self.exclude_modules = set(kwargs.get("exclude_modules", []) or [])
        hybrid_attn_quant_method = kwargs.get("hybrid_attn_quant_method", None)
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
        if self.mixed_attention and self.is_hybrid_fp8_per_block():
            raise ValueError(
                "ModelOptFp4Config does not support combining mixed_attention "
                "with hybrid_attn_quant_method='FP8_PER_BLOCK'"
            )

    @classmethod
    def get_method(cls) -> str:
        return "modelopt_fp4"

    @classmethod
    def get_algo(cls) -> str:
        return "modelopt_fp4"

    def get_supported_compute_dtypes(self) -> List[torch.dtype]:
        return [torch.float16, torch.bfloat16]

    def get_supported_kv_cache_dtypes(self) -> List[torch.dtype]:
        return [torch.float16, torch.bfloat16, torch.float8_e4m3fn, torch.uint8]

    @classmethod
    def _from_config(cls, config: Dict[str, Any]) -> "QuantizationConfig":
        return ModelOptFp4Config(**config)

    def is_hybrid_fp8_per_block(self) -> bool:
        return self.hybrid_attn_quant_method == "FP8_PER_BLOCK"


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


DEFAULT_FP8_BLOCK_WISE_QUANT_CONFIG = Fp8BlockWiseQuantConfig(
    bits=8,
    group_size=Fp8BlockWiseQuantConfig.DEFAULT_FP8_QUANT_BLOCK_SIZE,
    is_quanted=False,
)
DEFAULT_FP8_MX_BLOCK_WISE_QUANT_CONFIG = Fp8MxBlockWiseQuantConfig(is_quanted=True)
DEFAULT_FP8_BLOCK_WISE_NO_MOE_QUANT_CONFIG = Fp8BlockWiseQuantConfig(
    bits=8,
    group_size=Fp8BlockWiseQuantConfig.DEFAULT_FP8_QUANT_BLOCK_SIZE,
    is_quanted=False,
    skip_moe=True,
)
DEFAULT_FP8_PER_CHANNEL_COMPRESSED_QUANT_CONFIG = Fp8PerChannelCompressedQuantConfig(
    bits=8, is_quanted=False
)
DEFAULT_FP8_PER_CHANNEL_QUARK_QUANT_CONFIG = Fp8PerChannelQuarkQuantConfig(
    bits=8, is_quanted=False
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

preset_quant_config = {
    "MXFP8": DEFAULT_FP8_MX_BLOCK_WISE_QUANT_CONFIG,
    "INT8": DEFAULT_WEIGHT_ONLY_INT8_PER_CHANNEL_QUANT_CONFIG,
    "FP8": DEFAULT_FP8_PER_TENSOR_QUANT_CONFIG,
    "FP8_DYNAMIC_PER_TENSOR": DEFAULT_FP8_DYNAMIC_PER_TENSOR_QUANT_CONFIG,
    "FP8_PER_BLOCK": DEFAULT_FP8_BLOCK_WISE_QUANT_CONFIG,
    "FP8_PER_BLOCK_NO_MOE": DEFAULT_FP8_BLOCK_WISE_NO_MOE_QUANT_CONFIG,
    "FP8_PER_CHANNEL_COMPRESSED": DEFAULT_FP8_PER_CHANNEL_COMPRESSED_QUANT_CONFIG,
    "FP8_PER_CHANNEL_QUARK": DEFAULT_FP8_PER_CHANNEL_QUARK_QUANT_CONFIG,
    "MODELOPT_FP4": DEFAULT_MODELOPT_FP4_QUANT_CONFIG,
    "MODELOPT_FP4_HYBRID_FP8_PER_BLOCK": (
        DEFAULT_MODELOPT_FP4_HYBRID_FP8_PER_BLOCK_QUANT_CONFIG
    ),
    "W4A8_INT4_PER_CHANNEL": DEFAULT_W4A8_INT4_PER_CHANNEL_QUANT_CONFIG,
    "W4A8_INT4_PER_CHANNEL_COMPRESSED": (
        DEFAULT_COMPRESSED_W4A8_INT4_PER_CHANNEL_QUANT_CONFIG
    ),
}


def init_quant_config(quantization: str):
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
