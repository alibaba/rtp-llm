import copy
import fnmatch
import re
from abc import ABC, abstractmethod
from typing import Any, Dict, FrozenSet, Iterable, List, Optional, Tuple, Type

import torch
from rtp_llm.models_py.module_base import RtpModule


class QuantizeMethodBase(ABC):
    requires_staged_device_postprocess: bool = False
    owns_checkpoint_loading: bool = False
    checkpoint_suffix_family: Optional[str] = None
    required_checkpoint_parameters: Tuple[str, ...] = ("weight",)
    supports_fused_bias: bool = False
    uses_packed_weights: bool = False
    owns_expert_dispatch: bool = False
    source_fp8_block_size: Optional[int] = None
    resident_renamed_parameters: Optional[Dict[str, str]] = None
    resident_released_buffers: FrozenSet[str] = frozenset()
    prequantized_input_backend: Optional[str] = None

    def __init__(self, quant_config: Any = None):
        self.quant_config = quant_config
        from rtp_llm.models_py.quant_methods.checkpoint_names import (
            QuantizedCheckpointNames,
        )

        self._checkpoint_names = QuantizedCheckpointNames(
            self.checkpoint_suffix_family, quant_config
        )

    def resolve_checkpoint_name(self, name):
        return self._checkpoint_names.resolve(name)

    def normalize_checkpoint_weights(self, weights):
        return self._checkpoint_names.normalize(weights)

    def is_validation_only_checkpoint_tensor(self, layer, name: str) -> bool:
        """May load_weights validate this key without touching runtime tensors?"""
        return False

    def validate_runtime_device(self, device: torch.device) -> None:
        """Fail before device migration when no executable backend exists."""

    def checkpoint_read_spec(self, layer, name: str, shape: Tuple[int, ...]):
        """Plan reads when this method owns a nonstandard checkpoint layout."""
        raise NotImplementedError("Quant method does not own checkpoint reads")

    def load_weights(self, layer, weights: Dict[str, Any]) -> None:
        """Populate module parameters and record completeness for owned layouts."""
        raise NotImplementedError("Quant method does not own checkpoint loading")

    def prepare_weight_updates(
        self, layer, weights: Dict[str, Any]
    ) -> Optional[List[Any]]:
        """Prepare method-specific online weight updates, or None for default path."""
        return None

    def encode_lora_delta(
        self, layer, name: str, delta: torch.Tensor
    ) -> torch.Tensor:
        """Transform a LoRA delta before applying it to runtime storage."""
        return delta

    def can_stage_startup_lora(self, layer) -> bool:
        """Whether this method supports staging LoRA deltas before quantization."""
        return False

    def stage_startup_lora(self, layer, update: Any) -> None:
        """Stage a startup LoRA update to be applied before post-load quantization."""
        raise NotImplementedError(
            f"{type(self).__name__} does not support startup LoRA staging"
        )

    def bind_resident_runtime(self, layer) -> None:
        """Bind process-local runtime state after resident T1 weight restore."""

    def runtime_layout_is_ready(self, layer) -> bool:
        """Return False if post-load layout conversion must re-run on current device."""
        return True

    def can_defer_bias(self, layer) -> bool:
        """Whether the caller may defer output bias into a fused epilogue."""
        return False

    def supports_output_rows(self, layer) -> bool:
        """Whether the active backend supports pooled final-layer row selection."""
        return False

    def supports_ue8m0_prequantized(self, layer) -> bool:
        """Whether this layer accepts UE8M0 block-128 pre-quantized FP8 activations."""
        return False

    def apply_quantized(
        self,
        layer,
        input_fp8: torch.Tensor,
        input_scales: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Execute a quantized GEMM from caller-provided FP8 activations and scales."""
        raise NotImplementedError(
            f"{type(self).__name__} does not support pre-quantized FP8 inputs"
        )

    def apply_with_bias_gelu(
        self, layer, x: torch.Tensor, bias: Optional[torch.Tensor] = None
    ) -> Optional[torch.Tensor]:
        """Optional fused bias+GeLU path; return None to fall back to gelu(apply)."""
        return None

    def apply_with_bias_gelu_quantized(
        self, layer, x: torch.Tensor, bias: Optional[torch.Tensor] = None
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """Optional fused bias+GeLU+FP8-quant output path; return None to fall back."""
        return None

    def apply_quantized_with_bias_gelu_quantized(
        self,
        layer,
        input_fp8: torch.Tensor,
        input_scales: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """Optional pre-quantized input + fused bias+GeLU+FP8-quant output path."""
        return None

    def build_moe_executor(self, layer) -> Optional[Any]:
        """Optional method-owned MoE executor builder; return None for FusedMoeFactory."""
        return None

    def prepare_weights_on_cpu(self, layer) -> None:
        """Optional pre-migration CPU quantization hook for streaming scratch loads."""

    def configure_checkpoint_shards(
        self, layer, projections, dim: int, tp: int, rank: int
    ) -> None:
        """Optional checkpoint shard layout registration for groupwise layers."""

    def supports_checkpoint_shard_config(self) -> bool:
        """Whether this method overrides ``configure_checkpoint_shards``."""
        return (
            type(self).configure_checkpoint_shards
            is not QuantizeMethodBase.configure_checkpoint_shards
        )

    def export_resident_state(self, layer) -> Dict[str, Any]:
        """Return JSON-serializable method/layer state preserved across resident restarts."""
        return {}

    def restore_resident_state(
        self, layer, state: Dict[str, Any], values: Dict[str, Any], prefix: str
    ) -> None:
        """Restore method/layer state captured by ``export_resident_state``."""
        if state:
            raise ValueError(
                f"Unexpected resident quantizer state for {prefix}: {sorted(state)}"
            )

    @abstractmethod
    def create_weights(
        self,
        layer,
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **kwargs,
    ) -> None:
        raise NotImplementedError

    @abstractmethod
    def apply(
        self, layer, x: torch.Tensor, bias: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        raise NotImplementedError

    @abstractmethod
    def process_weights_after_loading(self, layer) -> None:
        raise NotImplementedError


class FusedMoEMethodBase(QuantizeMethodBase):
    """Quantization contract for stacked expert weights.

    MoE execution is owned by ``BaseMoEExperts`` and ``FusedMoeFactory``;
    quant methods own allocation, streamed auxiliary tensors, and post-load
    layout conversion.
    """

    # False if installing source weights alone leaves packed runtime state stale.
    supports_eplb_weight_install = True

    @abstractmethod
    def create_weights(
        self,
        layer,
        num_experts: int,
        hidden_size: int,
        intermediate_size: int,
        params_dtype: torch.dtype,
        **kwargs,
    ) -> None:
        raise NotImplementedError

    def apply(self, layer, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        raise RuntimeError("MoE forward must be executed by BaseMoEExperts")

    def dispatch_scale(
        self,
        layer,
        local_id: int,
        projection: str,
        parameter_name: str,
        tensor: torch.Tensor,
    ) -> bool:
        return False

    def dispatch_weight(
        self,
        layer,
        local_id: int,
        projection: str,
        parameter_name: str,
        tensor: torch.Tensor,
    ) -> bool:
        return False

    def required_aux_parameters(self) -> Iterable[str]:
        return ()

    def add_weight_tensors(self, layer, weights: Dict[str, Any]) -> None:
        return None

    def eplb_aux_weight_names(self) -> Iterable[str]:
        """Additional expert-indexed runtime tensors to install atomically."""
        return ()


_LINEAR_METHOD_REGISTRY: Dict[str, Type[QuantizeMethodBase]] = {}
_MOE_METHOD_REGISTRY: Dict[str, Type[FusedMoEMethodBase]] = {}

_FP8_METHOD_KEYS = frozenset(
    {
        "fp8",
        "fp8_online",
        "fp8_per_channel",
        "fp8_per_channel_online",
        "fp8_block",
        "fp8_block_online",
        "FP8_PER_TENSOR_COMPRESSED",
        "FP8_DYNAMIC_PER_TENSOR",
        "FP8_PER_CHANNEL_COMPRESSED",
        "FP8_PER_CHANNEL_QUARK",
        "FP8_PER_BLOCK",
    }
)

_W4A8_MOE_METHOD_KEYS = frozenset(
    {
        "W4A8_INT4_PER_CHANNEL",
        "W4A8_INT4_PER_CHANNEL_COMPRESSED",
    }
)


def register_quant_method(*keys: str):
    def decorator(cls: Type[QuantizeMethodBase]) -> Type[QuantizeMethodBase]:
        for key in keys:
            existing = (
                _LINEAR_METHOD_REGISTRY[key]
                if key in _LINEAR_METHOD_REGISTRY
                else None
            )
            if existing is not None and existing is not cls:
                raise ValueError(
                    f"Quant method {key!r} is already registered to "
                    f"{existing.__name__}"
                )
            _LINEAR_METHOD_REGISTRY[key] = cls
        return cls

    return decorator


def register_moe_quant_method(*keys: str):
    def decorator(cls: Type[FusedMoEMethodBase]) -> Type[FusedMoEMethodBase]:
        if not issubclass(cls, FusedMoEMethodBase):
            raise TypeError("MoE quant methods must inherit FusedMoEMethodBase")
        for key in keys:
            existing = (
                _MOE_METHOD_REGISTRY[key] if key in _MOE_METHOD_REGISTRY else None
            )
            if existing is not None and existing is not cls:
                raise ValueError(
                    f"MoE quant method {key!r} is already registered to "
                    f"{existing.__name__}"
                )
            _MOE_METHOD_REGISTRY[key] = cls
        return cls

    return decorator


class QuantizationConfig:
    """Runtime quantization dispatch for streamed newloader weights."""

    def __init__(
        self,
        quant_type: str = "none",
        source_config: Any = None,
        ignored_layers: Optional[Iterable[str]] = None,
        hw_kernel_config: Any = None,
    ):
        if type(quant_type) is not str:
            raise TypeError("quant_type must be a string")
        normalized = quant_type.strip()
        if normalized.lower() in ("", "none"):
            normalized = "none"
        self.quant_type = normalized
        self.source_config = source_config
        use_swizzle_a = (
            hw_kernel_config.use_swizzleA if hw_kernel_config is not None else False
        )
        if type(use_swizzle_a) is not bool:
            raise TypeError("hw_kernel_config.use_swizzleA must be a bool")
        self.hw_kernel_config = hw_kernel_config
        self.ignored_layers = self._normalize_ignored(
            self._source_ignored_layers(source_config)
            if ignored_layers is None
            else ignored_layers
        )
        self.activation_dynamic = self._activation_dynamic(source_config)
        self.weight_block_size = self._weight_block_size(self.quant_type, source_config)

    @property
    def fp8_block_size(self) -> Tuple[int, int]:
        """Return the validated output/input FP8 block dimensions."""
        return self.weight_block_size[0], self.weight_block_size[1]

    @staticmethod
    def _normalize_ignored(values: Iterable[str]) -> List[str]:
        if type(values) is str:
            values = [values]
        try:
            candidates = list(values)
        except TypeError as exc:
            raise TypeError("ignored_layers must be an iterable of strings") from exc
        result = []
        for value in candidates:
            if type(value) is not str:
                raise TypeError("ignored layer patterns must be strings")
            value = value.strip()
            if value and value not in result:
                result.append(value)
        return result

    @classmethod
    def _source_ignored_layers(cls, source_config: Any) -> List[str]:
        if source_config is None:
            return []
        return cls._normalize_ignored(source_config.ignored_modules())

    @staticmethod
    def _activation_dynamic(source_config: Any) -> bool:
        """Return whether per-tensor activation scales are computed at runtime."""
        if source_config is None:
            return True
        value = source_config.is_dynamic()
        if value is None:
            value = source_config.activation_dynamic
        if value is None:
            return True
        if type(value) is not bool:
            raise TypeError("activation dynamic flag must be a bool")
        return value

    @staticmethod
    def _weight_block_size(quant_type: str, source_config: Any) -> List[int]:
        value = source_config.weight_block_size if source_config is not None else None
        if value is None:
            group_size = (
                source_config.group_size() if source_config is not None else None
            )
            if (
                quant_type in ("fp8_block", "fp8_block_online", "FP8_PER_BLOCK")
                and type(group_size) is int
                and group_size > 0
            ):
                value = [group_size, group_size]
            else:
                value = [128, 128]
        if (
            type(value) not in (list, tuple)
            or len(value) != 2
            or any(type(item) is not int or item <= 0 for item in value)
        ):
            raise ValueError(
                "weight_block_size must contain two positive integers, "
                f"got {value!r}"
            )
        return list(value)

    @staticmethod
    def _canonical_parts(path: str) -> List[str]:
        parts = [part for part in path.split(".") if part]
        while parts and parts[0] in ("model", "language_model"):
            parts.pop(0)
        return parts

    def is_layer_ignored(self, prefix: str) -> bool:
        if not prefix or not self.ignored_layers:
            return False
        prefix_parts = self._canonical_parts(prefix)
        canonical_prefix = ".".join(prefix_parts)
        for pattern in self.ignored_layers:
            canonical_pattern = ".".join(self._canonical_parts(pattern))
            if pattern.startswith("re:"):
                candidates = (prefix, canonical_prefix)
                if (
                    self.quant_type == "W8A8_INT8_PER_CHANNEL_COMPRESSED"
                    and prefix_parts[:1] == ["layers"]
                ):
                    # The online recipe reads HF names; its owners see names
                    # without the language wrapper. Match anchored expressions
                    # against the same spellings on both sides of that boundary.
                    candidates += tuple(
                        f"{wrapper}.{canonical_prefix}"
                        for wrapper in ("model", "language_model", "model.language_model")
                    )
                if any(re.search(pattern[3:], path) for path in candidates):
                    return True
            elif "{i}" in canonical_pattern:
                expression = re.escape(canonical_pattern).replace(
                    re.escape("{i}"), r"\d+"
                )
                if re.fullmatch(rf"{expression}(?:\..+)?", canonical_prefix):
                    return True
            elif "*" in canonical_pattern or "?" in canonical_pattern:
                if fnmatch.fnmatch(
                    canonical_prefix, canonical_pattern
                ) or fnmatch.fnmatch(canonical_prefix, f"{canonical_pattern}.*"):
                    return True
            else:
                pattern_parts = self._canonical_parts(pattern)
                if not pattern_parts:
                    continue
                if len(pattern_parts) == 1 and pattern_parts[0] in prefix_parts:
                    return True
                if prefix_parts[: len(pattern_parts)] == pattern_parts:
                    return True
        return False

    def is_fused_layer_ignored(self, prefix, shard_names=()) -> bool:
        """Resolve one exclusion for both a fused owner and its checkpoint inputs."""
        if self.is_layer_ignored(prefix):
            return True
        if not self.ignored_layers or not prefix or not shard_names:
            return False
        parent, separator, _ = prefix.rpartition(".")
        ignored = [
            self.is_layer_ignored(f"{parent}{separator}{name}") for name in shard_names
        ]
        if all(ignored):
            return True
        if any(ignored):
            raise ValueError(
                f"Quantization exclusions partially match fused layer {prefix!r}; "
                "all fused projections must use the same quantization layout"
            )
        return False

    def get_quant_method(self, layer, prefix: str = "") -> QuantizeMethodBase:
        if self.ignored_layers and not prefix:
            raise ValueError(
                "A stable module prefix is required when quantization exclusions "
                "are configured"
            )
        if issubclass(type(layer), RtpModule):
            components = layer.quantization_aliases or layer.shard_names
        else:
            try:
                components = layer.shard_names
            except AttributeError:
                components = ()
        if self.is_fused_layer_ignored(prefix, components):
            from rtp_llm.models_py.quant_methods.unquantized import (
                UnquantizedLinearMethod,
            )

            return UnquantizedLinearMethod(self)

        # Online ModelOpt quantizes routed experts only unless hybrid attention
        # FP8 per-block quantization is requested. Mixed-attention checkpoints
        # retain their attention projections in the compute dtype.
        mixed_fp4_attention = (
            self.quant_type == "modelopt_fp4"
            and self.source_config is not None
            and self.source_config.mixed_attention
            and any(
                part in ("self_attn", "linear_attn", "attention")
                for part in prefix.split(".")
            )
        )
        hybrid_fp8_per_block = (
            self.quant_type in ("modelopt_fp4", "modelopt_fp4_online")
            and self.source_config is not None
            and self.source_config.hybrid_attn_quant_method == "FP8_PER_BLOCK"
            and not mixed_fp4_attention
        )
        if hybrid_fp8_per_block:
            from rtp_llm.models_py.quant_methods.fp8 import (
                Fp8BlockLinearMethod,
                Fp8BlockOnlineLinearMethod,
            )

            if self.quant_type == "modelopt_fp4_online":
                return Fp8BlockOnlineLinearMethod(self)
            return Fp8BlockLinearMethod(self)
        if (
            self.quant_type in _W4A8_MOE_METHOD_KEYS
            or self.quant_type == "modelopt_fp4_online"
            or mixed_fp4_attention
            or self.quant_type in ("mxfp4_quark", "QuarkMXFP4")
        ):
            from rtp_llm.models_py.quant_methods.unquantized import (
                UnquantizedLinearMethod,
            )

            return UnquantizedLinearMethod(self)

        if self.quant_type not in _LINEAR_METHOD_REGISTRY:
            if self.quant_type == "none":
                from rtp_llm.models_py.quant_methods import unquantized  # noqa: F401
            elif self.quant_type in _FP8_METHOD_KEYS:
                from rtp_llm.models_py.quant_methods import fp8  # noqa: F401
            elif self.quant_type == "modelopt_fp4":
                from rtp_llm.models_py.quant_methods import fp4  # noqa: F401
            elif self.quant_type == "INT8":
                from rtp_llm.models_py.quant_methods import weight_only_int8  # noqa: F401
            elif self.quant_type == "W8A8_INT8_PER_CHANNEL_COMPRESSED":
                from rtp_llm.models_py.quant_methods import w8a8_int8  # noqa: F401
            elif self.quant_type == "pertensor_quant":
                from rtp_llm.models_py.quant_methods import per_tensor_int8  # noqa: F401
            elif self.quant_type in ("smooth_quant", "omni_quant"):
                from rtp_llm.models_py.quant_methods import smooth_omni  # noqa: F401
            elif self.quant_type in ("awq", "gptq"):
                from rtp_llm.models_py.quant_methods import groupwise  # noqa: F401

        method_cls = (
            _LINEAR_METHOD_REGISTRY[self.quant_type]
            if self.quant_type in _LINEAR_METHOD_REGISTRY
            else None
        )
        if method_cls is None:
            raise ValueError(
                f"Quantization {self.quant_type!r} is not supported by the "
                "Qwen dense newloader path"
            )
        return method_cls(self)

    def is_moe_layer_ignored(self, prefix: str) -> bool:
        if not prefix:
            raise ValueError("MoE quantization requires a stable module prefix")
        # The calibrated INT8 checkpoint format quantizes dense projections,
        # never the routed expert bank. Select a floating executor as well.
        if self.quant_type == "pertensor_quant":
            return True
        if self.is_layer_ignored(prefix):
            return True
        # The checkpoint may call gate + up one projection. Both it and the
        # runtime allocate one quantization layout for the whole expert bank.
        gate_up = self.is_fused_layer_ignored(
            f"{prefix}.gate_up_proj", ("gate_proj", "up_proj")
        )
        down = self.is_layer_ignored(f"{prefix}.down_proj")
        if gate_up != down:
            raise ValueError(
                f"Quantization exclusions partially match fused MoE layer "
                f"{prefix!r}; all expert projections must use the same "
                "quantization layout"
            )
        return down

    def get_moe_quant_method(self, layer, prefix: str) -> FusedMoEMethodBase:
        if self.is_moe_layer_ignored(prefix):
            from rtp_llm.models_py.quant_methods.unquantized import (
                UnquantizedFusedMoEMethod,
            )

            return UnquantizedFusedMoEMethod(self)

        if self.quant_type not in _MOE_METHOD_REGISTRY:
            if self.quant_type == "none":
                from rtp_llm.models_py.quant_methods import unquantized  # noqa: F401
            elif self.quant_type in _FP8_METHOD_KEYS:
                from rtp_llm.models_py.quant_methods import fp8_moe  # noqa: F401
            elif self.quant_type in _W4A8_MOE_METHOD_KEYS:
                from rtp_llm.models_py.quant_methods import w4a8_moe  # noqa: F401
            elif self.quant_type in ("modelopt_fp4", "modelopt_fp4_online"):
                from rtp_llm.models_py.quant_methods import fp4_moe  # noqa: F401
            elif self.quant_type == "W8A8_INT8_PER_CHANNEL_COMPRESSED":
                from rtp_llm.models_py.quant_methods import w8a8_int8_moe  # noqa: F401
            elif self.quant_type == "INT8":
                from rtp_llm.models_py.quant_methods import weight_only_int8_moe  # noqa: F401
            elif self.quant_type in ("mxfp4_quark", "QuarkMXFP4"):
                from rtp_llm.models_py.quant_methods import mxfp4_moe  # noqa: F401
            elif self.quant_type in ("awq", "gptq"):
                from rtp_llm.models_py.quant_methods import groupwise_moe  # noqa: F401

        method_cls = (
            _MOE_METHOD_REGISTRY[self.quant_type]
            if self.quant_type in _MOE_METHOD_REGISTRY
            else None
        )
        if method_cls is None:
            raise ValueError(
                f"Quantization {self.quant_type!r} is not supported by the "
                "Qwen3 MoE newloader path"
            )
        return method_cls(self)
