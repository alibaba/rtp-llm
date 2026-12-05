"""FP8 MoE quant methods for the new loader.

This module owns the registered FP8 MoE loading paths. The per-tensor fusion
uses the runtime layout consumed by ``BaseMoEExperts`` and intentionally
uses max-scale rescaling for merged gate/up/down shards, so it is not a
byte-for-byte transform of each checkpoint shard. Forward execution
runs through BaseMoEExperts.forward and fused_moe after these buffers are built.
"""

import logging
from typing import Any, Dict, List

import torch
import torch.nn as nn

from rtp_llm.config.quant_config import QuantizationConfig as ConfigQuantizationConfig
from rtp_llm.models_py.quant_methods.base import (
    FusedMoEMethodBase,
    register_moe_quant_method,
)
from rtp_llm.models_py.quant_methods.state import (
    Fp8MoEState,
    ensure_moe_quant_state,
)

logger = logging.getLogger(__name__)


def _fp8_min_scale(fp8_max: float) -> float:
    return 1.0 / (fp8_max * 512.0)


def _runtime_fp8_dtype(device: torch.device) -> torch.dtype:
    from rtp_llm.models_py.quant_methods.fp8 import _runtime_fp8_dtype as resolve

    return resolve(device)


def _requant_per_tensor_to_runtime_fp8(
    weight: torch.Tensor, scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    if scale.shape[0] != weight.shape[0] or scale.numel() != weight.shape[0]:
        raise ValueError(
            f"MoE FP8 per-tensor scale/weight mismatch: "
            f"weight={tuple(weight.shape)} scale={tuple(scale.shape)}"
        )
    scale_f = scale.float()
    if not torch.isfinite(scale_f).all() or bool((scale_f <= 0).any()):
        raise ValueError("MoE FP8 per-tensor scales must be finite and positive")
    runtime_dtype = _runtime_fp8_dtype(weight.device)
    if weight.dtype == runtime_dtype:
        return weight.contiguous(), scale_f.contiguous()
    if weight.dtype == torch.float8_e4m3fn and runtime_dtype == torch.float8_e4m3fnuz:
        from rtp_llm.models_py.quant_methods.fp8 import _convert_e4m3fn_to_fnuz

        converted, converted_scale = _convert_e4m3fn_to_fnuz(weight, scale_f)
        return converted.contiguous(), converted_scale.contiguous()
    raise TypeError(
        f"Unsupported FP8 weight conversion from {weight.dtype} to {runtime_dtype}"
    )


def _requant_per_channel_to_runtime_fp8(
    weight: torch.Tensor, scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    if scale.shape != weight.shape[:2]:
        raise ValueError(
            f"MoE FP8 per-channel scale/weight mismatch: "
            f"weight={tuple(weight.shape)} scale={tuple(scale.shape)}"
        )
    scale_f = scale.float()
    if not torch.isfinite(scale_f).all() or bool((scale_f <= 0).any()):
        raise ValueError("MoE FP8 per-channel scales must be finite and positive")
    runtime_dtype = _runtime_fp8_dtype(weight.device)
    if weight.dtype == runtime_dtype:
        return weight.contiguous(), scale_f.contiguous()
    if weight.dtype == torch.float8_e4m3fn and runtime_dtype == torch.float8_e4m3fnuz:
        from rtp_llm.models_py.quant_methods.fp8 import _convert_e4m3fn_to_fnuz

        converted, converted_scale = _convert_e4m3fn_to_fnuz(weight, scale_f)
        return converted.contiguous(), converted_scale.contiguous()
    raise TypeError(
        f"Unsupported FP8 weight conversion from {weight.dtype} to {runtime_dtype}"
    )


@register_moe_quant_method(
    # Prequantized per-tensor families.
    "fp8",
    "FP8_PER_TENSOR_COMPRESSED",
    "FP8_DYNAMIC_PER_TENSOR",
    # Prequantized per-block families.
    "FP8_PER_BLOCK",
    "fp8_block",
    # Prequantized per-channel families.
    "FP8_PER_CHANNEL_COMPRESSED",
    "fp8_per_channel",
    "FP8_PER_CHANNEL_QUARK",
    # Online BF16/FP16 to FP8 families.
    "fp8_online",
    "fp8_block_online",
    "fp8_per_channel_online",
)
class Fp8MoEMethod(FusedMoEMethodBase):
    # Replaced by fused w13/w2 scales during finalization, not runtime inputs.
    resident_released_buffers = frozenset({
        "_gate_scales", "_up_scales", "_down_scales",
        "_gate_ch_scales", "_up_ch_scales", "_down_ch_scales",
    })
    checkpoint_suffix_family = "fp8_per_tensor"

    def __init__(self, quant_config: Any = None):
        super().__init__(quant_config)
        self._runtime_backend = None
        self._use_deep_gemm = False
        quant_type = quant_config.quant_type if quant_config is not None else ""
        source = quant_config.source_config if quant_config is not None else None
        self._static_activation_metadata = (
            issubclass(type(source), ConfigQuantizationConfig)
            and source.get_method() == "FP8_PER_TENSOR_COMPRESSED"
            and source.is_quanted()
            and not source.is_dynamic()
        )
        self.requires_staged_device_postprocess = quant_type in (
            "fp8_online",
            "fp8_block_online",
            "fp8_per_channel_online",
        )

    def export_resident_state(self, layer) -> Dict[str, Any]:
        quant_state = layer._quant_state
        gate_first = (
            quant_state.gate_first
            if issubclass(type(quant_state), Fp8MoEState)
            else False
        )
        return {
            "_fp8_gate_first": gate_first,
            "_runtime_backend": self._runtime_backend,
            "_use_deep_gemm": self._use_deep_gemm,
        }

    def restore_resident_state(
        self, layer, state: Dict[str, Any], values: Dict[str, Any], prefix: str
    ) -> None:
        for key, value in state.items():
            if key == "_fp8_gate_first":
                if type(value) is not bool:
                    raise ValueError(
                        f"Invalid resident quantizer field: {prefix}{key}"
                    )
                ensure_moe_quant_state(layer, Fp8MoEState).gate_first = value
            elif key == "_runtime_backend":
                if value is not None and type(value) is not str:
                    raise ValueError(
                        f"Invalid resident quantizer field: {prefix}{key}"
                    )
                self._runtime_backend = value
            elif key == "_use_deep_gemm":
                if type(value) is not bool:
                    raise ValueError(
                        f"Invalid resident quantizer field: {prefix}{key}"
                    )
                self._use_deep_gemm = value
            else:
                raise ValueError(
                    f"Invalid resident quantizer field: {prefix}{key}"
                )

    def validate_runtime_device(self, device: torch.device) -> None:
        device = torch.device(device)
        if device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError(
                f"FP8 MoE requires a supported accelerator, got {device}"
            )
        index = torch.cuda.current_device() if device.index is None else device.index
        properties = torch.cuda.get_device_properties(index)
        if torch.version.hip is not None:
            try:
                architecture = properties.gcnArchName
            except AttributeError:
                architecture = ""
            if not any(name in architecture for name in ("gfx942", "gfx950")):
                raise RuntimeError(
                    f"FP8 MoE is not supported on ROCm architecture {architecture!r}"
                )
        elif torch.cuda.get_device_capability(index) < (8, 9):
            raise RuntimeError("FP8 MoE requires CUDA compute capability 8.9 or newer")
        _runtime_fp8_dtype(device)

    def required_aux_parameters(self):
        quant_type = (
            self.quant_config.quant_type if self.quant_config is not None else ""
        )
        if quant_type in (
            "fp8",
            "FP8_PER_TENSOR_COMPRESSED",
            "FP8_DYNAMIC_PER_TENSOR",
            "FP8_PER_CHANNEL_COMPRESSED",
            "fp8_per_channel",
            "FP8_PER_CHANNEL_QUARK",
        ):
            return (
                ("weight_scale", "input_scale")
                if self._static_activation_metadata
                else ("weight_scale",)
            )
        if quant_type in ("FP8_PER_BLOCK", "fp8_block"):
            return ("weight_scale_inv",)
        return ()

    def dispatch_weight(self, layer, local_id, proj, param_name, tensor):
        if param_name != "weight":
            return False
        qf = layer._quant_family
        prequantized = qf in (
            "fp8_per_tensor",
            "fp8_per_channel",
            "fp8_per_block",
        )
        fp8_dtypes = {torch.float8_e4m3fn}
        try:
            fp8_dtypes.add(torch.float8_e4m3fnuz)
        except AttributeError:
            pass
        if prequantized and tensor.dtype not in fp8_dtypes:
            raise TypeError(
                f"Prequantized FP8 MoE {proj}.weight requires FP8 storage, "
                f"got {tensor.dtype}"
            )
        if not prequantized and (
            not tensor.is_floating_point() or tensor.dtype in fp8_dtypes
        ):
            raise TypeError(
                f"Online FP8 MoE {proj}.weight requires an unquantized floating "
                f"tensor, got {tensor.dtype}"
            )
        return False

    @staticmethod
    def _ceil_div(x: int, y: int) -> int:
        return (x + y - 1) // y

    def _weight_block_size(self, layer) -> List[int]:
        from rtp_llm.models_py.layers.moe_experts import BaseMoEExperts

        block_size = (
            layer._quant_config.weight_block_size
            if issubclass(type(layer), BaseMoEExperts)
            and layer._quant_config is not None
            else None
        )
        if block_size is None and self.quant_config is not None:
            block_size = self.quant_config.weight_block_size
        if block_size is None:
            block_size = [128, 128]
        if type(block_size) not in (list, tuple) or len(block_size) != 2:
            raise ValueError(f"weight_block_size must have 2 values, got {block_size}")
        if any(type(value) is not int for value in block_size):
            raise TypeError(
                f"weight_block_size values must be integers, got {block_size}"
            )
        block_n, block_k = block_size
        if block_n <= 0 or block_k <= 0:
            raise ValueError(
                f"weight_block_size values must be positive, got {block_size}"
            )
        return [block_n, block_k]

    def _requant_block_to_runtime_fp8(
        self, weight: torch.Tensor, scale: torch.Tensor, block_size: List[int]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        runtime_dtype = _runtime_fp8_dtype(weight.device)
        if weight.dtype == runtime_dtype:
            return weight.contiguous(), scale.contiguous()

        block_n, block_k = block_size
        expected = (
            weight.shape[0],
            self._ceil_div(weight.shape[1], block_n),
            self._ceil_div(weight.shape[2], block_k),
        )
        if tuple(scale.shape) != expected:
            raise ValueError(
                f"MoE FP8 block scale shape must be {expected}, got "
                f"{tuple(scale.shape)}"
            )
        if (
            weight.dtype == torch.float8_e4m3fn
            and runtime_dtype == torch.float8_e4m3fnuz
        ):
            from rtp_llm.models_py.quant_methods.fp8 import _convert_e4m3fn_to_fnuz

            return _convert_e4m3fn_to_fnuz(weight, scale)
        raise TypeError(
            f"Unsupported MoE FP8 conversion from {weight.dtype} to {runtime_dtype}"
        )

    # ------------------------------------------------------------------ #
    # Weight allocation.
    # ------------------------------------------------------------------ #
    def create_weights(
        self,
        layer,
        num_experts: int,
        hidden_size: int,
        intermediate_size: int,
        params_dtype: torch.dtype,
        **kwargs,
    ):
        E, M_tp, H = num_experts, intermediate_size, hidden_size
        qf = layer._quant_family
        dt = torch.float8_e4m3fn
        BS = layer._FP8_BLOCK_SIZE
        block_n, block_k = self._weight_block_size(layer)

        if qf == "fp8_per_tensor":
            layer.w13 = nn.Parameter(
                torch.empty(E, 2 * M_tp, H, dtype=dt), requires_grad=False
            )
            layer.w2 = nn.Parameter(
                torch.empty(E, H, M_tp, dtype=dt), requires_grad=False
            )
            layer.register_buffer("_gate_scales", torch.zeros(E, dtype=torch.float32))
            layer.register_buffer("_up_scales", torch.zeros(E, dtype=torch.float32))
            layer.register_buffer("_down_scales", torch.zeros(E, dtype=torch.float32))
            layer.register_buffer("w13_scale", torch.zeros(E, dtype=torch.float32))
            layer.register_buffer("w2_scale", torch.zeros(E, dtype=torch.float32))
            if self._static_activation_metadata:
                # Preserve checkpoint calibration separately from dynamic runtime
                # activation quantization. Columns are gate/up/down, per physical
                # expert; placement and redundant replicas use normal dispatch.
                layer.register_buffer(
                    "checkpoint_input_scales", torch.zeros(E, 3, dtype=torch.float32)
                )
                for name in (
                    "w13_input_scale",
                    "w2_input_scale",
                    "w13_input_scale_inv",
                    "w2_input_scale_inv",
                ):
                    layer.register_buffer(name, torch.zeros((), dtype=torch.float32))

        elif qf == "fp8_per_channel":
            layer.w13 = nn.Parameter(
                torch.empty(E, 2 * M_tp, H, dtype=dt), requires_grad=False
            )
            layer.w2 = nn.Parameter(
                torch.empty(E, H, M_tp, dtype=dt), requires_grad=False
            )
            layer.register_buffer(
                "_gate_ch_scales", torch.zeros(E, M_tp, dtype=torch.float32)
            )
            layer.register_buffer(
                "_up_ch_scales", torch.zeros(E, M_tp, dtype=torch.float32)
            )
            layer.register_buffer(
                "_down_ch_scales", torch.zeros(E, H, dtype=torch.float32)
            )
            layer.register_buffer(
                "w13_scale", torch.zeros(E, 2 * M_tp, dtype=torch.float32)
            )
            layer.register_buffer("w2_scale", torch.zeros(E, H, dtype=torch.float32))

        elif qf == "fp8_per_block":
            layer.w13 = nn.Parameter(
                torch.empty(E, 2 * M_tp, H, dtype=dt), requires_grad=False
            )
            layer.w2 = nn.Parameter(
                torch.empty(E, H, M_tp, dtype=dt), requires_grad=False
            )
            if layer.moe_expert_tp_size > 1 and (
                M_tp % block_n != 0 or M_tp % block_k != 0
            ):
                raise ValueError(
                    f"MoE FP8 block scale TP shard requires block-aligned "
                    f"moe_intermediate per rank, got moe_inter_tp={M_tp}, "
                    f"block_n={block_n}, block_k={block_k}, "
                    f"tp_size={layer.moe_expert_tp_size}"
                )
            nb = self._ceil_div(M_tp, block_n)
            hb = self._ceil_div(H, block_k)
            h_nb = self._ceil_div(H, block_n)
            k_nb = self._ceil_div(M_tp, block_k)
            state = ensure_moe_quant_state(layer, Fp8MoEState)
            state.n_scale_blocks_per_proj = nb
            state.k_scale_blocks_per_proj = k_nb
            state.weight_block_size = [block_n, block_k]
            if [block_n, block_k] == [BS, BS]:
                layer.register_buffer(
                    "w13_scale",
                    torch.zeros(E, 2 * nb, hb, dtype=torch.float32),
                )
                layer.register_buffer(
                    "w2_scale",
                    torch.zeros(E, h_nb, k_nb, dtype=torch.float32),
                )
            else:
                # These names belong to the final runtime grids, including on
                # resident replay where no checkpoint scale will be read.
                layer.register_buffer("w13_scale", None)
                layer.register_buffer("w2_scale", None)
                state.source_grid_shapes = ((E, 2 * nb, hb), (E, h_nb, k_nb))

        elif qf in (
            "fp8_per_tensor_online",
            "fp8_per_channel_online",
            "fp8_per_block_online",
        ):
            # Staging buffers keep the checkpoint dtype until post-load quantization.
            layer.w13 = nn.Parameter(
                torch.empty(E, 2 * M_tp, H, dtype=params_dtype), requires_grad=False
            )
            layer.w2 = nn.Parameter(
                torch.empty(E, H, M_tp, dtype=params_dtype), requires_grad=False
            )
            if qf == "fp8_per_tensor_online":
                layer.register_buffer("w13_scale", torch.zeros(E, dtype=torch.float32))
                layer.register_buffer("w2_scale", torch.zeros(E, dtype=torch.float32))
            elif qf == "fp8_per_channel_online":
                layer.register_buffer(
                    "w13_scale", torch.zeros(E, 2 * M_tp, dtype=torch.float32)
                )
                layer.register_buffer(
                    "w2_scale", torch.zeros(E, H, dtype=torch.float32)
                )
            else:  # fp8_per_block_online
                hb = self._ceil_div(H, block_k)
                h_nb = self._ceil_div(H, block_n)
                k_nb = self._ceil_div(M_tp, block_k)
                # Online quantization runs once over the fused [up, gate]
                # matrix, unlike prequantized checkpoints' two scale grids.
                state = ensure_moe_quant_state(layer, Fp8MoEState)
                state.k_scale_blocks_per_proj = k_nb
                state.weight_block_size = [block_n, block_k]
                layer.register_buffer(
                    "w13_scale",
                    torch.zeros(
                        E, self._ceil_div(2 * M_tp, block_n), hb, dtype=torch.float32
                    ),
                )
                layer.register_buffer(
                    "w2_scale",
                    torch.zeros(E, h_nb, k_nb, dtype=torch.float32),
                )
        else:
            raise ValueError(f"Fp8MoEMethod does not support quant family {qf!r}")

    # ------------------------------------------------------------------ #
    # Streamed auxiliary-scale dispatch.
    # ------------------------------------------------------------------ #
    def dispatch_scale(self, layer, local_id, proj, param_name, tensor):
        qf = layer._quant_family

        if param_name == "input_scale":
            if not self._static_activation_metadata or qf != "fp8_per_tensor":
                raise RuntimeError(
                    "Static-activation FP8 MoE input_scale requires a static "
                    "FP8_PER_TENSOR_COMPRESSED checkpoint configuration"
                )
            if not tensor.is_floating_point():
                raise TypeError("FP8 MoE input_scale must be floating point")
            if tensor.numel() != 1:
                raise ValueError("FP8 MoE input_scale must contain one value")
            if proj not in ("gate_proj", "up_proj", "down_proj"):
                return False
            column = ("gate_proj", "up_proj", "down_proj").index(proj)
            layer.checkpoint_input_scales[local_id, column].copy_(
                tensor.float().reshape(())
            )
            return True

        # Online families consume floating-point weights and must not receive
        # prequantized checkpoint scales.
        if param_name in ("weight_scale", "weight_scale_inv") and qf in (
            "fp8_per_tensor_online",
            "fp8_per_channel_online",
            "fp8_per_block_online",
        ):
            raise RuntimeError(
                f"[Fp8MoEMethod] Got {param_name!r} for proj={proj!r} while in "
                f"online quant family {qf!r}; use the matching prequantized "
                "FP8 quantization method for this checkpoint"
            )

        if param_name in ("weight_scale", "weight_scale_inv"):
            if not tensor.is_floating_point():
                raise TypeError(
                    f"FP8 MoE {param_name} must be floating point, got "
                    f"{tensor.dtype}"
                )

        if param_name == "weight_scale" and qf == "fp8_per_tensor":
            if tensor.numel() != 1:
                raise ValueError(
                    f"FP8 MoE per-tensor scale must contain one value, got "
                    f"shape {tuple(tensor.shape)}"
                )
            scale = tensor.float().reshape(())
            if proj == "gate_proj":
                layer._gate_scales.data[local_id].copy_(scale)
            elif proj == "up_proj":
                layer._up_scales.data[local_id].copy_(scale)
            elif proj == "down_proj":
                layer._down_scales.data[local_id].copy_(scale)
            else:
                return False
            return True

        elif param_name == "weight_scale" and qf == "fp8_per_channel":
            self._copy_per_channel_scale(layer, local_id, proj, tensor)
            return True

        elif param_name == "weight_scale_inv" and qf == "fp8_per_block":
            self._copy_block_scale(layer, local_id, proj, tensor)
            return True
        return False

    def _copy_per_channel_scale(self, layer, expert_id, proj, tensor):
        # Checkpoints commonly store channel scales as [N], [N, 1], or [1, N].
        # Flattening preserves the valid single-channel case instead of turning
        # it into a scalar as squeeze() would.
        scale = tensor.float().reshape(-1)
        if proj == "gate_proj":
            if scale.dim() != 1 or scale.shape[0] != layer.moe_inter:
                raise ValueError(
                    f"gate_proj per-channel scale must have shape "
                    f"({layer.moe_inter},), got {tuple(scale.shape)}"
                )
            start = layer.moe_expert_tp_rank * layer.moe_inter_tp
            layer._gate_ch_scales.data[expert_id].copy_(
                scale.narrow(0, start, layer.moe_inter_tp)
            )
        elif proj == "up_proj":
            if scale.dim() != 1 or scale.shape[0] != layer.moe_inter:
                raise ValueError(
                    f"up_proj per-channel scale must have shape "
                    f"({layer.moe_inter},), got {tuple(scale.shape)}"
                )
            start = layer.moe_expert_tp_rank * layer.moe_inter_tp
            layer._up_ch_scales.data[expert_id].copy_(
                scale.narrow(0, start, layer.moe_inter_tp)
            )
        elif proj == "down_proj":
            if scale.dim() != 1 or scale.shape[0] != layer.hidden_size:
                raise ValueError(
                    f"down_proj per-channel scale must have shape "
                    f"({layer.hidden_size},), got {tuple(scale.shape)}"
                )
            layer._down_ch_scales.data[expert_id].copy_(scale)

    @staticmethod
    def block_checkpoint_scales(layer):
        state = ensure_moe_quant_state(layer, Fp8MoEState)
        if state.source_grid_shapes is None:
            return layer.w13_scale, layer.w2_scale
        # Source-only: keep these off the accelerator during module migration,
        # and allocate nothing for a warm owner that attaches the final grids.
        if state.source_grids is None:
            state.source_grids = tuple(
                torch.zeros(shape, dtype=torch.float32, device="cpu")
                for shape in state.source_grid_shapes
            )
        return state.source_grids

    def _copy_block_scale(self, layer, expert_id, proj, tensor):
        state = ensure_moe_quant_state(layer, Fp8MoEState)
        block_n, block_k = (
            state.weight_block_size
            if state.weight_block_size is not None
            else [layer._FP8_BLOCK_SIZE, layer._FP8_BLOCK_SIZE]
        )
        nb = state.n_scale_blocks_per_proj
        shard_start = layer.moe_expert_tp_rank * layer.moe_inter_tp
        if proj in ("gate_proj", "up_proj"):
            if layer.moe_expert_tp_size > 1:
                self._check_block_aligned(
                    shard_start,
                    layer.moe_inter_tp,
                    block_n,
                    f"MoE FP8 block scale {proj} TP shard",
                )
            start_block = shard_start // block_n
            expected = (
                self._ceil_div(layer.moe_inter, block_n),
                self._ceil_div(layer.hidden_size, block_k),
            )
            if tuple(tensor.shape) != expected:
                raise ValueError(
                    f"{proj} block scale must have shape {expected}, got "
                    f"{tuple(tensor.shape)}"
                )
            sliced = tensor.narrow(0, start_block, nb).contiguous()
            row_start = nb if proj == "gate_proj" else 0
            w13_scale, _ = self.block_checkpoint_scales(layer)
            w13_scale[expert_id, row_start : row_start + nb].copy_(sliced)
        elif proj == "down_proj":
            if layer.moe_expert_tp_size > 1:
                self._check_block_aligned(
                    shard_start,
                    layer.moe_inter_tp,
                    block_k,
                    "MoE FP8 block scale down_proj TP shard",
                )
            start_block = shard_start // block_k
            k_nb = (
                state.k_scale_blocks_per_proj
                if state.k_scale_blocks_per_proj is not None
                else nb
            )
            expected = (
                self._ceil_div(layer.hidden_size, block_n),
                self._ceil_div(layer.moe_inter, block_k),
            )
            if tuple(tensor.shape) != expected:
                raise ValueError(
                    f"down_proj block scale must have shape {expected}, got "
                    f"{tuple(tensor.shape)}"
                )
            sliced = tensor.narrow(1, start_block, k_nb).contiguous()
            _, w2_scale = self.block_checkpoint_scales(layer)
            w2_scale[expert_id].copy_(sliced)

    @staticmethod
    def _check_block_aligned(start: int, size: int, block: int, what: str):
        if start % block != 0 or size % block != 0:
            raise ValueError(
                f"{what} requires block-aligned shard boundaries, got "
                f"start={start}, size={size}, block={block}. Non-aligned "
                f"FP8 block scales would overlap checkpoint blocks and cannot "
                f"be copied safely without requantization."
            )

    # ------------------------------------------------------------------ #
    # Post-load scale fusion and online quantization.
    # ------------------------------------------------------------------ #
    @staticmethod
    def _validate_positive_finite_scales(scales, description: str) -> None:
        """Validate a completed scale set with one host synchronization.

        Streamed FST tensors already reside on the accelerator. Converting the
        result of a reduction to ``bool`` for every expert scale serializes the
        loading stream thousands of times on large MoE checkpoints. Keep the
        cheap dtype/shape checks in ``dispatch_scale`` and aggregate value
        validation once after the layer's scale buffers are complete.
        """
        checks = [torch.isfinite(scale).all() & (scale > 0).all() for scale in scales]
        if checks and not bool(torch.stack(checks).all()):
            raise ValueError(
                f"MoE FP8 {description} scales must be finite and positive"
            )

    def process_weights_after_loading(self, layer):
        qf = layer._quant_family
        if self._static_activation_metadata:
            self._validate_positive_finite_scales(
                (layer.checkpoint_input_scales,), "checkpoint activation"
            )
            # Match main Fp8PerTensorCompressedWeight._postprocess: aggregate
            # selected expert calibration by max, retain both scale directions.
            # Public CUDA MoE still dynamically quantizes activations per token;
            # these metadata must NOT be forwarded as fixed a1_scale/a2_scale.
            layer.w13_input_scale.copy_(layer.checkpoint_input_scales[:, :2].amax())
            layer.w2_input_scale.copy_(layer.checkpoint_input_scales[:, 2].amax())
            layer.w13_input_scale_inv.copy_(layer.w13_input_scale.reciprocal())
            layer.w2_input_scale_inv.copy_(layer.w2_input_scale.reciprocal())
            self._validate_positive_finite_scales(
                (layer.w13_input_scale_inv, layer.w2_input_scale_inv),
                "checkpoint activation reciprocal",
            )
            logger.info(
                "FP8 MoE retains checkpoint activation calibration metadata; "
                "public CUDA per-tensor MoE uses dynamic per-token activations "
                "as in OldLoader (not fixed-scale execution)."
            )
        if qf == "fp8_per_tensor":
            self._validate_positive_finite_scales(
                (layer._up_scales, layer._gate_scales, layer._down_scales),
                "per-tensor",
            )
            self._fuse_per_tensor(layer)
        elif qf == "fp8_per_channel":
            self._validate_positive_finite_scales(
                (
                    layer._up_ch_scales,
                    layer._gate_ch_scales,
                    layer._down_ch_scales,
                ),
                "per-channel",
            )
            self._fuse_per_channel(layer)
        elif qf == "fp8_per_tensor_online":
            self._online_per_tensor(layer)
        elif qf == "fp8_per_channel_online":
            self._online_per_channel(layer)
        elif qf == "fp8_per_block_online":
            if self._should_use_direct_ue8m0_online_block(layer):
                self._online_per_block_ue8m0(layer)
            else:
                self._online_per_block(layer)
                self._validate_positive_finite_scales(
                    (layer.w13_scale, layer.w2_scale), "per-block"
                )
                self._requant_per_block_if_needed(layer)
        elif qf == "fp8_per_block":
            self._validate_positive_finite_scales(
                self.block_checkpoint_scales(layer), "per-block"
            )
            self._requant_per_block_if_needed(layer)

    def _fuse_per_tensor(self, layer):
        M_tp = layer.moe_inter_tp
        up_scales = layer._up_scales
        gate_scales = layer._gate_scales
        down_scales = layer._down_scales
        fused_scales = torch.maximum(up_scales, gate_scales)

        for e in range(layer.num_local_experts):
            up_ratio = up_scales[e] / fused_scales[e]
            gate_ratio = gate_scales[e] / fused_scales[e]
            up_half = layer.w13.data[e, :M_tp].to(torch.float16) * up_ratio
            gate_half = layer.w13.data[e, M_tp:].to(torch.float16) * gate_ratio
            layer.w13.data[e, :M_tp].copy_(up_half.to(layer.w13.dtype))
            layer.w13.data[e, M_tp:].copy_(gate_half.to(layer.w13.dtype))

        layer.w13_scale.copy_(fused_scales)
        layer.w2_scale.copy_(down_scales)

        layer.w13.data, layer.w13_scale.data = _requant_per_tensor_to_runtime_fp8(
            layer.w13.data, layer.w13_scale
        )
        layer.w2.data, layer.w2_scale.data = _requant_per_tensor_to_runtime_fp8(
            layer.w2.data, layer.w2_scale
        )

        del layer._gate_scales
        del layer._up_scales
        del layer._down_scales

    def _fuse_per_channel(self, layer):
        for e in range(layer.num_local_experts):
            layer.w13_scale.data[e, : layer.moe_inter_tp] = layer._up_ch_scales[e]
            layer.w13_scale.data[e, layer.moe_inter_tp :] = layer._gate_ch_scales[e]
            layer.w2_scale.data[e] = layer._down_ch_scales[e]
        layer.w13.data, layer.w13_scale.data = _requant_per_channel_to_runtime_fp8(
            layer.w13.data, layer.w13_scale
        )
        layer.w2.data, layer.w2_scale.data = _requant_per_channel_to_runtime_fp8(
            layer.w2.data, layer.w2_scale
        )
        del layer._gate_ch_scales
        del layer._up_ch_scales
        del layer._down_ch_scales

    def _online_per_tensor(self, layer):
        state = ensure_moe_quant_state(layer, Fp8MoEState)
        if state.cpu_weight_prepared:
            layer.w13.data, layer.w13_scale.data = _requant_per_tensor_to_runtime_fp8(
                layer.w13.data, layer.w13_scale.data
            )
            layer.w2.data, layer.w2_scale.data = _requant_per_tensor_to_runtime_fp8(
                layer.w2.data, layer.w2_scale.data
            )
            state.cpu_weight_prepared = False
            return
        E = layer.num_local_experts
        device = layer.w13.data.device
        runtime_dtype = _runtime_fp8_dtype(device)
        new_w13 = torch.empty_like(layer.w13.data, dtype=runtime_dtype)
        new_w2 = torch.empty_like(layer.w2.data, dtype=runtime_dtype)
        from rtp_llm.models_py.quant_methods.fp8 import _resolve_per_tensor_quant

        quant = _resolve_per_tensor_quant()

        for e in range(E):
            qw, sc = quant(layer.w13.data[e].contiguous())
            new_w13[e].copy_(qw)
            layer.w13_scale[e] = sc.view(-1)[0]

            qw, sc = quant(layer.w2.data[e].contiguous())
            new_w2[e].copy_(qw)
            layer.w2_scale[e] = sc.view(-1)[0]

        layer.w13 = nn.Parameter(new_w13.to(device), requires_grad=False)
        layer.w2 = nn.Parameter(new_w2.to(device), requires_grad=False)

    def prepare_weights_on_cpu(self, layer):
        state = ensure_moe_quant_state(layer, Fp8MoEState)
        if (
            layer._quant_family != "fp8_per_tensor_online"
            or state.cpu_weight_prepared
        ):
            return
        from rtp_llm.models_py.quant_methods.fp8_cpu import (
            quantize_weight_per_tensor_cpu,
        )

        # Prepare both planes before installing either; a CPU preparation error
        # must not leave a mixed BF16/FP8 expert module.
        prepared = {}
        for name in ("w13", "w2"):
            source = layer.get_parameter(name).data
            weight = torch.empty_like(source, dtype=torch.float8_e4m3fn)
            scales = torch.empty(
                layer.num_local_experts, dtype=torch.float32, device=source.device
            )
            for expert in range(layer.num_local_experts):
                quantized, scale = quantize_weight_per_tensor_cpu(source[expert])
                weight[expert].copy_(quantized)
                scales[expert] = scale
            prepared[name] = (weight, scales)
        for name, (weight, scales) in prepared.items():
            layer.get_parameter(name).data = weight
            layer.get_buffer(name + "_scale").data = scales
        state.cpu_weight_prepared = True

    def _online_per_channel(self, layer):
        E = layer.num_local_experts
        device = layer.w13.data.device
        runtime_dtype = _runtime_fp8_dtype(device)
        new_w13 = torch.empty_like(layer.w13.data, dtype=runtime_dtype)
        new_w2 = torch.empty_like(layer.w2.data, dtype=runtime_dtype)
        fp8_max = float(torch.finfo(runtime_dtype).max)
        min_scale = _fp8_min_scale(fp8_max)

        for e in range(E):
            w13_e = layer.w13.data[e].float()
            row_max = w13_e.abs().amax(dim=1)
            row_scale = (row_max / fp8_max).clamp_min(min_scale)
            new_w13[e] = (w13_e / row_scale.unsqueeze(1)).to(runtime_dtype)
            layer.w13_scale.data[e] = row_scale

            w2_e = layer.w2.data[e].float()
            row_max = w2_e.abs().amax(dim=1)
            row_scale = (row_max / fp8_max).clamp_min(min_scale)
            new_w2[e] = (w2_e / row_scale.unsqueeze(1)).to(runtime_dtype)
            layer.w2_scale.data[e] = row_scale

        layer.w13 = nn.Parameter(new_w13.to(device), requires_grad=False)
        layer.w2 = nn.Parameter(new_w2.to(device), requires_grad=False)

    @staticmethod
    def _skip_ue8m0_repack_for_layer(layer) -> bool:
        try:
            moe_config = layer._moe_config
        except AttributeError:
            return False
        if moe_config is None:
            return False
        try:
            moe_strategy = moe_config.moe_strategy
        except AttributeError:
            return False
        if moe_strategy is None:
            return False
        from rtp_llm.config.mega_moe import is_fp4_mega_moe_strategy

        return is_fp4_mega_moe_strategy(moe_strategy)

    @staticmethod
    def _should_use_direct_ue8m0_online_block(layer) -> bool:
        if torch.version.hip is not None:
            return False
        if Fp8MoEMethod._skip_ue8m0_repack_for_layer(layer):
            return False
        from rtp_llm.models_py.quant_methods import fp8 as fp8_linear

        return bool(fp8_linear.is_deep_gemm_e8m0_used(layer.w13.device))

    @staticmethod
    def _quant_experts_ue8m0_packed(
        weight_3d: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from rtp_llm.models_py.quant_methods import fp8 as fp8_linear

        num_experts = weight_3d.shape[0]
        out_w = torch.empty_like(weight_3d, dtype=torch.float8_e4m3fn)
        out_s = None
        for expert_id in range(num_experts):
            qw, qs = fp8_linear.quant_weight_ue8m0_packed(
                weight_3d[expert_id].contiguous()
            )
            out_w[expert_id].copy_(qw)
            if out_s is None:
                mn, k_packed = qs.shape
                aligned_mn = (
                    max(qs.stride(-1), (mn + 3) // 4 * 4)
                    if qs.stride(-2) == 1
                    else (mn + 3) // 4 * 4
                )
                storage = torch.zeros(
                    (num_experts, k_packed, aligned_mn),
                    dtype=qs.dtype,
                    device=qs.device,
                )
                out_s = storage.transpose(1, 2)[:, :mn, :]
            out_s[expert_id].copy_(qs)
        if out_s is None:
            raise ValueError("Cannot quantize zero local experts to UE8M0")
        return out_w, out_s

    def _online_per_block_ue8m0(self, layer):
        BS = layer._FP8_BLOCK_SIZE
        block_size = self._weight_block_size(layer)
        if block_size != [BS, BS]:
            raise ValueError(
                f"fp8_per_block_online MoE only supports [{BS}, {BS}] "
                f"runtime block size, got {block_size}"
            )
        state = ensure_moe_quant_state(layer, Fp8MoEState)
        state.gate_first = False
        new_w13, new_w13_scale = self._quant_experts_ue8m0_packed(layer.w13.data)
        new_w2, new_w2_scale = self._quant_experts_ue8m0_packed(layer.w2.data)
        layer.w13 = nn.Parameter(new_w13.contiguous(), requires_grad=False)
        layer.w2 = nn.Parameter(new_w2.contiguous(), requires_grad=False)
        # Preserve packed MN-major/TMA-aligned stride(-2) == 1 without calling
        # .contiguous(), matching _requant_block_scales_to_ue8m0_if_needed.
        layer.w13_scale = new_w13_scale
        layer.w2_scale = new_w2_scale
        logger.info(
            "[Fp8MoEMethod] directly quantized online MoE fp8 block weights to UE8M0: "
            "w13=%s w13_scale=%s/%s w2=%s w2_scale=%s/%s",
            tuple(layer.w13.shape),
            layer.w13_scale.dtype,
            tuple(layer.w13_scale.shape),
            tuple(layer.w2.shape),
            layer.w2_scale.dtype,
            tuple(layer.w2_scale.shape),
        )

    def _online_per_block(self, layer):
        BS = layer._FP8_BLOCK_SIZE
        block_size = self._weight_block_size(layer)
        if block_size != [BS, BS]:
            raise ValueError(
                f"fp8_per_block_online MoE only supports [{BS}, {BS}] "
                f"runtime block size, got {block_size}"
            )
        from rtp_llm.models_py.quant_methods.fp8 import per_block_quant_like_legacy

        # A tile may straddle the up/gate boundary. For ROCm quantize in
        # executor order before computing scales; a later swap would not
        # preserve that tile. CUDA already consumes the staging order.
        state = ensure_moe_quant_state(layer, Fp8MoEState)
        state.gate_first = (
            torch.version.hip is not None and layer.w13.device.type == "cuda"
        )
        # The quantizer emits FN codes even on FNUZ devices. Preserve the codes
        # until _requant_per_block_if_needed converts both weights and scales.
        new_w13 = torch.empty_like(layer.w13.data, dtype=torch.float8_e4m3fn)
        new_w2 = torch.empty_like(layer.w2.data, dtype=torch.float8_e4m3fn)
        for expert_id in range(layer.num_local_experts):
            w13 = layer.w13.data[expert_id]
            if state.gate_first:
                up, gate = w13.chunk(2, dim=0)
                w13 = torch.cat((gate, up))
            weight, scale = per_block_quant_like_legacy(w13.contiguous(), BS)
            new_w13[expert_id].copy_(weight)
            layer.w13_scale[expert_id].copy_(scale)
            weight, scale = per_block_quant_like_legacy(
                layer.w2.data[expert_id].contiguous(), BS
            )
            new_w2[expert_id].copy_(weight)
            layer.w2_scale[expert_id].copy_(scale)

        layer.w13 = nn.Parameter(new_w13.contiguous(), requires_grad=False)
        layer.w2 = nn.Parameter(new_w2.contiguous(), requires_grad=False)

    def _requant_per_block_if_needed(self, layer):
        state = ensure_moe_quant_state(layer, Fp8MoEState)
        block_size = (
            state.weight_block_size
            if state.weight_block_size is not None
            else [layer._FP8_BLOCK_SIZE, layer._FP8_BLOCK_SIZE]
        )
        from rtp_llm.models_py.quant_methods.fp8 import (
            _resolve_requant_weight_ue8m0,
            is_deep_gemm_e8m0_used,
            per_block_quant_like_legacy,
        )

        # Prequantized gate/up grids restart at their boundary; online
        # quantization already tiled the fused matrix in execution order.
        partial_join = (
            layer._quant_family == "fp8_per_block"
            and layer.moe_inter_tp % block_size[0] != 0
        )
        if list(block_size) == [layer._FP8_BLOCK_SIZE] * 2 and not partial_join:
            runtime_dtype = _runtime_fp8_dtype(layer.w13.device)
            if layer.w13.dtype != runtime_dtype or layer.w2.dtype != runtime_dtype:
                layer.w13.data, layer.w13_scale = self._requant_block_to_runtime_fp8(
                    layer.w13.data.contiguous(),
                    layer.w13_scale.to(
                        layer.w13.device, non_blocking=True
                    ).contiguous(),
                    list(block_size),
                )
                layer.w2.data, layer.w2_scale = self._requant_block_to_runtime_fp8(
                    layer.w2.data.contiguous(),
                    layer.w2_scale.to(layer.w2.device, non_blocking=True).contiguous(),
                    list(block_size),
                )
                logger.info(
                    "[Fp8MoEMethod] requantized MoE fp8 block weights to runtime dtype: "
                    "dtype=%s w13=%s w13_scale=%s w2=%s w2_scale=%s",
                    runtime_dtype,
                    tuple(layer.w13.shape),
                    tuple(layer.w13_scale.shape),
                    tuple(layer.w2.shape),
                    tuple(layer.w2_scale.shape),
                )

            self._requant_block_scales_to_ue8m0_if_needed(
                layer, is_deep_gemm_e8m0_used, _resolve_requant_weight_ue8m0
            )
            return

        def dequantize(weight, weight_scale):
            block_n, block_k = block_size
            expanded = weight_scale.float().repeat_interleave(block_n, dim=0)
            expanded = expanded.repeat_interleave(block_k, dim=1)
            return (
                weight.float() * expanded[: weight.shape[0], : weight.shape[1]]
            ).to(torch.bfloat16)

        def requantize(weight_dequant):
            quantized, scale = per_block_quant_like_legacy(
                weight_dequant, layer._FP8_BLOCK_SIZE
            )
            quantized, scale = self._requant_block_to_runtime_fp8(
                quantized.unsqueeze(0), scale.unsqueeze(0), [layer._FP8_BLOCK_SIZE] * 2
            )
            return quantized.squeeze(0), scale.squeeze(0)

        src_w13_scale, src_w2_scale = self.block_checkpoint_scales(layer)
        if src_w13_scale.is_meta or src_w2_scale.is_meta:
            raise RuntimeError(
                "FP8 MoE custom block source scales must be materialized before "
                "post-load requantization"
            )
        new_w13_scale = []
        new_w2_scale = []
        device = layer.w13.device
        runtime_dtype = _runtime_fp8_dtype(device)
        new_w13 = torch.empty_like(layer.w13.data, dtype=runtime_dtype)
        new_w2 = torch.empty_like(layer.w2.data, dtype=runtime_dtype)
        state.gate_first = torch.version.hip is not None and device.type == "cuda"
        for e in range(layer.num_local_experts):
            # The source grids restart at each projection, even if the last
            # source tile of 'up' is partial. Quantize the joined matrix in
            # executor order: a final 128-row tile may span that same boundary.
            fused = torch.empty_like(layer.w13[e], dtype=torch.bfloat16)
            destinations = fused.chunk(2)
            for i, (source, grid) in enumerate(
                zip(layer.w13[e].chunk(2), src_w13_scale[e].chunk(2))
            ):
                destinations[1 - i if state.gate_first else i].copy_(
                    dequantize(source, grid.to(device, non_blocking=True))
                )
            del destinations
            w, s = requantize(fused)
            del fused
            if w.dtype != runtime_dtype:
                raise TypeError(
                    f"MoE FP8 block quantizer returned {w.dtype}, expected "
                    f"runtime dtype {runtime_dtype}"
                )
            new_w13[e].copy_(w)
            new_w13_scale.append(s)
            del w
            w, s = requantize(
                dequantize(layer.w2[e], src_w2_scale[e].to(device, non_blocking=True))
            )
            if w.dtype != runtime_dtype:
                raise TypeError(
                    f"MoE FP8 block quantizer returned {w.dtype}, expected "
                    f"runtime dtype {runtime_dtype}"
                )
            new_w2[e].copy_(w)
            new_w2_scale.append(s)
            del w

        layer.w13 = nn.Parameter(new_w13.contiguous(), requires_grad=False)
        layer.w2 = nn.Parameter(new_w2.contiguous(), requires_grad=False)
        layer.w13_scale = torch.stack(new_w13_scale, dim=0).contiguous()
        layer.w2_scale = torch.stack(new_w2_scale, dim=0).contiguous()
        state.source_grids = None
        logger.info(
            "[Fp8MoEMethod] requantized MoE fp8 block scales from %s to [128, 128]: "
            "w13=%s w13_scale=%s w2=%s w2_scale=%s",
            block_size,
            tuple(layer.w13.shape),
            tuple(layer.w13_scale.shape),
            tuple(layer.w2.shape),
            tuple(layer.w2_scale.shape),
        )
        self._requant_block_scales_to_ue8m0_if_needed(
            layer, is_deep_gemm_e8m0_used, _resolve_requant_weight_ue8m0
        )

    @staticmethod
    def _requant_block_scales_to_ue8m0_if_needed(
        layer, is_ue8m0_used, resolve_requant
    ) -> None:
        if Fp8MoEMethod._skip_ue8m0_repack_for_layer(layer):
            return
        if not is_ue8m0_used(layer.w13.device):
            return

        requant_weight_ue8m0 = resolve_requant()
        layer.w13.data, layer.w13_scale = requant_weight_ue8m0(
            layer.w13.data.contiguous(),
            layer.w13_scale.to(layer.w13.device, non_blocking=True).contiguous(),
        )
        layer.w2.data, layer.w2_scale = requant_weight_ue8m0(
            layer.w2.data.contiguous(),
            layer.w2_scale.to(layer.w2.device, non_blocking=True).contiguous(),
        )
        logger.info(
            "[Fp8MoEMethod] requantized MoE fp8 block scales to UE8M0: "
            "w13=%s w13_scale=%s/%s w2=%s w2_scale=%s/%s",
            tuple(layer.w13.shape),
            layer.w13_scale.dtype,
            tuple(layer.w13_scale.shape),
            tuple(layer.w2.shape),
            layer.w2_scale.dtype,
            tuple(layer.w2_scale.shape),
        )

    # ------------------------------------------------------------------ #
    # Add runtime scales to the fused-MoE weight view.
    # ------------------------------------------------------------------ #
    def add_weight_tensors(self, layer, weights_dict: Dict[str, Any]) -> None:
        from rtp_llm.utils.model_weight import W

        weights_dict[W.moe_s1] = layer.w13_scale
        weights_dict[W.moe_s2] = layer.w2_scale
        if self._static_activation_metadata:
            weights_dict[W.moe_w1_input_s] = layer.w13_input_scale_inv
            weights_dict[W.moe_w1_input_sr] = layer.w13_input_scale
            weights_dict[W.moe_w2_input_s] = layer.w2_input_scale_inv
            weights_dict[W.moe_w2_input_sr] = layer.w2_input_scale
            weights_dict["fp8_checkpoint_input_scales"] = layer.checkpoint_input_scales

    def eplb_aux_weight_names(self):
        if not self._static_activation_metadata:
            return ()
        from rtp_llm.utils.model_weight import W

        return (
            W.moe_w1_input_s,
            W.moe_w1_input_sr,
            W.moe_w2_input_s,
            W.moe_w2_input_sr,
            "fp8_checkpoint_input_scales",
        )
