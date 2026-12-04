import importlib
from typing import Any, Dict, Optional, Tuple

import torch
from torch import nn

from rtp_llm.device.architecture import is_gfx950
from rtp_llm.models_py.kernels.cuda.fp8_quant import (
    create_per_token_group_quant_fp8_output_scale,
    quant_weight_ue8m0_packed,
    requant_weight_ue8m0,
    require_cuda_fp8_quant_helpers,
    scaled_fp8_per_tensor_quant,
    scaled_fp8_per_token_quant,
    sgl_per_token_group_quant_fp8,
)
from rtp_llm.models_py.quant_methods.base import (
    QuantizeMethodBase,
    register_quant_method,
)
from rtp_llm.models_py.quant_methods.startup_lora import FloatingStartupLoRA
from rtp_llm.models_py.quant_methods.state import (
    Fp8LinearState,
    ensure_linear_quant_state,
)


def _convert_e4m3fn_to_fnuz(
    weight: torch.Tensor, scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Match the legacy ROCm loader's lossless FP8 format conversion.

    For an identical bit pattern, e4m3fnuz represents half the e4m3fn value,
    so the scale must be doubled.  The e4m3fn negative-zero pattern (-128)
    represents NaN in e4m3fnuz and is normalized to zero before the bitcast.
    """
    bits = weight.contiguous().view(torch.int8)
    bits[bits == -128] = 0
    return bits.view(torch.float8_e4m3fnuz), scale.float() * 2.0


def _runtime_fp8_dtype(device: Optional[torch.device] = None) -> torch.dtype:
    if torch.version.hip is None:
        return torch.float8_e4m3fn
    if device is not None:
        target = torch.device(device)
        if target.type != "cuda":
            raise ValueError(f"ROCm FP8 runtime requires a CUDA device, got {target}")
        try:
            index = (
                torch.cuda.current_device() if target.index is None else target.index
            )
            properties = torch.cuda.get_device_properties(index)
        except (AssertionError, RuntimeError, ValueError) as error:
            raise RuntimeError(
                f"Unable to query ROCm FP8 dtype for {target}: {error}"
            ) from error
        try:
            gcn_arch = properties.gcnArchName
        except AttributeError:
            gcn_arch = ""
        return torch.float8_e4m3fn if "gfx950" in gcn_arch else torch.float8_e4m3fnuz

    return torch.float8_e4m3fn if is_gfx950() else torch.float8_e4m3fnuz


def _requant_per_tensor_to_runtime_fp8(
    weight: torch.Tensor, scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    if scale.numel() != 1:
        raise ValueError(f"FP8 per-tensor scale must be scalar, got {scale.shape}")
    scale_value = float(scale.float().reshape(-1)[0].item())
    if not torch.isfinite(scale.float()).all() or scale_value <= 0:
        raise ValueError(
            f"FP8 per-tensor scale must be finite and positive: {scale_value}"
        )
    runtime_dtype = _runtime_fp8_dtype(weight.device)
    if weight.dtype == runtime_dtype:
        return weight.contiguous(), scale.view(1).contiguous()
    if weight.dtype == torch.float8_e4m3fn and runtime_dtype == torch.float8_e4m3fnuz:
        converted, converted_scale = _convert_e4m3fn_to_fnuz(weight, scale)
        return converted.contiguous(), converted_scale.view(1).contiguous()

    raise TypeError(
        f"Unsupported FP8 weight conversion from {weight.dtype} to {runtime_dtype}"
    )


def _requant_per_channel_to_runtime_fp8(
    weight: torch.Tensor, scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    runtime_dtype = _runtime_fp8_dtype(weight.device)
    scale_rows = scale.float().view(-1, 1)
    if scale_rows.shape[0] != weight.shape[0]:
        raise ValueError(
            f"FP8 per-channel scale/weight mismatch: "
            f"weight={tuple(weight.shape)} scale={tuple(scale.shape)}"
        )
    if not torch.isfinite(scale_rows).all() or bool((scale_rows <= 0).any()):
        raise ValueError("FP8 per-channel scales must be finite and positive")
    if weight.dtype == runtime_dtype:
        return weight.contiguous(), scale_rows.contiguous()

    if weight.dtype == torch.float8_e4m3fn and runtime_dtype == torch.float8_e4m3fnuz:
        converted, converted_scale = _convert_e4m3fn_to_fnuz(weight, scale_rows)
        return converted.contiguous(), converted_scale.contiguous()

    raise TypeError(
        f"Unsupported FP8 weight conversion from {weight.dtype} to {runtime_dtype}"
    )


def _is_hip_runtime() -> bool:
    return torch.version.hip is not None


_CUDA_SCALED_MM = "cuda_scaled_mm"
_ROCM_SCALED_MM = "rocm_scaled_mm"
_ROCM_AITER_PTPC = "rocm_aiter_ptpc"
_ROCM_HIPBLASLT_PTPC = "rocm_hipblaslt_ptpc"
_ROCM_AITER_BLOCK = "rocm_aiter_block"
_CUDA_DEEP_GEMM = "cuda_deep_gemm"


def _device_index(device: torch.device) -> int:
    return torch.cuda.current_device() if device.index is None else device.index


def _device_arch(device: torch.device) -> tuple[tuple[int, int], str]:
    try:
        index = _device_index(device)
        capability = torch.cuda.get_device_capability(index)
        properties = torch.cuda.get_device_properties(index)
    except (AssertionError, RuntimeError, ValueError) as error:
        raise RuntimeError(f"Unable to query FP8 capability for {device}: {error}")
    try:
        gcn_arch = properties.gcnArchName
    except AttributeError:
        gcn_arch = ""
    return capability, gcn_arch


_AITER_SYMBOL_ACCESSORS = {
    "hipb_create_extension": lambda mod: mod.hipb_create_extension,
    "hipb_mm": lambda mod: mod.hipb_mm,
    "gemm_a8w8_bpreshuffle": lambda mod: mod.gemm_a8w8_bpreshuffle,
    "gemm_a8w8_blockscale_bpreshuffle": lambda mod: mod.gemm_a8w8_blockscale_bpreshuffle,
}


def _has_torch_scaled_mm() -> bool:
    try:
        torch._scaled_mm
    except AttributeError:
        return False
    return True


def _aiter_has_symbol(symbol: str) -> bool:
    try:
        import aiter
    except (ImportError, OSError, RuntimeError, AttributeError):
        return False
    try:
        if symbol in _AITER_SYMBOL_ACCESSORS:
            value = _AITER_SYMBOL_ACCESSORS[symbol](aiter)
        else:
            mod_vars = vars(aiter)
            if symbol in mod_vars:
                value = mod_vars[symbol]
            elif "__getattr__" in mod_vars:
                value = mod_vars["__getattr__"](symbol)
            else:
                return False
    except AttributeError:
        return False
    return callable(value)


def _use_rocm_swizzle_a(hw_kernel_config: object) -> bool:
    if hw_kernel_config is None:
        return False
    value = hw_kernel_config.use_swizzleA
    if type(value) is not bool:
        raise TypeError("hw_kernel_config.use_swizzleA must be a bool")
    return value


def _rocm_cktile_ptpc_available() -> bool:
    try:
        from aiter.ops.gemm_op_a8w8 import gemm_a8w8_bpreshuffle_cktile
    except (ImportError, OSError, RuntimeError, AttributeError):
        return False
    return callable(gemm_a8w8_bpreshuffle_cktile)


def _rocm_ptpc_executor_available(symbol: str) -> bool:
    try:
        module = importlib.import_module(
            "rtp_llm.models_py.modules.factory.linear.impl.rocm.fp8_ptpc_linear"
        )
    except (ImportError, OSError, RuntimeError, AttributeError):
        return False
    mod_vars = vars(module)
    return symbol in mod_vars and callable(mod_vars[symbol])


def _rocm_quant_helpers_available(*symbols: str) -> bool:
    try:
        module = importlib.import_module("rtp_llm.models_py.kernels.rocm.fp8_kernel")
    except (ImportError, OSError, RuntimeError, AttributeError):
        return False
    mod_vars = vars(module)
    return all(symbol in mod_vars and callable(mod_vars[symbol]) for symbol in symbols)


def _select_fp8_runtime_backend(
    device: torch.device,
    quant_kind: str,
    hw_kernel_config: object = None,
) -> str:
    """Resolve an executable FP8 backend before retaining runtime weights."""
    device = torch.device(device)
    if quant_kind not in ("per_tensor", "per_channel", "block"):
        raise ValueError(f"Unknown FP8 quantization kind {quant_kind!r}")
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError(
            f"FP8 {quant_kind} requires a supported accelerator, got {device}"
        )

    capability, gcn_arch = _device_arch(device)
    if _is_hip_runtime():
        supported_arch = any(name in gcn_arch for name in ("gfx942", "gfx950"))
        if not supported_arch:
            raise RuntimeError(
                f"FP8 {quant_kind} is not supported on ROCm architecture "
                f"{gcn_arch or capability}"
            )
        if quant_kind == "per_tensor":
            if _has_torch_scaled_mm() and _rocm_quant_helpers_available(
                "dynamic_per_tensor_quant", "static_per_tensor_quant"
            ):
                return _ROCM_SCALED_MM
            raise RuntimeError(
                "ROCm FP8 per-tensor requires torch._scaled_mm and the AITer "
                "dynamic/static quantization helpers"
            )
        if quant_kind == "per_channel":
            if _use_rocm_swizzle_a(hw_kernel_config):
                if (
                    _aiter_has_symbol("hipb_create_extension")
                    and _aiter_has_symbol("hipb_mm")
                    and _rocm_ptpc_executor_available("RocmFp8PTPCLinearWithSwizzle")
                ):
                    return _ROCM_HIPBLASLT_PTPC
                raise RuntimeError(
                    "ROCm FP8 per-channel use_swizzleA requires the complete "
                    "AITer hipBLASLt executor"
                )
            if (
                _aiter_has_symbol("gemm_a8w8_bpreshuffle")
                and _rocm_cktile_ptpc_available()
                and _rocm_ptpc_executor_available("run_rocm_fp8_ptpc_no_swizzle")
            ):
                return _ROCM_AITER_PTPC
            raise RuntimeError(
                "ROCm FP8 per-channel without use_swizzleA requires both "
                "AITer and CKTile PTPC kernels"
            )
        if quant_kind == "block":
            if _aiter_has_symbol(
                "gemm_a8w8_blockscale_bpreshuffle"
            ) and _rocm_quant_helpers_available("rocm_per_token_group_quant_fp8"):
                return _ROCM_AITER_BLOCK
            raise RuntimeError(
                "ROCm FP8 block requires the AITer block GEMM and group "
                "quantization helpers"
            )
        raise RuntimeError(
            f"No executable ROCm FP8 {quant_kind} backend is available on {gcn_arch}"
        )

    if quant_kind == "block":
        if is_deep_gemm_runtime_available(device):
            try:
                require_cuda_fp8_quant_helpers("group")
                _resolve_fp8_gemm_nt()
            except (ImportError, RuntimeError, AttributeError) as error:
                raise RuntimeError(
                    "FP8 block backend is present, but its CUDA quant/GEMM "
                    f"helpers are unavailable: {error}"
                ) from error
            return _CUDA_DEEP_GEMM
        raise RuntimeError(
            f"FP8 block requires DeepGEMM on CUDA device {device}; "
            f"current capability is {capability}"
        )
    if _has_torch_scaled_mm() and capability >= (8, 9):
        try:
            if quant_kind == "per_tensor":
                require_cuda_fp8_quant_helpers("per_tensor")
            else:
                require_cuda_fp8_quant_helpers("per_token")
        except (ImportError, RuntimeError, AttributeError) as error:
            raise RuntimeError(
                f"FP8 {quant_kind} CUDA helper is unavailable: {error}"
            ) from error
        return _CUDA_SCALED_MM
    raise RuntimeError(
        f"FP8 {quant_kind} requires torch._scaled_mm on CUDA SM89 or newer; "
        f"device {device} has capability {capability}"
    )


def _shuffle_rocm_fp8_weight(weight: torch.Tensor) -> torch.Tensor:
    from aiter.ops.shuffle import shuffle_weight

    return shuffle_weight(weight, layout=(16, 16))


def _prepare_rocm_fp8_ptpc_executor(
    layer,
    weight: torch.Tensor,
    scale: torch.Tensor,
    runtime_backend: str,
):
    """Materialize the exact layout consumed by the legacy ROCm strategies."""
    if runtime_backend == _ROCM_HIPBLASLT_PTPC:
        from rtp_llm.models_py.modules.factory.linear.impl.rocm.fp8_ptpc_linear import (
            RocmFp8PTPCLinearWithSwizzle,
        )
        from rtp_llm.utils.swizzle_utils import swizzle_tensor

        logical_n, logical_k = weight.shape
        pad_n, pad_k = -logical_n % 16, -logical_k % 64
        if pad_k or pad_n:
            # Pad the bytes: ROCm need not implement padding for FP8 itself.
            weight = torch.nn.functional.pad(
                weight.view(torch.uint8), (0, pad_k, 0, pad_n)
            ).view(weight.dtype)
        if pad_n:
            scale = torch.nn.functional.pad(scale.reshape(-1), (0, pad_n), value=1.0)
        runtime_weight = swizzle_tensor(weight.contiguous(), False).T
        runtime_scale = scale.float().reshape(-1, 1).T.contiguous()
        executor_type = RocmFp8PTPCLinearWithSwizzle
    elif runtime_backend == _ROCM_AITER_PTPC:
        from rtp_llm.models_py.modules.factory.linear.impl.rocm.fp8_ptpc_linear import (
            run_rocm_fp8_ptpc_no_swizzle,
        )

        runtime_weight = _shuffle_rocm_fp8_weight(weight).contiguous()
        runtime_scale = scale.float().reshape(-1, 1).contiguous()
        executor_type = run_rocm_fp8_ptpc_no_swizzle
    else:
        raise RuntimeError(f"Unsupported ROCm FP8 PTPC backend {runtime_backend!r}")

    del layer.weight
    layer.register_parameter(
        "weight", nn.Parameter(runtime_weight, requires_grad=False)
    )
    del layer.weight_scale
    layer.register_parameter(
        "weight_scale", nn.Parameter(runtime_scale, requires_grad=False)
    )
    if runtime_backend == _ROCM_AITER_PTPC:
        return executor_type
    state = ensure_linear_quant_state(layer, Fp8LinearState)
    state.logical_input_size = logical_k
    state.logical_output_size = logical_n
    return executor_type(
        weight=layer.weight,
        weight_scales=layer.weight_scale,
        bias=None,
        logical_input_size=logical_k,
        logical_output_size=logical_n,
    )


def _rocm_ptpc_runtime_signature(layer):
    return (
        layer.weight.device,
        layer.weight.dtype,
        layer.weight.data_ptr(),
        layer.weight.shape,
        layer.weight.stride(),
        layer.weight_scale.data_ptr(),
        layer.weight_scale.shape,
    )


def _bind_rocm_fp8_ptpc_executor(layer, runtime_backend: str, hw_kernel_config=None):
    """Rebuild a process-local ROCm FP8 PTPC executor on already-finalized storage."""
    _select_fp8_runtime_backend(
        layer.weight.device, "per_channel", hw_kernel_config
    )
    if runtime_backend == _ROCM_AITER_PTPC:
        from rtp_llm.models_py.modules.factory.linear.impl.rocm.fp8_ptpc_linear import (
            run_rocm_fp8_ptpc_no_swizzle,
        )

        return run_rocm_fp8_ptpc_no_swizzle
    if runtime_backend == _ROCM_HIPBLASLT_PTPC:
        from rtp_llm.models_py.modules.factory.linear.impl.rocm.fp8_ptpc_linear import (
            RocmFp8PTPCLinearWithSwizzle,
        )

        quant_state = layer._quant_state
        logical_k = (
            quant_state.logical_input_size
            if issubclass(type(quant_state), Fp8LinearState)
            and quant_state.logical_input_size is not None
            else layer.input_size
        )
        logical_n = (
            quant_state.logical_output_size
            if issubclass(type(quant_state), Fp8LinearState)
            and quant_state.logical_output_size is not None
            else layer.output_size
        )
        return RocmFp8PTPCLinearWithSwizzle(
            weight=layer.weight,
            weight_scales=layer.weight_scale,
            bias=None,
            logical_input_size=logical_k,
            logical_output_size=logical_n,
        )
    raise RuntimeError(f"Unsupported ROCm FP8 PTPC backend {runtime_backend!r}")


def _run_rocm_fp8_ptpc_executor(
    executor,
    runtime_backend: str,
    input_2d: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    output_size: int,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if executor is None:
        raise RuntimeError("ROCm FP8 PTPC executor was not initialized")
    if runtime_backend == _ROCM_AITER_PTPC:
        return executor(input_2d, weight, weight_scale, output_size)
    if runtime_backend == _ROCM_HIPBLASLT_PTPC:
        return executor.forward_with_owned_bias(input_2d, bias)
    raise RuntimeError(f"Unsupported ROCm FP8 PTPC backend {runtime_backend!r}")


class _RocmPtpcEpilogueMixin:
    @property
    def supports_fused_bias(self) -> bool:
        return self._runtime_backend == _ROCM_HIPBLASLT_PTPC

    def runtime_layout_is_ready(self, layer) -> bool:
        if self._runtime_backend not in (_ROCM_AITER_PTPC, _ROCM_HIPBLASLT_PTPC):
            return True
        if self._rocm_executor is None:
            return False
        if self._runtime_backend == _ROCM_HIPBLASLT_PTPC:
            return self._rocm_executor_signature == _rocm_ptpc_runtime_signature(layer)
        return True

    def bind_resident_runtime(self, layer) -> None:
        if self._runtime_backend not in (_ROCM_AITER_PTPC, _ROCM_HIPBLASLT_PTPC):
            return
        hw_config = (
            self.quant_config.hw_kernel_config
            if self.quant_config is not None
            else None
        )
        self._rocm_executor = _bind_rocm_fp8_ptpc_executor(
            layer, self._runtime_backend, hw_config
        )
        self._rocm_executor_signature = _rocm_ptpc_runtime_signature(layer)

    def apply_with_bias_gelu(self, layer, x, bias=None):
        if not self.supports_fused_bias:
            return torch.nn.functional.gelu(self.apply(layer, x, bias))
        executor = self._rocm_executor
        if executor is None:
            raise RuntimeError("ROCm FP8 PTPC executor was not initialized")
        input_2d = x.reshape(-1, x.shape[-1]).contiguous()
        output = executor.forward_with_owned_bias(input_2d, bias, use_gelu=True)
        return output.view(*x.shape[:-1], layer.output_size)


def _apply_rocm_fp8_block(
    input_2d: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    out_dtype: torch.dtype,
    block_size: int,
) -> torch.Tensor:
    import aiter

    from rtp_llm.models_py.kernels.rocm.fp8_kernel import rocm_per_token_group_quant_fp8

    original_dtype = input_2d.dtype
    input_bf16 = (
        input_2d if original_dtype == torch.bfloat16 else input_2d.to(torch.bfloat16)
    )
    qinput, input_scale = rocm_per_token_group_quant_fp8(
        input_bf16,
        group_size=block_size,
        eps=1e-4,
        column_major_scales=False,
        scale_tma_aligned=False,
    )
    fp8_max = float(torch.finfo(qinput.dtype).max)
    input_scale = torch.clamp(input_scale, min=1e-4 / fp8_max).to(torch.float32)
    shuffled_input_scale = input_scale.transpose(0, 1).contiguous().view_as(input_scale)
    output = aiter.gemm_a8w8_blockscale_bpreshuffle(
        qinput,
        weight,
        shuffled_input_scale,
        weight_scale,
    )
    return output if original_dtype == torch.bfloat16 else output.to(out_dtype)


def _validate_fp8_block_scales(
    weight: torch.Tensor,
    scale: torch.Tensor,
    block_n: int,
    block_k: int,
) -> None:
    if block_n <= 0 or block_k <= 0:
        raise ValueError(f"Invalid FP8 block size {(block_n, block_k)}")
    expected = (
        (weight.shape[0] + block_n - 1) // block_n,
        (weight.shape[1] + block_k - 1) // block_k,
    )
    if tuple(scale.shape) != expected:
        raise ValueError(
            f"FP8 block scale shape must be {expected}, got {tuple(scale.shape)}"
        )
    if not bool(torch.isfinite(scale).all()) or bool((scale <= 0).any()):
        raise ValueError("FP8 block scales must be finite and positive")


def _prepare_rocm_fp8_block_weight(
    weight: torch.Tensor, scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    runtime_dtype = _runtime_fp8_dtype(weight.device)
    if weight.dtype == runtime_dtype:
        runtime_weight = weight.contiguous()
        runtime_scale = scale.to(torch.float32).contiguous()
    elif weight.dtype == torch.float8_e4m3fn and runtime_dtype == torch.float8_e4m3fnuz:
        runtime_weight, runtime_scale = _convert_e4m3fn_to_fnuz(weight, scale)
    else:
        raise TypeError(
            f"Unsupported ROCm FP8 block conversion from {weight.dtype} "
            f"to {runtime_dtype}"
        )
    return (
        _shuffle_rocm_fp8_weight(runtime_weight).contiguous(),
        runtime_scale.to(torch.float32).contiguous(),
    )


fp8_gemm_nt = None


def is_deep_gemm_runtime_available(
    device: Optional[torch.device] = None,
) -> bool:
    """Probe DeepGEMM only when block FP8 selects its CUDA backend."""
    target = torch.device(device or "cuda")
    if target.type != "cuda" or not torch.cuda.is_available() or _is_hip_runtime():
        return False
    if _device_arch(target)[0][0] not in (9, 10, 12):
        return False
    try:
        _resolve_fp8_gemm_nt()
    except (ImportError, OSError, RuntimeError, AttributeError):
        return False
    return True


def is_deep_gemm_e8m0_used(device: Optional[torch.device] = None) -> bool:
    if _is_hip_runtime():
        return False
    if device is not None:
        target = torch.device(device)
        if target.type != "cuda":
            return False
        capability, _ = _device_arch(target)
        return capability[0] in (10, 12)
    if not torch.cuda.is_available():
        return False
    return torch.cuda.get_device_capability()[0] in (10, 12)


def _hip_scaled_fp8_per_tensor_quant(
    input: torch.Tensor,
    scale: Optional[torch.Tensor] = None,
    output: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if input.ndim != 2:
        raise ValueError(
            f"FP8 per-tensor quantization requires 2D input, got {input.shape}"
        )
    if not input.is_cuda:
        raise ValueError("ROCm FP8 per-tensor quantization requires a GPU tensor")
    if not input.is_contiguous():
        input = input.contiguous()
    runtime_dtype = _runtime_fp8_dtype(input.device)
    from rtp_llm.models_py.kernels.rocm.fp8_kernel import (
        dynamic_per_tensor_quant,
        static_per_tensor_quant,
    )

    if output is None:
        output = torch.empty_like(input, dtype=runtime_dtype)
    elif output.shape != input.shape or output.dtype != runtime_dtype:
        raise ValueError(
            f"FP8 output must have shape {tuple(input.shape)} and dtype "
            f"{runtime_dtype}, got {tuple(output.shape)} and {output.dtype}"
        )
    elif output.device != input.device:
        raise ValueError(f"FP8 output must be on {input.device}, got {output.device}")

    if scale is None:
        scale = torch.empty(1, dtype=torch.float32, device=input.device)
        dynamic_per_tensor_quant(output, input, scale)
    else:
        static_per_tensor_quant(output, input, scale.reshape(1))
    return output, scale


def _resolve_per_tensor_quant():
    """Return the selected per-tensor helper without grouped-GEMM imports."""
    if _is_hip_runtime():
        return _hip_scaled_fp8_per_tensor_quant
    return scaled_fp8_per_tensor_quant


def per_block_quant_like_legacy(
    input: torch.Tensor, block_size: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Block FP8 quantization without importing the legacy loader graph."""
    if input.dim() != 2:
        raise ValueError(f"Block FP8 quantization requires 2D input, got {input.shape}")
    if type(block_size) is not int or block_size <= 0:
        raise ValueError(f"block_size must be a positive integer, got {block_size!r}")
    rows, columns = input.shape
    padded_rows = (rows + block_size - 1) // block_size * block_size
    padded_columns = (columns + block_size - 1) // block_size * block_size
    padded = torch.zeros(
        padded_rows, padded_columns, dtype=torch.float32, device=input.device
    )
    padded[:rows, :columns].copy_(input)
    blocks = padded.view(
        padded_rows // block_size,
        block_size,
        padded_columns // block_size,
        block_size,
    )
    amax = blocks.abs().amax(dim=(1, 3), keepdim=True).clamp_min(1e-4)
    fp8_max = float(torch.finfo(torch.float8_e4m3fn).max)
    quantized = (blocks * (fp8_max / amax)).to(torch.float8_e4m3fn)
    quantized = quantized.view(padded_rows, padded_columns)[:rows, :columns]
    scales = (amax / fp8_max).squeeze(1).squeeze(-1).to(torch.float32)
    return quantized.contiguous(), scales.contiguous()


def _resolve_per_token_quant():
    """Return the selected per-token helper without grouped-GEMM imports."""
    if _is_hip_runtime():
        from rtp_llm.models_py.kernels.rocm.fp8_kernel import rocm_per_token_quant_fp8

        return rocm_per_token_quant_fp8
    return scaled_fp8_per_token_quant


def _resolve_requant_weight_ue8m0():
    """Return UE8M0 requantization without importing grouped-GEMM code."""
    return requant_weight_ue8m0


def _resolve_sgl_per_token_group_quant():
    """Return group quantization without importing grouped-GEMM code."""
    return sgl_per_token_group_quant_fp8


def _resolve_fp8_gemm_nt():
    """Return fp8_gemm_nt, lazy-importing on a hoist miss."""
    global fp8_gemm_nt
    if fp8_gemm_nt is None:
        # A dense linear must not require unrelated grouped FP4/MQA kernels.
        deep_gemm_mod = importlib.import_module("deep_gemm")
        try:
            native = deep_gemm_mod.fp8_gemm_nt
        except AttributeError:
            native = None
        if not callable(native):
            raise RuntimeError("deep_gemm.fp8_gemm_nt is not callable")

        def run(a, b, output, c=None, disable_ue8m0_cast=True):
            return native(
                a,
                b,
                output,
                c,
                compiled_dims="nk",
                disable_ue8m0_cast=disable_ue8m0_cast,
            )

        fp8_gemm_nt = run
    return fp8_gemm_nt


class _Fp8LinearStateMixin:
    def __init__(self, quant_config: Any = None):
        super().__init__(quant_config)
        self._use_deep_gemm = False
        self._runtime_backend = None
        self._rocm_executor = None
        self._rocm_executor_signature = None

    def export_resident_state(self, layer) -> Dict[str, Any]:
        state: Dict[str, Any] = {
            "_use_deep_gemm": self._use_deep_gemm,
            "_runtime_backend": self._runtime_backend,
        }
        quant_state = layer._quant_state
        if issubclass(type(quant_state), Fp8LinearState):
            if quant_state.logical_input_size is not None:
                state["_fp8_logical_input_size"] = quant_state.logical_input_size
            if quant_state.logical_output_size is not None:
                state["_fp8_logical_output_size"] = quant_state.logical_output_size
        return state

    def restore_resident_state(
        self, layer, state: Dict[str, Any], values: Dict[str, Any], prefix: str
    ) -> None:
        for key, value in state.items():
            if key == "_use_deep_gemm":
                if type(value) is not bool:
                    raise ValueError(
                        f"Invalid resident quantizer field: {prefix}{key}"
                    )
                self._use_deep_gemm = value
            elif key == "_runtime_backend":
                if value is not None and type(value) is not str:
                    raise ValueError(
                        f"Invalid resident quantizer field: {prefix}{key}"
                    )
                self._runtime_backend = value
            elif key == "_fp8_logical_input_size":
                if value is not None and (type(value) is not int or value <= 0):
                    raise ValueError(
                        f"Invalid resident quantizer field: {prefix}{key}"
                    )
                ensure_linear_quant_state(
                    layer, Fp8LinearState
                ).logical_input_size = value
            elif key == "_fp8_logical_output_size":
                if value is not None and (type(value) is not int or value <= 0):
                    raise ValueError(
                        f"Invalid resident quantizer field: {prefix}{key}"
                    )
                ensure_linear_quant_state(
                    layer, Fp8LinearState
                ).logical_output_size = value
            else:
                raise ValueError(
                    f"Invalid resident quantizer field: {prefix}{key}"
                )


@register_quant_method("fp8", "FP8_PER_TENSOR_COMPRESSED")
class Fp8LinearMethod(_Fp8LinearStateMixin, QuantizeMethodBase):
    """Already-quantized FP8 per-tensor (e.g. compressed-tensors) ckpt loader.

    ckpt provides:
      - weight: float8_e4m3fn [N, K]
      - weight_scale: fp32 scalar (per-tensor)
      - input_scale: fp32 scalar (optional; static activation scale)

    Forward: torch._scaled_mm with either the checkpoint's static activation
    scale or a dynamically computed per-tensor scale, as declared by the
    source quantization config.
    """

    checkpoint_suffix_family = "fp8_per_tensor"

    @property
    def required_checkpoint_parameters(self) -> Tuple[str, ...]:
        required = ["weight", "weight_scale"]
        if not self.quant_config.activation_dynamic:
            required.append("input_scale")
        return tuple(required)

    def create_weights(
        self,
        layer,
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **kwargs,
    ):
        weight = nn.Parameter(
            torch.empty(output_size, input_size, dtype=torch.float8_e4m3fn),
            requires_grad=False,
        )
        layer.register_parameter("weight", weight)

        weight_scale = nn.Parameter(
            torch.ones(1, dtype=torch.float32),
            requires_grad=False,
        )
        layer.register_parameter("weight_scale", weight_scale)

        input_scale = nn.Parameter(
            torch.ones(1, dtype=torch.float32),
            requires_grad=False,
        )
        layer.register_parameter("input_scale", input_scale)

    def validate_runtime_device(self, device: torch.device) -> None:
        _select_fp8_runtime_backend(device, "per_tensor")

    def apply(
        self, layer, x: torch.Tensor, bias: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if self._runtime_backend not in (
            _CUDA_SCALED_MM,
            _ROCM_SCALED_MM,
        ):
            raise RuntimeError("FP8 per-tensor backend was not initialized")
        out_dtype = x.dtype
        input_2d = x.reshape(-1, x.shape[-1])
        if not input_2d.is_contiguous():
            input_2d = input_2d.contiguous()
        out_features = layer.weight.shape[0]
        output_shape = list(x.shape[:-1]) + [out_features]

        input_scale = (
            None if self.quant_config.activation_dynamic else layer.input_scale
        )
        qinput, x_scale = _resolve_per_tensor_quant()(input_2d, input_scale)


        output = torch._scaled_mm(
            qinput,
            layer.weight.t(),
            scale_a=x_scale,
            scale_b=layer.weight_scale,
            bias=bias,
            out_dtype=out_dtype,
        )
        if issubclass(type(output), tuple):
            output = output[0]
        return output.view(*output_shape)

    def process_weights_after_loading(self, layer):
        self._runtime_backend = _select_fp8_runtime_backend(
            layer.weight.device, "per_tensor"
        )
        convert_e4m3fn_to_fnuz = (
            layer.weight.dtype == torch.float8_e4m3fn
            and _runtime_fp8_dtype(layer.weight.device) == torch.float8_e4m3fnuz
        )
        fp8_weight, scale = _requant_per_tensor_to_runtime_fp8(
            layer.weight.data, layer.weight_scale.data
        )
        del layer.weight
        layer.register_parameter(
            "weight", nn.Parameter(fp8_weight, requires_grad=False)
        )
        del layer.weight_scale
        layer.register_parameter(
            "weight_scale", nn.Parameter(scale, requires_grad=False)
        )
        params = layer._parameters
        input_scale_param = params["input_scale"] if "input_scale" in params else None
        if input_scale_param is not None and input_scale_param.dim() == 0:
            layer.register_parameter(
                "input_scale",
                nn.Parameter(input_scale_param.reshape(1), requires_grad=False),
            )
        if not self.quant_config.activation_dynamic:
            input_scale = layer.input_scale.detach().float().reshape(-1)
            if input_scale.numel() != 1:
                raise ValueError(
                    "Static FP8 per-tensor input_scale must contain one value"
                )
            if not bool(torch.isfinite(input_scale).all()) or bool(
                (input_scale <= 0).any()
            ):
                raise ValueError(
                    "Static FP8 per-tensor input_scale must be finite and positive"
                )
            if convert_e4m3fn_to_fnuz:
                input_scale = input_scale * 2.0
            del layer.input_scale
            layer.register_parameter(
                "input_scale",
                nn.Parameter(input_scale.contiguous(), requires_grad=False),
            )


@register_quant_method("fp8_online", "FP8_DYNAMIC_PER_TENSOR")
class Fp8OnlineLinearMethod(_Fp8LinearStateMixin, FloatingStartupLoRA, QuantizeMethodBase):
    """Online FP8 per-tensor quantization.

    Loads BF16/FP16 weights from ckpt, quantizes to float8_e4m3fn at load time,
    and runs forward via real FP8 GEMM (torch._scaled_mm) with dynamic per-tensor
    activation quantization.
    """

    requires_staged_device_postprocess = True
    required_checkpoint_parameters = ("weight",)

    def prepare_weights_on_cpu(self, layer):
        """Honor forced host conversion without declaring a serving backend."""
        state = ensure_linear_quant_state(layer, Fp8LinearState)
        if state.cpu_weight_prepared:
            return
        from rtp_llm.models_py.quant_methods.fp8_cpu import (
            quantize_weight_per_tensor_cpu,
        )

        weight, scale = quantize_weight_per_tensor_cpu(self.weight_before_quantization(layer))
        layer.weight.data = weight
        layer.weight_scale.data = scale.reshape(1).contiguous()
        state.cpu_weight_prepared = True

    def create_weights(
        self,
        layer,
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **kwargs,
    ):
        # Stage as params_dtype so existing param.data.copy_(bf16_tensor) in
        # linear.py's load_weights() works. process_weights_after_loading will
        # replace this Parameter with a fp8 one.
        weight = nn.Parameter(
            torch.empty(output_size, input_size, dtype=params_dtype),
            requires_grad=False,
        )
        layer.register_parameter("weight", weight)

        layer.register_parameter(
            "weight_scale",
            nn.Parameter(torch.ones(1, dtype=torch.float32), requires_grad=False),
        )

    def validate_runtime_device(self, device: torch.device) -> None:
        _select_fp8_runtime_backend(device, "per_tensor")

    def process_weights_after_loading(self, layer):
        weight = self.weight_before_quantization(layer)
        if weight.ndim != 2:
            raise ValueError(f"expected 2D weight, got {weight.shape}")

        self._runtime_backend = _select_fp8_runtime_backend(weight.device, "per_tensor")
        state = ensure_linear_quant_state(layer, Fp8LinearState)
        if state.cpu_weight_prepared:
            fp8_weight, scale = _requant_per_tensor_to_runtime_fp8(
                weight, layer.weight_scale
            )
        else:
            fp8_weight, scale = _resolve_per_tensor_quant()(weight)

        # nn.Parameter dtype is immutable; rebind both attributes as a
        # consistent accelerator-resident FP8/FP32 runtime pair.
        del layer.weight
        layer.register_parameter(
            "weight", nn.Parameter(fp8_weight, requires_grad=False)
        )
        del layer.weight_scale
        layer.register_parameter(
            "weight_scale",
            nn.Parameter(scale.view(1).contiguous(), requires_grad=False),
        )

        state.cpu_weight_prepared = False


    def apply(
        self, layer, x: torch.Tensor, bias: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if self._runtime_backend not in (
            _CUDA_SCALED_MM,
            _ROCM_SCALED_MM,
        ):
            raise RuntimeError("FP8 per-tensor backend was not initialized")
        out_dtype = x.dtype
        input_2d = x.reshape(-1, x.shape[-1])
        if not input_2d.is_contiguous():
            input_2d = input_2d.contiguous()
        out_features = layer.weight.shape[0]
        output_shape = list(x.shape[:-1]) + [out_features]

        qinput, x_scale = _resolve_per_tensor_quant()(input_2d)


        output = torch._scaled_mm(
            qinput,
            layer.weight.t(),
            scale_a=x_scale,
            scale_b=layer.weight_scale,
            bias=bias,
            out_dtype=out_dtype,
        )
        if issubclass(type(output), tuple):
            output = output[0]

        return output.view(*output_shape)


def _cuda_per_channel_mm(layer, x, bias):
    qinput, x_scale = _resolve_per_token_quant()(x)
    scale = layer.weight_scale
    if x.dtype == torch.float16:
        # CUDA's row-scaled FP8 GEMM only returns BF16. A tensor-scaled
        # FP8 GEMM can accumulate to FP32: apply the separable row/column
        # scales and bias there, then round directly to FP16.
        one = scale.new_ones(1)
        output = torch._scaled_mm(
            qinput, layer.weight.t(), scale_a=one, scale_b=one, out_dtype=torch.float32
        )
        if issubclass(type(output), tuple):
            output = output[0]
        output.mul_(x_scale).mul_(scale)
        if bias is not None:
            output.add_(bias)
        return output.to(x.dtype)
    output = torch._scaled_mm(
        qinput,
        layer.weight.t(),
        scale_a=x_scale,
        scale_b=scale,
        bias=bias,
        out_dtype=x.dtype,
    )
    return output[0] if issubclass(type(output), tuple) else output


@register_quant_method("fp8_per_channel_online")
class Fp8PerChannelOnlineLinearMethod(
    _RocmPtpcEpilogueMixin, _Fp8LinearStateMixin, FloatingStartupLoRA, QuantizeMethodBase
):
    """Online FP8 per-channel quantization for the new loader.

    Loads BF16/FP16 weights from ckpt, quantizes to float8_e4m3fn at load time
    with one fp32 scale per output channel (per-row of [N, K]), and runs forward
    via torch._scaled_mm with online per-token activation quantization
    (one fp32 scale per token-row of [M, K]).

    Same `per_token_quant_fp8` CUDA op is reused for both weight quant
    (rows of [N, K]) and activation quant (rows of [M, K]).
    """

    requires_staged_device_postprocess = True
    required_checkpoint_parameters = ("weight",)

    def create_weights(
        self,
        layer,
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **kwargs,
    ):
        # Stage as params_dtype (bf16) so existing param.data.copy_ flows in
        # linear.py work; process_weights_after_loading replaces with fp8.
        weight = nn.Parameter(
            torch.empty(output_size, input_size, dtype=params_dtype),
            requires_grad=False,
        )
        layer.register_parameter("weight", weight)

        layer.register_parameter(
            "weight_scale",
            nn.Parameter(
                torch.ones(output_size, 1, dtype=torch.float32),
                requires_grad=False,
            ),
        )

    def validate_runtime_device(self, device: torch.device) -> None:
        _select_fp8_runtime_backend(
            device,
            "per_channel",
            self.quant_config.hw_kernel_config,
        )

    def process_weights_after_loading(self, layer):
        weight = self.weight_before_quantization(layer)
        if weight.ndim != 2:
            raise ValueError(f"expected 2D weight, got {weight.shape}")
        self._runtime_backend = _select_fp8_runtime_backend(
            weight.device,
            "per_channel",
            self.quant_config.hw_kernel_config,
        )

        is_hip = self._runtime_backend in (
            _ROCM_AITER_PTPC,
            _ROCM_HIPBLASLT_PTPC,
        )
        if is_hip:
            from .rocm_ptpc_weight import encode_rocm_ptpc_weight

            encoded, scale = encode_rocm_ptpc_weight(weight)
            fp8_weight, scale = _requant_per_channel_to_runtime_fp8(encoded, scale)
            self._rocm_executor = _prepare_rocm_fp8_ptpc_executor(
                layer,
                fp8_weight,
                scale,
                self._runtime_backend,
            )
            self._rocm_executor_signature = _rocm_ptpc_runtime_signature(layer)
        else:
            fp8_weight, scale = _resolve_per_token_quant()(weight)
            # torch._scaled_mm consumes scale_b as [1, N]. Materialize that
            # layout once after loading instead of transposing every forward.
            scale = scale.view(1, -1).contiguous()

            del layer.weight
            layer.register_parameter(
                "weight", nn.Parameter(fp8_weight.contiguous(), requires_grad=False)
            )
            del layer.weight_scale
            layer.register_parameter(
                "weight_scale",
                nn.Parameter(scale, requires_grad=False),
            )


    def apply(
        self, layer, x: torch.Tensor, bias: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if self._runtime_backend not in (
            _CUDA_SCALED_MM,
            _ROCM_AITER_PTPC,
            _ROCM_HIPBLASLT_PTPC,
        ):
            raise RuntimeError("FP8 per-channel backend was not initialized")
        input_2d = x.reshape(-1, x.shape[-1])
        if not input_2d.is_contiguous():
            input_2d = input_2d.contiguous()
        N = layer.output_size
        output_shape = list(x.shape[:-1]) + [N]


        if self._runtime_backend in (
            _ROCM_AITER_PTPC,
            _ROCM_HIPBLASLT_PTPC,
        ):
            output = _run_rocm_fp8_ptpc_executor(
                self._rocm_executor,
                self._runtime_backend,
                input_2d,
                layer.weight,
                layer.weight_scale,
                layer.output_size,
                bias=bias,
            )
            if bias is not None and self._runtime_backend != _ROCM_HIPBLASLT_PTPC:
                output = output + bias.to(output.dtype)
        else:
            output = _cuda_per_channel_mm(layer, input_2d, bias)

        return output.view(*output_shape)


@register_quant_method(
    "fp8_per_channel",
    "FP8_PER_CHANNEL_COMPRESSED",
    "FP8_PER_CHANNEL_QUARK",
)
class Fp8PerChannelLinearMethod(
    _RocmPtpcEpilogueMixin, _Fp8LinearStateMixin, QuantizeMethodBase
):
    """Already-quantized FP8 per-channel ckpt loader (compressed-tensors / Quark).

    ckpt provides:
      - weight: float8_e4m3fn [N, K]
      - weight_scale: fp32 [N] or [N, 1]

    On ROCm, forward uses the same AITer per-token quantization, shuffled
    weight layout and gemm_a8w8_bpreshuffle kernel as the legacy loader.  This
    is required for old/new loader numerical parity.  Other platforms use
    torch._scaled_mm.
    """

    required_checkpoint_parameters = ("weight", "weight_scale")

    def create_weights(
        self,
        layer,
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **kwargs,
    ):
        weight = nn.Parameter(
            torch.empty(output_size, input_size, dtype=torch.float8_e4m3fn),
            requires_grad=False,
        )
        layer.register_parameter("weight", weight)

        layer.register_parameter(
            "weight_scale",
            nn.Parameter(
                torch.ones(output_size, 1, dtype=torch.float32),
                requires_grad=False,
            ),
        )

    def validate_runtime_device(self, device: torch.device) -> None:
        _select_fp8_runtime_backend(
            device,
            "per_channel",
            self.quant_config.hw_kernel_config,
        )

    def process_weights_after_loading(self, layer):
        # ckpt scale may arrive as [N] or [N, 1]. ROCm fp8 kernels expect the
        # platform runtime dtype (e4m3fnuz on MI308X), so convert already-FP8
        # checkpoint weights once after loading and store scale as [N, 1].
        self._runtime_backend = _select_fp8_runtime_backend(
            layer.weight.device,
            "per_channel",
            self.quant_config.hw_kernel_config,
        )
        fp8_weight, scale = _requant_per_channel_to_runtime_fp8(
            layer.weight.data, layer.weight_scale.data
        )
        is_hip = self._runtime_backend in (
            _ROCM_AITER_PTPC,
            _ROCM_HIPBLASLT_PTPC,
        )
        if is_hip:
            self._rocm_executor = _prepare_rocm_fp8_ptpc_executor(
                layer,
                fp8_weight,
                scale,
                self._runtime_backend,
            )
            self._rocm_executor_signature = _rocm_ptpc_runtime_signature(layer)
        else:
            # torch._scaled_mm consumes scale_b as [1, N]. Materialize that
            # layout once after loading instead of transposing every forward.
            scale = scale.t().contiguous()
            del layer.weight
            layer.register_parameter(
                "weight", nn.Parameter(fp8_weight, requires_grad=False)
            )
            del layer.weight_scale
            layer.register_parameter(
                "weight_scale",
                nn.Parameter(scale, requires_grad=False),
            )

    def apply(
        self, layer, x: torch.Tensor, bias: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if self._runtime_backend not in (
            _CUDA_SCALED_MM,
            _ROCM_AITER_PTPC,
            _ROCM_HIPBLASLT_PTPC,
        ):
            raise RuntimeError("FP8 per-channel backend was not initialized")
        input_2d = x.reshape(-1, x.shape[-1])
        if not input_2d.is_contiguous():
            input_2d = input_2d.contiguous()
        N = layer.output_size
        output_shape = list(x.shape[:-1]) + [N]


        if self._runtime_backend in (
            _ROCM_AITER_PTPC,
            _ROCM_HIPBLASLT_PTPC,
        ):
            output = _run_rocm_fp8_ptpc_executor(
                self._rocm_executor,
                self._runtime_backend,
                input_2d,
                layer.weight,
                layer.weight_scale,
                layer.output_size,
                bias=bias,
            )
            if bias is not None and self._runtime_backend != _ROCM_HIPBLASLT_PTPC:
                output = output + bias.to(output.dtype)
        else:
            output = _cuda_per_channel_mm(layer, input_2d, bias)
        return output.view(*output_shape)


@register_quant_method("fp8_block_online")
class Fp8BlockOnlineLinearMethod(
    _Fp8LinearStateMixin, FloatingStartupLoRA, QuantizeMethodBase
):
    """Online FP8 per-block (128x128) quantization for the new loader.

    Loads BF16/FP16 weights from ckpt, quantizes to float8_e4m3fn at load time
    using DeepSeek-style 128x128 block scales. CUDA runs DeepGEMM and ROCm
    runs the existing AITer blockscale kernel with online group activation
    quantization.
    """

    BLOCK: int = 128

    requires_staged_device_postprocess = True
    required_checkpoint_parameters = ("weight",)

    def validate_runtime_device(self, device: torch.device) -> None:
        _select_fp8_runtime_backend(device, "block")

    def create_weights(
        self,
        layer,
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **kwargs,
    ):
        configured_block_size = list(layer.quant_config.weight_block_size)
        if configured_block_size != [self.BLOCK, self.BLOCK]:
            raise ValueError(
                "Online FP8 block quantization supports only "
                f"{[self.BLOCK, self.BLOCK]}, got {configured_block_size}"
            )
        # Stage as params_dtype (bf16) so existing param.data.copy_ flows in
        # linear.py work; process_weights_after_loading replaces with fp8.
        backing = torch.empty(input_size, output_size, dtype=params_dtype)
        weight = nn.Parameter(backing.T, requires_grad=False)
        layer.register_parameter("weight", weight)

        n_blocks = (output_size + self.BLOCK - 1) // self.BLOCK
        k_blocks = (input_size + self.BLOCK - 1) // self.BLOCK
        layer.register_parameter(
            "weight_scale",
            nn.Parameter(
                torch.ones(n_blocks, k_blocks, dtype=torch.float32),
                requires_grad=False,
            ),
        )

    def process_weights_after_loading(self, layer):
        weight = self.weight_before_quantization(layer)
        self._runtime_backend = _select_fp8_runtime_backend(weight.device, "block")
        self._use_deep_gemm = self._runtime_backend == _CUDA_DEEP_GEMM
        if weight.ndim != 2:
            raise ValueError(f"expected 2D weight, got {weight.shape}")

        logical_n, logical_k = weight.shape
        padded_k = (logical_k + self.BLOCK - 1) // self.BLOCK * self.BLOCK
        shard_names = layer.shard_names
        num_shards = len(shard_names) if shard_names else 1

        shard_sizes = None
        if num_shards > 1:
            shard_sizes = (
                [layer.q_size, layer.kv_size, layer.kv_size]
                if layer.q_size is not None and layer.kv_size is not None
                else [logical_n // num_shards] * num_shards
            )
            if len(shard_sizes) != num_shards or sum(shard_sizes) != logical_n:
                raise ValueError(
                    f"FP8 shard sizes {shard_sizes} do not match merged output "
                    f"{logical_n} in {layer.prefix or '?'}"
                )
            # At TP=1 this is the complete fused matrix: its tiles may cross
            # projection boundaries. With TP, neighboring global rows can be
            # on another rank, so joining partial tiles would change the scale.
            # FFN owners handle this by padding gate/up AND down before TP;
            # a bare fused linear has no matching input owner to do so safely.
            if layer.tp_size != 1 and any(
                rows % self.BLOCK for rows in shard_sizes
            ):
                raise ValueError(
                    f"FP8 merged shard rows must align to {self.BLOCK}: {shard_sizes}"
                )
        direct_ue8m0 = self._use_deep_gemm and is_deep_gemm_e8m0_used(weight.device)
        if direct_ue8m0:
            # Main quantizes online dense source weights directly to UE8M0;
            # float-scale FP8 -> BF16 -> UE8M0 introduces a second rounding.
            runtime_n = (logical_n + self.BLOCK - 1) // self.BLOCK * self.BLOCK
            source = weight
            if padded_k != logical_k or runtime_n != logical_n:
                source = torch.nn.functional.pad(
                    source, (0, padded_k - logical_k, 0, runtime_n - logical_n)
                )
            fp8_weight, scale = quant_weight_ue8m0_packed(source.contiguous())
            logical_output_n = logical_n
        elif shard_sizes is not None and all(
            rows % self.BLOCK == 0 for rows in shard_sizes
        ):
            # On exact tile boundaries, process one projection at a time to
            # keep the float32 staging allocation small.
            quant_shards = []
            scale_shards = []
            for shard in torch.split(weight, shard_sizes, dim=0):
                quant_shard, scale_shard = per_block_quant_like_legacy(
                    shard, self.BLOCK
                )
                # Concatenation and zero padding move bytes, not FP8 values.
                # Older ROCm torch builds lack the corresponding float8 ops.
                quant_shards.append(torch.nn.functional.pad(
                    quant_shard.view(torch.uint8), (0, padded_k - logical_k)
                ))
                scale_shards.append(scale_shard)
            fp8_weight = torch.cat(quant_shards, dim=0).view(torch.float8_e4m3fn)
            scale = torch.cat(scale_shards, dim=0)
            runtime_n = logical_n
            logical_output_n = logical_n
        else:
            fp8_weight, scale = per_block_quant_like_legacy(weight, self.BLOCK)
            runtime_n = (logical_n + self.BLOCK - 1) // self.BLOCK * self.BLOCK
            if runtime_n != logical_n or padded_k != logical_k:
                fp8_weight = torch.nn.functional.pad(
                    fp8_weight.view(torch.uint8),
                    (0, padded_k - logical_k, 0, runtime_n - logical_n),
                ).view(torch.float8_e4m3fn)
            logical_output_n = logical_n

        expected_scale_shape = (
            runtime_n // self.BLOCK,
            padded_k // self.BLOCK,
        )
        if not direct_ue8m0 and scale.shape != expected_scale_shape:
            raise ValueError(
                f"FP8 scale shape {tuple(scale.shape)} != {expected_scale_shape}"
            )

        if not direct_ue8m0:
            _validate_fp8_block_scales(fp8_weight, scale, self.BLOCK, self.BLOCK)
        if self._runtime_backend == _ROCM_AITER_BLOCK:
            fp8_weight, scale = _prepare_rocm_fp8_block_weight(fp8_weight, scale)

        del layer.weight
        layer.register_parameter(
            "weight", nn.Parameter(fp8_weight.contiguous(), requires_grad=False)
        )
        state = ensure_linear_quant_state(layer, Fp8LinearState)
        state.logical_input_size = logical_k
        state.logical_output_size = logical_output_n
        del layer.weight_scale
        layer.register_parameter(
            "weight_scale",
            # UE8M0 requantization returns packed MN-major/TMA-aligned scales.
            # Row-major contiguous() destroys that ABI when K has >4 blocks,
            # triggering DeepGEMM's sf.stride(-2) == 1 assertion at first use.
            nn.Parameter(
                scale if scale.dtype == torch.int32 else scale.contiguous(),
                requires_grad=False,
            ),
        )


    def _is_cuda_deep_gemm_ue8m0(self, layer) -> bool:
        return (
            self._runtime_backend == _CUDA_DEEP_GEMM
            and layer.weight_scale.dtype == torch.int32
        )

    def can_defer_bias(self, layer) -> bool:
        return self._runtime_backend == _CUDA_DEEP_GEMM

    def supports_output_rows(self, layer) -> bool:
        if not self._is_cuda_deep_gemm_ue8m0(layer):
            return False
        from rtp_llm.models_py.utils.arch import is_sm120

        return is_sm120(layer.weight.device)

    def supports_ue8m0_prequantized(self, layer) -> bool:
        return (
            self._is_cuda_deep_gemm_ue8m0(layer)
            and layer.weight.shape[1] == layer.input_size
        )

    @staticmethod
    def _add_deep_gemm_bias(
        output: torch.Tensor, bias: Optional[torch.Tensor]
    ) -> torch.Tensor:
        if bias is None:
            return output
        bias_typed = bias.to(output.dtype)
        if (
            output.is_cuda
            and output.ndim == 2
            and output.is_contiguous()
            and bias_typed.is_contiguous()
        ):
            from rtp_llm.ops.compute_ops import rtp_llm_ops

            rtp_llm_ops.fused_bias_add(output, bias_typed)
            return output
        return output + bias_typed

    @staticmethod
    def _bias_gelu_quantize_output(
        output: torch.Tensor, bias: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        output_fp8 = torch.empty_like(output, dtype=torch.float8_e4m3fn)
        output_scales = create_per_token_group_quant_fp8_output_scale(
            x_shape=output.shape,
            device=output.device,
            group_size=128,
            column_major_scales=True,
            scale_tma_aligned=True,
            scale_ue8m0=True,
        )
        from rtp_llm.ops.compute_ops import rtp_llm_ops

        rtp_llm_ops.fused_bias_gelu_quant_fp8(
            output, bias.to(output.dtype), output_fp8, output_scales
        )
        return output_fp8, output_scales

    def apply_quantized(
        self,
        layer,
        input_fp8: torch.Tensor,
        input_scales: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self._runtime_backend != _CUDA_DEEP_GEMM:
            raise RuntimeError("Pre-quantized FP8 input requires CUDA DeepGEMM")
        if input_fp8.dtype != torch.float8_e4m3fn or input_fp8.ndim != 2:
            raise ValueError(
                f"Pre-quantized input must be 2D float8_e4m3fn, got "
                f"{input_fp8.dtype} {tuple(input_fp8.shape)}"
            )
        M, logical_k = input_fp8.shape
        padded_n, padded_k = layer.weight.shape
        if logical_k != padded_k:
            raise ValueError(
                f"Pre-quantized FP8 input K={logical_k} must match weight K={padded_k}"
            )
        quant_state = layer._quant_state
        logical_n = (
            quant_state.logical_output_size
            if issubclass(type(quant_state), Fp8LinearState)
            and quant_state.logical_output_size is not None
            else padded_n
        )
        scale_ue8m0 = layer.weight_scale.dtype == torch.int32
        output = torch.empty(M, padded_n, dtype=torch.bfloat16, device=input_fp8.device)
        _resolve_fp8_gemm_nt()(
            (input_fp8, input_scales),
            (layer.weight, layer.weight_scale),
            output,
            c=None,
            disable_ue8m0_cast=not scale_ue8m0,
        )
        if logical_n != padded_n:
            output = output[:, :logical_n]
        return self._add_deep_gemm_bias(output, bias)

    def apply_with_bias_gelu(
        self, layer, x: torch.Tensor, bias: Optional[torch.Tensor] = None
    ) -> Optional[torch.Tensor]:
        if self._runtime_backend != _CUDA_DEEP_GEMM:
            return None
        output = self.apply(layer, x, None)
        if bias is None:
            return torch.nn.functional.gelu(output)
        bias_typed = bias.to(output.dtype)
        if (
            output.is_cuda
            and output.ndim == 2
            and output.is_contiguous()
            and bias_typed.is_contiguous()
        ):
            from rtp_llm.ops.compute_ops import rtp_llm_ops

            rtp_llm_ops.fused_bias_gelu(output, bias_typed)
            return output
        return torch.nn.functional.gelu(output + bias_typed)

    def apply_with_bias_gelu_quantized(
        self, layer, x: torch.Tensor, bias: Optional[torch.Tensor] = None
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        if (
            not self._is_cuda_deep_gemm_ue8m0(layer)
            or bias is None
            or x.ndim != 2
            or layer.output_size % self.BLOCK != 0
            or layer.weight.shape[0] != layer.output_size
        ):
            return None
        output = self.apply(layer, x, None)
        return self._bias_gelu_quantize_output(output, bias)

    def apply_quantized_with_bias_gelu_quantized(
        self,
        layer,
        input_fp8: torch.Tensor,
        input_scales: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        if (
            not self._is_cuda_deep_gemm_ue8m0(layer)
            or bias is None
            or layer.output_size % self.BLOCK != 0
            or layer.weight.shape[0] != layer.output_size
        ):
            return None
        output = self.apply_quantized(layer, input_fp8, input_scales, None)
        return self._bias_gelu_quantize_output(output, bias)

    def apply(
        self, layer, x: torch.Tensor, bias: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if self._runtime_backend not in (_CUDA_DEEP_GEMM, _ROCM_AITER_BLOCK):
            raise RuntimeError("FP8 block backend was not initialized during loading")

        out_dtype = x.dtype
        input_2d = x.reshape(-1, x.shape[-1])
        if not input_2d.is_contiguous():
            input_2d = input_2d.contiguous()
        M, logical_k = input_2d.shape
        quant_state = layer._quant_state
        logical_n = (
            quant_state.logical_output_size
            if issubclass(type(quant_state), Fp8LinearState)
            and quant_state.logical_output_size is not None
            else layer.weight.shape[0]
        )
        padded_k = layer.weight.shape[1]
        padded_n = layer.weight.shape[0]
        if logical_k > padded_k:
            raise ValueError(f"FP8 input K={logical_k} exceeds weight K={padded_k}")
        if logical_k < padded_k:
            input_2d = torch.nn.functional.pad(input_2d, (0, padded_k - logical_k))
        output_shape = list(x.shape[:-1]) + [logical_n]

        if self._runtime_backend == _ROCM_AITER_BLOCK:
            output = _apply_rocm_fp8_block(
                input_2d,
                layer.weight,
                layer.weight_scale,
                out_dtype,
                self.BLOCK,
            )
        else:
            scale_ue8m0 = layer.weight_scale.dtype == torch.int32
            qinput, x_scales = _resolve_sgl_per_token_group_quant()(
                input_2d,
                group_size=self.BLOCK,
                eps=1e-4,
                column_major_scales=True,
                scale_tma_aligned=True,
                scale_ue8m0=scale_ue8m0,
            )
            output = torch.empty(M, padded_n, dtype=out_dtype, device=input_2d.device)
            _resolve_fp8_gemm_nt()(
                (qinput, x_scales),
                (layer.weight, layer.weight_scale),
                output,
                c=None,
                disable_ue8m0_cast=not scale_ue8m0,
            )

        if logical_n != padded_n:
            output = output[:, :logical_n]

        if bias is not None:
            if self._runtime_backend == _CUDA_DEEP_GEMM:
                output = self._add_deep_gemm_bias(output, bias)
            else:
                output = output + bias.to(out_dtype)
        return output.view(*output_shape)


@register_quant_method("fp8_block", "FP8_PER_BLOCK")
class Fp8BlockLinearMethod(Fp8BlockOnlineLinearMethod):
    """Already-quantized FP8 per-block (128x128) ckpt loader.

    ckpt provides:
      - weight: float8_e4m3fn [N, K]
      - weight_scale_inv: fp32 [ceil(N/128), ceil(K/128)]

    Unlike the online sibling (which loads BF16 and quantizes at load time),
    the weight is ALREADY fp8 + block-scaled. create_weights allocates the fp8
    weight plus a `weight_scale_inv` parameter; the parallel-linear load path
    (linear.py) TP-slices / shard-merges that block grid. process_weights_after_
    loading normalizes the checkpoint dtype/layout and renames
    `weight_scale_inv` -> `weight_scale`. The inherited apply() dispatches to
    CUDA DeepGEMM or ROCm AITer using the same runtime state as the online path.
    """

    requires_staged_device_postprocess = False
    required_checkpoint_parameters = ("weight", "weight_scale_inv")
    resident_renamed_parameters = {"weight_scale_inv": "weight_scale"}

    def create_weights(
        self,
        layer,
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **kwargs,
    ):
        weight = nn.Parameter(
            torch.empty(output_size, input_size, dtype=torch.float8_e4m3fn),
            requires_grad=False,
        )
        layer.register_parameter("weight", weight)

        block_n, block_k = layer.quant_config.weight_block_size
        for name, value in (("block_n", block_n), ("block_k", block_k)):
            if type(value) is not int or value <= 0:
                raise ValueError(
                    f"FP8 {name} must be a positive integer, got {value!r}"
                )
        if [block_n, block_k] != [self.BLOCK, self.BLOCK]:
            raise ValueError(
                "FP8 block runtime supports only "
                f"{[self.BLOCK, self.BLOCK]}, got {[block_n, block_k]}"
            )
        n_blocks = (output_size + block_n - 1) // block_n
        k_blocks = (input_size + block_k - 1) // block_k
        layer.register_parameter(
            "weight_scale_inv",
            nn.Parameter(
                torch.ones(n_blocks, k_blocks, dtype=torch.float32),
                requires_grad=False,
            ),
        )

    def process_weights_after_loading(self, layer):
        block_size = layer.quant_config.weight_block_size
        self._runtime_backend = _select_fp8_runtime_backend(
            layer.weight.device, "block"
        )
        self._use_deep_gemm = self._runtime_backend == _CUDA_DEEP_GEMM
        weight = layer.weight.data
        scale = layer.weight_scale_inv.data
        _validate_fp8_block_scales(weight, scale, block_size[0], block_size[1])
        logical_n, logical_k = weight.shape
        pad_n, pad_k = -logical_n % block_size[0], -logical_k % block_size[1]
        if pad_n or pad_k:
            # Quantized checkpoints may omit the last tile's padding. Extend
            # the codes with exact zeros before ROCm shuffle or UE8M0 packing;
            # the checkpoint scale grid already covers both partial tiles.
            weight = torch.nn.functional.pad(
                weight.view(torch.uint8), (0, pad_k, 0, pad_n)
            ).view(weight.dtype)
        state = ensure_linear_quant_state(layer, Fp8LinearState)
        state.logical_input_size = logical_k
        state.logical_output_size = logical_n
        if self._runtime_backend == _ROCM_AITER_BLOCK:
            weight, scale = _prepare_rocm_fp8_block_weight(weight, scale)
        if self._runtime_backend == _CUDA_DEEP_GEMM and is_deep_gemm_e8m0_used(
            weight.device
        ):
            weight, scale = _resolve_requant_weight_ue8m0()(weight, scale)
        del layer.weight
        layer.register_parameter(
            "weight", nn.Parameter(weight.contiguous(), requires_grad=False)
        )
        del layer.weight_scale_inv
        layer.register_parameter(
            "weight_scale",
            # DeepGEMM packed scales are MN-major/TMA-aligned.
            nn.Parameter(
                scale if scale.dtype == torch.int32 else scale.contiguous(),
                requires_grad=False,
            ),
        )
