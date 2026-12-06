"""Run fixed-row GLM5 routing in one host call on supported Triton CUDA builds."""

import logging
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path

import torch
import triton

from rtp_llm.models_py.kernels.cuda.mtp_frontend import no_module_hooks
from rtp_llm.models_py.modules.factory.linear.fixed_m_pad_triton import _pad_rows_kernel
from rtp_llm.models_py.modules.factory.linear.impl.cuda.f16_linear import CudaF16Linear
from rtp_llm.models_py.triton_kernels.moe.router_single_group import _route

try:
    from triton import knobs
except ImportError:
    knobs = None

try:
    from triton.knobs import HookChain
except ImportError:
    HookChain = None

try:
    from torch._C import _cuda_getCurrentRawStream as _raw_stream
except ImportError:
    _raw_stream = None

_executors = OrderedDict()


@lru_cache(maxsize=1)
def native():
    try:
        from torch.utils.cpp_extension import load

        return load(
            name="rtp_glm5_router",
            sources=[str(Path(__file__).with_suffix(".cc"))],
            extra_cflags=["-O3", "-g0"],
            extra_ldflags=["-ldl"],
            with_cuda=False,
        )
    except (ImportError, OSError, RuntimeError):
        logging.exception("Native GLM5 router unavailable")
        return None


def hooks_idle():
    if knobs is None:
        return False
    enter, leave = knobs.runtime.launch_enter_hook, knobs.runtime.launch_exit_hook
    return (enter is None or (type(enter) is HookChain and not enter.calls)) and (
        leave is None or (type(leave) is HookChain and not leave.calls)
    )


def native_launcher(kernel):
    """Prepare only the standard CUDA ABI; retain unsupported launch modes."""
    if triton.__version__ != "3.6.0" or torch.version.hip is not None:
        return False
    from triton.backends.nvidia.driver import CudaLauncher

    runner = kernel.run
    if (
        type(runner) is not CudaLauncher
        or runner.global_scratch_size
        or runner.profile_scratch_size
        or kernel.metadata.tensordesc_meta
        or runner.launch_cooperative_grid
        or runner.launch_pdl
        or kernel.metadata.num_ctas != 1
    ):
        return False
    # Triton 3.6 keys the signature by argument name and constexprs by index path.
    signature = kernel.src.signature
    constants = kernel.src.constants
    scalar_types = ("i32", "u32", "i64", "u64", "fp32", "fp64")
    slots, codes = [], []
    for index, name in enumerate(kernel.src.fn.arg_names):
        if name not in signature or (index,) in constants:
            continue
        dtype = signature[name]
        if dtype == "constexpr":
            continue
        # These are the pointer types passed by the routing and padding kernels.
        if dtype in ("*bf16", "*fp32", "*i32", "*i64"):
            code = 0
        elif dtype in scalar_types:
            code = 1 + scalar_types.index(dtype)
        else:
            return False
        slots.append(index)
        codes.append(code)
    library = native()
    if library is None or len(slots) > 64:
        return False
    return library.NativeLauncher(
        kernel.function,
        kernel.metadata.shared,
        kernel.metadata.num_warps,
        slots,
        codes,
        kernel,
    )


def try_route(layer, hidden):
    if (
        triton.__version__ != "3.6.0"
        or _raw_stream is None
        or torch.compiler.is_compiling()
    ):
        return None
    gate, bias, config = layer.gate, layer.correction_bias, layer.config
    if not (
        type(gate) in (CudaF16Linear, torch.nn.Linear)
        and torch.version.hip is None
        and gate.bias is None
        and bias is not None
        and config.moe_n_group == config.moe_topk_group == 1
        and layer.top_k == 8
        and hidden.is_cuda
        and hidden.dtype == torch.bfloat16
        and hidden.ndim == 2
        and hidden.shape[0] > 0
        and hidden.is_contiguous()
        and hidden.shape[1] % 16 == 0
        and not hidden.requires_grad
        and gate.weight.dtype == torch.bfloat16
        and gate.weight.shape == (256, hidden.shape[1])
        and gate.weight.device == hidden.device
        and not gate.weight.requires_grad
        and bias.dtype == torch.float32
        and bias.shape == (256,)
        and bias.device == hidden.device
        and bias.is_contiguous()
        and not bias.requires_grad
        and bias.data_ptr() % 16 == 0
        and hidden.data_ptr() % 16 == 0
        and knobs is not None
        and hooks_idle()
        and layer.fused_moe.topk_ids_dtype in (torch.int32, torch.int64)
        and no_module_hooks(gate)
        and no_module_hooks(layer.group_topk)
    ):
        return None
    if torch.cuda.current_device() != hidden.device.index:
        with torch.cuda.device(hidden.device):
            return try_route(layer, hidden)
    rows, width = hidden.shape
    step = layer.gate_chunk_rows or rows
    if step * width >= 2**31:
        return None
    ids64 = layer.fused_moe.topk_ids_dtype == torch.int64
    key = (
        hidden.device.index,
        ids64,
        config.has_moe_norm,
        config.routed_scaling_factor,
    )
    try:
        executor = _executors[key]
    except KeyError:
        if torch.cuda.is_current_stream_capturing():
            return None
        library = native()
        if library is None:
            return None
        weights = torch.empty((1, 8), device=hidden.device, dtype=torch.float32)
        ids = torch.empty(
            (1, 8), device=hidden.device, dtype=layer.fused_moe.topk_ids_dtype
        )
        route = _route.warmup(
            hidden,
            bias,
            weights,
            ids,
            256,
            8,
            config.has_moe_norm,
            config.routed_scaling_factor,
            grid=(1,),
            num_warps=1,
            enable_fp_fusion=False,
        )
        pad = _pad_rows_kernel.warmup(
            hidden,
            hidden,
            width * min(rows, step),
            width * step,
            1024,
            grid=(1,),
            num_warps=4,
        )
        route, pad = native_launcher(route), native_launcher(pad)
        if not route or not pad:
            return None
        executor = library.NativeRouter(route, pad)
        if len(_executors) >= 128:
            _executors.popitem(last=False)
        _executors[key] = executor
    return executor.run(
        hidden,
        gate.weight,
        bias,
        layer.gate_chunk_rows,
        ids64,
        _raw_stream(hidden.device.index),
    )
