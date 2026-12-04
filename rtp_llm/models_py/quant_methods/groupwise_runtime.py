"""Packed affine integer projection for CUDA and ROCm.

Decode only the current tile in the shared Triton kernel. Pinned ROCm Aiter's
A16W4 MoE is MXFP4 with E8M0 scales, not this asymmetric integer format.
"""

import importlib
import logging
from dataclasses import asdict, dataclass

import torch

from rtp_llm.models_py.module_base import RtpModule
from rtp_llm.models_py.quant_methods.state import (
    GroupwiseLinearState,
    GroupwiseMoEState,
    ensure_linear_quant_state,
    ensure_moe_quant_state,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class GroupwiseLayout:
    method: str
    bits: int
    group_size: int
    input_size: int
    output_size: int
    gptq_v2: bool = False

    @classmethod
    def parse(cls, value):
        if type(value) is dict:
            value = {"gptq_v2": False, **value}
        if type(value) is not dict or set(value) != set(cls.__dataclass_fields__):
            raise ValueError(
                "Groupwise runtime requires explicit local parameter layout"
            )
        result = cls(**value)
        if type(result.gptq_v2) is not bool or (
            result.gptq_v2 and result.method != "gptq"
        ):
            raise ValueError("GPTQ v2 zero points require a GPTQ checkpoint")
        if result.method not in ("awq", "gptq"):
            raise ValueError("Groupwise runtime method must be awq or gptq")
        for name, field_value in (
            ("bits", result.bits),
            ("group_size", result.group_size),
            ("input_size", result.input_size),
            ("output_size", result.output_size),
        ):
            if type(field_value) is not int:
                raise TypeError(f"Groupwise {name} must be an integer")
        if result.bits not in (4, 8) or min(result.input_size, result.output_size) <= 0:
            raise ValueError("Groupwise runtime requires positive shapes and 4/8 bits")
        group = result.input_size if result.group_size == -1 else result.group_size
        if group <= 0 or result.input_size % group:
            raise ValueError("Groupwise local K must be divisible by group_size")
        pack = 32 // result.bits
        if result.output_size % pack or (
            result.method == "gptq" and result.input_size % pack
        ):
            raise ValueError("Groupwise packed shape is not word aligned")
        if result.bits == 4 and result.input_size % 2:
            raise ValueError("Native W4A16 requires pairs of input channels")
        if result.method == "awq" and result.output_size % 8:
            raise ValueError("AWQ output width must preserve its eight-channel order")
        return result

    @property
    def group(self):
        return self.input_size if self.group_size == -1 else self.group_size


@dataclass(frozen=True)
class GroupwiseRuntimeState:
    weight: torch.Tensor
    scale: torch.Tensor
    zero: torch.Tensor
    layout: GroupwiseLayout
    runtime_bits: int
    promotion_reason: str | None

    @property
    def metadata(self):
        return dict(
            layout=(
                "cuda_wna16_v1"
                if torch.version.hip is None
                else "rocm_wna16_v1"
            ),
            method=self.layout.method,
            source_bits=self.layout.bits,
            runtime_bits=self.runtime_bits,
            promotion_reason=self.promotion_reason,
            group_size=self.layout.group,
            input_size=self.layout.input_size,
            output_size=self.layout.output_size,
        )


def _unpack_last(words, bits):
    shifts = torch.arange(0, 32, bits, dtype=torch.int32, device=words.device)
    return ((words.unsqueeze(-1) >> shifts) & ((1 << bits) - 1)).reshape(
        *words.shape[:-1], -1
    )


def _undo_awq_order(values):
    return (
        values.reshape(*values.shape[:-1], -1, 2, 4)
        .transpose(-1, -2)
        .reshape(values.shape)
    )


@torch.no_grad()
def prepare_groupwise_state(qweight, qzeros, scales, layout):
    """Pure integer repacking, usable on CPU for exact checkpoint regressions.

    GPTQ v1 can have an effective zero point of 16 (stored nibble 15 + 1). A
    four-bit zero-point ABI cannot represent it. Select the native W8A16
    branch for that projection, retaining integer values and recording the 2x
    weight-storage promotion. Never clip, wrap, or dequantize to float weights.
    """
    layout = GroupwiseLayout.parse(layout)
    if qweight.dtype != torch.int32 or qzeros.dtype != torch.int32:
        raise TypeError("Groupwise checkpoint weights and zeros must be int32 words")
    if scales.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError("Groupwise scales must be FP16, BF16 or FP32")
    if qweight.device != qzeros.device or qweight.device != scales.device:
        raise ValueError("Groupwise checkpoint tensors must share one device")
    if (
        qweight.ndim not in (2, 3)
        or qzeros.ndim != qweight.ndim
        or scales.ndim != qweight.ndim
    ):
        raise ValueError(
            "Groupwise checkpoint must be dense matrices or stacked experts"
        )
    dense = qweight.ndim == 2
    if dense:
        qweight, qzeros, scales = (
            qweight.unsqueeze(0),
            qzeros.unsqueeze(0),
            scales.unsqueeze(0),
        )
    experts, k, n = qweight.shape[0], layout.input_size, layout.output_size
    if experts <= 0:
        raise ValueError("Groupwise runtime requires at least one local expert")
    pack, groups = 32 // layout.bits, k // layout.group
    expected_weight = (
        (experts, k, n // pack) if layout.method == "awq" else (experts, k // pack, n)
    )
    if (
        tuple(qweight.shape) != expected_weight
        or tuple(qzeros.shape) != (experts, groups, n // pack)
        or tuple(scales.shape) != (experts, groups, n)
    ):
        raise ValueError(
            "Groupwise checkpoint shapes disagree with the explicit local layout"
        )
    if not bool(torch.isfinite(scales).all()) or bool((scales <= 0).any()):
        raise ValueError("Groupwise scales must be finite and positive")
    zero = _unpack_last(qzeros, layout.bits).to(torch.int16)
    if layout.method == "awq":
        zero = _undo_awq_order(zero)
    elif not layout.gptq_v2:
        zero = zero + 1
    promoted = layout.bits == 4 and bool((zero > 15).any())
    runtime_bits = 8 if promoted else layout.bits
    weight = torch.empty(
        (experts, n, k // (2 if runtime_bits == 4 else 1)),
        dtype=torch.uint8,
        device=qweight.device,
    )
    # Bound unpacking scratch to one expert and 128 K rows, not all experts.
    for expert in range(experts):
        for begin in range(0, k, 128):
            end = min(begin + 128, k)
            if layout.method == "awq":
                values = _undo_awq_order(
                    _unpack_last(qweight[expert, begin:end], layout.bits)
                ).T
            else:
                values = _unpack_last(
                    qweight[expert, begin // pack : end // pack].T, layout.bits
                )
            values = values.to(torch.uint8)
            if runtime_bits == 4:
                weight[expert, :, begin // 2 : end // 2] = values[:, 0::2] | (
                    values[:, 1::2] << 4
                )
            else:
                weight[expert, :, begin:end] = values
    zero = zero.transpose(1, 2).contiguous()
    if runtime_bits == 4:
        if n % 2:
            raise ValueError("Native W4A16 zero points require an even output width")
        zero = (zero[:, 0::2] | (zero[:, 1::2] << 4)).to(torch.uint8)
    scale = scales.transpose(1, 2).contiguous().clone()
    reason = "effective_zero_exceeds_uint4" if promoted else None
    return GroupwiseRuntimeState(weight, scale, zero, layout, runtime_bits, reason)


def validate_runtime_device(device, method, bits):
    if method not in ("awq", "gptq") or type(bits) is not int or bits not in (4, 8):
        raise ValueError("AWQ/GPTQ runtime requires an explicit 4/8-bit method")
    validate_integer_device(device)


def validate_integer_device(device):
    device = torch.device(device)
    if device.type != "cuda":
        raise RuntimeError(
            "AWQ/GPTQ serving requires a native accelerator backend; CPU supports checkpoint staging only"
        )
    if torch.version.hip is None:
        if (
            not torch.cuda.is_available()
            or torch.cuda.get_device_capability(device)[0] < 8
        ):
            raise RuntimeError("CUDA integer projections require a CUDA SM80+ device")
    else:
        if not torch.cuda.is_available():
            raise RuntimeError("ROCm AWQ/GPTQ accelerator is unavailable")
        props = torch.cuda.get_device_properties(device)
        try:
            arch = props.gcnArchName
        except AttributeError:
            arch = ""
        arch = arch.split(":", 1)[0]
        if arch not in ("gfx942", "gfx950"):
            raise RuntimeError(
                f"ROCm integer projections require gfx942 or gfx950, got {arch}"
            )
    try:
        backend = importlib.import_module(
            "rtp_llm.models_py.quant_methods.groupwise_triton"
        )
    except ImportError as exc:
        raise RuntimeError("Triton integer projection backend is unavailable") from exc
    try:
        project = backend.project
    except AttributeError:
        project = None
    if not callable(project):
        raise RuntimeError("Triton integer projection backend requires callable project")


def _validate_parameters(layer, parameter_names):
    params = layer._parameters
    for name in parameter_names:
        parameter = params[name] if name in params else None
        if (
            not issubclass(type(parameter), torch.nn.Parameter)
            or parameter.requires_grad
        ):
            raise TypeError(
                "Groupwise runtime requires inference-only module parameters"
            )


def _install_state(layer, parameter_names, state):
    # Commit only after all projections have been prepared. Replace the actual
    # module parameters; do not keep a second GPU copy of packed source words.
    _validate_parameters(layer, parameter_names)
    w_name, z_name, s_name = parameter_names
    layer.get_parameter(w_name).data = state.weight
    layer.get_parameter(z_name).data = state.zero
    layer.get_parameter(s_name).data = state.scale
    if state.promotion_reason:
        label = (
            layer.prefix
            if issubclass(type(layer), RtpModule) and layer.prefix
            else type(layer).__name__
        )
        logger.warning(
            "AWQ/GPTQ %s uses native W8A16 integer storage for effective zero >15; runtime weight storage is 2x W4 (no float dequantization)",
            label,
        )
    return GroupwiseRuntimeState(
        layer.get_parameter(w_name),
        layer.get_parameter(s_name),
        layer.get_parameter(z_name),
        state.layout,
        state.runtime_bits,
        state.promotion_reason,
    )


def export_integer_resident_state(runtime):
    if runtime is None:
        return {}
    states = runtime if type(runtime) is dict else {"linear": runtime}
    return {
        "integer": {
            key: [asdict(value.layout), value.runtime_bits, value.promotion_reason]
            for key, value in states.items()
        }
    }


def restore_integer_resident_state(layer, state, values, prefix, *, is_moe: bool):
    if not state:
        return
    if set(state) != {"integer"} or type(state["integer"]) is not dict:
        raise ValueError(
            f"Invalid resident quantizer field: {prefix}{sorted(state)}"
        )
    entries = state["integer"]
    states = {}
    params = layer._parameters
    buffers = layer._buffers
    for key, entry in entries.items():
        if type(entry) not in (list, tuple) or len(entry) != 3:
            raise ValueError(f"Invalid resident integer state for {prefix}{key}")
        layout_dict, bits, reason = entry
        if (
            type(layout_dict) is not dict
            or type(bits) is not int
            or (reason is not None and type(reason) is not str)
        ):
            raise ValueError(f"Invalid resident integer metadata for {prefix}{key}")
        layout = GroupwiseLayout(**layout_dict)
        if not is_moe and key == "linear":
            weight, scale, zero = layer.qweight, layer.scales, layer.qzeros
        elif is_moe and key in ("w13", "w2"):
            raw = layout.method == "INT8"
            weight = params[key] if key in params else None
            if weight is None:
                raise ValueError(f"Missing resident integer parameter: {prefix}{key}")
            if raw:
                scale_key = f"{key}_int8_scale"
                zero_key = f"{key}_int8_zero"
                scale = buffers[scale_key] if scale_key in buffers else None
                zero = buffers[zero_key] if zero_key in buffers else None
            else:
                scale_key = f"{key}_scales"
                zero_key = f"{key}_qzeros"
                scale = params[scale_key] if scale_key in params else None
                zero = params[zero_key] if zero_key in params else None
            if scale is None or zero is None:
                raise ValueError(f"Missing resident integer scales/zeros: {prefix}{key}")
        else:
            raise ValueError(f"Invalid resident integer projection {key}")
        states[key] = GroupwiseRuntimeState(
            weight, scale, zero, layout, bits, reason
        )
    if not is_moe:
        if "linear" not in states:
            raise ValueError(f"Missing resident linear integer state: {prefix}")
        quant_state = ensure_linear_quant_state(layer, GroupwiseLinearState)
        quant_state.runtime = states["linear"]
        quant_state.runtime_metadata = states["linear"].metadata
    else:
        quant_state = ensure_moe_quant_state(layer, GroupwiseMoEState)
        quant_state.runtime = states
        quant_state.runtime_metadata = {k: v.metadata for k, v in states.items()}


def finalize_linear(layer):
    quant_state = ensure_linear_quant_state(layer, GroupwiseLinearState)
    if quant_state.runtime_metadata is not None:
        return
    if layer.qweight.device.type == "cpu":
        return
    layout = GroupwiseLayout.parse(quant_state.layout)
    validate_runtime_device(layer.qweight.device, layout.method, layout.bits)
    state = prepare_groupwise_state(
        layer.qweight, layer.qzeros, layer.scales, quant_state.layout
    )
    quant_state.runtime = _install_state(
        layer, ("qweight", "qzeros", "scales"), state
    )
    quant_state.runtime_metadata = state.metadata


def finalize_moe(layer):
    quant_state = ensure_moe_quant_state(layer, GroupwiseMoEState)
    if quant_state.runtime_metadata is not None:
        return
    if layer.w13.device.type == "cpu":
        return
    states = {}
    for name in ("w13", "w2"):
        _validate_parameters(layer, (name, name + "_qzeros", name + "_scales"))
        weight_param = layer.get_parameter(name)
        layout = GroupwiseLayout.parse(quant_state.layout[name])
        validate_runtime_device(weight_param.device, layout.method, layout.bits)
        states[name] = prepare_groupwise_state(
            weight_param,
            layer.get_parameter(name + "_qzeros"),
            layer.get_parameter(name + "_scales"),
            quant_state.layout[name],
        )
    for name, state in states.items():
        states[name] = _install_state(
            layer, (name, name + "_qzeros", name + "_scales"), state
        )
    quant_state.runtime = states
    quant_state.runtime_metadata = {
        name: state.metadata for name, state in states.items()
    }


def _projection(
    state,
    x,
    topk_ids,
    topk_weights,
    *,
    input_top_k,
    multiply_weights,
    all_zero_expert: bool = False,
):
    if (
        x.device.type != "cuda"
        or x.device != state.weight.device
        or x.dtype not in (torch.float16, torch.bfloat16)
    ):
        raise ValueError(
            "Grouped integer GEMM requires colocated FP16/BF16 activations"
        )
    if x.ndim != 2 or x.shape[1] != state.layout.input_size:
        raise ValueError("Grouped integer GEMM activation shape mismatch")
    from rtp_llm.models_py.quant_methods.groupwise_triton import project

    return project(
        state,
        x,
        topk_ids,
        topk_weights,
        input_top_k,
        multiply_weights,
        all_zero_expert=all_zero_expert,
    )


def _validate_routes(topk_ids, experts):
    torch._assert_async(
        ((topk_ids >= -1) & (topk_ids < experts)).all(),
        "Groupwise router supplied an invalid local expert ID",
    )


def linear(layer, x, bias=None):
    quant_state = layer._quant_state
    state = (
        quant_state.runtime
        if issubclass(type(quant_state), GroupwiseLinearState)
        else None
    )
    if not issubclass(type(state), GroupwiseRuntimeState):
        raise RuntimeError("Groupwise linear has no finalized native runtime state")
    original = x.shape[:-1]
    flat = x.reshape(-1, x.shape[-1])
    if flat.shape[0] == 0:
        return x.new_empty((*original, state.layout.output_size))
    ids = torch.zeros((flat.shape[0], 1), dtype=torch.int32, device=x.device)
    weights = torch.ones(ids.shape, dtype=torch.float32, device=x.device)
    output = _projection(
        state,
        flat,
        ids,
        weights,
        input_top_k=1,
        multiply_weights=False,
        all_zero_expert=True,
    ).reshape(*original, state.layout.output_size)
    return output if bias is None else output + bias


def build_moe_executor(layer):
    """Use the existing FusedMoe shell with TP, stage NCCL or normal DeepEP.

    Only the packed expert GEMM executor is new. No EP collective, process group,
    or communication buffer is reimplemented here.
    """
    from rtp_llm.models_py.modules.factory.fused_moe.defs.config_adapter import (
        MoEConfigAdapter,
    )
    from rtp_llm.models_py.modules.factory.fused_moe.defs.fused_moe import (
        CombineForwardPayload,
        FusedMoe,
        FusedMoeExpertExecutor,
    )
    from rtp_llm.models_py.modules.factory.fused_moe.defs.quant_config import (
        FusedMoEQuantConfig,
    )
    from rtp_llm.models_py.modules.factory.fused_moe.defs.type import ExecutorType
    from rtp_llm.models_py.modules.factory.fused_moe.utils.condition_checker import (
        ConditionChecker,
    )

    platform = "cuda" if torch.version.hip is None else "rocm"
    routers = (
        "rtp_llm.models_py.modules.factory.fused_moe.impl." + platform + ".routers."
    )

    quant_state = layer._quant_state
    states = (
        quant_state.runtime
        if issubclass(type(quant_state), GroupwiseMoEState)
        else None
    )
    if type(states) is not dict or set(states) != {"w13", "w2"}:
        raise RuntimeError("Grouped MoE has no finalized native expert states")
    w13, w2 = states["w13"], states["w2"]
    if (
        w13.weight.shape[0] != w2.weight.shape[0]
        or w13.layout.output_size != 2 * w2.layout.input_size
        or w2.layout.output_size != w13.layout.input_size
    ):
        raise ValueError("Grouped MoE gate/up/down layouts do not form a SwiGLU expert")
    config = MoEConfigAdapter(
        model_config=layer._model_config,
        parallelism_config=layer._parallelism_config,
        moe_config=layer._moe_config,
        quant_config=layer._effective_model_quant_config,
        enable_cuda_graph=layer._enable_cuda_graph(),
    )
    if config.physical_expert_num != layer.physical_num_experts:
        raise ValueError(
            "Grouped MoE placement and router physical expert counts differ"
        )
    if config.n_local_experts != w13.weight.shape[0]:
        raise ValueError(
            "Grouped MoE native storage does not match the router's local expert count"
        )
    config.expert_num = layer.physical_num_experts
    quant = FusedMoEQuantConfig()  # W-only: router must pass FP16/BF16 unchanged.
    checker = ConditionChecker(f"groupwise_{platform}_router")
    if platform == "cuda" and config.ep_size > 1:
        raise NotImplementedError(
            "CUDA weight-only EP routers are split to a separate PR"
        )
    if config.ep_size == 1:
        pure = importlib.import_module(routers + "pure_tp_router")
        router_type = pure.PureTpRouterNoQuant
        pure.PureTpRouterBase.check_conditions(checker, config)
    elif platform == "rocm" and config.use_mori_ep:
        if config.use_deepep_moe:
            raise ValueError(
                "use_deepep_moe and use_mori_ep are mutually exclusive; "
                "enable only one EP router"
            )
        mori = importlib.import_module(routers + "mori_ep_intranode_router")
        router_type = mori.MoriEpIntranodeRouter
        router_type.check_conditions(checker, config)
    else:
        normal = importlib.import_module(routers + "deepep_normal_router")
        router_type = normal.DeepepNormalRouter
        router_type.check_conditions(checker, config)
    if not checker.all_passed():
        failed = ", ".join(expr for _, expr, ok, _ in checker.conditions if not ok)
        if platform == "cuda":
            raise NotImplementedError(
                f"CUDA weight-only EP routers are split to a separate PR ({failed})"
            )
        raise RuntimeError(
            f"Weight-only MoE cannot use {router_type.__name__} on {platform}: {failed}"
        )
    router = router_type(config, quant)

    class IntegerExpertExecutor(FusedMoeExpertExecutor):
        def __init__(self):
            super().__init__(config, quant, {})
            self.states = states

        @classmethod
        def executor_type(cls):
            return ExecutorType.FUSED_MOE

        @property
        def topk_ids_dtype(self):
            return torch.int32

        def execute(
            self,
            payload,
            activation,
            expert_map,
            a2_scale,
            apply_router_weight_on_input,
            extra_expert_args,
        ):
            if (
                activation.lower() not in ("silu", "siglu", "swiglu")
                or expert_map is not None
                or a2_scale is not None
                or extra_expert_args
            ):
                raise ValueError(
                    "Grouped integer MoE expects SwiGLU, physical expert IDs and unquantized activations"
                )
            if payload.expert_x_scale is not None:
                raise ValueError(
                    "Grouped W-only MoE router must not quantize activations"
                )
            x, ids, weights = (
                payload.expert_x,
                payload.expert_topk_ids,
                payload.expert_topk_weights,
            )
            if (
                ids is None
                or weights is None
                or ids.ndim != 2
                or weights.shape != ids.shape
                or x.shape[0] != ids.shape[0]
            ):
                raise ValueError("Grouped MoE router payload is incomplete")
            if x.shape[0] == 0:
                return CombineForwardPayload(
                    x.new_empty((0, w2.layout.output_size)),
                    router_context=payload.router_context,
                )
            ids = ids.to(torch.int32).contiguous()
            weights = weights.float().contiguous()
            # Both EP transports deliver rank-local IDs and -1 holes. With
            # unsharded experts (EP=1), global and local IDs are identical.
            _validate_routes(ids, w13.weight.shape[0])
            first = _projection(
                w13,
                x,
                ids,
                weights,
                input_top_k=ids.shape[1],
                multiply_weights=apply_router_weight_on_input,
            )
            up, gate = first.chunk(2, dim=-1)
            limit = self.config.swiglu_limit
            if limit > 0:
                up = up.clamp(min=-limit, max=limit)
                gate = gate.clamp(max=limit)
            activated = (torch.nn.functional.silu(gate) * up).reshape(
                -1, w2.layout.input_size
            )
            second = _projection(
                w2,
                activated,
                ids,
                weights,
                input_top_k=1,
                multiply_weights=not apply_router_weight_on_input,
            )
            return CombineForwardPayload(
                second.sum(dim=1), router_context=payload.router_context
            )

    return FusedMoe(
        router,
        IntegerExpertExecutor(),
        config.expert_num,
        strategy_name=platform + "_groupwise_integer",
    )
