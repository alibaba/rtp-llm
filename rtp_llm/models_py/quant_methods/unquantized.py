import copy
from dataclasses import replace
from typing import Any, Dict, Optional

import torch

from rtp_llm.models_py.quant_methods.base import (
    FusedMoEMethodBase,
    QuantizeMethodBase,
    register_moe_quant_method,
    register_quant_method,
)
from rtp_llm.models_py.quant_methods.state import (
    DenseLinearState,
    ensure_linear_quant_state,
)


@register_quant_method("none")
class UnquantizedLinearMethod(QuantizeMethodBase):
    @staticmethod
    def _runtime_signature(layer):
        return (
            layer.weight.device,
            layer.weight.dtype,
            layer.weight.data_ptr(),
            layer.weight.shape,
            layer.weight.stride(),
        )

    @staticmethod
    def _dense_state(layer) -> Optional[DenseLinearState]:
        state = layer._quant_state
        return state if issubclass(type(state), DenseLinearState) else None

    def validate_runtime_device(self, device: torch.device) -> None:
        device = torch.device(device)
        if device.type == "cuda" and torch.version.hip is not None:
            from rtp_llm.models_py.quant_methods.dense_layout import (
                rocm_dense_executor_type,
            )

            # Resolve and initialize the real backend before publication or graph
            # capture, never hide import/ABI failure behind F.linear fallback.
            with torch.cuda.device(device):
                rocm_dense_executor_type(False).init_hipblas()

    def runtime_layout_is_ready(self, layer) -> bool:
        if not (layer.weight.is_cuda and torch.version.hip is not None):
            return True
        state = self._dense_state(layer)
        return (
            state is not None
            and state.runtime_executor is not None
            and state.runtime_signature == self._runtime_signature(layer)
        )

    def export_resident_state(self, layer) -> Dict[str, Any]:
        state = self._dense_state(layer)
        if state is None or not state.swizzled:
            return {}
        return {
            "swizzled": True,
            "layout_dtype": (
                str(state.layout_dtype) if state.layout_dtype is not None else None
            ),
        }

    def restore_resident_state(
        self, layer, state: Dict[str, Any], values: Dict[str, Any], prefix: str
    ) -> None:
        if not state:
            return
        extra_keys = set(state) - {"swizzled", "layout_dtype"}
        if extra_keys:
            raise ValueError(
                f"Invalid resident quantizer field: {prefix}{sorted(extra_keys)[0]}"
            )
        swizzled = state["swizzled"] if "swizzled" in state else False
        if type(swizzled) is not bool:
            raise ValueError(f"Invalid resident quantizer field: {prefix}swizzled")
        if not swizzled:
            return
        layout_dtype_name = state["layout_dtype"] if "layout_dtype" in state else None
        layout_dtype = None
        if layout_dtype_name is not None:
            if type(layout_dtype_name) is not str or not layout_dtype_name.startswith(
                "torch."
            ):
                raise ValueError(
                    f"Invalid resident quantizer field: {prefix}layout_dtype"
                )
            dtype_attr = layout_dtype_name.split(".", 1)[1]
            torch_vars = vars(torch)
            if dtype_attr in torch_vars:
                layout_dtype = torch_vars[dtype_attr]
            elif "__getattr__" in torch_vars:
                try:
                    layout_dtype = torch_vars["__getattr__"](dtype_attr)
                except AttributeError:
                    layout_dtype = None
            else:
                layout_dtype = None
            if type(layout_dtype) is not torch.dtype:
                raise ValueError(
                    f"Invalid resident quantizer field: {prefix}layout_dtype"
                )
        dense_state = ensure_linear_quant_state(layer, DenseLinearState)
        dense_state.swizzled = True
        dense_state.layout_dtype = layout_dtype or layer.weight.dtype

    def bind_resident_runtime(self, layer) -> None:
        if layer.weight.device.type != "cuda" or torch.version.hip is None:
            return
        if self.runtime_layout_is_ready(layer):
            return
        self.process_weights_after_loading(layer)

    def encode_lora_delta(self, layer, name, delta):
        state = self._dense_state(layer)
        if name == "weight" and state is not None and state.swizzled:
            from rtp_llm.models_py.quant_methods.dense_layout import encode_dense_weight

            return encode_dense_weight(delta)
        return delta

    def prepare_weight_updates(self, layer, weights):
        from rtp_llm.models_py.quant_methods.dense_layout import decode_dense_weight
        from rtp_llm.models_py.runtime_weight_update import prepare_leaf_weight_updates

        conversion = layer
        state = self._dense_state(layer)
        if state is not None and state.swizzled:
            conversion = copy.copy(layer)
            conversion._parameters = dict(layer._parameters)
            conversion._parameters["weight"] = torch.nn.Parameter(
                decode_dense_weight(layer.weight.detach().to(device="cpu", copy=True)),
                requires_grad=False,
            )
        updates = prepare_leaf_weight_updates(
            conversion,
            weights,
            reset_fields=(
                "_loaded_parameter_names",
                "_loaded_weight_shards",
                "_loaded_parameter_shards",
                "_fused_loaded_parameters",
                "_merged_per_tensor_scales",
                "_qkv_per_tensor_scales",
            ),
        )
        return [
            replace(
                update,
                target=layer._parameters[update.name],
                source=self.encode_lora_delta(layer, update.name, update.source),
            )
            for update in updates
        ]

    def create_weights(
        self,
        layer,
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
    ) -> None:
        backing = torch.empty(input_size, output_size, dtype=params_dtype)
        layer.register_parameter(
            "weight",
            torch.nn.Parameter(
                backing.T,
                requires_grad=False,
            ),
        )

    def can_defer_bias(self, layer) -> bool:
        state = self._dense_state(layer)
        return state is None or state.runtime_executor is None

    def apply_with_bias_gelu(
        self, layer, x: torch.Tensor, bias: Optional[torch.Tensor] = None
    ) -> Optional[torch.Tensor]:
        if bias is None:
            return None
        state = self._dense_state(layer)
        if state is not None and state.runtime_executor is not None:
            return None
        out_features = layer.weight.size(0)
        can_fuse = (
            x.is_cuda
            and torch.version.hip is None
            and x.ndim == 2
            and bias.device == x.device
            and bias.dtype in (torch.float16, torch.bfloat16)
            and bias.is_contiguous()
            and bias.shape in ((out_features,), (1, out_features))
        )
        if not can_fuse:
            return None
        output = self.apply(layer, x, None)
        if bias.dtype != output.dtype:
            return torch.nn.functional.gelu(output + bias.to(output.dtype))
        from rtp_llm.ops.compute_ops import rtp_llm_ops

        rtp_llm_ops.fused_bias_gelu(output, bias)
        return output

    def apply(
        self, layer, x: torch.Tensor, bias: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        state = self._dense_state(layer)
        executor = state.runtime_executor if state is not None else None
        if executor is not None:
            if self._runtime_signature(layer) != state.runtime_signature:
                raise RuntimeError(
                    "Dense runtime storage changed; finalize weights again before inference"
                )
            shape = x.shape[:-1]
            if not x.numel():
                return x.new_empty((*shape, layer.weight.shape[0]))
            rows = x.reshape(-1, x.shape[-1])
            # hipb_mm accepts pitched row- or column-major matrices, but
            # asserts on layouts such as a feature slice with stride two.
            m, k = rows.shape
            sm, sk = rows.stride()
            if not ((sk == 1 and sm >= k) or (sm == 1 and sk >= m)):
                rows = rows.contiguous()
            return executor(rows).reshape(*shape, layer.weight.shape[0])
        if layer.weight.is_cuda and torch.version.hip is not None:
            raise RuntimeError("ROCm dense weights must be finalized before inference")
        if state is not None and state.swizzled:
            raise RuntimeError(
                "Swizzled dense parameters are not CPU inference weights"
            )
        if bias is not None and layer.bias_as_matrix:
            bias = bias.view(1, -1)
        return torch.nn.functional.linear(x, layer.weight, bias)

    def process_weights_after_loading(self, layer) -> None:
        state = self._dense_state(layer)
        is_swizzled = state.swizzled if state is not None else False
        layout_dtype = (
            state.layout_dtype
            if state is not None and state.layout_dtype is not None
            else layer.weight.dtype
        )
        if is_swizzled and layer.weight.dtype != layout_dtype:
            raise RuntimeError(
                "Changing dtype of packed dense weights requires checkpoint reload"
            )
        expected_stride = (
            (layer.weight.shape[1], 1)
            if is_swizzled
            else (1, layer.weight.shape[0])
        )
        if layer.weight.ndim != 2 or layer.weight.stride() != expected_stride:
            raise RuntimeError(
                f"Unquantized weight has unexpected stride {layer.weight.stride()}; "
                f"expected {expected_stride}"
            )
        if layer.weight.device.type != "cuda" or torch.version.hip is None:
            return
        from rtp_llm.models_py.quant_methods.dense_layout import (
            can_swizzle_dense,
            encode_dense_weight,
            rocm_dense_executor_type,
        )

        self.validate_runtime_device(layer.weight.device)
        hw_config = (
            self.quant_config.hw_kernel_config
            if self.quant_config is not None
            else None
        )
        swizzled = bool(hw_config.use_swizzleA) if hw_config is not None else False
        # The current runtime also keeps unaligned BA projections raw. The
        # module's TP-local shape is authoritative, not a legacy weight name.
        swizzled = swizzled and can_swizzle_dense(layer.weight)
        state = ensure_linear_quant_state(layer, DenseLinearState)
        if state.swizzled and not swizzled:
            raise RuntimeError("Cannot reinterpret an existing swizzled weight as raw")
        if swizzled and not state.swizzled:
            with torch.no_grad():
                # One-time load finalization owns the layout allocation. Match
                # OldLoader's exact [K,N] transpose stride for hipBLASLt, not
                # merely its logical values. Keep the Parameter object; online
                # update contracts are captured after this finalization.
                layer.weight.data = encode_dense_weight(layer.weight)
            state.swizzled = True
            state.layout_dtype = layer.weight.dtype
        executor = rocm_dense_executor_type(swizzled)(
            layer.weight.T,
            bias=layer.matmul_bias,
            quant_config=None,
        )
        # Executors hold non-owning views and live inside DenseLinearState, so
        # they are never registered as child nn.Modules.
        state.runtime_executor = executor
        state.runtime_device = layer.weight.device
        state.runtime_signature = self._runtime_signature(layer)


@register_moe_quant_method("none")
class UnquantizedFusedMoEMethod(FusedMoEMethodBase):
    def create_weights(
        self,
        layer,
        num_experts: int,
        hidden_size: int,
        intermediate_size: int,
        params_dtype: torch.dtype,
        **kwargs,
    ) -> None:
        layer.register_parameter(
            "w13",
            torch.nn.Parameter(
                torch.empty(
                    num_experts,
                    2 * intermediate_size,
                    hidden_size,
                    dtype=params_dtype,
                ),
                requires_grad=False,
            ),
        )
        layer.register_parameter(
            "w2",
            torch.nn.Parameter(
                torch.empty(
                    num_experts,
                    hidden_size,
                    intermediate_size,
                    dtype=params_dtype,
                ),
                requires_grad=False,
            ),
        )

    def process_weights_after_loading(self, layer) -> None:
        return None

    def dispatch_weight(self, layer, local_id, projection, parameter_name, tensor):
        if parameter_name == "weight" and not tensor.is_floating_point():
            raise TypeError(
                f"Unquantized MoE {projection}.weight must be floating point, "
                f"got {tensor.dtype}"
            )
        return False
