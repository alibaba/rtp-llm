import functools
import logging
from collections.abc import Mapping
from typing import Any, Optional

import torch
from torch import nn

from rtp_llm.config.layer_partition import local_layer_range
from rtp_llm.config.model_config import ModelConfig
from rtp_llm.device.device_type import DeviceType, get_device_type
from rtp_llm.model_loader.model_weight_info import ModelWeights
from rtp_llm.models_py.model_desc.block_map import (
    get_attention_inputs_value,
    select_attention_inputs_for_tag,
)
from rtp_llm.models_py.model_desc.hidden_state_capture import (
    CanonicalHiddenHook,
    CaptureContext,
)
from rtp_llm.models_py.modules import AttnImplFactory
from rtp_llm.models_py.modules.factory.attention.attn_factory import AttentionImpl
from rtp_llm.ops.compute_ops import (
    KVCache,
    PyModelInitResources,
    PyModelInputs,
    PyModelOutputs,
)
from rtp_llm.utils.model_weight import W


class GptModelBase(nn.Module):
    offload_plans: dict[tuple[int, str], Any] = {}
    _offload_signature: Any = None

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        orig_forward = cls.__dict__.get("forward")
        if orig_forward is None or getattr(orig_forward, "_offload_wrapped", False):
            return

        @functools.wraps(orig_forward)
        def _wrapped_forward(self, *args: Any, **kwargs: Any):
            if not self.offload_plans or getattr(self, "_in_offload_forward", False):
                return orig_forward(self, *args, **kwargs)
            inputs = args[0] if args else kwargs.get("inputs")
            if inputs is not None:
                self.validate_sparse_kv_offload_inputs(inputs.attention_inputs)
            self._in_offload_forward = True
            try:
                return orig_forward(self, *args, **kwargs)
            except Exception:
                self.cleanup_sparse_kv_offload_after_forward_error()
                raise
            finally:
                self._in_offload_forward = False

        _wrapped_forward._offload_wrapped = True  # type: ignore[attr-defined]
        cls.forward = _wrapped_forward  # type: ignore[assignment]

    def __init__(
        self,
        config: ModelConfig,
        parallelism_config,
        weight: ModelWeights,
        max_generate_batch_size: int,
        fmha_config=None,  # Optional FMHAConfig
        py_hw_kernel_config=None,  # Optional HWKernelConfig
    ) -> None:
        super().__init__()
        self.config = config
        self.parallelism_config = parallelism_config
        self.weight = weight
        self.fmha_config = fmha_config
        self.py_hw_kernel_config = py_hw_kernel_config
        self.decode_cascade_max_requests = (
            max_generate_batch_size
            if py_hw_kernel_config
            and getattr(py_hw_kernel_config, "enable_decode_cascade_attention", False)
            else 0
        )
        self.layer_num: int = config.num_layers
        self.vocab_size: int = config.vocab_size
        self.max_generate_batch_size = max_generate_batch_size

        self.kv_cache: Optional[KVCache] = None
        self.offload_plans: dict[tuple[int, str], Any] = {}
        self._offload_signature: Any = None
        self.device_type: DeviceType = get_device_type()
        self._mtp_aux_capture_layer_ids = tuple(
            config.capture_aux_hidden_layer_ids or ()
        )
        self._mtp_aux_capture_layer_id_set = frozenset(self._mtp_aux_capture_layer_ids)
        self._mtp_target_hidden_states: Optional[torch.Tensor] = None
        self._mtp_target_graph_buffer: Optional[torch.Tensor] = None
        self._mtp_target_prompt_buffer: Optional[torch.Tensor] = None
        self._mtp_aux_capture_buffer: Optional[torch.Tensor] = None
        self._mtp_aux_capture_rows = 0
        self._mtp_aux_capture_index = 0
        self._mtp_aux_capture_expected_parts = 0

        self._capture_context = CaptureContext.unsupported()
        self._decode_gate = None
        self._dynamic_decode_enabled = False
        self.decode_backend_plan = {}

    def set_decode_backend_gate(self, names) -> None:
        from rtp_llm.models_py.modules.factory.attention.attn_factory import (
            DECODE_MHA_IMPS,
        )

        self.decode_backend_plan.clear()
        if names is None:
            self._decode_gate = None
            return
        registry = {cls.__name__: cls for cls in DECODE_MHA_IMPS}
        if not names or any(name not in registry for name in names):
            raise ValueError("decode gate contains no backend or an unknown backend")
        self._decode_gate = frozenset(registry[name] for name in names)

    def configure_dynamic_decode(self, enabled: bool) -> None:
        if enabled and not self._decode_gate:
            raise RuntimeError(
                "dynamic decode cannot start before precision qualification"
            )
        if enabled and getattr(self.config, "headwise_config", None) is not None:
            logging.warning(
                "dynamic decode disabled, falling back to static path: "
                "precision gate does not qualify headwise attention"
            )
            enabled = False
        self._dynamic_decode_enabled = enabled
        self.decode_backend_plan.clear()

    def _init_capture_context(
        self,
        canonical_layer: CanonicalHiddenHook,
        canonical_final: CanonicalHiddenHook,
    ) -> None:
        self._capture_context = CaptureContext.configured(
            self.config.hidden_state_capture_layer_ids,
            canonical_layer,
            canonical_final,
        )

    def _init_capture_passthrough(self) -> None:
        self._capture_context = CaptureContext.passthrough()

    def _disable_capture_context(self) -> None:
        self._capture_context = CaptureContext.unsupported()

    @property
    def supports_hidden_state_capture(self) -> bool:
        return self._capture_context.supported

    def capture_context(self, requested: bool) -> CaptureContext:
        return self._capture_context.for_forward(requested)

    def layer_ids(self) -> range:
        """Global layer IDs constructed and executed by this model instance."""
        return local_layer_range(self.config, self.parallelism_config)

    @property
    def owns_model_input(self) -> bool:
        """Whether this instance owns the model's first decoder layer."""
        return 0 in self.layer_ids()

    @property
    def owns_model_output(self) -> bool:
        """Whether this instance owns the model's final decoder layer."""
        return self.layer_num - 1 in self.layer_ids()

    def make_empty_intermediate_tensors(self, hidden_template: Any) -> dict[str, Any]:
        """Build this model's stage-boundary inputs for stage-local PP warmup."""
        return {"hidden_states": hidden_template}

    def get_eplb_layers(self):
        """Return the model's initialized, layer-indexed EPLB descriptors."""
        raise NotImplementedError(f"{type(self).__name__} does not support EPLB")

    def initialize(self, init_resource: PyModelInitResources) -> bool:
        if init_resource.kv_cache is None:
            self.release_kv_cache()
            return True
        self.kv_cache = init_resource.kv_cache
        if self.kv_cache is not None:
            num_layers = self.kv_cache.layer_count
            layer0_caches = (
                self.kv_cache.get_layer_cache_groups(0) if num_layers > 0 else []
            )
            layer0_shapes = [cache.kv_cache_base.shape for cache in layer0_caches]
            layer0_scale_count = sum(
                cache.kv_scale_base is not None and cache.kv_scale_base.numel() > 0
                for cache in layer0_caches
            )
            logging.info(
                f"GptModelBase initialized with "
                f"num_kv_layers={num_layers}, "
                f"layer0_kv_cache_shapes={layer0_shapes}, "
                f"layer0_scale_groups={layer0_scale_count}, "
            )
        return True

    def offload_max_write_rows(
        self,
        max_batch_size: Optional[int] = None,
        gen_num_per_cycle: Optional[int] = None,
    ) -> int:
        batch = (
            self.max_generate_batch_size
            if max_batch_size is None
            else int(max_batch_size)
        )
        gen = (
            int(self.config.gen_num_per_cycle)
            if gen_num_per_cycle is None
            else int(gen_num_per_cycle)
        )
        return batch * max(1, gen + 1)

    def release_model_kv_cache_resources(self) -> None:
        """Release model-specific references to the cache being detached."""

    def release_model_offload_resources(self) -> None:
        """Release attention adapters and staging separately from other state."""

    def release_sparse_kv_offload(self) -> None:
        """Release only buffers separately budgeted by offload capacity sizing."""
        runtimes = {
            plan.runtime for plan in getattr(self, "offload_plans", {}).values()
        }
        for runtime in runtimes:
            runtime.drain()
            runtime.transfer_stream.synchronize()
        # Writes and writer staging run on the compute stream. Joining only
        # the fetch stream is insufficient before freeing/replacing them.
        for device in {runtime.device for runtime in runtimes}:
            torch.cuda.current_stream(device).synchronize()
        self.release_model_offload_resources()
        self.offload_plans = {}
        self._offload_signature = None

    def release_kv_cache(self) -> None:
        """Detach temporary warmup storage before production capacity is sized."""
        self.release_sparse_kv_offload()
        self.release_model_kv_cache_resources()
        self.kv_cache = None

    def reset_sparse_kv_offload(self) -> None:
        runtimes = {
            plan.runtime for plan in getattr(self, "offload_plans", {}).values()
        }
        for runtime in runtimes:
            runtime.drain()
            runtime.reset()

    def cleanup_sparse_kv_offload_after_forward_error(self) -> None:
        if not getattr(self, "offload_plans", {}) or not torch.cuda.is_initialized():
            return
        try:
            if torch.cuda.is_current_stream_capturing():
                return
            # The failed forward may have enqueued fetches without recording
            # their ready events. reset() joins the whole transfer stream.
            self.reset_sparse_kv_offload()
            torch.cuda.current_stream().synchronize()
        except Exception:
            logging.exception("Failed to drain sparse KV offload after forward error")

    def validate_sparse_kv_offload_inputs(self, attention_inputs: Any) -> None:
        if not getattr(self, "offload_plans", {}):
            return
        groups = (
            attention_inputs.values()
            if isinstance(attention_inputs, Mapping)
            else (attention_inputs,)
        )
        for attn in groups:
            if (
                bool(getattr(attn, "is_prefill", False))
                and not bool(getattr(attn, "is_target_verify", False))
                and not bool(getattr(attn, "is_draft_extend", False))
            ):
                raise ValueError(
                    "sparse KV offload does not support ordinary context prefill; "
                    "only decode, target verify and draft extend are supported"
                )

    def sparse_kv_offload_error_tensor(self) -> Optional[torch.Tensor]:
        """Return the shared scalar error tensor when all runtimes share one."""
        runtimes = {
            plan.runtime for plan in getattr(self, "offload_plans", {}).values()
        }
        if not runtimes:
            return None
        unique_errors: dict[int, torch.Tensor] = {}
        for runtime in runtimes:
            err = getattr(runtime, "error", None)
            if (
                not isinstance(err, torch.Tensor)
                or not err.is_cuda
                or err.dtype != torch.int32
                or err.numel() != 1
            ):
                return None
            unique_errors[err.data_ptr()] = err.reshape(())
        if len(unique_errors) == 1:
            return next(iter(unique_errors.values()))
        return None

    def check_sparse_kv_offload_errors(self) -> None:
        """Check device guards after eager execution AND CUDA graph replay.

        Keep this on the GPU: a healthy step must not acquire an extra CPU/GPU
        barrier. This production assertion is independent of TRITON_DEBUG;
        an internal cache invariant violation fails at the next CUDA boundary.
        """
        runtimes = {
            plan.runtime for plan in getattr(self, "offload_plans", {}).values()
        }
        if not runtimes:
            return
        for runtime in runtimes:
            runtime.drain()
        unique_errors: dict[int, torch.Tensor] = {}
        for runtime in runtimes:
            err = runtime.error
            unique_errors[err.data_ptr()] = err.reshape(())
        errors = list(unique_errors.values())
        condition = (
            errors[0].eq(0)
            if len(errors) == 1
            else torch.stack(errors).eq(0).all()
        )
        torch._assert_async(
            condition,
            "sparse KV offload: invalid row/request identity or insufficient hot-cache capacity/quota",
        )

    def prepare_fmha_impl(
        self,
        inputs: PyModelInputs,
        is_cuda_graph: bool = False,
        cuda_graph_selection_mode: Optional[str] = None,
    ) -> AttentionImpl | dict[str, AttentionImpl]:
        attention_inputs = get_attention_inputs_value(inputs)
        self.validate_sparse_kv_offload_inputs(attention_inputs)
        if getattr(self, "_dynamic_decode_enabled", False) and is_cuda_graph:
            from rtp_llm.config.cuda_graph import CudaGraphSelectionMode
            from rtp_llm.models_py.modules.factory.attention.dispatch.backend_selector import (
                instantiate_decode_backend,
                select_decode_backend,
            )

            mode = CudaGraphSelectionMode(
                cuda_graph_selection_mode or CudaGraphSelectionMode.DECODE_GRAPH
            )
            primary = (
                next(iter(attention_inputs.values()))
                if isinstance(attention_inputs, Mapping)
                else attention_inputs
            )
            if mode == CudaGraphSelectionMode.DECODE_GRAPH and not primary.is_prefill:
                if isinstance(attention_inputs, Mapping) and len(attention_inputs) != 1:
                    raise RuntimeError(
                        "dynamic decode does not support multiple cache groups"
                    )
                primary.headwise_config = getattr(self.config, "headwise_config", None)
                primary.is_cuda_graph = True
                batch = primary.input_lengths.numel()
                if batch not in self.decode_backend_plan:
                    selected = select_decode_backend(self, primary, self._decode_gate)
                    if selected is not None:
                        self.decode_backend_plan[batch] = selected
                    else:
                        logging.warning(
                            "dynamic decode static fallback batch=%d: no eligible "
                            "backend for this CUDA Graph bucket",
                            batch,
                        )
                if batch in self.decode_backend_plan:
                    cls = self.decode_backend_plan[batch]
                    instance = instantiate_decode_backend(self, primary, cls)
                    logging.info(
                        "dynamic decode capture batch=%d backend=%s",
                        batch,
                        cls.__name__,
                    )
                    if isinstance(attention_inputs, Mapping):
                        return {next(iter(attention_inputs)): instance}
                    return instance
        if isinstance(attention_inputs, Mapping):
            fmha_group_tags = self._get_fmha_group_tags()
            selected_group_inputs = (
                attention_inputs.items()
                if fmha_group_tags is None
                else (
                    (tag, select_attention_inputs_for_tag(attention_inputs, tag))
                    for tag in fmha_group_tags
                )
            )
            return {
                tag: AttnImplFactory.get_fmha_impl(
                    model_config=self.config,
                    parallelism_config=self.parallelism_config,
                    weight=self.weight,
                    attn_inputs=group_inputs,
                    fmha_config=self.fmha_config,
                    hw_kernel_config=self.py_hw_kernel_config,
                    is_cuda_graph=is_cuda_graph,
                    cuda_graph_selection_mode=cuda_graph_selection_mode,
                    decode_cascade_max_requests=getattr(
                        self, "decode_cascade_max_requests", 0
                    ),
                )
                for tag, group_inputs in selected_group_inputs
            }
        return AttnImplFactory.get_fmha_impl(
            model_config=self.config,
            parallelism_config=self.parallelism_config,
            weight=self.weight,
            attn_inputs=attention_inputs,
            fmha_config=self.fmha_config,
            hw_kernel_config=self.py_hw_kernel_config,
            is_cuda_graph=is_cuda_graph,
            cuda_graph_selection_mode=cuda_graph_selection_mode,
            decode_cascade_max_requests=getattr(self, "decode_cascade_max_requests", 0),
        )

    def _get_fmha_group_tags(self) -> Optional[list[str]]:
        """Model hook: None means every attention-input tag requires FMHA."""
        return None

    def _aux_hidden_capture_parts(self) -> tuple[int, int]:
        """Count configured boundaries before and through this model's layers."""
        if not self._mtp_aux_capture_layer_ids:
            return 0, 0
        layer_ids = self.layer_ids()
        previous_parts = sum(
            layer_id < layer_ids[0] for layer_id in self._mtp_aux_capture_layer_ids
        )
        expected_parts = sum(
            layer_id <= layer_ids[-1] for layer_id in self._mtp_aux_capture_layer_ids
        )
        return previous_parts, expected_parts

    def begin_aux_hidden_capture(
        self,
        hidden_states: torch.Tensor,
        is_target_verify: bool,
        upstream_hidden: Optional[torch.Tensor] = None,
    ) -> None:
        """Capture this model's configured layers after any upstream prefix.

        Prompt and verify use separate grow-only buffers so prompt growth does
        not change the addresses used by decode graphs. The executor snapshots
        PP outputs before another forward can reuse these buffers.
        """
        self._mtp_target_hidden_states = None
        self._mtp_aux_capture_buffer = None
        self._mtp_aux_capture_rows = int(hidden_states.shape[0])
        previous_parts, expected_parts = self._aux_hidden_capture_parts()
        # Local captures append after the slots supplied by upstream stages.
        self._mtp_aux_capture_index = previous_parts
        self._mtp_aux_capture_expected_parts = expected_parts

        if expected_parts == 0:
            return

        hidden_width = int(hidden_states.shape[-1])
        width = expected_parts * hidden_width
        buffer = (
            self._mtp_target_graph_buffer
            if is_target_verify
            else self._mtp_target_prompt_buffer
        )
        if (
            buffer is None
            or int(buffer.shape[0]) < self._mtp_aux_capture_rows
            or int(buffer.shape[1]) != width
            or buffer.dtype != hidden_states.dtype
            or buffer.device != hidden_states.device
        ):
            buffer = torch.empty(
                (self._mtp_aux_capture_rows, width),
                dtype=hidden_states.dtype,
                device=hidden_states.device,
            )
            if is_target_verify:
                self._mtp_target_graph_buffer = buffer
            else:
                self._mtp_target_prompt_buffer = buffer
        self._mtp_aux_capture_buffer = buffer[: self._mtp_aux_capture_rows]
        if previous_parts:
            prefix_width = previous_parts * hidden_width
            self._mtp_aux_capture_buffer[:, :prefix_width].copy_(upstream_hidden)

    def capture_aux_hidden(
        self,
        layer_id: int,
        hidden_states: torch.Tensor,
        residual: Optional[torch.Tensor] = None,
    ) -> None:
        """Materialize one configured decoder-layer boundary into the capture."""
        if layer_id not in self._mtp_aux_capture_layer_id_set:
            return

        buffer = self._mtp_aux_capture_buffer
        if buffer is None:
            raise RuntimeError(
                "auxiliary hidden capture was not initialized for this forward"
            )
        hidden_width = int(hidden_states.shape[-1])
        start = self._mtp_aux_capture_index * hidden_width
        target = buffer[: self._mtp_aux_capture_rows, start : start + hidden_width]
        if residual is None:
            target.copy_(hidden_states)
        else:
            # Qwen3Next keeps the layer-boundary value split between the fused
            # residual and hidden tensors. DSpARK was trained on their sum.
            torch.add(hidden_states, residual, out=target)
        self._mtp_aux_capture_index += 1

    def finish_aux_hidden_capture(self) -> None:
        """Validate this stage's prefix; only a complete target publishes it."""
        expected_parts = self._mtp_aux_capture_expected_parts
        if expected_parts == 0:
            return
        if self._mtp_aux_capture_index != expected_parts:
            raise RuntimeError(
                "auxiliary hidden capture missed configured layers: "
                f"captured={self._mtp_aux_capture_index}, expected={expected_parts}"
            )
        if self._mtp_aux_capture_buffer is None:
            raise RuntimeError("auxiliary hidden capture buffer is unavailable")
        if self.owns_model_output:
            self._mtp_target_hidden_states = self._mtp_aux_capture_buffer

    def get_mtp_target_hidden_states(self, num_tokens: int) -> Optional[torch.Tensor]:
        hidden = self._mtp_target_hidden_states
        if hidden is None:
            return None
        if num_tokens < 0:
            return hidden
        if num_tokens > hidden.shape[0]:
            raise RuntimeError(
                f"requested {num_tokens} MTP target rows from "
                f"{hidden.shape[0]} captured rows"
            )
        return hidden[:num_tokens]

    def forward(self, inputs: PyModelInputs, fmha_impl: Any = None) -> PyModelOutputs:
        raise NotImplementedError("forward method must be implemented in subclass")
