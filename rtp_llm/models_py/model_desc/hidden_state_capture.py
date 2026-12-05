from __future__ import annotations

import sys
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import torch

from rtp_llm.models_py.utils.profiler import (
    _NOOP_RECORD_FUNCTION_RANGE,
    record_function_ranges_enabled,
)

if TYPE_CHECKING:
    from rtp_llm.ops.compute_ops import PyModelOutputs
else:
    PyModelOutputs: Any = None
    if "rtp_llm.ops.compute_ops" in sys.modules:
        _compute_ops = sys.modules["rtp_llm.ops.compute_ops"]
        if _compute_ops is not None:
            try:
                PyModelOutputs = _compute_ops.PyModelOutputs
            except AttributeError:
                PyModelOutputs = None


def _py_model_outputs_cls() -> Any:
    global PyModelOutputs
    output_cls = PyModelOutputs
    if output_cls is None:
        from rtp_llm.ops.compute_ops import PyModelOutputs as _PyModelOutputs

        PyModelOutputs = _PyModelOutputs
        output_cls = _PyModelOutputs
    return output_cls

CanonicalHiddenHook = Callable[
    [torch.Tensor, torch.Tensor | None],
    torch.Tensor,
]


_CAPTURE_ALLOCATION_TYPES = (MemoryError, torch.cuda.OutOfMemoryError)
_FATAL_CAPTURE_TYPES = _CAPTURE_ALLOCATION_TYPES
try:
    from torch import AcceleratorError
except ImportError:  # Older Torch versions do not export AcceleratorError.
    pass
else:
    _FATAL_CAPTURE_TYPES += (AcceleratorError,)

try:
    from torch.distributed import DistError
except ImportError:  # Distributed support is optional.
    pass
else:
    _FATAL_CAPTURE_TYPES += (DistError,)

_ALLOCATION_MARKERS = ("out of memory", "outofmemoryerror")
_FATAL_CAPTURE_MARKERS = (
    "cuda error",
    "cuda driver error",
    "cuda runtime error",
    "hip error",
    "hip runtime error",
    "cublas_status_alloc_failed",
    "cusparse_status_alloc_failed",
    "cudnn_status_alloc_failed",
    "hipblas_status_alloc_failed",
    "rocblas_status_memory_error",
    "cublas_status_execution_failed",
    "cusparse_status_execution_failed",
    "cudnn_status_execution_failed",
    "hipblas_status_execution_failed",
    "rocblas_status_internal_error",
    "illegal memory access",
    "illegal address",
    "invalid device pointer",
    "misaligned address",
    "device-side assert",
    "device side assert",
    "launch failure",
    "launch failed",
    "launch timed out",
    "launch_failure",
    "launch_failed",
    "cudaerrorlaunchfailure",
    "hiperrorlaunchfailure",
    "cudaerrorillegaladdress",
    "cuda_error_illegal_address",
    "hiperrorillegaladdress",
    "cudaerrormemoryallocation",
    "hiperroroutofmemory",
    "nccl error",
    "collective failed",
    "collective failure",
    "collective operation timeout",
    "collective timed out",
)


def _recoverable_capture_message(error: BaseException, *, capture_only: bool = False) -> str | None:
    error_type = type(error)
    allocation = capture_only and issubclass(error_type, _CAPTURE_ALLOCATION_TYPES)
    if allocation:
        if error.__cause__ is not None or error.__context__ is not None:
            return None  # An allocation while handling another failure cannot exonerate the device.
    elif not issubclass(error_type, Exception) or issubclass(error_type, _FATAL_CAPTURE_TYPES):
        return None
    try:
        message = str(error)
    except Exception:
        # Without a message we cannot safely classify the original error as recoverable.
        return None
    lowered = message.lower()
    if not allocation and any(marker in lowered for marker in _ALLOCATION_MARKERS):
        return None
    return None if any(marker in lowered for marker in _FATAL_CAPTURE_MARKERS) else message


def is_fatal_capture_error(error: BaseException) -> bool:
    """Shared Python/C++ capture policy: typed fatal errors precede message fallback."""
    return _recoverable_capture_message(error) is None


class CaptureContext:
    """Model-instance capture plan and forward-local capture state.

    A configured model owns one inactive root context. Ordinary forwards reuse
    that object without allocating capture storage. Capture-enabled forwards
    derive an active context whose captured tensors are local to that forward.
    """

    __slots__ = (
        "_ordered_layer_ids",
        "_layer_slots",
        "_canonical_layer",
        "_canonical_final",
        "_captured_hidden_states",
        "_capture_error",
        "_allocation_fallback",
        "_supported",
        "_enabled",
        "_profile_enabled",
        "_profile_noop",
        "_record_function_fast",
    )

    def __init__(
        self,
        *,
        ordered_layer_ids: tuple[int, ...] = (),
        layer_slots: dict[int, int] | None = None,
        canonical_layer: CanonicalHiddenHook | None = None,
        canonical_final: CanonicalHiddenHook | None = None,
        captured_hidden_states: list[torch.Tensor | None] | None = None,
        supported: bool = False,
        enabled: bool = False,
    ) -> None:
        self._ordered_layer_ids = ordered_layer_ids
        self._layer_slots = layer_slots or {}
        self._canonical_layer = canonical_layer
        self._canonical_final = canonical_final
        self._captured_hidden_states = captured_hidden_states
        self._capture_error: str | None = None
        self._allocation_fallback: CaptureContext | None = None
        self._supported = supported
        self._enabled = enabled
        self._profile_enabled = False
        self._profile_noop = _NOOP_RECORD_FUNCTION_RANGE
        self._record_function_fast = None
        if enabled and record_function_ranges_enabled():
            # Snapshot before DSV4 suppresses nested ranges. Optional private APIs
            # must not prevent capture on torch builds without FUNCTION ranges.
            profiler_enabled = getattr(torch.autograd, "_profiler_enabled", None)
            if callable(profiler_enabled) and profiler_enabled():
                torch_profiler = getattr(torch._C, "_profiler", None)
                record_function_fast = getattr(
                    torch_profiler, "_RecordFunctionFast", None
                )
                if callable(record_function_fast):
                    self._record_function_fast = record_function_fast
                    self._profile_enabled = True

    @classmethod
    def unsupported(cls) -> "CaptureContext":
        return _UNSUPPORTED_CAPTURE_CONTEXT

    @classmethod
    def configured(
        cls,
        layer_ids: Sequence[int] | None,
        canonical_layer: CanonicalHiddenHook,
        canonical_final: CanonicalHiddenHook,
    ) -> "CaptureContext":
        ordered_layer_ids = tuple(layer_ids or ())
        plan = cls(
            ordered_layer_ids=ordered_layer_ids,
            layer_slots={
                layer_id: slot for slot, layer_id in enumerate(ordered_layer_ids)
            },
            canonical_layer=canonical_layer,
            canonical_final=canonical_final,
            supported=True,
        )
        if ordered_layer_ids:
            # Read-only, model-specific fallback: finalize must still run the
            # canonical hook if even the per-forward capture slots cannot be allocated.
            fallback = cls(canonical_final=canonical_final, supported=True, enabled=True)
            fallback._capture_error = "capture context allocation failed"
            plan._allocation_fallback = fallback
        return plan

    @classmethod
    def passthrough(cls) -> "CaptureContext":
        """Declare capability for a wrapper that transports packed outputs."""
        return cls(supported=True)

    @property
    def supported(self) -> bool:
        return self._supported

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def layer_ids(self) -> tuple[int, ...]:
        return self._ordered_layer_ids

    def for_forward(self, requested: bool) -> "CaptureContext":
        if not requested or not self._ordered_layer_ids:
            return self
        if self._canonical_layer is None or self._canonical_final is None:
            raise RuntimeError(
                "hidden-state capture was requested from a passthrough-only model"
            )
        try:
            return CaptureContext(
                ordered_layer_ids=self._ordered_layer_ids,
                layer_slots=self._layer_slots,
                canonical_layer=self._canonical_layer,
                canonical_final=self._canonical_final,
                captured_hidden_states=[None] * len(self._ordered_layer_ids),
                supported=True,
                enabled=True,
            )
        except _CAPTURE_ALLOCATION_TYPES as error:
            if self._allocation_fallback is None or _recoverable_capture_message(error, capture_only=True) is None:
                raise
            return self._allocation_fallback

    def _record_error(self, error: Exception) -> None:
        message = _recoverable_capture_message(error, capture_only=True)
        if message is None:
            raise error
        self._capture_error = f"{type(error).__name__}: {message}"
        self._captured_hidden_states = None

    def wants_layer(self, layer_id: int) -> bool:
        return (
            self._enabled
            and self._capture_error is None
            and layer_id in self._layer_slots
        )

    def capture_layer(
        self,
        layer_id: int,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> None:
        if not self.wants_layer(layer_id):
            return
        slot = self._layer_slots[layer_id]
        try:
            canonical_layer = self._canonical_layer
            captured_hidden_states = self._captured_hidden_states
            if canonical_layer is None or captured_hidden_states is None:
                raise RuntimeError("active capture context is missing canonical hooks")
            # Hooks consume inputs on the forward stream. Keep the result for pack:
            # a view owns its storage, while an HC reduction no longer needs its source.
            with (
                self._record_function_fast(f"hidden_state_capture.layer(layer={layer_id})")
                if self._record_function_fast is not None
                else self._profile_noop
            ):
                captured_hidden_states[slot] = canonical_layer(hidden_states, residual)
        except Exception as error:
            self._record_error(error)

    def finalize(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> PyModelOutputs:
        py_model_outputs = _py_model_outputs_cls()

        canonical_final = self._canonical_final
        if canonical_final is None:
            if self._enabled:
                raise RuntimeError(
                    "active capture context is missing canonical final hook"
                )
            return py_model_outputs(hidden_states)
        final_hidden_states = canonical_final(hidden_states, residual)
        if not self._enabled:
            return py_model_outputs(final_hidden_states)

        outputs = py_model_outputs(final_hidden_states)
        if self._capture_error is None:
            try:
                captured_hidden_states = self._captured_hidden_states
                if captured_hidden_states is None:
                    raise RuntimeError("active capture context has no forward-local storage")
                missing_layer_ids = [
                    layer_id
                    for layer_id, captured in zip(
                        self._ordered_layer_ids, captured_hidden_states
                    )
                    if captured is None
                ]
                if missing_layer_ids:
                    raise RuntimeError(
                        "hidden-state capture did not visit configured layers "
                        f"{missing_layer_ids}"
                    )
                with (
                    self._record_function_fast("hidden_state_capture.pack")
                    if self._record_function_fast is not None
                    else self._profile_noop
                ):
                    packed_hidden_states = torch.cat(
                        [
                            captured
                            for captured in captured_hidden_states
                            if captured is not None
                        ]
                        + [final_hidden_states],
                        dim=-1,
                    )
            except Exception as error:
                self._record_error(error)
            else:
                outputs.captured_hidden_states = packed_hidden_states
        outputs.capture_error = self._capture_error
        return outputs


_UNSUPPORTED_CAPTURE_CONTEXT = CaptureContext()


__all__ = ["CanonicalHiddenHook", "CaptureContext", "is_fatal_capture_error"]
