"""DashSc gRPC wire codec: parse ``ModelInferRequest`` tensors; build ``ModelStreamInferResponse``.

Merged from the original ``dash_sc_grpc_request`` / ``_response_real`` modules
so the single public entry is now this file.

Defaults for ``SamplingParams`` align with ``rtp_llm.config.generate_config.GenerateConfig``
(same field names).
"""

from __future__ import annotations

import hashlib
import json
import logging
import struct
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from enum import IntEnum
from functools import cache
from itertools import chain
from typing import TYPE_CHECKING, Any, Iterator, NamedTuple

import torch

from rtp_llm.config.dsv41_config import v41_image_detail_size
from rtp_llm.config.glm54_image import image_detail_max_pixels
from rtp_llm.config.response_format import parse_response_format
from rtp_llm.config.thinking_mode import INT32_MAX
from rtp_llm.dash_sc.proto import predict_v2_pb2
from rtp_llm.dash_sc.structural_tag import (
    DashScStructuralTagError,
    adapt_dashscope_tool_call_wrapper_to_tag,
    structural_tag_from_response_format,
    validate_structural_tag_shape,
)
from rtp_llm.server.request_headers import (
    extract_request_headers,
    extract_workspace_region,
    greennet_request_fields,
)
from rtp_llm.utils.base_model_datatypes import (
    GenerateOutput,
    GenerateOutputs,
    MMUrlType,
)

if TYPE_CHECKING:
    from rtp_llm.config.generate_config import GenerateConfig
    from rtp_llm.utils.base_model_datatypes import AuxInfo

_INT32_MIN = -2_147_483_648
_DEFAULT_MAX_NEW_TOKENS = 32000

_LOGGING_CONSENT_HEADERS = {
    "x-dashscope-loggingconsent",
    "x-dashscope-inner-loggingconsent",
}


def is_logging_consent_allowed(headers: Iterable[tuple[object, object]]) -> bool:
    """Allow absent consent or 'all', ignoring case without trimming values."""
    for key, value in headers:
        if value is None or str(key).lower() not in _LOGGING_CONSENT_HEADERS:
            continue
        if not isinstance(value, str) or value.lower() != "all":
            return False
    return True


class LLMFinishReason(IntEnum):
    """Mirrors dashllm.core.enums.enums.LLMFinishReason values."""

    STOP = 0
    LENGTH = 1
    STREAMING = 2
    STOP_WORDS_LIST = 3
    STOP_FORCE = 4
    TASK_LIST_FULL = 5
    TIME_OUT_FOR_FIRST_TOKEN = 6
    STOP_FROM_ENGINE = 7
    STOP_ENGINE_PARAM = 8
    STOP_ENGINE_ERROR = 9
    ABORT = 10
    PREFILL_RETRY = 11
    DECODE_RETRY = 12
    STOP_TIMEOUT = 13
    INNER_ENGINE_STUCK = 501
    INNER_ENGINE_ERROR = 502
    INNER_GENERATE_EXIT = 503
    STOP_ENGINE_INVALID_OUTPUT = 504
    USE_PARAMETER_STATUS = 1000


class DashErrorSpec(NamedTuple):
    error_no: int
    finish_reason: int
    status_code: int
    status_name: str


DASHSERVING_INNER_ENGINE_ERROR_NO = 19

DASH_ERROR_BAD_REQUEST = DashErrorSpec(
    error_no=LLMFinishReason.STOP_ENGINE_PARAM,
    # USE_PARAMETER_STATUS tells DashScope api-server to use the explicit
    # status_* response parameters instead of mapping STOP_ENGINE_PARAM to a
    # generic 500 EngineAbort. Keep error_no=8 for compatibility and metrics.
    finish_reason=LLMFinishReason.USE_PARAMETER_STATUS,
    status_code=400,
    status_name="InvalidParameter",
)
DASH_ERROR_DATA_INSPECTION = DashErrorSpec(
    error_no=LLMFinishReason.STOP_ENGINE_PARAM,
    finish_reason=LLMFinishReason.USE_PARAMETER_STATUS,
    status_code=400,
    status_name="DataInspectionFailed",
)
DASH_ERROR_TOO_LONG = DashErrorSpec(
    error_no=LLMFinishReason.STOP_ENGINE_PARAM,
    finish_reason=LLMFinishReason.USE_PARAMETER_STATUS,
    status_code=413,
    status_name="InvalidParameter",
)
DASH_ERROR_UNSUPPORTED = DashErrorSpec(
    error_no=LLMFinishReason.STOP_ENGINE_PARAM,
    finish_reason=LLMFinishReason.USE_PARAMETER_STATUS,
    status_code=422,
    status_name="InvalidParameter",
)
# NOTE: finish_reason must be USE_PARAMETER_STATUS for any spec whose
# status_code differs from what the DashScope api-server would derive via
# LlmFinishReasonUtils.finishReasonToStatusCode().  The api-server only
# passes the explicit status_code (from the error_msg JSON) through verbatim
# when finish_reason == USE_PARAMETER_STATUS (1000); otherwise it re-derives
# HTTP from the finish_reason code, which maps most non-trivial codes to
# InternalError.EngineAbort/500.  error_no is kept at the semantic value for
# downstream metric/labelling; only finish_reason is remapped.
# Mirrors the STOP_ENGINE_PARAM→USE_PARAMETER_STATUS translation that
# dashllm's processor.py (L1438-1442) applies at the wire boundary.
DASH_ERROR_CAPACITY = DashErrorSpec(
    error_no=LLMFinishReason.TASK_LIST_FULL,
    finish_reason=LLMFinishReason.USE_PARAMETER_STATUS,
    status_code=503,
    status_name="ServiceUnavailable",
)
# Auto-TPM victim preemption (Master 8429 PRIORITY_PREEMPTED): the request was
# already dispatched and then cancelled as a victim of a strictly
# higher-priority request.  Distinct from generic capacity backpressure
# (DASH_ERROR_CAPACITY): error_no carries ABORT(10) for downstream
# metric/labelling, status_name is Throttling.Aborted, and finish_reason is
# USE_PARAMETER_STATUS so the api-server passes the explicit 429 through
# verbatim (same wire convention as the specs above).
DASH_ERROR_AUTO_TPM_PREEMPTED = DashErrorSpec(
    error_no=LLMFinishReason.ABORT,
    finish_reason=LLMFinishReason.USE_PARAMETER_STATUS,
    status_code=429,
    status_name="Throttling.Aborted",
)
DASH_ERROR_ADMISSION_OVERLOADED = DashErrorSpec(
    error_no=LLMFinishReason.TASK_LIST_FULL,
    finish_reason=LLMFinishReason.USE_PARAMETER_STATUS,
    status_code=429,
    status_name="Throttling.ServiceOverloaded",
)
DASH_ERROR_RESOURCE_EXHAUSTED = DashErrorSpec(
    error_no=LLMFinishReason.TASK_LIST_FULL,
    finish_reason=LLMFinishReason.USE_PARAMETER_STATUS,
    status_code=429,
    status_name="Throttling.ResourceExhausted",
)
DASH_ERROR_TIMEOUT = DashErrorSpec(
    error_no=LLMFinishReason.STOP_TIMEOUT,
    finish_reason=LLMFinishReason.USE_PARAMETER_STATUS,
    status_code=504,
    status_name="GatewayTimeout",
)
DASH_ERROR_INVALID_OUTPUT = DashErrorSpec(
    error_no=LLMFinishReason.STOP_ENGINE_INVALID_OUTPUT,
    finish_reason=LLMFinishReason.STOP_ENGINE_INVALID_OUTPUT,
    status_code=500,
    status_name="InternalError",
)
DASH_ERROR_ABORT = DashErrorSpec(
    error_no=LLMFinishReason.ABORT,
    finish_reason=LLMFinishReason.USE_PARAMETER_STATUS,
    status_code=499,
    status_name="ClientClosedRequest",
)
DASH_ERROR_INTERNAL = DashErrorSpec(
    error_no=DASHSERVING_INNER_ENGINE_ERROR_NO,
    finish_reason=LLMFinishReason.INNER_ENGINE_ERROR,
    status_code=500,
    status_name="InternalError",
)


class DashScParameterError(ValueError):
    """Explicit user-parameter parse/validation error for dash-sc gRPC."""


class DashScInputIdsError(RuntimeError):
    """Input IDs cannot be represented by the engine's INT32 tensor."""


# ----------------------------------------------------------------------------
# Low-level tensor decoding helpers (shared by request parsing and access log)
# ----------------------------------------------------------------------------


def unpack_int_tensor_flat(datatype: str, raw: bytes | None) -> list[int] | None:
    """Bulk unpack INT32/INT64 little-endian tensor bytes.

    Returns ``None`` if ``raw`` is missing / misaligned / has an unsupported ``datatype``.
    One ``struct.unpack`` call instead of a per-element list comprehension.
    """
    if raw is None or not raw:
        return None
    if datatype == "INT32":
        if len(raw) & 3:
            return None
        n = len(raw) >> 2
        return list(struct.unpack(f"<{n}i", raw)) if n else []
    if datatype == "INT64":
        if len(raw) & 7:
            return None
        n = len(raw) >> 3
        return [int(x) for x in struct.unpack(f"<{n}q", raw)] if n else []
    return None


def _find_input_raw(request, tensor_name: str):
    """Return ``(InferInputTensor | None, raw bytes | None)`` for ``tensor_name``."""
    for i, inp in enumerate(request.inputs):
        if inp.name != tensor_name:
            continue
        if i >= len(request.raw_input_contents):
            return inp, None
        return inp, request.raw_input_contents[i]
    return None, None


def _parse_int_tensor_flat(inp, raw: bytes | None) -> list[int] | None:
    if raw is None:
        return None
    return unpack_int_tensor_flat(inp.datatype, raw)


def _parse_optional_scalar_int(request, tensor_name: str) -> int | None:
    inp, raw = _find_input_raw(request, tensor_name)
    if inp is None or raw is None:
        return None
    ids = _parse_int_tensor_flat(inp, raw)
    if not ids:
        return None
    return int(ids[0])


def _parse_optional_scalar_float(request, tensor_name: str) -> float | None:
    inp, raw = _find_input_raw(request, tensor_name)
    if inp is None or raw is None or not raw:
        return None
    dt = inp.datatype
    if dt == "FP32" and len(raw) >= 4:
        return float(struct.unpack_from("<f", raw, 0)[0])
    if dt == "FP64" and len(raw) >= 8:
        return float(struct.unpack_from("<d", raw, 0)[0])
    # Tolerate integer-typed scalars as floats (e.g. top_p arriving as INT32 1).
    if dt == "INT32" and len(raw) >= 4:
        return float(struct.unpack_from("<i", raw, 0)[0])
    if dt == "INT64" and len(raw) >= 8:
        return float(struct.unpack_from("<q", raw, 0)[0])
    return None


def _parse_optional_parameter_int(request, param_name: str) -> int | None:
    """Read a scalar int from ``request.parameters``.

    DashScope-serving usually sends request controls as tensors, but some proxy
    paths put scalar knobs into the Triton ``parameters`` map. Accept both native
    int64 and numeric strings so the hot path does not silently fall back to
    defaults when the wire shape changes.
    """
    if param_name not in request.parameters:
        return None
    p = request.parameters[param_name]
    if p.HasField("int64_param"):
        return int(p.int64_param)
    if p.HasField("string_param"):
        s = str(p.string_param).strip()
        if not s:
            return None
        try:
            return int(s)
        except ValueError:
            return None
    if p.HasField("bool_param"):
        return 1 if p.bool_param else 0
    return None


def _parse_optional_parameter_bool(request, param_name: str) -> bool | None:
    if param_name not in request.parameters:
        return None
    p = request.parameters[param_name]
    if p.HasField("bool_param"):
        return bool(p.bool_param)
    if p.HasField("int64_param"):
        return _parse_optional_bool(p.int64_param)
    if p.HasField("string_param"):
        return _parse_optional_bool(p.string_param)
    return None


def _parse_optional_parameter_string(request, param_name: str) -> str | None:
    if param_name not in request.parameters:
        return None
    p = request.parameters[param_name]
    if not p.HasField("string_param"):
        return None
    value = str(p.string_param).strip()
    return value or None


def _parse_optional_int_value(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return int(value)
    s = str(value).strip()
    if not s:
        return None
    try:
        return int(s)
    except ValueError:
        try:
            return int(float(s))
        except ValueError:
            return None


def _parse_optional_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if value is None:
        return None
    s = str(value).strip().lower()
    if not s:
        return None
    if s in {"1", "true", "yes", "y", "on", "enable", "enabled"}:
        return True
    if s in {"0", "false", "no", "n", "off", "disable", "disabled"}:
        return False
    return None


def parse_ds_header_attributes(
    request: predict_v2_pb2.ModelInferRequest,
) -> dict[str, Any]:
    """Parse ``ds_header_attributes`` into a lower-case-key dict.

    The value is a JSON string produced by dashscope-serving. Returning an empty
    dict on malformed input preserves inference while keeping the parser
    defensive against partial or legacy requests.
    """
    if "ds_header_attributes" not in request.parameters:
        return {}
    p = request.parameters["ds_header_attributes"]
    if not p.HasField("string_param") or not p.string_param:
        return {}
    try:
        attrs = json.loads(p.string_param)
    except Exception as e:
        logging.warning("failed to parse ds_header_attributes: %s", e)
        return {}
    if not isinstance(attrs, dict):
        return {}
    normalized = {str(k).lower(): v for k, v in attrs.items()}
    # Case folding can overwrite an explicitly lowercase estimated-usage key.
    for name in _ESTIMATED_USAGE_HEADERS:
        if name in attrs:
            normalized[name] = attrs[name]
    # Empty aliases from upstream must not erase a real request identity.
    normalized.update(extract_request_headers(attrs))
    return normalized


def _dict_get_case_insensitive(value: Any, key: str) -> Any:
    if not isinstance(value, dict):
        return None
    lower_key = key.lower()
    if lower_key in _ESTIMATED_USAGE_HEADERS and lower_key in value:
        return value[lower_key]
    for k, v in value.items():
        if str(k).lower() == lower_key:
            return v
    return None


def _nested_get_case_insensitive(value: Any, path: tuple[str, ...]) -> Any:
    cur = value
    for key in path:
        cur = _dict_get_case_insensitive(cur, key)
        if cur is None:
            return None
    return cur


def _lookup_ds_request_control(attrs: dict[str, Any], name: str) -> Any:
    """Find a Dash request control in common ds_header_attributes layouts."""
    direct = _dict_get_case_insensitive(attrs, name)
    if direct is not None:
        return direct
    for prefix in (
        ("parameters",),
        ("body",),
        ("body", "parameters"),
        ("payload",),
        ("payload", "parameters"),
        ("request",),
        ("request", "parameters"),
    ):
        value = _nested_get_case_insensitive(attrs, prefix + (name,))
        if value is not None:
            return value
    return None


def _is_openai_compatible_request(
    request: predict_v2_pb2.ModelInferRequest,
    ds_attrs: dict[str, Any] | None = None,
) -> bool:
    attrs = ds_attrs if ds_attrs is not None else parse_ds_header_attributes(request)
    path = str(attrs.get("x-envoy-original-path", "")).lower()
    raw_path = str(attrs.get("x-dashscope-inner-rawhttppath", "")).lower()
    baggage = str(attrs.get("baggage", "")).lower()
    return any(
        marker in text
        for text in (path, raw_path, baggage)
        for marker in ("/compatible-mode/", "/api-openai/")
    )


def _normalize_non_empty_str(value: Any) -> str | None:
    if value is None:
        return None
    s = str(value).strip()
    return s if s else None


def _jsonable_to_string(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return _normalize_non_empty_str(value)


_REASONING_EFFORT_ALIASES: dict[str, str | None] = {
    "none": None,
    "minimum": "minimum",
    "low": "low",
    "medium": "medium",
    "high": "high",
    "xhigh": "xhigh",
    "max": "xhigh",
}


def _extract_reasoning_effort_value(value: Any) -> str | None:
    """Read Dash/OpenAI reasoning_effort shapes and normalize max -> xhigh."""
    if value is None:
        return None
    parsed = value
    if isinstance(value, str):
        s = value.strip()
        if not s:
            return None
        try:
            parsed = json.loads(s)
        except Exception:
            parsed = s
    if isinstance(parsed, dict):
        nested = _dict_get_case_insensitive(parsed, "effort")
        if nested is None:
            nested = _dict_get_case_insensitive(parsed, "reasoning_effort")
        return _extract_reasoning_effort_value(nested)
    if isinstance(parsed, list):
        for item in parsed:
            normalized = _extract_reasoning_effort_value(item)
            if normalized is not None:
                return normalized
        return None
    effort = str(parsed).strip().lower()
    return _REASONING_EFFORT_ALIASES.get(effort)


def _parse_optional_parameter_reasoning_effort(request, param_name: str) -> str | None:
    if param_name not in request.parameters:
        return None
    p = request.parameters[param_name]
    if p.HasField("string_param"):
        return _extract_reasoning_effort_value(p.string_param)
    return None


def _parse_response_format_value(value: Any) -> Any:
    """Parse Dash wire shapes to the OpenAI response_format object contract."""
    if value is None:
        return None
    parsed = value
    while isinstance(parsed, (str, list)):
        if isinstance(parsed, list):
            if not parsed:
                return None
            parsed = parsed[0]
            continue
        s = parsed.strip()
        if not s:
            return None
        try:
            parsed = json.loads(s)
        except Exception:
            raise DashScParameterError("invalid response_format") from None
    return parsed


def _parse_guided_json_response_format(value: Any) -> dict[str, Any] | None:
    """Normalize Dash/dashllm guided_json to response_format json_schema."""
    if value is None:
        return None
    schema = value
    if isinstance(schema, str):
        s = schema.strip()
        if not s:
            return None
        try:
            schema = json.loads(s)
        except Exception:
            schema = s
    if isinstance(schema, list):
        if not schema:
            return None
        schema = schema[0]
        if isinstance(schema, str):
            s = schema.strip()
            if not s:
                return None
            try:
                schema = json.loads(s)
            except Exception:
                schema = s
    return {"type": "json_schema", "json_schema": {"schema": schema}}


def _decode_structural_tag_payload(
    value: Any, field_name: str
) -> dict[str, Any] | None:
    if value is None:
        return None
    while isinstance(value, (str, list)):
        if isinstance(value, list):
            if not value:
                return None
            value = value[0]
            continue
        s = value.strip()
        if not s:
            return None
        try:
            value = json.loads(s)
        except Exception:
            raise DashScParameterError(f"invalid {field_name}") from None
    if not isinstance(value, dict):
        raise DashScParameterError(f"invalid {field_name}: $ must be an object")
    try:
        validate_structural_tag_shape(value, field_name)
    except DashScStructuralTagError as e:
        raise DashScParameterError(str(e)) from None
    return adapt_dashscope_tool_call_wrapper_to_tag(value)


def _parse_grammar_controls(
    request: predict_v2_pb2.ModelInferRequest,
    ds_attrs: dict[str, Any] | None = None,
) -> tuple[str | None, bool, str | None]:
    response_format = _parse_optional_parameter_string(request, "response_format")
    guided_json = _parse_optional_parameter_string(request, "guided_json")
    json_format_value = _parse_optional_parameter_bool(request, "json_format")
    ds_attrs = ds_attrs if ds_attrs is not None else parse_ds_header_attributes(request)

    response_format = _parse_response_format_value(response_format)
    if response_format is None:
        response_format = _parse_response_format_value(
            _lookup_ds_request_control(ds_attrs, "response_format")
        )

    guided_response_format = _parse_guided_json_response_format(guided_json)
    if guided_response_format is None:
        guided_response_format = _parse_guided_json_response_format(
            _lookup_ds_request_control(ds_attrs, "guided_json")
        )
    if guided_response_format is not None:
        response_format = guided_response_format

    if json_format_value is None:
        json_format_value = _parse_optional_bool(
            _lookup_ds_request_control(ds_attrs, "json_format")
        )

    raw_structural_tag = _parse_optional_parameter_string(
        request, "tool_call_structural_tag"
    )
    if raw_structural_tag is None:
        raw_structural_tag = _parse_optional_parameter_string(request, "structural_tag")
    if raw_structural_tag is None:
        raw_structural_tag = _lookup_ds_request_control(
            ds_attrs, "tool_call_structural_tag"
        )
    if raw_structural_tag is None:
        raw_structural_tag = _lookup_ds_request_control(ds_attrs, "structural_tag")

    structural_tag = _decode_structural_tag_payload(
        raw_structural_tag, "tool_call_structural_tag"
    )

    if isinstance(response_format, dict):
        if response_format.get("type") == "structural_tag":
            try:
                response_structural_tag = structural_tag_from_response_format(
                    response_format, "response_format"
                )
            except DashScStructuralTagError as e:
                raise DashScParameterError(str(e)) from None
            response_structural_tag = adapt_dashscope_tool_call_wrapper_to_tag(
                response_structural_tag
            )
            if structural_tag is None:
                structural_tag = response_structural_tag
            response_format = None

    return (
        _jsonable_to_string(response_format),
        bool(json_format_value),
        _jsonable_to_string(structural_tag),
    )


def _parse_stop_words_list_input(
    request: predict_v2_pb2.ModelInferRequest,
) -> tuple[tuple[int, ...], ...] | None:
    """Input name ``stop_words_list`` -> ``GenerateConfig.stop_words_list`` (groups of token ids)."""
    inp, raw = _find_input_raw(request, "stop_words_list")
    if inp is None or raw is None:
        return None
    flat = _parse_int_tensor_flat(inp, raw)
    if flat is None:
        return None
    shape = [int(x) for x in inp.shape]
    if not shape or (len(shape) == 1 and shape[0] <= 0):
        return tuple()
    if len(shape) == 1:
        return (tuple(flat),) if flat else tuple()
    if len(shape) == 2:
        rows, cols = shape[0], shape[1]
        if rows * cols != len(flat):
            return None
        return tuple(tuple(flat[r * cols : (r + 1) * cols]) for r in range(rows))
    return (tuple(flat),) if flat else tuple()


# ----------------------------------------------------------------------------
# Sampling / Other params (dataclasses consumed by the inference path)
# ----------------------------------------------------------------------------


def parse_max_new_tokens_for_proxy(
    request: predict_v2_pb2.ModelInferRequest,
) -> tuple[int, bool]:
    """Read only max-token controls; proxy hot path must not parse grammar."""
    max_new_tokens, from_completion_alias, _ = _parse_max_token_limits(request)
    return max_new_tokens, from_completion_alias


def _parse_max_token_limits(
    request: predict_v2_pb2.ModelInferRequest,
    ds_attrs: dict[str, Any] | None = None,
) -> tuple[int, bool, int | None]:
    max_new_tokens = _DEFAULT_MAX_NEW_TOKENS
    max_new_tokens_from_completion_alias = False
    max_total_tokens: int | None = None

    v = _parse_optional_scalar_int(request, "max_tokens")
    if v is None:
        v = _parse_optional_parameter_int(request, "max_tokens")
    if v is not None and v > 0:
        max_total_tokens = v

    v = _parse_optional_scalar_int(request, "max_completion_tokens")
    if v is None:
        v = _parse_optional_parameter_int(request, "max_completion_tokens")
    if v is not None:
        if v > 0:
            max_new_tokens = v
        else:
            # Preserve the invalid alias value so dash-sc can reject it before
            # it reaches the engine as max_new_tokens=0/-1 and becomes a 500.
            max_new_tokens = v
        max_new_tokens_from_completion_alias = True
    else:
        legacy_max_new_tokens = _parse_optional_scalar_int(request, "max_new_tokens")
        if legacy_max_new_tokens is None:
            v = _parse_optional_scalar_int(request, "max_tokens")
        else:
            v = legacy_max_new_tokens
        if v is None:
            legacy_max_new_tokens = _parse_optional_parameter_int(
                request, "max_new_tokens"
            )
            v = legacy_max_new_tokens
        if v is None:
            v = _parse_optional_parameter_int(request, "max_tokens")
        if legacy_max_new_tokens is not None and legacy_max_new_tokens <= 0:
            if ds_attrs is None:
                ds_attrs = parse_ds_header_attributes(request)
            if _is_openai_compatible_request(request, ds_attrs):
                pass
            else:
                max_new_tokens = v if v is not None else max_new_tokens
        elif v is not None:
            max_new_tokens = v

    return max_new_tokens, max_new_tokens_from_completion_alias, max_total_tokens


@dataclass(frozen=True)
class DashScRequestControls:
    """Request-scoped controls carried alongside ``input_ids``.

    These fields are not sampler behavior; they control DashSc-specific
    frontend/backend handling such as thinking mode, timeout, priority, and
    scheduler headers.
    """

    return_input_ids: bool = False
    force_sp_accept: bool = False
    can_use_pd_separation: bool = True
    enable_thinking: bool | None = None
    max_new_think_tokens: int | None = None
    timeout_ms: int | None = None
    traffic_reject_priority: int | None = None
    reasoning_effort: str | int | None = None
    request_headers: dict[str, str] = field(default_factory=dict)
    log_input_output: bool = True
    enable_estimated_usage: bool | None = None
    support_frontend_estimated_usage: bool = False


@dataclass(frozen=True)
class SamplingParams:
    """Sampling / generation options from ``request.inputs`` (+ legacy ``top_k`` in ``request.parameters``)."""

    max_new_tokens: int = _DEFAULT_MAX_NEW_TOKENS
    max_new_tokens_from_completion_alias: bool = False
    max_total_tokens: int | None = None
    num_return_sequences: int = 0
    top_p: float = 1.0
    top_k: int = 0
    temperature: float = 1.0
    min_new_tokens: int = 0
    random_seed: int | None = None
    repetition_penalty: float = 1.0
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0
    stop_words_list: tuple[tuple[int, ...], ...] = field(default_factory=tuple)
    max_new_think_tokens: int | None = None
    response_format: str | None = None
    json_format: bool = False
    structural_tag: str | None = None
    return_logprobs: bool = False
    top_logprobs: int = 0

    @property
    def n(self) -> int:
        """Alias for ``num_return_sequences`` (same as HuggingFace ``n``)."""
        return self.num_return_sequences

    def stop_words_list_py(self) -> list[list[int]]:
        """``GenerateConfig.stop_words_list`` shape: ``List[List[int]]``."""
        return [list(group) for group in self.stop_words_list]

    def to_generate_config(
        self,
        *,
        request_controls: DashScRequestControls | None = None,
    ):
        """Build ``GenerateConfig``; request controls supply non-sampling knobs."""
        from rtp_llm.config.generate_config import GenerateConfig

        structural_tag = self.structural_tag
        if self.response_format is not None:
            response_format = parse_response_format(self.response_format)
            # Dash sends text as a default alongside forced tool-call constraints.
            if response_format is not None and response_format.type == "text":
                response_format = None
            else:
                structural_tag = None
        elif self.json_format and structural_tag is None:
            response_format = parse_response_format({"type": "json_object"})
        else:
            response_format = None

        return_input_ids = (
            request_controls.return_input_ids if request_controls is not None else False
        )
        request_max_think = self.max_new_think_tokens
        if request_max_think is None and request_controls is not None:
            request_max_think = request_controls.max_new_think_tokens
        backend_max_new_tokens = self.max_new_tokens
        if (
            request_controls is not None
            and self.max_new_tokens_from_completion_alias
            and backend_max_new_tokens > 0
        ):
            if self.max_total_tokens is not None and self.max_total_tokens > 0:
                backend_max_new_tokens = min(
                    backend_max_new_tokens, int(self.max_total_tokens)
                )
        if request_max_think is None:
            max_thinking_tokens = backend_max_new_tokens
        elif request_max_think < 0:
            max_thinking_tokens = INT32_MAX
        else:
            max_thinking_tokens = request_max_think
        return GenerateConfig(
            max_new_tokens=backend_max_new_tokens,
            can_use_pd_separation=(
                request_controls.can_use_pd_separation
                if request_controls is not None
                else True
            ),
            num_return_sequences=self.num_return_sequences,
            top_k=self.top_k,
            top_p=self.top_p,
            temperature=self.temperature,
            min_new_tokens=self.min_new_tokens,
            random_seed=self.random_seed,
            repetition_penalty=self.repetition_penalty,
            frequency_penalty=self.frequency_penalty,
            presence_penalty=self.presence_penalty,
            stop_words_list=self.stop_words_list_py(),
            max_thinking_tokens=max_thinking_tokens,
            return_input_ids=return_input_ids,
            return_logprobs=self.return_logprobs,
            top_logprobs=self.top_logprobs,
            # ModelStreamInfer returns raw generated IDs, including reasoning.
            logprobs_include_reasoning=self.return_logprobs,
            is_streaming=True,
            response_format=response_format,
            structural_tag=structural_tag,
        )


# ----------------------------------------------------------------------------
# Request parsing: input_ids + sampling + request controls
# ----------------------------------------------------------------------------


@dataclass(frozen=True)
class ParsedInputIds:
    _values: list[int] | None
    tensor: torch.Tensor
    _view: memoryview | None = None

    def __init__(
        self,
        values: list[int] | None = None,
        tensor: torch.Tensor | None = None,
        *,
        view: memoryview | None = None,
    ) -> None:
        if tensor is None:
            tensor = torch.tensor(values or [], dtype=torch.int32)
        object.__setattr__(self, "_values", values)
        object.__setattr__(self, "tensor", tensor)
        object.__setattr__(self, "_view", view)

    @property
    def sequence(self) -> Sequence[int]:
        """Return the request IDs without materializing a Python list."""
        return self._view if self._view is not None else (self._values or [])

    @property
    def values(self) -> list[int]:
        """Materialize a list for compatibility callers that require one."""
        values = self._values
        if values is None:
            values = list(self.sequence)
            object.__setattr__(self, "_values", values)
        return values


def parse_input_ids_from_request(
    request: predict_v2_pb2.ModelInferRequest,
) -> list[int] | None:
    """Read ``input_ids`` (INT32 / INT64, little-endian).

    Returns ``None`` if tensor missing, index mismatch, or unsupported datatype.
    """
    inp, raw = _find_input_raw(request, "input_ids")
    if inp is None or raw is None:
        return None
    return _parse_int_tensor_flat(inp, raw)


def _parse_input_ids_for_inference(request) -> ParsedInputIds | None:
    inp, raw = _find_input_raw(request, "input_ids")
    if inp is None or raw is None:
        return None
    if inp.datatype == "INT32":
        if not raw or len(raw) & 3:
            return None
        tensor = torch.frombuffer(bytearray(raw), dtype=torch.int32)
        view = memoryview(raw).cast("i")
    elif inp.datatype == "INT64":
        if not raw or len(raw) & 7:
            return None
        tensor = torch.frombuffer(bytearray(raw), dtype=torch.int64)
        if tensor.numel():
            min_value, max_value = torch.aminmax(tensor)
            if min_value.item() < _INT32_MIN or max_value.item() > INT32_MAX:
                raise DashScInputIdsError("input_ids value is outside the INT32 range")
        tensor = tensor.to(torch.int32)
        view = memoryview(raw).cast("q")
    else:
        return None
    return ParsedInputIds(tensor=tensor, view=view)


def _logprob_control(request, ds_attrs, json_payload, name, *, boolean=False):
    """Read a scalar from the tensor, parameter map, or Spectrum request JSON."""
    kind = "boolean" if boolean else "integer"
    inp, raw = _find_input_raw(request, name)
    if inp is not None:
        if raw is None:
            raise DashScParameterError(f"invalid {name}: missing tensor payload")
        if any(dim != 1 for dim in inp.shape):
            raise DashScParameterError(
                f"invalid {name}: tensor must contain exactly one value"
            )
        if boolean and inp.datatype == "BOOL" and len(raw) == 1:
            value = raw[0]
        else:
            size = {"INT32": 4, "INT64": 8}.get(inp.datatype)
            if size != len(raw):
                raise DashScParameterError(f"invalid {name}: expected {kind} scalar")
            value = int.from_bytes(raw, "little", signed=True)
        if boolean and value not in (0, 1):
            raise DashScParameterError(f"invalid {name}: must be a boolean scalar")
        return bool(value) if boolean else value

    if name in request.parameters:
        parameter = request.parameters[name]
        field = parameter.WhichOneof("parameter_choice")
        value = getattr(parameter, field) if field else None
    else:
        value = _lookup_ds_request_control(ds_attrs, name)
        if value is None:
            value = _lookup_ds_request_control(json_payload(), name)
        if value is None:
            return None

    if boolean:
        if isinstance(value, str):
            parsed = _parse_optional_bool(value)
            if parsed is not None:
                return parsed
        elif isinstance(value, int) and value in (0, 1):
            return bool(value)
    elif type(value) is int:
        return value
    elif isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            pass
    raise DashScParameterError(f"invalid {name}: expected {kind}")


def parse_sampling_params(
    request: predict_v2_pb2.ModelInferRequest,
    ds_attrs: dict[str, Any] | None = None,
) -> SamplingParams:
    """Read sampling fields from ``request.inputs``.

    Tensor names: ``max_completion_tokens`` (or legacy ``max_new_tokens`` /
    ``max_tokens``), ``num_return_sequences`` (or DashScope alias ``n``),
    ``top_p``, ``top_k``, ``stop_words_list``, ``temperature``,
    ``min_new_tokens`` (or DashScope alias ``min_length``), ``seed``,
    ``repetition_penalty``, ``frequency_penalty``, ``presence_penalty``,
    ``logprobs`` / ``return_logprobs``, ``top_logprobs``,
    ``max_new_think_tokens`` / ``max_think_length``.

    Legacy: if there is no ``top_k`` input, ``request.parameters["top_k"].int64_param``
    is used instead.
    """
    num_return_sequences = 0
    top_p = 1.0
    top_k = 0
    temperature = 1.0
    min_new_tokens = 0
    random_seed: int | None = None
    repetition_penalty = 1.0
    frequency_penalty = 0.0
    presence_penalty = 0.0
    max_new_think_tokens: int | None = None
    stop_words_list: tuple[tuple[int, ...], ...] = tuple()
    ds_attrs = ds_attrs if ds_attrs is not None else parse_ds_header_attributes(request)
    (
        max_new_tokens,
        max_new_tokens_from_completion_alias,
        max_total_tokens,
    ) = _parse_max_token_limits(request, ds_attrs)

    @cache
    def json_payload() -> dict[str, Any]:
        # Spectrum also sends parameters within the JSON body of the request.
        raw = _parse_optional_parameter_string(request, "payload")
        if raw:
            try:
                payload = json.loads(raw)
                if isinstance(payload, dict):
                    return payload
            except ValueError:
                pass
        return {}

    def control(name, *, boolean=False):
        return _logprob_control(request, ds_attrs, json_payload, name, boolean=boolean)

    return_logprobs = control("logprobs", boolean=True)
    if return_logprobs is None:
        return_logprobs = control("return_logprobs", boolean=True) or False
    top_logprobs = control("top_logprobs") or 0
    if not 0 <= top_logprobs <= 20:
        raise DashScParameterError("top_logprobs must be between 0 and 20")
    if top_logprobs and not return_logprobs:
        raise DashScParameterError("top_logprobs requires logprobs=true")

    v = _parse_optional_scalar_int(request, "num_return_sequences")
    if v is None:
        v = _parse_optional_scalar_int(request, "n")
    if v is None and return_logprobs:
        num_sequences = control("num_return_sequences")
        n = control("n")
        if num_sequences is not None and n is not None and num_sequences != n:
            raise DashScParameterError(
                "conflicting n and num_return_sequences parameters"
            )
        v = num_sequences if num_sequences is not None else n
    if v is not None:
        num_return_sequences = max(0, v)
    if return_logprobs and num_return_sequences > 1:
        raise DashScParameterError("logprobs does not support n > 1")

    vf = _parse_optional_scalar_float(request, "top_p")
    if vf is not None:
        top_p = vf

    v = _parse_optional_scalar_int(request, "top_k")
    if v is not None:
        top_k = v
    elif "top_k" in request.parameters:
        p = request.parameters["top_k"]
        if p.HasField("int64_param"):
            top_k = int(p.int64_param)

    vf = _parse_optional_scalar_float(request, "temperature")
    if vf is not None:
        temperature = vf

    v = _parse_optional_scalar_int(request, "min_new_tokens")
    if v is None:
        v = _parse_optional_scalar_int(request, "min_length")
    if v is not None:
        min_new_tokens = max(0, v)

    v = _parse_optional_scalar_int(request, "seed")
    if v is not None:
        random_seed = v

    vf = _parse_optional_scalar_float(request, "repetition_penalty")
    if vf is not None:
        repetition_penalty = vf

    vf = _parse_optional_scalar_float(request, "frequency_penalty")
    if vf is not None:
        frequency_penalty = vf

    vf = _parse_optional_scalar_float(request, "presence_penalty")
    if vf is not None:
        presence_penalty = vf

    for tensor_name in ("max_think_length", "max_new_think_tokens"):
        v = _parse_optional_scalar_int(request, tensor_name)
        if v is not None:
            max_new_think_tokens = v
            break

    sw = _parse_stop_words_list_input(request)
    if sw is not None:
        stop_words_list = sw

    response_format, json_format, structural_tag = _parse_grammar_controls(
        request, ds_attrs
    )

    return SamplingParams(
        max_new_tokens=max_new_tokens,
        max_new_tokens_from_completion_alias=max_new_tokens_from_completion_alias,
        max_total_tokens=max_total_tokens,
        num_return_sequences=num_return_sequences,
        top_p=top_p,
        top_k=top_k,
        temperature=temperature,
        min_new_tokens=min_new_tokens,
        random_seed=random_seed,
        repetition_penalty=repetition_penalty,
        frequency_penalty=frequency_penalty,
        presence_penalty=presence_penalty,
        return_logprobs=return_logprobs,
        top_logprobs=top_logprobs,
        max_new_think_tokens=max_new_think_tokens,
        stop_words_list=stop_words_list,
        response_format=response_format,
        json_format=json_format,
        structural_tag=structural_tag,
    )


# Per-request switch for the early first packet (estimated usage frame).
_ESTIMATED_USAGE_HEADER = "x-dashscope-inner-enableestimatedusage"
# Gateway capability gate for the early first packet. Missing is false.
_SUPPORT_FRONTEND_ESTIMATED_USAGE_HEADER = (
    "x-dashscope-inner-support-frontend-estimatedusage"
)
_ESTIMATED_USAGE_HEADERS = (
    _ESTIMATED_USAGE_HEADER,
    _SUPPORT_FRONTEND_ESTIMATED_USAGE_HEADER,
)


def _request_header_value(
    ds_attrs: dict[str, Any] | None,
    invocation_metadata: Iterable[tuple[object, object]],
    name: str,
) -> Any:
    value = _dict_get_case_insensitive(ds_attrs, name)
    if value is not None:
        return value
    lower = name.lower()
    if lower in _ESTIMATED_USAGE_HEADERS:
        invocation_metadata = tuple(invocation_metadata)
        for key, value in invocation_metadata:
            if key == lower:
                return value
    for key, value in invocation_metadata:
        if str(key).lower() == lower:
            return value
    return None


def parse_request_controls(
    request: predict_v2_pb2.ModelInferRequest,
    ds_attrs: dict[str, Any] | None = None,
    model_type: str | None = None,
    *,
    invocation_metadata: Iterable[tuple[object, object]] = (),
) -> DashScRequestControls:
    """Parse non-sampling request controls.

    ``ds_header_attributes`` carries DashScope request-scoped controls that need
    backend effects (timeout, priority, scheduler headers) even though they are
    not ordinary sampler behavior. Thinking is controlled by the top-level
    ``enable_thinking`` parameter, with nested ``enable_thinking`` retained as
    a compatibility fallback. The legacy ``x-ds-llm-thinking`` attribute is
    intentionally ignored.
    """
    return_input_ids = False
    inp, raw = _find_input_raw(request, "return_input_ids")
    if inp is not None and raw:
        if inp.datatype == "BOOL" and len(raw) >= 1:
            return_input_ids = raw[0] != 0
        else:
            v = _parse_optional_scalar_int(request, "return_input_ids")
            if v is not None:
                return_input_ids = v != 0
            else:
                vf = _parse_optional_scalar_float(request, "return_input_ids")
                if vf is not None:
                    return_input_ids = vf != 0.0

    force_sp_accept = bool(
        _parse_optional_parameter_bool(request, "force_sp_accept") or False
    )
    ds_attrs = ds_attrs if ds_attrs is not None else parse_ds_header_attributes(request)
    raw_estimated_usage = _request_header_value(
        ds_attrs, invocation_metadata, _ESTIMATED_USAGE_HEADER
    )
    if raw_estimated_usage is None:
        raw_estimated_usage = _lookup_ds_request_control(
            ds_attrs, _ESTIMATED_USAGE_HEADER
        )
    enable_estimated_usage = _parse_optional_bool(raw_estimated_usage)
    raw_support = _request_header_value(
        ds_attrs, invocation_metadata, _SUPPORT_FRONTEND_ESTIMATED_USAGE_HEADER
    )
    if raw_support is None:
        raw_support = _lookup_ds_request_control(
            ds_attrs, _SUPPORT_FRONTEND_ESTIMATED_USAGE_HEADER
        )
    support_frontend_estimated_usage = _parse_optional_bool(raw_support) is True
    enable_thinking = _parse_optional_parameter_bool(request, "enable_thinking")
    if enable_thinking is None:
        enable_thinking = _parse_optional_bool(
            _lookup_ds_request_control(ds_attrs, "enable_thinking")
        )

    can_use_pd_separation = _parse_optional_parameter_bool(
        request, "can_use_pd_separation"
    )

    max_new_think_tokens = _parse_optional_scalar_int(request, "max_new_think_tokens")
    if max_new_think_tokens is None:
        max_new_think_tokens = _parse_optional_parameter_int(
            request, "max_new_think_tokens"
        )
    if max_new_think_tokens is None:
        max_new_think_tokens = _parse_optional_int_value(
            _lookup_ds_request_control(ds_attrs, "thinking_budget")
        )
    if max_new_think_tokens is None:
        max_new_think_tokens = _parse_optional_parameter_int(request, "thinking_budget")
    if max_new_think_tokens is not None:
        max_new_think_tokens = int(max_new_think_tokens)

    if model_type == "deepseek_v41":
        from rtp_llm.openai.reasoning_effort import normalize_v41_reasoning_effort

        raw_effort = _lookup_ds_request_control(ds_attrs, "reasoning_effort")
        if "reasoning_effort" in request.parameters:
            parameter = request.parameters["reasoning_effort"]
            if parameter.HasField("int64_param"):
                raw_effort = parameter.int64_param
            elif parameter.HasField("string_param"):
                raw_effort = parameter.string_param
            else:
                raise DashScParameterError(
                    "reasoning_effort must be a strict string or integer"
                )
        try:
            normalized = normalize_v41_reasoning_effort(raw_effort)
            reasoning_effort = (
                raw_effort if raw_effort in (None, "none") else normalized
            )
        except ValueError as error:
            raise DashScParameterError(str(error)) from error
    else:
        reasoning_effort = _parse_optional_parameter_reasoning_effort(
            request, "reasoning_effort"
        )
        if reasoning_effort is None:
            reasoning_effort = _extract_reasoning_effort_value(
                _lookup_ds_request_control(ds_attrs, "reasoning_effort")
            )

    timeout_s = _parse_optional_int_value(ds_attrs.get("x-dashscope-inner-timeout"))
    timeout_ms = timeout_s * 1000 if timeout_s is not None and timeout_s > 0 else None

    traffic_reject_priority = _parse_optional_int_value(
        ds_attrs.get("x-ds-request-priority")
    )
    if traffic_reject_priority is None:
        traffic_reject_priority = _parse_optional_int_value(
            ds_attrs.get("x-dashscope-inner-request-priority")
        )

    request_headers = greennet_request_fields(ds_attrs)
    request_headers.pop(
        "x-dashscope-requestid", None
    )  # canonicalized below with request.id fallback
    for header_name in (
        "user_id",
        "x-dashscope-uid",
        "x-dashscope-service",
        "x-dashscope-apikeyid",
        "x-dashscope-inner-qos-level",
    ):
        value = _normalize_non_empty_str(ds_attrs.get(header_name))
        if value is not None:
            request_headers[header_name] = value

    # Request-level download region parsed from the gateway workspace metadata.
    region = extract_workspace_region(ds_attrs)
    if region is not None:
        request_headers["region"] = region

    # Request-scoped content-inspection override, forwarded verbatim so the
    # ViT RPC can parse it; an empty value means "follow configuration".
    inspection = _jsonable_to_string(
        _lookup_ds_request_control(ds_attrs, "x-dashscope-datainspection")
    )
    if inspection is not None:
        request_headers["x-dashscope-datainspection"] = inspection

    # Keep the full upstream ID for inspection; tracing may truncate its copy.
    for header_name in ("x-dashscope-request-id", "x-dashscope-requestid"):
        value = _normalize_non_empty_str(
            _lookup_ds_request_control(ds_attrs, header_name)
        )
        if value is not None:
            request_headers["x-dashscope-request-id"] = value
            break
    if "x-dashscope-request-id" not in request_headers:
        value = _normalize_non_empty_str(request.id)
        if value is not None:
            request_headers["x-dashscope-request-id"] = value

    return DashScRequestControls(
        return_input_ids=return_input_ids,
        force_sp_accept=force_sp_accept,
        can_use_pd_separation=(
            can_use_pd_separation if can_use_pd_separation is not None else True
        ),
        enable_thinking=enable_thinking,
        enable_estimated_usage=enable_estimated_usage,
        support_frontend_estimated_usage=support_frontend_estimated_usage,
        max_new_think_tokens=max_new_think_tokens,
        timeout_ms=timeout_ms,
        traffic_reject_priority=traffic_reject_priority,
        reasoning_effort=reasoning_effort,
        request_headers=request_headers,
        log_input_output=is_logging_consent_allowed(
            chain(ds_attrs.items(), invocation_metadata)
        ),
    )


def parse_dash_sc_grpc_request(
    request: predict_v2_pb2.ModelInferRequest,
    model_type: str | None = None,
    *,
    invocation_metadata: Iterable[tuple[object, object]] = (),
) -> tuple[ParsedInputIds | None, SamplingParams | None, DashScRequestControls | None]:
    """Parse one ``ModelInferRequest`` into ids, sampling, and request controls.

    ``input_ids`` are returned as a :class:`ParsedInputIds` so the engine can take the
    zero-copy INT32 tensor directly instead of re-materializing it from the list.
    """
    ids = _parse_input_ids_for_inference(request)
    if ids is None:
        return None, None, None
    ds_attrs = parse_ds_header_attributes(request)
    return (
        ids,
        parse_sampling_params(request, ds_attrs),
        parse_request_controls(
            request,
            ds_attrs,
            model_type=model_type,
            invocation_metadata=invocation_metadata,
        ),
    )


# ----------------------------------------------------------------------------
# Multimodal parsing: OpenAI/DashScope messages embedded in gRPC parameters.
# ----------------------------------------------------------------------------


@cache
def _multimodal_type_maps() -> (
    tuple[dict[str, tuple[str, MMUrlType]], dict[str, MMUrlType]]
):
    return (
        {
            "image_url": ("image_url", MMUrlType.IMAGE),
            "video_url": ("video_url", MMUrlType.VIDEO),
            "audio_url": ("audio_url", MMUrlType.AUDIO),
        },
        {
            "image": MMUrlType.IMAGE,
            "video": MMUrlType.VIDEO,
            "audio": MMUrlType.AUDIO,
        },
    )


_MULTIMODAL_PARAMETER_KEYS: tuple[str, ...] = ("payload", "__messages__")
_PER_PART_CONFIG_INT_KEYS: tuple[str, ...] = (
    "min_pixels",
    "max_pixels",
    "max_long_side_pixel",
    "fps",
    "max_frames",
    "min_frames",
)


@dataclass(frozen=True)
class MultimodalPart:
    """One parsed multimodal content part from a DashSc request."""

    url: str
    mm_type: MMUrlType
    min_pixels: int = -1
    max_pixels: int = -1
    max_long_side_pixel: int = -1
    fps: int = -1
    max_frames: int = -1
    min_frames: int = -1
    width: int = -1
    height: int = -1


def _extract_openai_url(part: dict[str, Any], inner_field: str) -> str | None:
    value = part.get(inner_field)
    if isinstance(value, dict):
        url = value.get("url")
        return url if isinstance(url, str) and url else None
    return value if isinstance(value, str) and value else None


def _extract_per_part_config(
    part: dict[str, Any], mm_type: MMUrlType, model_type: str | None
) -> dict[str, int]:
    """Prefer positive inline values and fall back to the nested preprocess_config."""
    out: dict[str, int] = {}
    nested = part.get("preprocess_config")
    sources = (part, nested) if isinstance(nested, dict) else (part,)
    for key in _PER_PART_CONFIG_INT_KEYS:
        for source in sources:
            value = source.get(key)
            if (
                not isinstance(value, bool)
                and isinstance(value, (int, float))
                and value > 0
            ):
                if value >= INT32_MAX + 1:
                    raise DashScParameterError(f"{key} exceeds the int32 limit")
                out[key] = int(value)
                break
    if model_type == "deepseek_v41" and mm_type == MMUrlType.IMAGE:
        source = part.get("image_url")
        detail = part.get("detail")
        if isinstance(source, dict):
            detail = source.get("detail", detail)
        try:
            out["width"], out["height"] = v41_image_detail_size(detail)
        except ValueError as error:
            raise DashScParameterError(str(error)) from error
    if model_type in ("glm_5", "glm5_4_loop_vit") and mm_type == MMUrlType.IMAGE:
        source = part.get("image_url", part.get("image"))
        detail = part.get("detail")
        if isinstance(source, dict):
            detail = source.get("detail", detail)
        try:
            limit = image_detail_max_pixels(detail)
        except ValueError as error:
            raise DashScParameterError(str(error)) from error
        if limit > 0:
            out.setdefault("max_pixels", limit)
    return out


def _parts_from_openai_content(
    part: dict[str, Any], model_type: str | None
) -> Iterator[MultimodalPart]:
    openai_part_types, _ = _multimodal_type_maps()
    mapping = openai_part_types.get(part.get("type"))
    if mapping is None:
        return
    inner_field, mm_type = mapping
    url = _extract_openai_url(part, inner_field)
    if url is None:
        raise DashScParameterError(
            f"{part.get('type')} requires a non-empty URL string"
        )
    yield MultimodalPart(
        url=url,
        mm_type=mm_type,
        **_extract_per_part_config(part, mm_type, model_type),
    )


def _parts_from_dashscope_native(
    part: dict[str, Any], model_type: str | None
) -> Iterator[MultimodalPart]:
    _, native_part_types = _multimodal_type_maps()
    for key, mm_type in native_part_types.items():
        if key not in part:
            continue
        value = part[key]
        if key == "video" and isinstance(value, list):
            raise DashScParameterError(
                "video frame lists are not supported; provide a video URL string"
            )
        if not isinstance(value, str) or not value:
            raise DashScParameterError(f"{key} requires a non-empty URL string")
        yield MultimodalPart(
            url=value,
            mm_type=mm_type,
            **_extract_per_part_config(part, mm_type, model_type),
        )


def _iter_messages_from_payload(obj: Any) -> Iterator[Any]:
    """Accept bare messages and the observed DashScope/OpenAI wrappers."""
    if isinstance(obj, list):
        yield from obj
        return
    if not isinstance(obj, dict):
        return
    payload = obj.get("payload")
    if isinstance(payload, dict):
        inner = payload.get("input")
        if isinstance(inner, dict) and isinstance(inner.get("messages"), list):
            yield from inner["messages"]
            return
    inner = obj.get("input")
    if isinstance(inner, dict) and isinstance(inner.get("messages"), list):
        yield from inner["messages"]
        return
    messages = obj.get("messages")
    if isinstance(messages, list):
        yield from messages


def _load_multimodal_payload(
    request: predict_v2_pb2.ModelInferRequest,
) -> Any:
    for key in _MULTIMODAL_PARAMETER_KEYS:
        if key not in request.parameters:
            continue
        param = request.parameters[key]
        if not param.HasField("string_param") or not param.string_param:
            raise DashScParameterError(
                f"parameters[{key!r}] must be a non-empty JSON string"
            )
        try:
            return json.loads(param.string_param)
        except (TypeError, ValueError) as e:
            raise DashScParameterError(
                f"failed to parse multimodal payload from parameters[{key!r}]: {e}"
            ) from e
    return None


def parse_multimodal_parts_from_request(
    request: predict_v2_pb2.ModelInferRequest,
    model_type: str | None = None,
) -> list[MultimodalPart]:
    """Extract image, video, and audio parts without changing text-only requests."""
    payload = _load_multimodal_payload(request)
    if payload is None:
        return []

    openai_part_types, _ = _multimodal_type_maps()
    result: list[MultimodalPart] = []
    for message in _iter_messages_from_payload(payload):
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, dict):
                continue
            if part.get("type") in openai_part_types:
                result.extend(_parts_from_openai_content(part, model_type))
            else:
                result.extend(_parts_from_dashscope_native(part, model_type))
    return result


# ----------------------------------------------------------------------------
# Response builders
# ----------------------------------------------------------------------------


def _token_ids_list_from_generate_output(out_py: GenerateOutput) -> list[int]:
    ids: list[int] = []
    if out_py.output_ids is not None:
        t = out_py.output_ids
        if t.dim() > 1:
            t = t[0]
        ids = t.cpu().int().tolist()
    return ids


def _first_int(value: int | list[int] | tuple[int, ...] | None) -> int | None:
    if value is None:
        return None
    if isinstance(value, list):
        return int(value[0]) if value else None
    if isinstance(value, tuple):
        return int(value[0]) if value else None
    return int(value)


def _mm_key_for_hashes(hashes: Iterable[int]) -> str:
    """Stable 32-hex identifier for one media item's feature-hash segment."""
    values = [int(value) for value in hashes]
    payload = struct.pack("<%di" % len(values), *values) if values else b""
    return hashlib.sha256(payload).hexdigest()[:32]


def _build_multimodal_metadata(
    split_sizes: Iterable[int], feature_hashes: Iterable[int]
) -> dict[str, Any]:
    sizes = [int(size) for size in split_sizes]
    hashes = [int(value) for value in feature_hashes]
    if not sizes:
        if hashes:
            raise ValueError("multimodal metadata size/hash mismatch")
        return {"version": 1, "items": []}
    if sum(sizes) != len(hashes):
        raise ValueError("multimodal metadata size/hash mismatch")
    items = []
    offset = 0
    for index, size in enumerate(sizes):
        if size <= 0:
            raise ValueError("multimodal metadata segment length must be positive")
        segment = hashes[offset : offset + size]
        offset += size
        items.append(
            {
                "item_id": f"m{index}",
                "modality": "image",
                "mm_key": _mm_key_for_hashes(segment),
                "llm_sequence_length": size,
            }
        )
    return {"version": 1, "items": items}


def _append_prompt_token_ids_output(
    infer: predict_v2_pb2.ModelInferResponse,
    prompt_token_ids: list[int],
) -> None:
    """``prompt_token_ids``: INT32 little-endian, shape ``[1, len]``."""
    raw = (
        struct.pack("<%di" % len(prompt_token_ids), *prompt_token_ids)
        if prompt_token_ids
        else struct.pack("<i", 0)
    )
    out = infer.outputs.add()
    out.name = "prompt_token_ids"
    out.datatype = "INT32"
    out.shape[:] = [1, len(prompt_token_ids)]
    infer.raw_output_contents.append(raw)


def _append_generated_ids_output(
    infer: predict_v2_pb2.ModelInferResponse,
    generated_ids: list[int],
) -> None:
    """``generated_ids``: INT32 little-endian, shape ``[1, len]``.

    When empty, a 4-byte filler (single INT32 ``0``) is appended because
    ``raw_input_contents`` indices must stay aligned with ``outputs``. The consumer
    side (access_log ``_scan_response_outputs``) checks declared ``shape`` so the
    filler byte does not leak into token accumulators.
    """
    raw = (
        struct.pack("<%di" % len(generated_ids), *generated_ids)
        if generated_ids
        else struct.pack("<i", 0)
    )
    out = infer.outputs.add()
    out.name = "generated_ids"
    out.datatype = "INT32"
    out.shape[:] = [1, len(generated_ids)]
    infer.raw_output_contents.append(raw)


def prepend_to_generated_ids_tensor(
    infer: predict_v2_pb2.ModelInferResponse,
    token_ids: list[int],
) -> bool:
    """Prepend ``token_ids`` to the already-appended ``generated_ids`` tensor on ``infer``.

    Returns ``False`` and leaves ``infer`` untouched when ``token_ids`` is empty, when
    ``generated_ids`` is absent, or when its declared shape is a zero-length / filler
    payload (``shape[-1] <= 0``). On success, re-packs the raw bytes as
    ``token_ids + existing_ids`` (INT32 little-endian) and updates ``shape`` to
    ``[1, len(token_ids) + cur_len]``.
    """
    if not token_ids:
        return False
    for i, out in enumerate(infer.outputs):
        if out.name != "generated_ids":
            continue
        if i >= len(infer.raw_output_contents):
            return False
        shape = list(out.shape)
        cur_len = shape[-1] if shape else 0
        if cur_len <= 0:
            return False
        prefix_raw = struct.pack("<%di" % len(token_ids), *token_ids)
        infer.raw_output_contents[i] = prefix_raw + bytes(infer.raw_output_contents[i])
        out.shape[:] = [1, cur_len + len(token_ids)]
        return True
    return False


def _append_finish_reason_output(
    infer: predict_v2_pb2.ModelInferResponse,
    finished: bool,
    finish_reason_override: int | None = None,
) -> None:
    """``finish_reason``: INT64 scalar (``[1]``)."""
    out = infer.outputs.add()
    out.name = "finish_reason"
    out.datatype = "INT64"
    out.shape.append(1)
    if finish_reason_override is not None:
        value = finish_reason_override
    else:
        value = LLMFinishReason.STOP if finished else LLMFinishReason.STREAMING
    infer.raw_output_contents.append(struct.pack("<q", int(value)))


def _append_finished_output(
    infer: predict_v2_pb2.ModelInferResponse,
    finished: bool,
) -> None:
    """``finished``: BOOL scalar (``[1]``), 1 byte."""
    out = infer.outputs.add()
    out.name = "finished"
    out.datatype = "BOOL"
    out.shape.append(1)
    infer.raw_output_contents.append(b"\x01" if finished else b"\x00")


def _append_dashllm_limit_parameters(
    infer: predict_v2_pb2.ModelInferResponse,
    *,
    generate_config: GenerateConfig | None = None,
    eos_token_id: int | None = None,
    max_token_id: int | None = None,
    generate_think_token_num: int | None = None,
) -> None:
    """Mirror dashllm response parameters consumed by dashscope-serving."""
    if generate_config is not None:
        infer.parameters["max_new_tokens"].int64_param = int(
            generate_config.max_new_tokens or 0
        )
        max_think = int(generate_config.max_thinking_tokens or 0)
        if max_think > 0:
            infer.parameters["max_new_think_tokens"].int64_param = max_think

    stop_id = _first_int(eos_token_id)
    if stop_id is not None:
        infer.parameters["stop_token_id"].int64_param = stop_id
    if max_token_id is not None:
        infer.parameters["max_token_id"].int64_param = int(max_token_id)
    if generate_think_token_num is not None:
        infer.parameters["generate_think_token_num"].int64_param = int(
            generate_think_token_num
        )


def _append_int32_scalar_output(
    infer: predict_v2_pb2.ModelInferResponse,
    tensor_name: str,
    value: int,
) -> None:
    """INT32 scalar tensor (``[1]``) matching client ``_raw_matches_output_metadata``."""
    out = infer.outputs.add()
    out.name = tensor_name
    out.datatype = "INT32"
    out.shape.append(1)
    infer.raw_output_contents.append(struct.pack("<i", int(value)))


def _append_prompt_cache_usage_parameters(
    infer: predict_v2_pb2.ModelInferResponse,
    prompt_tokens: int,
    cached_tokens: int,
) -> None:
    prompt_tokens = int(prompt_tokens)
    cached_tokens = int(cached_tokens)
    # dashllm converts response parameters to extra_params, then emits
    # output_body["prompt_cached_token_num"]. DashScope uses that field to build
    # usage.prompt_tokens_details.cached_tokens.
    infer.parameters["prompt_token_num"].int64_param = prompt_tokens
    infer.parameters["prompt_cached_token_num"].int64_param = cached_tokens


def _append_aux_info_metrics_outputs(
    infer: predict_v2_pb2.ModelInferResponse,
    out_py: GenerateOutput,
    prompt_token_fallback: int = 0,
) -> None:
    """``prompt_token_num`` = AuxInfo.input_len; ``prompt_cached_token_num`` = AuxInfo.reuse_len."""
    ax = out_py.aux_info
    input_len = int(ax.input_len) if ax is not None else int(prompt_token_fallback)
    reuse_len = int(ax.reuse_len) if ax is not None else 0
    _append_int32_scalar_output(infer, "prompt_token_num", input_len)
    _append_int32_scalar_output(infer, "prompt_cached_token_num", reuse_len)
    _set_aux_info_timing_parameters(infer, ax)
    _append_prompt_cache_usage_parameters(infer, input_len, reuse_len)


def _set_aux_info_timing_parameters(
    infer: predict_v2_pb2.ModelInferResponse,
    aux_info: Any,
) -> None:
    """Expose engine timings as integer microseconds without output tensors."""
    infer.parameters["engine_cost_time_us"].int64_param = int(
        round((float(aux_info.cost_time) if aux_info is not None else 0.0) * 1000.0)
    )
    infer.parameters["engine_first_token_cost_time_us"].int64_param = int(
        round(
            (float(aux_info.first_token_cost_time) if aux_info is not None else 0.0)
            * 1000.0
        )
    )
    infer.parameters["engine_wait_time_us"].int64_param = int(
        round((float(aux_info.wait_time) if aux_info is not None else 0.0) * 1000.0)
    )


def _logprob_rows(value: torch.Tensor, name: str, rank: int) -> torch.Tensor:
    value = value.detach().cpu()
    if value.dim() == rank + 1 and value.shape[0] == 1:
        value = value[0]
    if value.dim() != rank:
        raise ValueError(f"invalid {name} shape: {tuple(value.shape)}")
    if name == "top_logprob_token_ids":
        if value.is_floating_point() or value.is_complex() or value.dtype == torch.bool:
            raise ValueError(f"{name} must use an integer dtype")
        if value.numel() and (value.min().item() < 0 or value.max().item() >= 2**31):
            raise ValueError(f"{name} contains an invalid token ID")
        return value.to(torch.int32)
    if not value.is_floating_point() or not torch.isfinite(value).all():
        raise ValueError(f"{name} must contain finite floating-point values")
    return value.to(torch.float32)


def _sampled_logprob_rows(
    output: GenerateOutput,
    backend_tokens: int,
    model_tokens: int,
    requested_k: int,
) -> tuple[list[float], torch.Tensor | None, torch.Tensor | None]:
    offset, count = output.logprobs_offset, output.logprobs_count
    if offset is None and count is None:
        offset, count = 0, backend_tokens
    if offset is None or count is None:
        raise ValueError("logprobs_offset and logprobs_count must be provided together")
    # A stop or a generation cap can elide the final sampled token.
    if (
        offset < 0
        or count < 0
        or offset + count not in (backend_tokens, backend_tokens + 1)
    ):
        raise ValueError("compact logprobs must cover a suffix of backend output_ids")

    visible = max(0, model_tokens - offset)
    selected = output.token_logprobs
    top_ids, top_values = output.top_logprob_token_ids, output.top_logprobs
    if (top_ids is None) != (top_values is None):
        raise ValueError(
            "top_logprob_token_ids and top_logprobs must be returned together"
        )
    if selected is None:
        if visible or top_ids is not None:
            raise ValueError(
                "token_logprobs is missing for a DashScope logprobs request"
            )
        return [], None, None

    selected = _logprob_rows(selected, "token_logprobs", 1)
    rows = selected.shape[0]
    # Some MTP packets carry one extra uncommitted verification row.
    if rows != count and not (offset + count == backend_tokens and rows == count + 1):
        raise ValueError("token_logprobs row count disagrees with output_ids")
    values = selected[:visible].tolist()
    if top_ids is None or top_values is None:
        if requested_k and visible:
            raise ValueError("positive top_logprobs requires candidate tensors")
        return values, None, None

    top_ids = _logprob_rows(top_ids, "top_logprob_token_ids", 2)
    top_values = _logprob_rows(top_values, "top_logprobs", 2)
    if top_ids.shape != top_values.shape or top_ids.shape[0] != rows:
        raise ValueError("top-logprob tensors must align with token_logprobs")
    width = top_ids.shape[1]
    if width > requested_k or (requested_k and not width and visible):
        raise ValueError("backend top_logprobs width disagrees with the request")
    return values, top_ids[:visible], top_values[:visible]


def _append_frame_logprobs(
    infer: predict_v2_pb2.ModelInferResponse,
    output: GenerateOutput,
    config: GenerateConfig | None,
    generated_ids: list[int],
    token_ids: list[int] | None,
    prefix_token_ids: list[int] | None,
    forced_tokens: bool,
) -> None:
    if (
        not generated_ids
        or config is None
        or not getattr(config, "return_logprobs", False)
    ):
        return

    # DashServing slices the probability rows alongside generated_ids. Echoed,
    # controller-inserted and unscored reasoning tokens each occupy one row.
    requested_k = int(getattr(config, "top_logprobs", 0) or 0)
    sampled_values: list[float] = []
    sampled_top_ids = sampled_top_values = None
    if not forced_tokens:
        model_tokens = len(generated_ids) - len(prefix_token_ids or ())
        backend_tokens = model_tokens
        if token_ids is not None:
            backend_ids = _token_ids_list_from_generate_output(output)
            if token_ids != backend_ids[:model_tokens]:
                raise ValueError(
                    "sampled token_ids must be a prefix of backend output_ids"
                )
            backend_tokens = len(backend_ids)
        sampled_values, sampled_top_ids, sampled_top_values = _sampled_logprob_rows(
            output, backend_tokens, model_tokens, requested_k
        )

    width = sampled_top_ids.shape[1] if sampled_top_ids is not None else requested_k
    emit_top = sampled_top_ids is not None or requested_k > 0
    total = len(generated_ids)
    unscored = total - len(sampled_values)
    values = [0.0] * unscored + sampled_values
    top_id_rows = []
    top_value_rows = []
    if emit_top:
        for token_id in generated_ids[:unscored]:
            # Preserve the sampled ID first and use distinct -inf alternatives.
            alternatives = [i for i in range(width) if i != token_id]
            top_id_rows.append(([token_id] + alternatives)[:width])
            top_value_rows.append(([0.0] + [-float("inf")] * width)[:width])
        if sampled_top_ids is not None and sampled_top_values is not None:
            top_id_rows.extend(sampled_top_ids.tolist())
            top_value_rows.extend(sampled_top_values.tolist())

    def append_tensor(name: str, datatype: str, shape: list[int], flat: list) -> None:
        out = infer.outputs.add(name=name, datatype=datatype, shape=shape)
        code = "i" if out.datatype == "INT32" else "f"
        infer.raw_output_contents.append(struct.pack(f"<{len(flat)}{code}", *flat))

    append_tensor("token_logprobs", "FP32", [1, total], values)
    wire = [{str(token_id): value} for token_id, value in zip(generated_ids, values)]
    if emit_top:
        shape = [1, total, width]
        append_tensor(
            "top_logprob_token_ids",
            "INT32",
            shape,
            list(chain.from_iterable(top_id_rows)),
        )
        append_tensor(
            "top_logprobs", "FP32", shape, list(chain.from_iterable(top_value_rows))
        )
        for row, ids, scores in zip(wire, top_id_rows, top_value_rows):
            row.update((str(token_id), score) for token_id, score in zip(ids, scores))
    infer.parameters["logprobs"].string_param = json.dumps(wire, separators=(",", ":"))


def build_stream_response_from_generate_outputs(
    dash_sc_request_id: str,
    model_name: str,
    go: GenerateOutputs,
    request_log_tag: str,
    request_input_ids: list[int] | None = None,
    return_input_ids: bool = False,
    is_streaming: bool = True,
    generate_config: GenerateConfig | None = None,
    eos_token_id: int | None = None,
    max_token_id: int | None = None,
    generate_think_token_num: int | None = None,
    finish_reason_override: int | None = None,
    _request_shape: list[int] | None = None,
    *,
    stream_finished: bool | None = None,
    token_ids: list[int] | None = None,
    prefix_token_ids: list[int] | None = None,
    forced_tokens: bool = False,
    log_input_output: bool = True,
) -> predict_v2_pb2.ModelStreamInferResponse:
    """Build ``ModelStreamInferResponse`` from one ``GenerateOutputs`` chunk.

    ``stream_finished``: if provided, overrides ``out_py.finished`` for the wire
    ``finished`` / ``finish_reason`` fields. Use when the servicer knows the gRPC
    stream is not done yet (e.g. phase-2 will follow).

    ``token_ids`` may truncate the backend chunk to a prefix. Set
    ``forced_tokens`` when the controller supplies the entire chunk, e.g. EOS.
    ``prefix_token_ids`` echoes prompt tokens before a nonempty chunk.
    """
    del _request_shape  # reserved for future shape alignment
    if not go.generate_outputs:
        raise ValueError(
            "build_stream_response_from_generate_outputs expects non-empty go.generate_outputs"
        )
    stream_resp = predict_v2_pb2.ModelStreamInferResponse()
    infer = stream_resp.infer_response
    infer.id = dash_sc_request_id
    infer.model_name = model_name

    out_py = go.generate_outputs[0]
    finished = stream_finished if stream_finished is not None else out_py.finished
    generated_ids = (
        token_ids
        if token_ids is not None
        else _token_ids_list_from_generate_output(out_py)
    )

    if prefix_token_ids and generated_ids:
        generated_ids = prefix_token_ids + generated_ids
    if return_input_ids and request_input_ids is not None:
        _append_prompt_token_ids_output(infer, request_input_ids)

    _append_generated_ids_output(infer, generated_ids)
    _append_finish_reason_output(infer, finished, finish_reason_override)
    _append_finished_output(infer, finished)
    _append_aux_info_metrics_outputs(
        infer,
        out_py,
        prompt_token_fallback=len(request_input_ids or []),
    )
    infer.parameters["incremental_output"].int64_param = 1 if is_streaming else 0
    _append_dashllm_limit_parameters(
        infer,
        generate_config=generate_config,
        eos_token_id=eos_token_id,
        max_token_id=max_token_id,
        generate_think_token_num=generate_think_token_num,
    )

    _append_frame_logprobs(
        infer,
        out_py,
        generate_config,
        generated_ids,
        token_ids,
        prefix_token_ids,
        forced_tokens,
    )
    logging.debug(
        "[DashScGrpc] [%s] generated_ids: %s",
        request_log_tag,
        generated_ids if log_input_output else None,
    )
    logging.debug(
        "[DashScGrpc] [%s] return_input_ids=%s prompt_len=%s is_streaming=%s",
        request_log_tag,
        return_input_ids,
        len(request_input_ids or []),
        is_streaming,
    )
    return stream_resp


class StreamResponseBuilder:
    """Request-scoped protobuf builder with a cached static response template.

    A streaming response repeats the same tensor descriptors, request identity,
    generation limits, and most parameters for every chunk. Construct them once,
    then clone the protobuf and patch only values that can change per frame.
    """

    __slots__ = (
        "_dash_sc_request_id",
        "_model_name",
        "_explicit_image_tokens",
        "_last_backend_image_tokens",
        "_prompt_token_fallback",
        "_request_log_tag",
        "_request_input_ids",
        "_return_input_ids",
        "_is_streaming",
        "_generate_config",
        "_eos_token_id",
        "_max_token_id",
        "_template",
        "_generated_index",
        "_finish_index",
        "_finished_index",
        "_prompt_index",
        "_cached_index",
        "_template_finish_reason",
        "_template_finished",
        "_template_prompt_tokens",
        "_template_cached_tokens",
        "_template_think_token_num",
        "_log_input_output",
    )

    def __init__(
        self,
        *,
        dash_sc_request_id: str,
        model_name: str,
        request_log_tag: str,
        request_input_ids: list[int] | None = None,
        return_input_ids: bool = False,
        is_streaming: bool = True,
        generate_config: Any = None,
        eos_token_id: int | None = None,
        max_token_id: int | None = None,
        log_input_output: bool = True,
        image_tokens: int | None = None,
        previous_image_tokens: int | None = None,
        prompt_token_fallback: int | None = None,
    ) -> None:
        self._dash_sc_request_id = dash_sc_request_id
        self._model_name = model_name
        self._explicit_image_tokens = image_tokens
        self._last_backend_image_tokens = previous_image_tokens
        self._prompt_token_fallback = (
            len(request_input_ids or [])
            if prompt_token_fallback is None
            else prompt_token_fallback
        )
        self._request_log_tag = request_log_tag
        self._request_input_ids = request_input_ids
        self._return_input_ids = return_input_ids
        self._is_streaming = is_streaming
        self._generate_config = generate_config
        self._eos_token_id = eos_token_id
        self._max_token_id = max_token_id
        self._log_input_output = log_input_output
        self._template: predict_v2_pb2.ModelStreamInferResponse | None = None
        self._generated_index = -1
        self._finish_index = -1
        self._finished_index = -1
        self._prompt_index = -1
        self._cached_index = -1
        self._template_finish_reason: int | None = None
        self._template_finished: bool | None = None
        self._template_prompt_tokens: int | None = None
        self._template_cached_tokens: int | None = None
        self._template_think_token_num: int | None = None

    def resolve_image_tokens(self, aux_info: AuxInfo | None) -> int | None:
        if self._explicit_image_tokens is not None:
            return self._explicit_image_tokens
        lengths = getattr(aux_info, "multimodal_lengths", None)
        if isinstance(lengths, dict):
            count = lengths.get(int(MMUrlType.IMAGE))
            if type(count) is int and count >= 0:
                self._last_backend_image_tokens = count
        return self._last_backend_image_tokens

    def build_fake_first_packet(
        self,
        *,
        prompt_token_num: int,
        split_sizes: Iterable[int] = (),
        feature_hashes: Iterable[int] = (),
    ) -> predict_v2_pb2.ModelStreamInferResponse:
        """Build a standalone prefill-time frame without touching the template.

        The frame carries estimated prompt/media accounting and per-image hash
        metadata, but no generated tokens. It must be emitted before the first
        real ``build()`` call so the cached template still initializes from a
        genuine backend output.
        """
        response = predict_v2_pb2.ModelStreamInferResponse()
        infer = response.infer_response
        infer.id = self._dash_sc_request_id
        infer.model_name = self._model_name
        if self._return_input_ids and self._request_input_ids is not None:
            _append_prompt_token_ids_output(infer, self._request_input_ids)
        _append_generated_ids_output(infer, [])
        _append_finish_reason_output(infer, False, int(LLMFinishReason.STREAMING))
        _append_finished_output(infer, False)
        _append_int32_scalar_output(infer, "prompt_token_num", prompt_token_num)
        _append_int32_scalar_output(infer, "prompt_cached_token_num", 0)
        infer.parameters["estimated_usage"].bool_param = True
        infer.parameters["prompt_token_num"].int64_param = int(prompt_token_num)
        infer.parameters["image_tokens"].int64_param = sum(
            int(size) for size in split_sizes
        )
        infer.parameters["incremental_output"].int64_param = (
            1 if self._is_streaming else 0
        )
        infer.parameters["multimodal_metadata"].string_param = json.dumps(
            _build_multimodal_metadata(split_sizes, feature_hashes),
            separators=(",", ":"),
        )
        _append_dashllm_limit_parameters(
            infer,
            generate_config=self._generate_config,
            eos_token_id=self._eos_token_id,
            max_token_id=self._max_token_id,
        )
        return response

    def build(
        self,
        go: GenerateOutputs,
        *,
        generate_think_token_num: int | None = None,
        finish_reason_override: int | None = None,
        stream_finished: bool | None = None,
        token_ids: list[int] | None = None,
        prefix_token_ids: list[int] | None = None,
        forced_tokens: bool = False,
    ) -> predict_v2_pb2.ModelStreamInferResponse:
        """Encode this frame using the token and prefix rules of the standalone builder."""
        if not go.generate_outputs:
            raise ValueError("StreamResponseBuilder.build expects non-empty outputs")
        out_py = go.generate_outputs[0]
        generated_ids = (
            token_ids
            if token_ids is not None
            else _token_ids_list_from_generate_output(out_py)
        )
        if prefix_token_ids and generated_ids:
            generated_ids = prefix_token_ids + generated_ids
        finished = stream_finished if stream_finished is not None else out_py.finished
        finish_reason = (
            finish_reason_override
            if finish_reason_override is not None
            else LLMFinishReason.STOP if finished else LLMFinishReason.STREAMING
        )
        aux_info = getattr(out_py, "aux_info", None)
        image_tokens = self.resolve_image_tokens(aux_info)
        prompt_tokens = (
            int(aux_info.input_len)
            if aux_info is not None
            else self._prompt_token_fallback
        )
        cached_tokens = int(aux_info.reuse_len) if aux_info is not None else 0

        if self._template is None:
            response = predict_v2_pb2.ModelStreamInferResponse()
            infer = response.infer_response
            infer.id = self._dash_sc_request_id
            infer.model_name = self._model_name
            if self._return_input_ids and self._request_input_ids is not None:
                _append_prompt_token_ids_output(infer, self._request_input_ids)
            _append_generated_ids_output(infer, generated_ids)
            _append_finish_reason_output(infer, finished, finish_reason_override)
            _append_finished_output(infer, finished)
            _append_aux_info_metrics_outputs(
                infer,
                out_py,
                prompt_token_fallback=self._prompt_token_fallback,
            )
            if image_tokens is not None:
                infer.parameters["image_tokens"].int64_param = image_tokens
            infer.parameters["incremental_output"].int64_param = (
                1 if self._is_streaming else 0
            )
            _append_dashllm_limit_parameters(
                infer,
                generate_config=self._generate_config,
                eos_token_id=self._eos_token_id,
                max_token_id=self._max_token_id,
                generate_think_token_num=generate_think_token_num,
            )
            self._template = predict_v2_pb2.ModelStreamInferResponse()
            self._template.CopyFrom(response)
            output_indexes = {
                output.name: index
                for index, output in enumerate(response.infer_response.outputs)
            }
            self._generated_index = output_indexes["generated_ids"]
            self._finish_index = output_indexes["finish_reason"]
            self._finished_index = output_indexes["finished"]
            self._prompt_index = output_indexes["prompt_token_num"]
            self._cached_index = output_indexes["prompt_cached_token_num"]
            self._template_finish_reason = int(finish_reason)
            self._template_finished = bool(finished)
            self._template_prompt_tokens = prompt_tokens
            self._template_cached_tokens = cached_tokens
            self._template_think_token_num = generate_think_token_num
            _append_frame_logprobs(
                infer,
                out_py,
                self._generate_config,
                generated_ids,
                token_ids,
                prefix_token_ids,
                forced_tokens,
            )
            logging.debug(
                "[DashScGrpc] [%s] generated_ids: %s",
                self._request_log_tag,
                generated_ids if self._log_input_output else None,
            )
            logging.debug(
                "[DashScGrpc] [%s] return_input_ids=%s prompt_len=%s is_streaming=%s",
                self._request_log_tag,
                self._return_input_ids,
                len(self._request_input_ids or []),
                self._is_streaming,
            )
            return response

        response = predict_v2_pb2.ModelStreamInferResponse()
        response.CopyFrom(self._template)
        infer = response.infer_response
        if image_tokens is not None:
            # A first frame may precede media accounting. Patch the cloned
            # response too, without mutating previously emitted frames.
            infer.parameters["image_tokens"].int64_param = image_tokens

        generated_raw = (
            struct.pack("<%di" % len(generated_ids), *generated_ids)
            if generated_ids
            else struct.pack("<i", 0)
        )
        infer.raw_output_contents[self._generated_index] = generated_raw
        infer.outputs[self._generated_index].shape[:] = [1, len(generated_ids)]

        if int(finish_reason) != self._template_finish_reason:
            infer.raw_output_contents[self._finish_index] = struct.pack(
                "<q", int(finish_reason)
            )
        if bool(finished) != self._template_finished:
            infer.raw_output_contents[self._finished_index] = (
                b"\x01" if finished else b"\x00"
            )
        if prompt_tokens != self._template_prompt_tokens:
            infer.raw_output_contents[self._prompt_index] = struct.pack(
                "<i", prompt_tokens
            )
            infer.parameters["prompt_token_num"].int64_param = prompt_tokens
        if cached_tokens != self._template_cached_tokens:
            infer.raw_output_contents[self._cached_index] = struct.pack(
                "<i", cached_tokens
            )
            infer.parameters["prompt_cached_token_num"].int64_param = cached_tokens

        _append_frame_logprobs(
            infer,
            out_py,
            self._generate_config,
            generated_ids,
            token_ids,
            prefix_token_ids,
            forced_tokens,
        )
        # Engine timings evolve across streaming frames. The cached protobuf is
        # only a structural template; always publish the current frame's values.
        _set_aux_info_timing_parameters(infer, aux_info)

        if generate_think_token_num != self._template_think_token_num:
            if generate_think_token_num is None:
                if "generate_think_token_num" in infer.parameters:
                    del infer.parameters["generate_think_token_num"]
            else:
                infer.parameters["generate_think_token_num"].int64_param = int(
                    generate_think_token_num
                )

        logging.debug(
            "[DashScGrpc] [%s] generated_ids: %s",
            self._request_log_tag,
            generated_ids if self._log_input_output else None,
        )
        logging.debug(
            "[DashScGrpc] [%s] return_input_ids=%s prompt_len=%s is_streaming=%s",
            self._request_log_tag,
            self._return_input_ids,
            len(self._request_input_ids or []),
            self._is_streaming,
        )
        return response


def iter_fake_model_stream_infer(
    request,
    input_ids_list: list[int],
    top_k: int,
) -> Iterator[predict_v2_pb2.ModelStreamInferResponse]:
    """Mock: ``generated_ids = input_ids + 100``; single finished chunk."""
    del top_k  # unused in fake path
    out_ids = [x + 100 for x in input_ids_list]
    stream_resp = predict_v2_pb2.ModelStreamInferResponse()
    infer = stream_resp.infer_response
    infer.id = request.id
    infer.model_name = request.model_name
    _append_generated_ids_output(infer, out_ids)
    logging.debug("[DashScGrpc] fake out_gen.shape: %s", list(infer.outputs[0].shape))
    _append_finish_reason_output(infer, finished=True)
    _append_finished_output(infer, finished=True)
    infer.parameters["incremental_output"].int64_param = 1
    yield stream_resp


def build_dash_error_response(
    request_id: str,
    model_name: str,
    *,
    error_spec: DashErrorSpec,
    status_message: str,
) -> predict_v2_pb2.ModelStreamInferResponse:
    """Build a Dash-compatible terminal business error frame."""
    error_msg = json.dumps(
        {
            "service_id": "",
            "status_code": int(error_spec.status_code),
            "status_name": error_spec.status_name,
            "status_message": status_message,
        },
        ensure_ascii=False,
        separators=(",", ":"),
    )

    resp = predict_v2_pb2.ModelStreamInferResponse()
    infer = resp.infer_response
    infer.id = str(request_id)
    infer.model_name = model_name

    # Do not append empty generated_ids/token_ids: Dash raw decode would see
    # the filler 0 used by _append_generated_ids_output([]).
    _append_finish_reason_output(
        infer,
        finished=True,
        finish_reason_override=int(error_spec.finish_reason),
    )
    _append_finished_output(infer, finished=True)
    infer.parameters["incremental_output"].int64_param = 1
    infer.parameters["error_no"].int64_param = int(error_spec.error_no)
    infer.parameters["error_msg"].string_param = error_msg
    # DashScope api-server reads status_* as standalone parameters; without
    # status_name it degrades every error to 500 "missing status name".
    # error_no/error_msg above are kept for backward compatibility.
    infer.parameters["status_code"].int64_param = int(error_spec.status_code)
    infer.parameters["status_name"].string_param = error_spec.status_name
    infer.parameters["status_message"].string_param = status_message
    return resp


def parse_v41_image_request(request) -> list[dict[str, str]]:
    """Extract ordered images from Spectrum's media-only payload."""
    raw = _parse_optional_parameter_string(request, "payload")
    try:
        payload = json.loads(raw) if raw is not None else None
    except ValueError as error:
        raise DashScParameterError("invalid V4.1 payload JSON") from error
    if not isinstance(payload, dict):
        raise DashScParameterError("V4.1 payload must be a JSON object")
    input_value = payload.get("input")
    messages = input_value.get("messages") if isinstance(input_value, dict) else None
    if not isinstance(messages, list):
        raise DashScParameterError("V4.1 payload.input.messages must be an array")
    images = []
    for message in messages:
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, list):
            raise DashScParameterError("V4.1 media content must be an array")
        for item in content:
            if not isinstance(item, dict):
                raise DashScParameterError("V4.1 media item must be an object")
            if "image" in item:
                url = item["image"]
            elif item.get("type") == "image_url":
                source = item.get("image_url")
                url = source.get("url") if isinstance(source, dict) else None
            else:
                raise DashScParameterError("V4.1 payload supports images only")
            if not isinstance(url, str) or not url:
                raise DashScParameterError("V4.1 image URL must be non-empty")
            images.append({"url": url})
    return images
