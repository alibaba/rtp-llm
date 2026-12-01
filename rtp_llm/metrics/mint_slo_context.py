"""Mint v1 request dimensions for metrics at an external inference entry point."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Iterable, Mapping
from itertools import chain
from types import MappingProxyType

# Private capability negotiation between the gRPC proxy and its backend.
MINT_USAGE_METADATA = "x-rtp-mint-prefill-usage"
MINT_USAGE_PARAMETER = "rtp_mint_prefill_usage"

_CONTEXT_HEADER = "x-dashscope-inner-request-slo-context"
_REPLICA_HEADERS = frozenset(
    {
        "x-ds-replicated",
        "x-ds-replicated-v2",
        "x-ds-replicated-physical",
        "x-ds-intra-cluster-replicated",
        "x-ds-is-replicated-traffic",
        "x-ds-replicated-warmup",
        "x-dashscope-shadow",
    }
)
_MODEL = re.compile(r"[A-Za-z0-9_.-]{1,128}")
_MAX_CONTEXT_BYTES = 4096
_ENUMS = {
    "request_product_form": {"api", "tpm", "ptu", "prime", "fast"},
    "ptu_overflow": {"true", "false", "not_applicable"},
    "request_stream_mode": {"http", "sse", "ws"},
    "request_modality": {"text", "multimodal"},
    "request_input_token_length_bucket": {"0-8k", "8-32k", "32k-128k", "128k+"},
}

_Headers = Mapping[str, object] | Iterable[tuple[object, object]]


def mint_slo_metrics_enabled() -> bool:
    """Read once when constructing the servicer for a deployment."""
    return os.getenv("RTP_MINT_SLO_METRICS_ENABLED", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _header_items(headers: _Headers) -> Iterable[tuple[object, object]]:
    return headers.items() if isinstance(headers, Mapping) else headers


def _reject_json_constant(value: str) -> None:
    raise ValueError(value)


def _decode_context(payload: str | None) -> dict[str, object]:
    # Bound the encoding allocation too, even if a carrier supplies a very long string.
    if payload is None or len(payload) > _MAX_CONTEXT_BYTES:
        return {}
    try:
        if len(payload.encode("utf-8")) > _MAX_CONTEXT_BYTES:
            return {}
        context = json.loads(payload, parse_constant=_reject_json_constant)
    except (ValueError, RecursionError):
        return {}
    if not isinstance(context, dict):
        return {}
    version = context.get("v")
    return context if type(version) is int and version == 1 else {}


def _model_name(value: object) -> str | None:
    if isinstance(value, str) and value != "unknown" and _MODEL.fullmatch(value):
        return value
    return None


def parse_mint_slo_context(
    attributes: _Headers, metadata: _Headers, model_name: object
) -> Mapping[str, str]:
    """Freeze safe tags from first-frame attributes and original header pairs.

    Mint serializes the context once. The same string can occur on both
    carriers. A conflicting copy invalidates the context, while replica flags
    are ORed across all occurrences regardless of the context's validity.
    """
    payload = None
    conflicting = False
    replicated = False
    for key, value in chain(_header_items(attributes), _header_items(metadata)):
        if not isinstance(key, str) or not key.isascii():
            continue
        name = key.lower()
        if name == _CONTEXT_HEADER:
            if isinstance(value, str) and payload is None:
                payload = value
            elif not isinstance(value, str) or value != payload:
                conflicting = True
        elif name in _REPLICA_HEADERS:
            if (
                value is True
                or isinstance(value, str)
                and value.strip().lower() == "true"
            ):
                replicated = True

    context = {} if conflicting else _decode_context(payload)
    if replicated or context.get("traffic") == "replica":
        traffic = "replica"
    elif context.get("traffic") == "original":
        traffic = "original"
    else:
        traffic = "unknown"
    model = (
        _model_name(context.get("request_model"))
        or _model_name(model_name)
        or "unknown"
    )

    tags = {"traffic": traffic, "request_model": model}
    if context:
        for field, allowed in _ENUMS.items():
            value = context.get(field)
            tags[field] = (
                value if isinstance(value, str) and value in allowed else "unknown"
            )
    return MappingProxyType(tags)
