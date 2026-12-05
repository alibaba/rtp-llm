import json
from math import isclose
from typing import AbstractSet, Any, NoReturn, Protocol, Sequence

from rtp_llm.config.exceptions import ExceptionType, FtRuntimeException

THINK_OPEN = "<|open|>think<|sep|>"
THINK_CLOSE = "<|close|>think<|sep|>"
RESPONSE_OPEN = "<|open|>response<|sep|>"
RESPONSE_CLOSE = "<|close|>response<|sep|>"
THINK_TO_RESPONSE = THINK_CLOSE + RESPONSE_OPEN


def kimi_k3_pending_prompt_token_ids(tokenizer: Any, thinking: bool) -> list[int]:
    """Encode the trusted open generation channel excluded from public usage."""
    # Use the native tokenizer's default special-token policy for XTML tags,
    # as in K3 prompt rendering; do not pass HF-only encoding kwargs.
    token_ids = tokenizer.encode(THINK_OPEN if thinking else RESPONSE_OPEN)
    if (
        type(token_ids) is not list
        or not token_ids
        or not all(type(token_id) is int for token_id in token_ids)
    ):
        raise TypeError("Kimi K3 tokenizer.encode must return a non-empty List[int]")
    return token_ids


class _GenerationConfig(Protocol):
    max_new_tokens: int
    temperature: Any
    top_p: Any
    presence_penalty: Any
    frequency_penalty: Any
    num_return_sequences: int
    in_think_mode: bool
    max_thinking_tokens: int


_TOP_P_ABS_TOL = 1e-6
_DEFAULT_MAX_COMPLETION_TOKENS = 131072


def _reject(name: str, value: Any, expected: str) -> NoReturn:
    raise FtRuntimeException(
        ExceptionType.INVALID_PARAMS,
        f"Kimi K3 requires {name} {expected}, got {value!r}",
    )


def _reject_n(value: Any) -> NoReturn:
    raise FtRuntimeException(
        ExceptionType.INVALID_PARAMS,
        f"Range of n should be [1, 1], got {value!r}",
    )


def _scalar_float(name: str, value: Any) -> float:
    if type(value) not in (int, float):
        _reject(name, value, "to be a scalar")
    return float(value)


_FIELD_GETTERS = {
    "role": lambda obj: obj.role,
    "tool_calls": lambda obj: obj.tool_calls,
    "tool_call_id": lambda obj: obj.tool_call_id,
    "id": lambda obj: obj.id,
    "type": lambda obj: obj.type,
    "function": lambda obj: obj.function,
    "name": lambda obj: obj.name,
    "arguments": lambda obj: obj.arguments,
}


def _field(value: Any, name: str, default: Any = None) -> Any:
    if type(value) is dict:
        return value[name] if name in value else default
    getter = _FIELD_GETTERS[name]
    try:
        return getter(value)
    except AttributeError:
        return default


def _reject_tool_history(detail: str) -> NoReturn:
    raise FtRuntimeException(
        ExceptionType.INVALID_PARAMS,
        f"Invalid Kimi K3 tool-call history: {detail}",
    )


def _reject_tool_call(message_index: int, call_index: int, detail: str) -> NoReturn:
    _reject_tool_history(f"messages[{message_index}].tool_calls[{call_index}].{detail}")


def validate_kimi_k3_tool_history(messages: Sequence[Any]) -> None:
    """Validate complete OpenAI tool-call turns before K3 prompt rendering.

    Tool results for one parallel assistant call may arrive in any order, but
    every result must match exactly one pending call before the conversation can
    advance. The validator accepts either pydantic message models or their JSON
    dictionaries.
    """

    # Ordinary text histories need no ID sets.
    seen_call_ids: set[str] | None = None
    pending_call_ids: set[str] | None = None

    for message_index, message in enumerate(messages):
        role_value = _field(message, "role")
        try:
            role = role_value.value
        except AttributeError:
            role = role_value

        if pending_call_ids and role != "tool":
            pending = ", ".join(sorted(pending_call_ids))
            _reject_tool_history(
                f"messages[{message_index}] advances the conversation before "
                f"tool results are supplied for: {pending}"
            )

        tool_calls = _field(message, "tool_calls")
        if tool_calls is None and role != "tool":
            continue
        if tool_calls is not None and role != "assistant":
            _reject_tool_history(
                f"messages[{message_index}].tool_calls is only valid for role='assistant'"
            )

        if role == "assistant" and tool_calls:
            if type(tool_calls) not in (list, tuple):
                _reject_tool_history(
                    f"messages[{message_index}].tool_calls must be an array"
                )
            if seen_call_ids is None:
                seen_call_ids = set()
                pending_call_ids = set()
            for call_index, tool_call in enumerate(tool_calls):
                call_id = _field(tool_call, "id")
                if type(call_id) is not str or not call_id.strip():
                    _reject_tool_call(
                        message_index, call_index, "id must be a non-empty string"
                    )
                if call_id in seen_call_ids:
                    _reject_tool_call(
                        message_index, call_index, f"id duplicates {call_id!r}"
                    )
                if _field(tool_call, "type") != "function":
                    _reject_tool_call(
                        message_index, call_index, "type must be 'function'"
                    )

                function = _field(tool_call, "function")
                if function is None:
                    _reject_tool_call(
                        message_index, call_index, "function must be an object"
                    )
                name = _field(function, "name")
                if type(name) is not str or not name.strip():
                    _reject_tool_call(
                        message_index,
                        call_index,
                        "function.name must be a non-empty string",
                    )
                arguments = _field(function, "arguments")
                if type(arguments) is not str or not arguments.strip():
                    _reject_tool_call(
                        message_index,
                        call_index,
                        "function.arguments must be a non-empty JSON object string",
                    )
                try:
                    decoded_arguments = json.loads(arguments)
                except (TypeError, ValueError) as error:
                    _reject_tool_call(
                        message_index,
                        call_index,
                        f"function.arguments must be valid JSON: {error}",
                    )
                if type(decoded_arguments) is not dict:
                    _reject_tool_call(
                        message_index,
                        call_index,
                        "function.arguments must decode to a JSON object",
                    )

                seen_call_ids.add(call_id)
                if pending_call_ids is not None:
                    pending_call_ids.add(call_id)

        if role == "tool":
            tool_call_id = _field(message, "tool_call_id")
            if type(tool_call_id) is not str or not tool_call_id.strip():
                _reject_tool_history(
                    f"messages[{message_index}].tool_call_id must be a non-empty string"
                )
            if pending_call_ids is None or tool_call_id not in pending_call_ids:
                _reject_tool_history(
                    f"messages[{message_index}].tool_call_id {tool_call_id!r} "
                    "does not match a pending assistant tool call"
                )
            pending_call_ids.remove(tool_call_id)

    if pending_call_ids:
        pending = ", ".join(sorted(pending_call_ids))
        _reject_tool_history(f"missing tool results for: {pending}")


def apply_kimi_k3_request_contract(
    config: _GenerationConfig,
    *,
    specified_fields: AbstractSet[str],
    thinking: bool,
) -> None:
    """Apply Kimi K3 generation defaults and validate explicitly supplied values.

    ``specified_fields`` contains canonical, non-null request field names.  Keeping
    presence separate from ``GenerateConfig`` matters because each transport fills
    its own generic defaults before the model-specific contract runs.
    """

    if not specified_fields.intersection(
        ("max_completion_tokens", "max_new_tokens", "max_tokens")
    ):
        config.max_new_tokens = _DEFAULT_MAX_COMPLETION_TOKENS
    elif config.max_new_tokens > _DEFAULT_MAX_COMPLETION_TOKENS:
        config.max_new_tokens = _DEFAULT_MAX_COMPLETION_TOKENS

    if "temperature" not in specified_fields:
        config.temperature = 1.0 if thinking else 0.6
    else:
        temperature = _scalar_float("temperature", config.temperature)
        if not 0.0 <= temperature <= 1.0:
            _reject("temperature", config.temperature, "in [0, 1]")
        config.temperature = temperature

    if "top_p" not in specified_fields:
        config.top_p = 0.95
    else:
        top_p = _scalar_float("top_p", config.top_p)
        if isclose(top_p, 0.95, rel_tol=0.0, abs_tol=_TOP_P_ABS_TOL):
            # DashSc commonly carries this value as FP32. Canonicalize its
            # round-off so both entry points produce the same GenerateConfig.
            config.top_p = 0.95
        elif isclose(top_p, 1.0, rel_tol=0.0, abs_tol=_TOP_P_ABS_TOL):
            config.top_p = 1.0
        elif config.temperature == 0.0 and 0.0 <= top_p <= 1.0:
            # Greedy decoding (temperature == 0) does not perform nucleus
            # sampling; accept any valid probability in [0, 1].
            config.top_p = top_p
        else:
            _reject("top_p", config.top_p, "to be 0.95 or 1.0")

    presence_penalty = _scalar_float("presence_penalty", config.presence_penalty)
    if presence_penalty != 0.0:
        _reject("presence_penalty", presence_penalty, "to be 0")
    config.presence_penalty = 0.0

    frequency_penalty = _scalar_float("frequency_penalty", config.frequency_penalty)
    if frequency_penalty != 0.0:
        _reject("frequency_penalty", frequency_penalty, "to be 0")
    config.frequency_penalty = 0.0

    if config.num_return_sequences not in (0, 1):
        _reject_n(config.num_return_sequences)
    if "n" in specified_fields and config.num_return_sequences != 1:
        _reject_n(config.num_return_sequences)

    config.in_think_mode = bool(thinking)
    if not thinking:
        config.max_thinking_tokens = 0
