import math
import time
from enum import Enum
from typing import Any, Dict, List, Literal, Optional, Union

from pydantic import (
    BaseModel,
    Field,
    StrictInt,
    StrictStr,
    field_validator,
    model_validator,
)

from rtp_llm.config.generate_config import GenerateConfig, ThinkingMode
from rtp_llm.config.grammar_constraint import GRAMMAR_FIELD_NAMES
from rtp_llm.config.response_format import ResponseFormat, parse_response_format
from rtp_llm.utils.base_model_datatypes import AuxInfo, CustomOutput


class ModelCard(BaseModel):
    id: str
    object: str = "model"
    created: int = Field(default_factory=lambda: int(time.time()))
    owned_by: str = "owner"
    root: Optional[str] = None
    parent: Optional[str] = None
    permission: Optional[list] = None


class ModelList(BaseModel):
    object: str = "list"
    data: List[ModelCard] = []


class FunctionCall(BaseModel):
    name: Optional[str]
    arguments: Optional[Union[str, Dict[str, Any], List[Any]]]


class ToolCall(BaseModel):
    # 参照 openai 官方api definition
    index: Optional[int] = None
    id: Optional[str] = None
    type: str
    function: FunctionCall


class RoleEnum(str, Enum):
    user = "user"
    assistant = "assistant"
    system = "system"
    function = "function"
    tool = "tool"
    observation = "observation"


class ContentPartTypeEnum(str, Enum):
    text = "text"
    igraph = "igraph"
    image_url = "image_url"
    video_url = "video_url"
    audio_url = "audio_url"


class MMPreprocessConfigPart(BaseModel):
    resized_width: Optional[int] = None
    resized_height: Optional[int] = None
    min_pixels: Optional[int] = None
    max_pixels: Optional[int] = None
    max_long_side_pixel: Optional[int] = None
    fps: Optional[int] = None
    min_frames: Optional[int] = None
    max_frames: Optional[int] = None
    crop_positions: Optional[str] = None
    # Unset values inherit MM_TIMEOUT_MS (120s by default). Set MM_TIMEOUT_MS=30000
    # to preserve the legacy 30s timeout for requests that omit this field.
    mm_timeout_ms: int = -1


class IgraphInfo(BaseModel):
    table_name: str
    item_id: str


class ImageURL(BaseModel):
    url: str
    detail: Optional[str] = "auto"


class AudioURL(BaseModel):
    url: str


_INT64_MAX = 9223372036854775807


def _validate_cache_control(cache_control: Any) -> None:
    if not isinstance(cache_control, dict) or cache_control.get("type") != "ephemeral":
        raise ValueError(
            "If cache_control is provided, type is required and must be ephemeral"
        )


def _reject_bool_field(value: Any, *, type_error_message: str) -> Any:
    if isinstance(value, bool):
        raise ValueError(type_error_message)
    return value


def _validate_float_range(
    value: Optional[float],
    *,
    min_value: Optional[float],
    max_value: Optional[float],
    min_inclusive: bool,
    max_inclusive: bool,
    error_message: str,
) -> Optional[float]:
    if value is None:
        return None
    if not math.isfinite(value):
        raise ValueError(error_message)
    if min_value is not None:
        if min_inclusive and value < min_value:
            raise ValueError(error_message)
        if not min_inclusive and value <= min_value:
            raise ValueError(error_message)
    if max_value is not None:
        if max_inclusive and value > max_value:
            raise ValueError(error_message)
        if not max_inclusive and value >= max_value:
            raise ValueError(error_message)
    return value


def _validate_int_range(
    value: Optional[int],
    *,
    range_error_message: str,
    min_value: Optional[int] = None,
    max_value: Optional[int] = None,
) -> Optional[int]:
    if value is None:
        return None
    if min_value is not None and value < min_value:
        raise ValueError(range_error_message)
    if max_value is not None and value > max_value:
        raise ValueError(range_error_message)
    return value


class ContentPart(BaseModel):
    type: ContentPartTypeEnum
    text: Optional[str] = None
    igraph: Optional[IgraphInfo] = None
    image_url: Optional[ImageURL] = None
    video_url: Optional[ImageURL] = None
    audio_url: Optional[AudioURL] = None
    preprocess_config: Optional[MMPreprocessConfigPart] = None
    cache_control: Optional[Dict[str, Any]] = Field(default=None, exclude=True)

    @model_validator(mode="before")
    @classmethod
    def _validate_content_part_cache_control(cls, data: Any) -> Any:
        if isinstance(data, dict) and "cache_control" in data:
            _validate_cache_control(data["cache_control"])
        return data


class ChatMessage(BaseModel):
    role: RoleEnum
    content: Union[str, None, List[ContentPart]] = ""
    name: Optional[str] = None
    reasoning_content: Optional[str] = None
    function_call: Optional[FunctionCall] = None
    tool_calls: Optional[List[ToolCall]] = None
    partial: Optional[bool] = False
    tool_call_id: Optional[str] = None
    # Conversation-local tool declarations carried by a system message.
    tools: Optional[List[Dict[str, Any]]] = None

    @field_validator("content", mode="before")
    @classmethod
    def _validate_content_items(cls, value: Any) -> Any:
        if isinstance(value, list):
            for item in value:
                if isinstance(item, dict) and "cache_control" in item:
                    _validate_cache_control(item["cache_control"])
                elif isinstance(item, ContentPart) and item.cache_control is not None:
                    _validate_cache_control(item.cache_control)
        return value


# NOTE: according to openai api definition, `function_call` is deprecated, and replaced by `tool_calls`.
# see `openai/types/chat/chat_completion_chunk.py`

# TODO: maybe also implement Qwen Style function call.
# See https://github.com/QwenLM/Qwen/blob/35023b6f2a932bde6ed27f21ec03164ccf09a25f/examples/function_call_examples.py#L47


class GPTFunctionDefinition(BaseModel):
    name: str
    description: str
    parameters: Dict[str, Any]

    # These parameters are for qwen style function.
    name_for_model: Optional[str] = None
    name_for_human: Optional[str] = None
    description_for_model: Optional[str] = None


class GPTToolDefinition(BaseModel):
    # 目前仅考虑type为function的tool
    type: str = "function"
    function: GPTFunctionDefinition


ToolChoice = Union[Literal["none", "auto", "required"], Dict[str, Any]]


def get_tool_choice_function_name(tool_choice: Optional[ToolChoice]) -> Optional[str]:
    if tool_choice is None:
        return None
    if isinstance(tool_choice, str):
        if tool_choice in {"none", "auto", "required"}:
            return None
        raise ValueError(
            "tool_choice must be 'none', 'auto', 'required', or a function choice"
        )
    if not isinstance(tool_choice, dict):
        raise ValueError(
            "tool_choice must be 'none', 'auto', 'required', or a function choice"
        )
    if tool_choice.get("type") != "function":
        raise ValueError("tool_choice.type must be 'function'")

    function = tool_choice.get("function")
    if not isinstance(function, dict):
        raise ValueError("tool_choice.function must be an object")
    name = function.get("name")
    if not isinstance(name, str) or not name:
        raise ValueError("tool_choice.function.name must be a non-empty string")
    return name


class ThinkingConfig(BaseModel):
    type: Literal["enabled", "disabled"]
    effort: Optional[Union[StrictInt, StrictStr]] = None


class StreamOptions(BaseModel):
    include_usage: bool = False


class ChatCompletionRequest(BaseModel):
    model: Optional[str] = None
    messages: List[ChatMessage]
    functions: Optional[List[GPTFunctionDefinition]] = None
    tools: Optional[List[GPTToolDefinition]] = None
    tool_choice: Optional[ToolChoice] = None
    parallel_tool_calls: Optional[bool] = None
    reasoning_effort: Optional[Union[StrictInt, StrictStr]] = None
    thinking: Optional[ThinkingConfig] = None
    temperature: Optional[float] = 0.7
    top_p: Optional[float] = 1.0
    top_k: Optional[int] = None
    max_tokens: Optional[int] = None
    max_completion_tokens: Optional[int] = None
    thinking_budget: Optional[int] = None
    stop: Optional[Union[str, List[Union[str, int]]]] = Field(default_factory=list)
    stream: Optional[bool] = False
    stream_options: Optional[StreamOptions] = None
    user: Optional[str] = None
    seed: Optional[int] = None
    n: Optional[int] = None
    logprobs: Optional[bool] = None
    logprobs_mode: Optional[Literal["original", "default"]] = None
    top_logprobs: Optional[int] = Field(default=None, strict=True)
    prompt_logprobs: Optional[int] = None
    response_format: Optional[ResponseFormat] = None
    json_format: Optional[bool] = None
    presence_penalty: Optional[float] = None
    frequency_penalty: Optional[float] = None
    repetition_penalty: Optional[float] = None

    # ---- These functions are not implemented yet.
    # logit_bias: Optional[Dict[str, float]] = None

    # ---- These params are hacked for our framework, not standard.
    extra_configs: Optional[GenerateConfig] = None
    private_request: bool = False
    trace_id: Optional[str] = None
    chat_id: Optional[str] = None
    template_key: Optional[str] = None
    user_template: Optional[str] = None
    debug_info: Optional[bool] = False
    aux_info: Optional[bool] = True
    extend_fields: Optional[Dict[str, Any]] = (
        None  # This field is not effective, only for logging.
    )
    master_info: Optional[Dict[str, Any]] = None
    chat_template_kwargs: Optional[Dict[str, Any]] = None
    enable_thinking: Optional[bool] = None
    clear_thinking: Optional[bool] = None
    partial: Optional[bool] = None

    @model_validator(mode="before")
    @classmethod
    def _reject_nested_structured_output_fields(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        extra_configs = data.get("extra_configs")
        if isinstance(extra_configs, dict):
            forbidden = ("response_format", "json_format", *GRAMMAR_FIELD_NAMES)
            present = [name for name in forbidden if name in extra_configs]
            if present:
                raise ValueError(
                    "structured output must use top-level response_format; "
                    f"extra_configs contains: {', '.join(present)}"
                )
        return data

    @field_validator("response_format", mode="before")
    @classmethod
    def _parse_response_format(cls, value):
        return parse_response_format(value)

    @field_validator("temperature", mode="before")
    @classmethod
    def _reject_temperature_bool(cls, value: Any) -> Any:
        return _reject_bool_field(
            value, type_error_message="'temperature' must be Float"
        )

    @field_validator("temperature", mode="after")
    @classmethod
    def _validate_temperature(cls, value: Optional[float]) -> Optional[float]:
        return _validate_float_range(
            value,
            min_value=0.0,
            max_value=2.0,
            min_inclusive=True,
            max_inclusive=True,
            error_message="Temperature should be in [0.0, 2.0]",
        )

    @field_validator("top_p", mode="before")
    @classmethod
    def _reject_top_p_bool(cls, value: Any) -> Any:
        return _reject_bool_field(value, type_error_message="'top_p' must be Float")

    @field_validator("top_p", mode="after")
    @classmethod
    def _validate_top_p(cls, value: Optional[float]) -> Optional[float]:
        return _validate_float_range(
            value,
            min_value=0.0,
            max_value=1.0,
            min_inclusive=True,
            max_inclusive=True,
            error_message="Range of top_p should be [0.0, 1.0]",
        )

    @field_validator("presence_penalty", mode="before")
    @classmethod
    def _reject_presence_penalty_bool(cls, value: Any) -> Any:
        return _reject_bool_field(
            value, type_error_message="'presence_penalty' must be Float"
        )

    @field_validator("presence_penalty", mode="after")
    @classmethod
    def _validate_presence_penalty(cls, value: Optional[float]) -> Optional[float]:
        return _validate_float_range(
            value,
            min_value=-2.0,
            max_value=2.0,
            min_inclusive=True,
            max_inclusive=True,
            error_message="Range of presence_penalty should be [-2.0, 2.0]",
        )

    @field_validator("frequency_penalty", mode="before")
    @classmethod
    def _reject_frequency_penalty_bool(cls, value: Any) -> Any:
        return _reject_bool_field(
            value, type_error_message="'frequency_penalty' must be Float"
        )

    @field_validator("frequency_penalty", mode="after")
    @classmethod
    def _validate_frequency_penalty(cls, value: Optional[float]) -> Optional[float]:
        return _validate_float_range(
            value,
            min_value=-2.0,
            max_value=2.0,
            min_inclusive=True,
            max_inclusive=True,
            error_message="Range of frequency_penalty should be [-2.0, 2.0]",
        )

    @field_validator("repetition_penalty", mode="before")
    @classmethod
    def _reject_repetition_penalty_bool(cls, value: Any) -> Any:
        return _reject_bool_field(
            value, type_error_message="'repetition_penalty' must be Float"
        )

    @field_validator("repetition_penalty", mode="after")
    @classmethod
    def _validate_repetition_penalty(cls, value: Optional[float]) -> Optional[float]:
        return _validate_float_range(
            value,
            min_value=0.0,
            max_value=None,
            min_inclusive=False,
            max_inclusive=False,
            error_message="Range of repetition_penalty should be (0.0, +inf)",
        )

    @field_validator("top_k", mode="before")
    @classmethod
    def _reject_top_k_bool(cls, value: Any) -> Any:
        return _reject_bool_field(value, type_error_message="'top_k' must be Integer")

    @field_validator("top_k", mode="after")
    @classmethod
    def _validate_top_k(cls, value: Optional[int]) -> Optional[int]:
        return _validate_int_range(
            value,
            range_error_message="Range of top_k should be >= 0",
            min_value=0,
        )

    @field_validator("seed", mode="before")
    @classmethod
    def _reject_seed_bool(cls, value: Any) -> Any:
        return _reject_bool_field(
            value, type_error_message=f"'seed' must be Integer in [0, {_INT64_MAX}]"
        )

    @field_validator("seed", mode="after")
    @classmethod
    def _validate_seed(cls, value: Optional[int]) -> Optional[int]:
        return _validate_int_range(
            value,
            range_error_message=f"'seed' must be Integer in [0, {_INT64_MAX}]",
            min_value=0,
            max_value=_INT64_MAX,
        )

    @field_validator("max_tokens", mode="before")
    @classmethod
    def _reject_max_tokens_bool(cls, value: Any) -> Any:
        return _reject_bool_field(
            value, type_error_message="'max_tokens' must be Integer"
        )

    @field_validator("max_tokens", mode="after")
    @classmethod
    def _validate_max_tokens(cls, value: Optional[int]) -> Optional[int]:
        return _validate_int_range(
            value,
            range_error_message="Range of max_tokens should be [1, +inf)",
            min_value=1,
        )

    @field_validator("max_completion_tokens", mode="before")
    @classmethod
    def _reject_max_completion_tokens_bool(cls, value: Any) -> Any:
        return _reject_bool_field(
            value, type_error_message="'max_completion_tokens' must be Integer"
        )

    @field_validator("max_completion_tokens", mode="after")
    @classmethod
    def _validate_max_completion_tokens(cls, value: Optional[int]) -> Optional[int]:
        return _validate_int_range(
            value,
            range_error_message="Range of max_completion_tokens should be [1, 131072]",
            min_value=1,
            max_value=131072,
        )

    @field_validator("n", mode="before")
    @classmethod
    def _reject_n_bool(cls, value: Any) -> Any:
        return _reject_bool_field(value, type_error_message="'n' must be Integer")

    @field_validator("n", mode="after")
    @classmethod
    def _validate_n(cls, value: Optional[int]) -> Optional[int]:
        return _validate_int_range(
            value,
            range_error_message="Range of n should be >= 1",
            min_value=1,
        )

    @field_validator("stop", mode="before")
    @classmethod
    def _validate_stop(cls, value: Any) -> Any:
        if value is None or isinstance(value, str):
            return value
        if not isinstance(value, (list, tuple)):
            raise ValueError("stop must be a string or list of strings/integers")
        for item in value:
            if isinstance(item, str):
                continue
            if isinstance(item, bool) or not isinstance(item, int):
                raise ValueError("stop items must be strings or integers")
            if item < 0:
                raise ValueError("stop token id must be >= 0")
        return value

    @model_validator(mode="after")
    def _check_tool_choice(self) -> "ChatCompletionRequest":
        if self.top_logprobs is not None:
            if isinstance(self.top_logprobs, bool) or not isinstance(
                self.top_logprobs, int
            ):
                raise ValueError("top_logprobs must be an integer between 0 and 20")
            if not 0 <= self.top_logprobs <= 20:
                raise ValueError("top_logprobs must be between 0 and 20")
            if self.logprobs is not True:
                raise ValueError("top_logprobs requires logprobs=true")

        name = get_tool_choice_function_name(self.tool_choice)
        if self.tool_choice != "required" and name is None:
            return self

        tool_names = (
            {tool.function.name for tool in self.tools}
            if self.tools
            else {function.name for function in self.functions or []}
        )
        for message in self.messages:
            for tool in message.tools or []:
                function = tool.get("function")
                if tool.get("type") == "function" and isinstance(function, dict):
                    dynamic_name = function.get("name")
                    if isinstance(dynamic_name, str) and dynamic_name:
                        tool_names.add(dynamic_name)
        if not tool_names:
            if self.tool_choice == "required":
                raise ValueError("tool_choice='required' requires non-empty tools")
            raise ValueError("tool_choice function requires non-empty tools")
        if name is not None and name not in tool_names:
            raise ValueError(f"tool_choice function {name!r} is not in tools")
        return self

    @staticmethod
    def is_openai_request(request: Dict[str, Any]):
        return "messages" in request

    def get_chat_template_kwargs(self):
        if (
            self.extra_configs is not None
            and self.extra_configs.chat_template_kwargs is not None
        ):
            return self.extra_configs.chat_template_kwargs
        return self.chat_template_kwargs

    def enable_thinking_requested(self):
        if self.enable_thinking is True:
            return True
        chat_template_kwargs = self.get_chat_template_kwargs()
        return (
            chat_template_kwargs is not None
            and chat_template_kwargs.get("enable_thinking") is True
        )

    def get_enable_thinking(self, default: Optional[bool] = None) -> Optional[bool]:
        chat_template_kwargs = self.get_chat_template_kwargs()
        if (
            chat_template_kwargs is None
            or "enable_thinking" not in chat_template_kwargs
        ):
            return default
        enable_thinking = chat_template_kwargs["enable_thinking"]
        if enable_thinking is True or enable_thinking is False:
            return enable_thinking
        raise ValueError("chat_template_kwargs.enable_thinking must be a boolean")

    def disable_thinking(self):
        if self.thinking_budget == 0:
            return True
        if (
            self.extra_configs is not None
            and self.extra_configs.max_thinking_tokens == 0
        ):
            return True
        if self.enable_thinking is False:
            return True
        chat_template_kwargs = self.get_chat_template_kwargs()
        if (
            chat_template_kwargs is not None
            and chat_template_kwargs.get("enable_thinking", True) is False
        ):
            return True
        return False

    def get_explicit_thinking_mode(self) -> Optional[ThinkingMode]:
        chat_template_kwargs = self.get_chat_template_kwargs() or {}
        requested_mode: Optional[ThinkingMode] = None
        if "thinking_mode" in chat_template_kwargs:
            raw_mode = chat_template_kwargs["thinking_mode"]
            request_modes = {
                "disabled": ThinkingMode.DISABLED,
                "adaptive": ThinkingMode.ADAPTIVE,
                "enabled": ThinkingMode.ENABLED,
            }
            if not isinstance(raw_mode, str) or raw_mode not in request_modes:
                raise ValueError(
                    "chat_template_kwargs.thinking_mode must be one of: "
                    "disabled, adaptive, enabled"
                )
            requested_mode = request_modes[raw_mode]

        if self.disable_thinking():
            return ThinkingMode.DISABLED
        if self.enable_thinking is True:
            return ThinkingMode.ENABLED

        if (
            self.extra_configs is not None
            and "thinking_mode" in self.extra_configs.model_fields_set
            and self.extra_configs.thinking_mode != ThinkingMode.UNSPECIFIED
        ):
            return self.extra_configs.thinking_mode

        if requested_mode is not None:
            return requested_mode
        if chat_template_kwargs.get("enable_thinking") is True:
            return ThinkingMode.ENABLED
        return None

    def resolve_thinking_mode(
        self, default_mode: ThinkingMode = ThinkingMode.DISABLED
    ) -> ThinkingMode:
        return self.get_explicit_thinking_mode() or default_mode


class BatchChatCompletionRequest(BaseModel):
    requests: List[ChatCompletionRequest]


class BatchChatCompletionResponse(BaseModel):
    responses: List[Any] = []


class CompletionTokensDetails(BaseModel):
    audio_tokens: Optional[int] = None
    reasoning_tokens: Optional[int] = None


class PromptTokensDetails(BaseModel):
    audio_tokens: Optional[int] = None
    cached_tokens: Optional[int] = None
    image_tokens: Optional[int] = None
    video_tokens: Optional[int] = None


class UsageInfo(BaseModel):
    prompt_tokens: int = 0
    total_tokens: int = 0
    completion_tokens: Optional[int] = 0
    completion_tokens_details: Optional[CompletionTokensDetails] = None
    prompt_tokens_details: Optional[PromptTokensDetails] = None


class TopLogprob(BaseModel):
    token: str
    bytes: Optional[List[int]] = None
    logprob: float


class ChatCompletionTokenLogprob(BaseModel):
    token: str
    bytes: Optional[List[int]] = None
    logprob: float
    top_logprobs: List[TopLogprob]


class ChoiceLogprobs(BaseModel):
    content: Optional[List[ChatCompletionTokenLogprob]] = None
    refusal: Optional[List[ChatCompletionTokenLogprob]] = None


class FinisheReason(str, Enum):
    stop = "stop"
    length = "length"
    function_call = "function_call"
    tool_calls = "tool_calls"


class RendererInfo(BaseModel):
    class_name: str
    renderer_model_type: str
    extra_stop_word_ids_list: List[List[int]]
    extra_stop_words_list: List[str]
    template: Optional[Union[str, Dict[str, str]]] = None


class DebugInfo(BaseModel):
    input_prompt: Optional[str] = None
    input_ids: Optional[List[int]] = None
    input_urls: Optional[List[str]] = None
    tokenizer_info: Optional[str] = None
    max_seq_len: Optional[int] = None
    eos_token_id: Optional[int] = None
    stop_word_ids_list: Optional[List[List[int]]] = None
    stop_words_list: Optional[List[str]] = None
    renderer_info: Optional[RendererInfo] = None
    generate_config: Optional[GenerateConfig] = None
    output_ids: Optional[List[List[int]]] = None
    raw_output: Optional[List[str]] = None


class ChatCompletionResponseChoice(BaseModel):
    index: int
    message: ChatMessage
    finish_reason: Optional[FinisheReason] = None
    logprobs: Optional[ChoiceLogprobs] = None
    matched_stop_sequence: Optional[str] = Field(default=None, exclude=True)


class ChatCompletionExtraOutputs(BaseModel):
    hidden_states: Optional[Union[List[float], List[List[float]]]] = None
    all_hidden_states: Optional[Union[List[float], List[List[float]]]] = None
    loss: Optional[Union[float, List[float]]] = None
    logits: Optional[Union[List[float], List[List[float]]]] = None
    output_ids: Optional[List[List[int]]] = None
    input_ids: Optional[List[List[int]]] = None
    custom_output: Optional[CustomOutput] = None


class ChatCompletionResponse(BaseModel):
    id: str = Field(default_factory=lambda: f"chat-")
    object: str = "chat.completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str = ""
    choices: List[ChatCompletionResponseChoice]
    usage: UsageInfo
    debug_info: Optional[Union[DebugInfo, str]] = None
    aux_info: Optional[AuxInfo] = None
    extra_outputs: Optional[ChatCompletionExtraOutputs] = None
    prompt_logprobs: Optional[Dict[str, Any]] = None


class DeltaMessage(BaseModel):
    role: Optional[RoleEnum] = None
    content: Optional[str] = None
    reasoning_content: Optional[str] = None
    function_call: Optional[FunctionCall] = None
    tool_calls: Optional[List[ToolCall]] = None


class ChatCompletionResponseStreamChoice(BaseModel):
    index: int
    delta: DeltaMessage
    finish_reason: Optional[FinisheReason] = None
    logprobs: Optional[ChoiceLogprobs] = None
    matched_stop_sequence: Optional[str] = Field(default=None, exclude=True)
    usage: Optional[UsageInfo] = None


class ChatCompletionStreamResponse(BaseModel):
    id: str = Field(default_factory=lambda: f"chat")
    object: str = "chat.completion.chunk"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: Optional[str] = None
    choices: List[ChatCompletionResponseStreamChoice]
    usage: Optional[UsageInfo] = Field(default=None)
    debug_info: Optional[Union[DebugInfo, str]] = None
    aux_info: Optional[AuxInfo] = None
    extra_outputs: Optional[ChatCompletionExtraOutputs] = None
