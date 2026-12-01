import time
from enum import Enum
from typing import Any, Dict, List, Literal, Optional, Union

from pydantic import (
    BaseModel,
    Field,
    PrivateAttr,
    StrictInt,
    StrictStr,
    ValidationInfo,
    field_validator,
    model_validator,
)

from rtp_llm.config.generate_config import GenerateConfig, ThinkingMode
from rtp_llm.config.generate_config_normalizer import (
    INT64_MAX,
    GenerateConfigNormalizer,
)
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


def _validate_cache_control(cache_control: Any) -> None:
    if not isinstance(cache_control, dict) or cache_control.get("type") != "ephemeral":
        raise ValueError(
            "If cache_control is provided, type is required and must be ephemeral"
        )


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


class ChatCompletionRequest(BaseModel):
    _rendered_prompt_ends_with_think: Optional[bool] = PrivateAttr(default=None)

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

    @field_validator("temperature", "top_p", "presence_penalty", "frequency_penalty", "repetition_penalty", mode="before")
    @classmethod
    def _reject_float_bools(cls, value: Any, info: ValidationInfo) -> Any:
        return GenerateConfigNormalizer.reject_bool(value, type_error_message=f"'{info.field_name}' must be Float")

    @field_validator("temperature", "top_p", "presence_penalty", "frequency_penalty", "repetition_penalty", mode="after")
    @classmethod
    def _validate_float_fields(cls, value: Optional[float], info: ValidationInfo) -> Optional[float]:
        return GenerateConfigNormalizer.validate_float_field(info.field_name, value)

    @field_validator("top_k", "seed", "max_tokens", "max_completion_tokens", "n", mode="before")
    @classmethod
    def _reject_int_bools(cls, value: Any, info: ValidationInfo) -> Any:
        msg = f"'seed' must be Integer in [0, {INT64_MAX}]" if info.field_name == "seed" else f"'{info.field_name}' must be Integer"
        return GenerateConfigNormalizer.reject_bool(value, type_error_message=msg)

    @field_validator("top_k", "seed", "max_tokens", "max_completion_tokens", "n", mode="after")
    @classmethod
    def _validate_int_fields(cls, value: Optional[int], info: ValidationInfo) -> Optional[int]:
        return GenerateConfigNormalizer.validate_int_field(info.field_name, value)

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
            GenerateConfigNormalizer.validate_stop_token_id(item)
        return value

    @model_validator(mode="after")
    def _check_tool_choice(self) -> "ChatCompletionRequest":
        if self.top_logprobs is not None:
            GenerateConfigNormalizer.validate_top_logprobs(
                self.top_logprobs,
                logprobs_enabled=self.logprobs,
                require_logprobs_enabled=True,
            )
        if self.tool_choice == "required" and not self.tools:
            raise ValueError("tool_choice='required' requires non-empty tools")

        name = get_tool_choice_function_name(self.tool_choice)
        if name is None:
            return self

        if not self.tools:
            raise ValueError("tool_choice function requires non-empty tools")
        tool_names = {tool.function.name for tool in self.tools}
        if name not in tool_names:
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

    def to_logprob_list(self) -> List["ChatCompletionTokenLogprob"]:
        """Return a single-element list for uniform ChoiceLogprobs assembly."""
        return [self]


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
