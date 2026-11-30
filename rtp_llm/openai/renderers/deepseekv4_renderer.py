import importlib.util
import json
import logging
import os
import sys
from enum import Enum
from typing import Any, List, Optional, Tuple

from pydantic import BaseModel
from typing_extensions import override

from rtp_llm.config.exceptions import ExceptionType, FtRuntimeException
from rtp_llm.config.generate_config import GenerateConfig, ThinkingMode
from rtp_llm.frontend.tokenizer_factory.tokenizers import BaseTokenizer
from rtp_llm.openai.api_datatype import (
    ChatCompletionRequest,
    ContentPart,
    ContentPartTypeEnum,
    DeltaMessage,
    RoleEnum,
    ToolCall,
    get_tool_choice_function_name,
)
from rtp_llm.openai.renderer_factory_register import register_renderer
from rtp_llm.openai.renderers.custom_renderer import (
    OutputDelta,
    RendererParams,
    StreamStatus,
)
from rtp_llm.openai.renderers.reasoning_tool_base_renderer import (
    ReasoningToolBaseRenderer,
    ReasoningToolStreamStatus,
)
from rtp_llm.openai.renderers.sglang_helpers.format_convert_helper import (
    rtp_tools_to_sglang_tools,
    streaming_parse_result_to_tool_calls,
)
from rtp_llm.openai.renderers.sglang_helpers.function_call.base_format_detector import (
    BaseFormatDetector,
)
from rtp_llm.openai.renderers.sglang_helpers.function_call.core_types import (
    StreamingParseResult,
)
from rtp_llm.openai.renderers.sglang_helpers.function_call.deepseekv4_detector import (
    DeepSeekV4Detector,
)
from rtp_llm.openai.renderers.sglang_helpers.reasoning_parser import ReasoningParser
from rtp_llm.utils.base_model_datatypes import GenerateOutput

_GRAMMAR_RESPONSE_FORMAT_TYPES = {
    "json_object",
    "json_schema",
    "regex",
    "ebnf",
}
DSML_PREFIX = "<｜DSML｜"
DSML_TOOL_CALLS_MARKER = f"{DSML_PREFIX}tool_calls>"


def _dsv4_renderer_debug_enabled() -> bool:
    return os.environ.get("RTP_LLM_DSV4_RENDERER_DEBUG", "").lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _preview_text(text: str, limit: int = 512) -> str:
    text = text.replace("\n", "\\n")
    if len(text) <= limit:
        return text
    half = limit // 2
    return f"{text[:half]}...[{len(text)} chars]...{text[-half:]}"


def _split_reasoning_before_dsml(text: str) -> Optional[Tuple[str, str]]:
    idx = text.find(DSML_TOOL_CALLS_MARKER)
    if idx == -1:
        return None

    reasoning_text = text[:idx].replace("<think>", "").replace("</think>", "").strip()
    return reasoning_text, text[idx:]


def _split_content_left_in_reasoning(
    reasoning_content: str,
    content: str,
) -> Tuple[str, str]:
    if content:
        return reasoning_content, _strip_leading_repeated_think_end(content)
    if not reasoning_content:
        return reasoning_content, content

    think_end = "</think>"
    idx = reasoning_content.find(think_end)
    if idx == -1:
        return reasoning_content, content

    reasoning_text = reasoning_content[:idx].replace("<think>", "").rstrip()
    content_text = _strip_leading_repeated_think_end(
        reasoning_content[idx + len(think_end) :].lstrip()
    )
    return reasoning_text, content_text


def _strip_leading_repeated_think_end(text: str) -> str:
    think_end = "</think>"
    candidate = text.lstrip()
    if not candidate.startswith(think_end):
        return text
    while candidate.startswith(think_end):
        candidate = candidate[len(think_end) :].lstrip()
    return candidate


def _longest_suffix_prefix(text: str, tokens: list[str]) -> int:
    max_len = 0
    for token in tokens:
        for length in range(1, min(len(text), len(token) - 1) + 1):
            if token.startswith(text[-length:]):
                max_len = max(max_len, length)
    return max_len


class DeepseekV4Renderer(ReasoningToolBaseRenderer):
    """DeepSeek V4.0 Renderer

    This renderer uses a dedicated Python encoding script instead of Jinja templates.
    The encoding script is loaded from the checkpoint's "encoding" folder.

    Key features:
    1. Loads encoding_dsv4.py from checkpoint/encoding folder
    2. Uses encode_messages function for rendering
    3. Supports thinking mode and tool calls
    """

    render_chat_in_thread = True

    def __init__(
        self,
        tokenizer: BaseTokenizer,
        renderer_params: RendererParams,
        generate_env_config,
        render_config=None,
        ckpt_path=None,
        misc_config=None,
        vit_config=None,
    ):
        # Load the encoding module before calling super().__init__()
        self.encoding_module = self._load_encoding_module(renderer_params.ckpt_path)
        super().__init__(
            tokenizer,
            renderer_params,
            generate_env_config,
            render_config,
            ckpt_path,
            misc_config,
            vit_config,
        )

    def _load_encoding_module(self, ckpt_path: str):
        """
        Load the encoding_dsv4.py module from the checkpoint's encoding folder.

        Args:
            ckpt_path: Path to the checkpoint directory

        Returns:
            The loaded encoding module

        Raises:
            FileNotFoundError: If the encoding script is not found
            ImportError: If the encoding script cannot be loaded
        """
        encoding_folder = os.path.join(ckpt_path, "encoding")
        encoding_script_path = os.path.join(encoding_folder, "encoding_dsv4.py")

        if not os.path.exists(encoding_script_path):
            raise FileNotFoundError(
                f"DeepSeek V4.0 encoding script not found at {encoding_script_path}. "
                f"Please ensure the checkpoint includes the 'encoding' folder with encoding_dsv4.py"
            )

        try:
            spec = importlib.util.spec_from_file_location(
                "encoding_dsv4", encoding_script_path
            )
            if spec is None or spec.loader is None:
                raise ImportError(f"Failed to load spec from {encoding_script_path}")

            module = importlib.util.module_from_spec(spec)
            sys.modules["encoding_dsv4"] = module
            spec.loader.exec_module(module)

            logging.info(
                f"Successfully loaded DeepSeek V4.0 encoding module from {encoding_script_path}"
            )
            return module
        except Exception as e:
            raise ImportError(
                f"Failed to load DeepSeek V4.0 encoding module from {encoding_script_path}: {str(e)}"
            )

    @override
    def _setup_chat_template(self, template_file_name: str = "chat_template.jinja"):
        """
        DeepSeek V4.0 doesn't use Jinja templates.
        The chat_template attribute is set to None to indicate custom rendering.
        """
        self.chat_template = None

    @override
    def resolve_thinking_mode(self, request: ChatCompletionRequest) -> ThinkingMode:
        """Collapse adaptive thinking onto the binary mode DeepSeek V4 templates support."""
        mode = super().resolve_thinking_mode(request)
        if mode == ThinkingMode.ADAPTIVE:
            return (
                ThinkingMode.ENABLED
                if self.default_thinking_mode == ThinkingMode.ENABLED
                else ThinkingMode.DISABLED
            )
        return mode

    @override
    def in_think_mode(self, request: ChatCompletionRequest) -> bool:
        """
        Check if thinking mode is enabled.

        Delegates to the resolved binary thinking mode so prompt rendering,
        reasoning parsing, and GenerateConfig stay aligned.
        """
        return super().in_think_mode(request)

    def _normalize_reasoning_effort(self, effort: Any) -> Optional[str]:
        if not isinstance(effort, str) or effort == "none":
            return None
        valid_efforts = ("low", "medium", "high", "xhigh", "max")
        if effort not in valid_efforts:
            raise FtRuntimeException(
                ExceptionType.INVALID_PARAMS,
                "'reasoning_effort' must be one of: "
                "'low', 'medium', 'high', 'xhigh', 'max'",
            )
        if effort in ("low", "medium"):
            return None
        if effort == "xhigh":
            return "max"
        return effort

    def _normalize_tool_arguments(self, arguments: Any) -> str:
        if arguments is None:
            return "{}"
        if isinstance(arguments, str):
            return arguments
        return json.dumps(arguments, ensure_ascii=False)

    def _tool_choice_name(self, request: ChatCompletionRequest) -> Optional[str]:
        try:
            return get_tool_choice_function_name(request.tool_choice)
        except ValueError as error:
            raise FtRuntimeException(
                ExceptionType.INVALID_PARAMS, str(error)
            ) from error

    def _tool_choice_forces_tool(self, request: ChatCompletionRequest) -> bool:
        tool_choice = request.tool_choice
        if tool_choice == "required":
            return True
        return self._tool_choice_name(request) is not None

    def _active_tools_for_request(self, request: ChatCompletionRequest):
        tools = request.tools or []
        tool_choice = request.tool_choice
        if tool_choice == "none":
            return []

        name = self._tool_choice_name(request)
        if not tools:
            return []
        if name is None:
            return tools

        selected = [tool for tool in tools if tool.function.name == name]
        if not selected:
            raise FtRuntimeException(
                ExceptionType.INVALID_PARAMS,
                f"tool_choice function {name!r} is not in tools",
            )
        return selected

    @override
    def _effective_tools(self, request: ChatCompletionRequest):
        return self._active_tools_for_request(request)

    def _response_format_has_grammar(self, response_format: Any) -> bool:
        if response_format is None:
            return False
        if isinstance(response_format, str):
            try:
                response_format = json.loads(response_format)
            except Exception:
                return True
        if isinstance(response_format, dict):
            format_type = response_format.get("type")
        else:
            # Canonicalized ResponseFormat model (rtp_llm.config.response_format).
            format_type = getattr(response_format, "type", None)
        return format_type in _GRAMMAR_RESPONSE_FORMAT_TYPES

    def _grammar_constraint_fields(self, config: GenerateConfig):
        fields = []
        if config.json_format:
            fields.append("json_format")
        if config.json_schema is not None:
            fields.append("json_schema")
        if config.regex is not None:
            fields.append("regex")
        if config.ebnf is not None:
            fields.append("ebnf")
        if config.structural_tag is not None:
            fields.append("structural_tag")
        if self._response_format_has_grammar(config.response_format):
            fields.append("response_format")
        return fields

    def _build_tool_call_structural_tag(self, request: ChatCompletionRequest):
        if not self._tool_choice_forces_tool(request):
            return None

        active_tools = self._active_tools_for_request(request)
        if not active_tools:
            raise FtRuntimeException(
                ExceptionType.INVALID_PARAMS,
                "tool_choice requires at least one tool",
            )

        detector = DeepSeekV4Detector()
        return detector.tool_call_structural_tag(
            rtp_tools_to_sglang_tools(active_tools),
            stop_after_first=(
                self._tool_choice_name(request) is not None
                or request.parallel_tool_calls is False
            ),
        )

    def apply_chat_completion_constraints(
        self,
        request: ChatCompletionRequest,
        config: GenerateConfig,
    ) -> None:
        structural_tag = self._build_tool_call_structural_tag(request)
        if structural_tag is None:
            return
        conflicts = self._grammar_constraint_fields(config)
        if conflicts:
            raise FtRuntimeException(
                ExceptionType.INVALID_PARAMS,
                "tool_choice forced tool-call decoding conflicts with existing "
                f"grammar constraint(s): {', '.join(conflicts)}",
            )
        config.structural_tag = json.dumps(
            structural_tag, ensure_ascii=False, separators=(",", ":")
        )

    @staticmethod
    def _apply_template_kwargs(
        encode_config: dict[str, Any], kwargs: dict[str, Any]
    ) -> None:
        # ChatCompletionRequest uses disabled/adaptive/enabled, while the
        # DeepSeek encoding script uses chat/thinking. The request mode was
        # already resolved above, so do not pass its public enum value into
        # encode_messages as an encoding-level override.
        encode_config.update(
            {key: value for key, value in kwargs.items() if key != "thinking_mode"}
        )
        if (
            "drop_thinking" not in kwargs
            and "clear_thinking" in kwargs
            and kwargs["clear_thinking"] is not None
        ):
            encode_config["drop_thinking"] = bool(kwargs["clear_thinking"])

    @staticmethod
    def _content_part_to_dict(part: Any) -> dict[str, Any]:
        if isinstance(part, str):
            return {"type": "text", "text": part}
        if isinstance(part, dict):
            part_type = part.get("type")
            if isinstance(part_type, Enum):
                part_type = part_type.value
            normalized = dict(part)
            if part_type is not None:
                normalized["type"] = part_type
            if part_type == ContentPartTypeEnum.text.value:
                normalized["text"] = normalized.get("text") or ""
            return normalized
        if isinstance(part, ContentPart):
            part_type = part.type.value
            if part_type == ContentPartTypeEnum.text.value:
                return {"type": "text", "text": part.text or ""}
            dumped = part.model_dump(mode="json", exclude_none=True)
            dumped["type"] = part_type
            return dumped
        if isinstance(part, BaseModel):
            return part.model_dump(mode="json", exclude_none=True)
        raise TypeError(f"Unsupported content part type: {type(part).__name__}")

    @classmethod
    def _normalize_message_content(cls, role: Any, content: Any) -> Any:
        if content is None or isinstance(content, str):
            return content
        if not isinstance(content, list):
            return str(content)
        parts = [cls._content_part_to_dict(part) for part in content]
        role_val = role.value if isinstance(role, Enum) else role
        if role_val == RoleEnum.tool.value:
            return parts
        rendered_parts: List[str] = []
        for part in parts:
            part_type = part.get("type")
            if part_type == "text":
                rendered_parts.append(part.get("text") or "")
            else:
                rendered_parts.append(f"[Unsupported {part_type}]")
        return "\n\n".join(rendered_parts)

    def _build_prompt(self, request: ChatCompletionRequest) -> str:
        """
        Build prompt string using the DeepSeek V4.0 encoding script.

        Args:
            request: Chat completion request

        Returns:
            str: Rendered prompt string
        """
        # Convert request messages to the format expected by encoding_dsv4
        messages = []
        for msg in request.messages:
            message_dict = {
                "role": msg.role.value,
                "content": self._normalize_message_content(msg.role, msg.content),
            }
            if msg.name:
                message_dict["name"] = msg.name
            if msg.tool_call_id:
                message_dict["tool_call_id"] = msg.tool_call_id

            # Add tool_calls if present (on assistant messages)
            if msg.tool_calls:
                message_dict["tool_calls"] = [
                    {
                        "type": "function",
                        "id": tc.id,
                        "function": {
                            "name": tc.function.name,
                            "arguments": self._normalize_tool_arguments(
                                tc.function.arguments
                            ),
                        },
                    }
                    for tc in msg.tool_calls
                ]

            # Add reasoning_content if present
            if msg.reasoning_content:
                message_dict["reasoning_content"] = msg.reasoning_content

            messages.append(message_dict)

        # Add tools from request level to the first system message
        # According to encoding_dsv4 format, tools must be attached to a system message
        active_tools = self._active_tools_for_request(request)
        if active_tools:
            tools_data = [
                {
                    "type": "function",
                    "function": {
                        "name": tool.function.name,
                        "description": tool.function.description,
                        "parameters": tool.function.parameters,
                    },
                }
                for tool in active_tools
            ]

            # Find the first system message and add tools to it
            has_system = False
            for msg in messages:
                if msg["role"] == "system":
                    msg["tools"] = tools_data
                    has_system = True
                    break

            # If no system message exists, create one with tools
            if not has_system:
                messages.insert(
                    0, {"role": "system", "content": "", "tools": tools_data}
                )

        # Determine thinking mode
        thinking_mode = "thinking" if self.in_think_mode(request) else "chat"

        # Configure encoding
        # drop_thinking=True: Remove reasoning_content from historical assistant messages
        # add_default_bos_token=True: Always add BOS token since we encode full messages
        clear_thinking = request.clear_thinking
        drop_thinking = True if clear_thinking is None else bool(clear_thinking)
        encode_config = {
            "thinking_mode": thinking_mode,
            "drop_thinking": drop_thinking,
            "add_default_bos_token": True,
            "reasoning_effort": self._normalize_reasoning_effort(
                request.reasoning_effort
            ),
        }

        # Override with custom configs if provided
        # Note: context parameter is not used since RTP-LLM always provides full message history
        if request.chat_template_kwargs:
            self._apply_template_kwargs(encode_config, request.chat_template_kwargs)

        if (
            request.extra_configs
            and request.extra_configs.chat_template_kwargs
            and isinstance(request.extra_configs.chat_template_kwargs, dict)
        ):
            self._apply_template_kwargs(
                encode_config, request.extra_configs.chat_template_kwargs
            )
        if request.disable_thinking():
            encode_config["thinking_mode"] = "chat"

        encode_config["reasoning_effort"] = self._normalize_reasoning_effort(
            encode_config.get("reasoning_effort")
        )

        # Filter encode_config to only include parameters accepted by encode_messages()
        # Valid parameters: thinking_mode, context, drop_thinking,
        # add_default_bos_token, reasoning_effort
        valid_params = {
            "thinking_mode",
            "context",
            "drop_thinking",
            "add_default_bos_token",
            "reasoning_effort",
        }
        filtered_config = {k: v for k, v in encode_config.items() if k in valid_params}

        try:
            # Use the encoding module to encode messages
            rendered_prompt = self.encoding_module.encode_messages(
                messages, **filtered_config
            )

            if _dsv4_renderer_debug_enabled():
                logging.info(
                    "[DeepSeekV4RendererDebug] render_prompt "
                    "messages=%d tools=%d thinking_mode=%s filtered_config=%s "
                    "prompt_len=%d prompt_tail=%s",
                    len(messages),
                    len(active_tools),
                    thinking_mode,
                    filtered_config,
                    len(rendered_prompt),
                    _preview_text(rendered_prompt[-1024:]),
                )

            logging.debug(
                f"DeepSeek V4.0 rendered prompt (thinking_mode={thinking_mode}): {rendered_prompt[:200]}..."
            )

            return rendered_prompt
        except Exception as e:
            logging.error(f"Failed to render DeepSeek V4.0 prompt: {str(e)}")
            raise ValueError(f"Error rendering DeepSeek V4.0 prompt: {str(e)}")

    @override
    def _create_detector(
        self, request: ChatCompletionRequest
    ) -> Optional[BaseFormatDetector]:
        """
        Create DSML format detector for tool calls.

        Args:
            request: Chat completion request

        Returns:
            DeepSeekV4Detector if tools are present, None otherwise
        """
        if self._active_tools_for_request(request):
            # Determine thinking_mode based on whether request is in thinking mode
            thinking_mode = "thinking" if self.in_think_mode(request) else "chat"

            # Pass the encoding module and thinking_mode to detector
            # Detector is created fresh for each request (not singleton)
            return DeepSeekV4Detector(
                encoding_module=self.encoding_module,
                thinking_mode=thinking_mode,
                parallel_tool_calls=(request.parallel_tool_calls is not False),
            )
        return None

    @staticmethod
    def _filter_parallel_tool_calls(
        request: ChatCompletionRequest,
        tool_calls: Optional[List[ToolCall]],
    ) -> Optional[List[ToolCall]]:
        if not tool_calls or request.parallel_tool_calls is not False:
            return tool_calls
        filtered = [tc for tc in tool_calls if tc.index is None or tc.index == 0]
        if not filtered:
            return None
        if len(filtered) > 1:
            filtered = filtered[:1]
        if filtered[0].index is None:
            filtered[0].index = 0
        return filtered

    def _thinking_mode_for_request(self, request: ChatCompletionRequest) -> str:
        return "thinking" if self.in_think_mode(request) else "chat"

    def _convert_official_tool_calls(
        self,
        detector: Optional[BaseFormatDetector],
        tools: Any,
        parsed_tool_calls: Any,
    ):
        if not detector or not tools or not parsed_tool_calls:
            return None

        sglang_tools = rtp_tools_to_sglang_tools(tools)
        calls = []
        for tool_call in parsed_tool_calls:
            function = tool_call.get("function", {})
            arguments = function.get("arguments") or "{}"
            if isinstance(arguments, str):
                arguments = json.loads(arguments)
            tool_item = {
                "name": function.get("name"),
                "parameters": arguments,
            }
            calls.extend(
                detector.parse_base_json(
                    tool_item, sglang_tools, start_index=len(calls)
                )
            )

        tool_calls, _ = streaming_parse_result_to_tool_calls(
            StreamingParseResult(calls=calls)
        )
        return tool_calls or None

    async def _parse_full_dsv4_completion(
        self,
        status: ReasoningToolStreamStatus,
        output: GenerateOutput,
    ) -> Optional[OutputDelta]:
        raw_text = status.delta_output_string
        if (
            not raw_text
            or not self.encoding_module
            or not hasattr(self.encoding_module, "parse_message_from_completion_text")
        ):
            return None

        thinking_mode = self._thinking_mode_for_request(status.request)
        try:
            parsed_msg = self.encoding_module.parse_message_from_completion_text(
                raw_text, thinking_mode
            )
        except Exception as e:
            if _dsv4_renderer_debug_enabled():
                logging.warning(
                    "[DeepSeekV4RendererDebug] official_full_parse_failed "
                    "thinking_mode=%s error=%r raw_preview=%s",
                    thinking_mode,
                    e,
                    _preview_text(raw_text),
                )
            return None

        try:
            content = parsed_msg.get("content", "")
            reasoning_content = parsed_msg.get(
                "reasoning_content", parsed_msg.get("reasoning", "")
            )
            active_tools = self._active_tools_for_request(status.request)
            tool_calls = self._convert_official_tool_calls(
                status.detector,
                active_tools,
                parsed_msg.get("tool_calls", []),
            )
            reasoning_content, content = _split_content_left_in_reasoning(
                reasoning_content or "",
                content or "",
            )
            if (
                not tool_calls
                and reasoning_content
                and DSML_PREFIX in reasoning_content
            ):
                split_result = _split_reasoning_before_dsml(reasoning_content)
                if split_result is not None:
                    reasoning_content, tool_text = split_result
                    tool_calls, remaining_text = await self._extract_tool_calls_content(
                        status.detector,
                        active_tools,
                        tool_text,
                        is_streaming=False,
                    )
                    if remaining_text:
                        content = (content or "") + remaining_text
            if not tool_calls and content and DSML_PREFIX in content:
                tool_calls, content = await self._extract_tool_calls_content(
                    status.detector,
                    active_tools,
                    content,
                    is_streaming=False,
                )
            tool_calls = self._filter_parallel_tool_calls(status.request, tool_calls)
        except Exception as e:
            if _dsv4_renderer_debug_enabled():
                logging.warning(
                    "[DeepSeekV4RendererDebug] official_full_parse_convert_failed "
                    "error=%r parsed_msg=%s",
                    e,
                    _preview_text(str(parsed_msg)),
                )
            return None

        if _dsv4_renderer_debug_enabled():
            logging.info(
                "[DeepSeekV4RendererDebug] official_full_parse_ok "
                "thinking_mode=%s reasoning_len=%d content_len=%d tool_calls=%d",
                thinking_mode,
                len(reasoning_content or ""),
                len(content or ""),
                len(tool_calls or []),
            )

        if tool_calls:
            status.generating_tool_call = True

        status.delta_output_string = ""
        return OutputDelta(
            output_str=DeltaMessage(
                content=content or None,
                tool_calls=tool_calls,
                reasoning_content=reasoning_content or None,
            ),
            logprobs=(
                None
                if status.compact_logprobs
                else await self._generate_log_probs(status, output)
            ),
            input_length=output.aux_info.input_len,
            output_length=output.aux_info.output_len,
            reuse_length=output.aux_info.reuse_len,
        )

    @override
    def _filter_extracted_tool_calls(
        self,
        request: ChatCompletionRequest,
        tool_calls: Optional[List[ToolCall]],
    ) -> Optional[List[ToolCall]]:
        return self._filter_parallel_tool_calls(request, tool_calls)

    def _compute_think_tokens_at_exit(
        self,
        consumed_ids: List[int],
        prev_consumed_len: int,
        prev_buffer: str,
        reasoning_detector: Any,
    ) -> int:
        if prev_consumed_len > len(consumed_ids):
            prev_consumed_len = 0
            prev_buffer = ""
        think_end = reasoning_detector.think_end_token
        lookback = max(len(prev_buffer), 1) if prev_buffer else 0
        window_start = max(0, prev_consumed_len - lookback)
        window = consumed_ids[window_start:]
        for idx in range(1, len(window) + 1):
            decoded = self.tokenizer.decode(window[:idx])
            end_pos = decoded.find(think_end)
            dsml_pos = decoded.find(DSML_TOOL_CALLS_MARKER)
            if end_pos != -1 and (dsml_pos == -1 or end_pos < dsml_pos):
                return window_start + self._count_tokens(decoded[:end_pos])
            if dsml_pos != -1:
                return window_start + self._count_tokens(decoded[:dsml_pos])
        fallback_marker = (
            think_end if reasoning_detector.after_think else DSML_TOOL_CALLS_MARKER
        )
        return max(0, len(consumed_ids) - self._count_tokens(fallback_marker))

    @override
    async def _update_single_status(
        self,
        status: StreamStatus,
        output: GenerateOutput,
        max_new_tokens: int,
        stop_words_str: List[str],
        stop_word_slice_list: List[str],
        is_streaming: bool,
    ) -> OutputDelta:
        reasoning_detector = (
            status.reasoning_parser.detector
            if isinstance(status, ReasoningToolStreamStatus)
            and status.reasoning_parser is not None
            else None
        )
        was_in_reasoning = bool(
            reasoning_detector is not None and reasoning_detector.in_reasoning
        )
        prev_consumed_len = len(status.last_output_ids)
        prev_buffer = (
            reasoning_detector.buffer if reasoning_detector is not None else ""
        )

        delta = await super()._update_single_status(
            status,
            output,
            max_new_tokens,
            stop_words_str,
            stop_word_slice_list,
            is_streaming,
        )

        if is_streaming and reasoning_detector is not None and was_in_reasoning:
            now_in_reasoning = reasoning_detector.in_reasoning
            consumed_ids = status.last_output_ids
            if now_in_reasoning:
                pending = reasoning_detector.buffer
                delta.think_tokens = max(
                    0, len(consumed_ids) - self._count_tokens(pending)
                )
            else:
                delta.think_tokens = self._compute_think_tokens_at_exit(
                    consumed_ids,
                    prev_consumed_len,
                    prev_buffer,
                    reasoning_detector,
                )
        return delta

    @override
    async def _process_reasoning_and_tool_calls(
        self,
        status: ReasoningToolStreamStatus,
        output: GenerateOutput,
        is_streaming: bool,
    ) -> Optional[OutputDelta]:
        if not is_streaming:
            parsed_delta = await self._parse_full_dsv4_completion(status, output)
            if parsed_delta is not None:
                return parsed_delta

        delta = await super()._process_reasoning_and_tool_calls(
            status, output, is_streaming
        )
        if (
            delta is not None
            and isinstance(delta.output_str, DeltaMessage)
            and delta.output_str.tool_calls
            and status.request.parallel_tool_calls is False
        ):
            delta.output_str.tool_calls = self._filter_parallel_tool_calls(
                status.request, delta.output_str.tool_calls
            )
            if (
                not delta.output_str.tool_calls
                and not delta.output_str.reasoning_content
                and not delta.output_str.content
            ):
                return None
        return delta

    def _extract_streaming_reasoning_content(
        self,
        reasoning_parser: ReasoningParser,
        text: str,
    ) -> Tuple[str, str]:
        detector = reasoning_parser.detector
        if detector is None:
            return reasoning_parser.parse_stream_chunk(text)

        think_start = detector.think_start_token
        think_end = detector.think_end_token
        dsml_start = DSML_TOOL_CALLS_MARKER

        detector.buffer += text
        current_text = detector.buffer

        if not detector.stripped_think_start:
            if think_start in current_text:
                current_text = current_text.replace(think_start, "", 1)
                detector.stripped_think_start = True
                detector.in_reasoning = True

        if not detector.in_reasoning:
            if detector.after_think:
                current_text = current_text.lstrip()
                if not current_text:
                    detector.buffer = ""
                    return "", ""
                detector.buffer = current_text
                detector.after_think = False

            hold_len = _longest_suffix_prefix(
                current_text, [think_start, think_end, dsml_start]
            )
            if hold_len:
                detector.buffer = current_text[-hold_len:]
                return "", current_text[:-hold_len]
            detector.buffer = ""
            return "", current_text

        end_idx = current_text.find(think_end)
        dsml_idx = current_text.find(dsml_start)
        if end_idx != -1 and (dsml_idx == -1 or end_idx < dsml_idx):
            reasoning_text = current_text[:end_idx].rstrip()
            normal_text = current_text[end_idx + len(think_end) :].lstrip()
            detector.buffer = ""
            detector.in_reasoning = False
            detector.after_think = True
            return reasoning_text, normal_text

        if dsml_idx != -1:
            if _dsv4_renderer_debug_enabled():
                logging.warning(
                    "[DeepSeekV4RendererDebug] implicit_think_end_before_dsml "
                    "text_preview=%s",
                    _preview_text(current_text),
                )
            reasoning_text = (
                current_text[:dsml_idx]
                .replace(think_start, "")
                .replace(think_end, "")
                .strip()
            )
            normal_text = current_text[dsml_idx:]
            detector.buffer = ""
            detector.in_reasoning = False
            detector.after_think = False
            return reasoning_text, normal_text

        hold_len = _longest_suffix_prefix(current_text, [think_end, dsml_start])
        if detector.stream_reasoning:
            if hold_len:
                reasoning_text = current_text[:-hold_len]
                detector.buffer = current_text[-hold_len:]
            else:
                reasoning_text = current_text
                detector.buffer = ""
            return reasoning_text, ""

        return "", ""

    @override
    def _extract_reasoning_content(
        self,
        reasoning_parser: Optional[ReasoningParser],
        text: str,
        is_streaming: bool,
    ) -> Tuple[str, str]:
        if is_streaming and reasoning_parser:
            reasoning_text, remaining_text = self._extract_streaming_reasoning_content(
                reasoning_parser, text
            )
        else:
            reasoning_text, remaining_text = super()._extract_reasoning_content(
                reasoning_parser, text, is_streaming
            )
        if (
            reasoning_parser
            and DSML_TOOL_CALLS_MARKER in text
            and DSML_TOOL_CALLS_MARKER not in remaining_text
        ):
            split_result = _split_reasoning_before_dsml(text)
            if split_result is not None:
                reasoning_text, remaining_text = split_result

        if _dsv4_renderer_debug_enabled():
            text_has_dsml = DSML_PREFIX in text
            remaining_has_dsml = DSML_PREFIX in remaining_text
            logging.info(
                "[DeepSeekV4RendererDebug] reasoning_extract "
                "streaming=%s parser=%s input_len=%d reasoning_len=%d "
                "remaining_len=%d input_has_dsml=%s remaining_has_dsml=%s "
                "remaining_preview=%s",
                is_streaming,
                type(reasoning_parser).__name__ if reasoning_parser else None,
                len(text),
                len(reasoning_text),
                len(remaining_text),
                text_has_dsml,
                remaining_has_dsml,
                _preview_text(remaining_text),
            )
            if text_has_dsml and not remaining_has_dsml:
                logging.warning(
                    "[DeepSeekV4RendererDebug] reasoning parser consumed DSML "
                    "tool markup; input_preview=%s",
                    _preview_text(text),
                )
        return reasoning_text, remaining_text

    @override
    async def _extract_tool_calls_content(
        self,
        detector: Optional[BaseFormatDetector],
        tools: Any,
        text: str,
        is_streaming: bool,
    ):
        tool_calls, remaining_text = await super()._extract_tool_calls_content(
            detector, tools, text, is_streaming
        )
        if _dsv4_renderer_debug_enabled():
            logging.info(
                "[DeepSeekV4RendererDebug] tool_extract "
                "streaming=%s detector=%s input_len=%d input_has_dsml=%s "
                "tool_calls=%d remaining_len=%d remaining_preview=%s",
                is_streaming,
                type(detector).__name__ if detector else None,
                len(text),
                DSML_PREFIX in text,
                len(tool_calls or []),
                len(remaining_text),
                _preview_text(remaining_text),
            )
        return tool_calls, remaining_text

    @override
    def _create_reasoning_parser(
        self, request: ChatCompletionRequest
    ) -> Optional[ReasoningParser]:
        """
        Create reasoning parser if in thinking mode.

        Args:
            request: Chat completion request

        Returns:
            ReasoningParser if thinking mode is enabled, None otherwise
        """
        if not self.in_think_mode(request):
            return None
        return ReasoningParser(model_type="deepseek-v3", force_reasoning=True)


register_renderer("deepseek_v4", DeepseekV4Renderer)
