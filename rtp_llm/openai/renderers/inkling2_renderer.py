"""OpenAI chat, thinking, tool-calling, and vision renderer for Inkling-2."""

from __future__ import annotations

import json
import logging
import re
import uuid
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Tuple, cast

from typing_extensions import override

from rtp_llm.config.exceptions import ExceptionType, FtRuntimeException
from rtp_llm.config.generate_config import ThinkingMode
from rtp_llm.config.response_format_compiler import ReasoningFormat
from rtp_llm.frontend.tokenizer_factory.tokenizers import BaseTokenizer
from rtp_llm.openai.api_datatype import ChatCompletionRequest, ChatMessage, DeltaMessage, FinisheReason, FunctionCall, ToolCall
from rtp_llm.openai.reasoning_effort import normalize_inkling2_reasoning_effort
from rtp_llm.openai.renderer_factory_register import register_renderer
from rtp_llm.openai.renderers.basic_renderer import PromptWithMMInput
from rtp_llm.openai.renderers.custom_renderer import OutputDelta, RenderedInputs, RendererParams, StreamStatus
from rtp_llm.openai.renderers.llava_renderer import get_preprocess_config
from rtp_llm.openai.renderers.reasoning_tool_base_renderer import ReasoningToolBaseRenderer
from rtp_llm.ops import MMPreprocessConfig
from rtp_llm.utils.base_model_datatypes import GenerateOutput, MMUrlType

logger = logging.getLogger(__name__)

MESSAGE_USER_TOKEN = "<|message_user|>"
MESSAGE_MODEL_TOKEN = "<|message_model|>"
MESSAGE_SYSTEM_TOKEN = "<|message_system|>"
MESSAGE_TOOL_TOKEN = "<|message_tool|>"
CONTENT_TEXT_TOKEN = "<|content_text|>"
CONTENT_IMAGE_TOKEN = "<|content_image|>"
CONTENT_THINKING_TOKEN = "<|content_thinking|>"
CONTENT_TOOL_ERROR_TOKEN = "<|content_tool_error|>"
CONTENT_XML_TOKEN = "<|content_xml|>"
CONTENT_INVOKE_TOOL_JSON_TOKEN = "<|content_invoke_tool_json|>"
CONTENT_INVOKE_TOOL_TEXT_TOKEN = "<|content_invoke_tool_text|>"
END_MESSAGE_TOKEN = "<|end_message|>"
EOS_TOKEN = "<|content_model_end_sampling|>"
BEGIN_OF_TEXT_TOKEN = "<|begin_of_text|>"
IMAGE_PLACEHOLDER_TOKEN = "<|unused_200054|>"
EOS_TOKEN_ID = 200006
END_MESSAGE_TOKEN_ID = 200010
IMAGE_PLACEHOLDER_TOKEN_ID = 200054

_ROLE_TOKENS: Dict[str, str] = {
    "user": MESSAGE_USER_TOKEN, "assistant": MESSAGE_MODEL_TOKEN,
    "system": MESSAGE_SYSTEM_TOKEN, "tool": MESSAGE_TOOL_TOKEN,
}
_OPEN_TAG_TO_KIND: Tuple[Tuple[str, str], ...] = (
    (CONTENT_THINKING_TOKEN, "reasoning"),
    (CONTENT_TEXT_TOKEN, "content"),
    (CONTENT_TOOL_ERROR_TOKEN, "content"),
    (CONTENT_INVOKE_TOOL_TEXT_TOKEN, "content"),
    (CONTENT_INVOKE_TOOL_JSON_TOKEN, "tool_json"),
)
_CLOSE_TAGS: Tuple[str, ...] = (END_MESSAGE_TOKEN, EOS_TOKEN)
_MODEL_HEADER_RE = re.compile(r"<\|message_model\|>([^<]*)$")


def _format_thinking_effort_value(num: float) -> str:
    return "0" if num == 0.0 else str(num)


def _format_thinking_effort_block(num: float) -> str:
    return f"{MESSAGE_SYSTEM_TOKEN}{CONTENT_TEXT_TOKEN}Thinking effort level: {_format_thinking_effort_value(num)}{END_MESSAGE_TOKEN}"


def _format_tool_declare_block(tools: Sequence[Dict[str, Any]]) -> str:
    specs = []
    for tool in tools:
        raw_fn = tool["function"] if "function" in tool else None
        fn = raw_fn if type(raw_fn) is dict else tool
        specs.append({
            "description": (fn["description"] if "description" in fn else "") or "",
            "name": fn["name"],
            "parameters": (fn["parameters"] if "parameters" in fn else None) or {},
            "type": (tool["type"] if "type" in tool else "") or "function",
        })
    payload = json.dumps(specs, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return f"{MESSAGE_SYSTEM_TOKEN}tool_declare{CONTENT_XML_TOKEN}{payload}{END_MESSAGE_TOKEN}"


def _canonicalize_tool_arguments(arguments: Any) -> Dict[str, Any]:
    if arguments is None or arguments == "":
        return {}
    if type(arguments) is dict:
        return arguments
    if type(arguments) is str:
        try:
            parsed = json.loads(arguments)
        except json.JSONDecodeError as exc:
            raise FtRuntimeException(ExceptionType.INVALID_PARAMS, f"tool call arguments must be valid JSON object: {exc}") from exc
        if type(parsed) is dict:
            return parsed
    raise FtRuntimeException(ExceptionType.INVALID_PARAMS, "tool call arguments must be an object")


def _format_tool_call_block(fn_name: str, args: Dict[str, Any]) -> str:
    name_json = json.dumps(fn_name, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    items = [f"{json.dumps(k, ensure_ascii=False)}:{json.dumps(args[k], ensure_ascii=False, separators=(',', ':'))}" for k in sorted(args.keys())]
    return f'{MESSAGE_MODEL_TOKEN}{fn_name}{CONTENT_INVOKE_TOOL_JSON_TOKEN}{{"name":{name_json},"args":{{{",".join(items)}}}}}{END_MESSAGE_TOKEN}'


def _longest_suffix_prefix_len(text: str, markers: Sequence[str]) -> int:
    best, text_len = 0, len(text)
    for marker in markers:
        for k in range(min(len(marker) - 1, text_len), best, -1):
            if text.endswith(marker[:k]):
                best = k
                break
    return best


class _ParseStage(str, Enum):
    SEEK_OPEN = "seek_open"
    IN_THINKING = "in_thinking"
    IN_CONTENT = "in_content"
    IN_TOOL_JSON = "in_tool_json"
    FINISHED = "finished"


@dataclass(frozen=True)
class Inkling2StreamEvent:
    kind: str
    text: str = ""
    tool_index: int = -1
    tool_name: Optional[str] = None
    tool_arguments: Optional[str] = None


class Inkling2StreamParser:
    def __init__(self, initial_stage: _ParseStage = _ParseStage.SEEK_OPEN) -> None:
        self._stage = initial_stage
        self._buf = ""
        self._current_header_name = ""
        self._tool_index = -1
        self.stopped = False
        self._closed = False

    @property
    def has_tool_calls(self) -> bool:
        return self._tool_index >= 0

    def _emit_tool_json(self, raw_payload: str, events: List[Inkling2StreamEvent]) -> None:
        payload = raw_payload.strip()
        if not payload:
            return
        try:
            parsed = json.loads(payload)
        except json.JSONDecodeError:
            logger.warning("Inkling2StreamParser failed to parse tool JSON payload: %r", payload[:200])
            return
        if type(parsed) is not dict:
            logger.warning("Inkling2StreamParser expected JSON object in tool payload, got %s", type(parsed).__name__)
            return
        raw_name = parsed["name"] if "name" in parsed else None
        name = raw_name if type(raw_name) is str and raw_name else self._current_header_name
        if not name:
            logger.warning("Inkling2StreamParser tool payload missing function name")
            return
        args = parsed["args"] if "args" in parsed else (parsed["arguments"] if "arguments" in parsed else {})
        args_str = args if type(args) is str else json.dumps(args, ensure_ascii=False, separators=(",", ":"))
        self._tool_index += 1
        events.append(Inkling2StreamEvent(kind="tool_call", tool_index=self._tool_index, tool_name=name, tool_arguments=args_str))

    @staticmethod
    def _extract_untagged_text(raw: str) -> str:
        text = raw[len(MESSAGE_MODEL_TOKEN) :] if raw.startswith(MESSAGE_MODEL_TOKEN) else raw
        if not text or text.lstrip().startswith("<|"):
            return ""
        return text

    def _step_seek_open(self, events: List[Inkling2StreamEvent]) -> bool:
        best_pos, best_tag, best_kind = -1, "", ""
        eos_pos = self._buf.find(EOS_TOKEN)
        if eos_pos != -1:
            best_pos, best_tag, best_kind = eos_pos, EOS_TOKEN, "eos"
        for tag, kind in _OPEN_TAG_TO_KIND:
            pos = self._buf.find(tag)
            if pos != -1 and (best_pos == -1 or pos < best_pos):
                best_pos, best_tag, best_kind = pos, tag, kind
        if best_pos == -1:
            stray_end = self._buf.find(END_MESSAGE_TOKEN)
            if stray_end != -1:
                if stray_end > 0:
                    untagged = self._extract_untagged_text(self._buf[:stray_end])
                    if untagged:
                        events.append(Inkling2StreamEvent(kind="content", text=untagged))
                self._buf = self._buf[stray_end + len(END_MESSAGE_TOKEN) :]
                return True
            return False
        if best_kind == "eos":
            if best_pos > 0:
                untagged = self._extract_untagged_text(self._buf[:best_pos])
                if untagged:
                    events.append(Inkling2StreamEvent(kind="content", text=untagged))
            self._buf, self._stage, self.stopped = "", _ParseStage.FINISHED, True
            return False
        header_match = _MODEL_HEADER_RE.search(self._buf[:best_pos])
        self._current_header_name = header_match.group(1).strip() if header_match is not None else ""
        self._buf = self._buf[best_pos + len(best_tag) :]
        stage_map = {"reasoning": _ParseStage.IN_THINKING, "content": _ParseStage.IN_CONTENT}
        self._stage = stage_map[best_kind] if best_kind in stage_map else _ParseStage.IN_TOOL_JSON
        return True

    def _find_earliest_close(self) -> Tuple[int, str]:
        end_pos, eos_pos = self._buf.find(END_MESSAGE_TOKEN), self._buf.find(EOS_TOKEN)
        if end_pos != -1 and (eos_pos == -1 or end_pos <= eos_pos):
            return end_pos, END_MESSAGE_TOKEN
        return (eos_pos, EOS_TOKEN) if eos_pos != -1 else (-1, "")

    def _step_in_body(self, events: List[Inkling2StreamEvent]) -> bool:
        close_pos, close_tag = self._find_earliest_close()
        if close_pos != -1:
            body = self._buf[:close_pos]
            if self._stage == _ParseStage.IN_THINKING and body:
                events.append(Inkling2StreamEvent(kind="reasoning", text=body))
            elif self._stage == _ParseStage.IN_CONTENT and body:
                events.append(Inkling2StreamEvent(kind="content", text=body))
            elif self._stage == _ParseStage.IN_TOOL_JSON:
                self._emit_tool_json(body, events)
            if close_tag == EOS_TOKEN:
                self._buf, self._stage, self.stopped = "", _ParseStage.FINISHED, True
                return False
            self._buf = self._buf[close_pos + len(close_tag) :]
            self._current_header_name, self._stage = "", _ParseStage.SEEK_OPEN
            return True
        if self._stage in (_ParseStage.IN_THINKING, _ParseStage.IN_CONTENT):
            emit_len = len(self._buf) - _longest_suffix_prefix_len(self._buf, _CLOSE_TAGS)
            if emit_len > 0:
                kind = "reasoning" if self._stage == _ParseStage.IN_THINKING else "content"
                events.append(Inkling2StreamEvent(kind=kind, text=self._buf[:emit_len]))
                self._buf = self._buf[emit_len:]
        return False

    def feed(self, text: str) -> List[Inkling2StreamEvent]:
        if self._closed:
            raise ValueError("Cannot feed a finished Inkling2StreamParser")
        if not text or self._stage == _ParseStage.FINISHED:
            return []
        self._buf += text
        events: List[Inkling2StreamEvent] = []
        while self._stage != _ParseStage.FINISHED and self._buf:
            if not (self._step_seek_open(events) if self._stage == _ParseStage.SEEK_OPEN else self._step_in_body(events)):
                break
        return self._merge_events(events)

    def finish(self) -> List[Inkling2StreamEvent]:
        if self._closed:
            return []
        self._closed = True
        events: List[Inkling2StreamEvent] = []
        if self._buf:
            if self._stage == _ParseStage.IN_THINKING:
                events.append(Inkling2StreamEvent(kind="reasoning", text=self._buf))
            elif self._stage == _ParseStage.IN_CONTENT:
                events.append(Inkling2StreamEvent(kind="content", text=self._buf))
            elif self._stage == _ParseStage.IN_TOOL_JSON:
                self._emit_tool_json(self._buf, events)
            elif self._stage == _ParseStage.SEEK_OPEN:
                untagged = self._extract_untagged_text(self._buf)
                if untagged:
                    events.append(Inkling2StreamEvent(kind="content", text=untagged))
        self._buf = ""
        return self._merge_events(events)

    @staticmethod
    def _merge_events(events: List[Inkling2StreamEvent]) -> List[Inkling2StreamEvent]:
        merged: List[Inkling2StreamEvent] = []
        for event in events:
            if merged and event.kind in ("reasoning", "content") and merged[-1].kind == event.kind:
                prev = merged.pop()
                event = Inkling2StreamEvent(kind=event.kind, text=prev.text + event.text)
            merged.append(event)
        return merged

    @classmethod
    def parse_complete(cls, text: str) -> Dict[str, Any]:
        parser = cls()
        events = parser.feed(text) + parser.finish()
        content_parts = [e.text for e in events if e.kind == "content"]
        reasoning_parts = [e.text for e in events if e.kind == "reasoning"]
        tool_calls = [
            {"index": e.tool_index, "type": "function", "function": {"name": e.tool_name, "arguments": e.tool_arguments}}
            for e in events if e.kind == "tool_call"
        ]
        return {
            "content": "".join(content_parts) if content_parts else None,
            "reasoning_content": "".join(reasoning_parts) if reasoning_parts else None,
            "tool_calls": tool_calls or None,
        }


class Inkling2StreamStatus(StreamStatus):
    def __init__(self, request: ChatCompletionRequest, initial_stage: _ParseStage = _ParseStage.SEEK_OPEN) -> None:
        super().__init__(request)
        self.call_prefix = uuid.uuid4().hex[:16]
        self.parser = Inkling2StreamParser(initial_stage=initial_stage)


class Inkling2Renderer(ReasoningToolBaseRenderer):
    def __init__(
        self, tokenizer: BaseTokenizer, renderer_params: RendererParams, generate_env_config: Any,
        render_config: Any = None, ckpt_path: Optional[str] = None, misc_config: Any = None, vit_config: Any = None,
    ) -> None:
        super().__init__(tokenizer, renderer_params, generate_env_config, render_config, ckpt_path, misc_config, vit_config)

    @override
    def _setup_stop_words(self) -> None:
        self.add_extra_stop_words([EOS_TOKEN])

    @override
    def _setup_chat_template(self, template_file_name: str = "chat_template.jinja") -> None:
        try:
            self.chat_template = self.tokenizer.chat_template
        except AttributeError:
            self.chat_template = None

    @override
    def get_reasoning_format(self) -> ReasoningFormat:
        return ReasoningFormat(tag_begin=CONTENT_THINKING_TOKEN, tag_end=END_MESSAGE_TOKEN, suffix="")

    @staticmethod
    def _resolve_reasoning_effort(request: ChatCompletionRequest) -> float:
        ctk = request.get_chat_template_kwargs() or {}
        ctk_thinking = ctk["thinking"] if "thinking" in ctk else None
        ctk_thinking_disabled = type(ctk_thinking) is dict and (
            "type" in ctk_thinking and ctk_thinking["type"] == "disabled"
        )
        if (
            request.disable_thinking()
            or (request.thinking is not None and request.thinking.type == "disabled")
            or ("thinking_mode" in ctk and ctk["thinking_mode"] == "disabled")
            or ctk_thinking_disabled
        ):
            return 0.0
        raw_effort: Any = request.reasoning_effort
        if raw_effort is None and "reasoning_effort" in ctk and ctk["reasoning_effort"] is not None:
            raw_effort = ctk["reasoning_effort"]
        if raw_effort is None:
            if (
                request.extra_configs is not None
                and "thinking_mode" in request.extra_configs.model_fields_set
                and request.extra_configs.thinking_mode == ThinkingMode.DISABLED
            ):
                return 0.0
            return normalize_inkling2_reasoning_effort(None)
        if type(raw_effort) is str:
            raw_effort = raw_effort.strip()
        try:
            return normalize_inkling2_reasoning_effort(raw_effort)
        except ValueError as exc:
            raise FtRuntimeException(ExceptionType.INVALID_PARAMS, str(exc)) from exc

    @override
    def resolve_thinking_mode(self, request: ChatCompletionRequest) -> ThinkingMode:
        return ThinkingMode.DISABLED if self._resolve_reasoning_effort(request) == 0.0 else ThinkingMode.ENABLED

    @override
    def in_think_mode(self, request: ChatCompletionRequest) -> bool:
        return self.resolve_thinking_mode(request) == ThinkingMode.ENABLED

    @override
    def should_process_think(self, request: ChatCompletionRequest) -> bool:
        return False

    @staticmethod
    def _effective_tool_dicts(request: ChatCompletionRequest) -> List[Dict[str, Any]]:
        if request.tool_choice == "none":
            return []
        if request.tools:
            return [t.model_dump(exclude_none=True, mode="json") for t in request.tools]
        if request.functions:
            return [{"type": "function", "function": fn.model_dump(exclude_none=True, mode="json")} for fn in request.functions]
        return []

    @staticmethod
    def _resolve_tool_header_name(msg: ChatMessage, all_messages: Sequence[ChatMessage]) -> str:
        if msg.name:
            return msg.name
        if not msg.tool_call_id:
            return ""
        matched: List[str] = []
        for prev in all_messages:
            if prev.role.value == "assistant" and prev.tool_calls:
                for tc in prev.tool_calls:
                    if tc.id is not None and tc.id == msg.tool_call_id and tc.function is not None and tc.function.name is not None:
                        matched.append(tc.function.name)
        return "".join(matched)

    def _render_content_parts(
        self, role: str, rtok: str, parts: Sequence[Any], urls: List[str],
        mm_types: List[MMUrlType], preprocess_configs: List[MMPreprocessConfig],
    ) -> List[str]:
        rendered: List[str] = []
        for part in parts:
            if type(part) is str:
                rendered.append(f"{rtok}{CONTENT_TEXT_TOKEN}{part}{END_MESSAGE_TOKEN}")
                continue
            ptype = part.type.value
            if ptype in ("text", "input_text"):
                rendered.append(f"{rtok}{CONTENT_TEXT_TOKEN}{part.text or ''}{END_MESSAGE_TOKEN}")
            elif ptype in ("image", "input_image", "image_url"):
                if role not in ("user", "tool"):
                    raise FtRuntimeException(ExceptionType.INVALID_PARAMS, "Image content is only supported for user and tool messages")
                if part.image_url is None or not part.image_url.url:
                    raise FtRuntimeException(ExceptionType.INVALID_PARAMS, "Image content part is missing image_url.url")
                urls.append(part.image_url.url)
                mm_types.append(MMUrlType.IMAGE)
                preprocess_configs.append(get_preprocess_config(part.preprocess_config) if part.preprocess_config is not None else MMPreprocessConfig())
                rendered.append(f"{rtok}{CONTENT_IMAGE_TOKEN}{IMAGE_PLACEHOLDER_TOKEN}{END_MESSAGE_TOKEN}")
            elif ptype in ("audio", "input_audio", "audio_url"):
                raise FtRuntimeException(ExceptionType.INVALID_PARAMS, "Inkling 2 does not accept audio input")
            else:
                raise FtRuntimeException(ExceptionType.INVALID_PARAMS, f"Unsupported content part type: {ptype}")
        return rendered

    def _render_assistant_tool_calls(self, msg: ChatMessage) -> List[str]:
        rendered: List[str] = []
        for tc in msg.tool_calls or []:
            fn = tc.function
            if fn is None or not fn.name:
                raise FtRuntimeException(ExceptionType.INVALID_PARAMS, "tool call function name must be a string")
            if msg.name and msg.name != fn.name:
                raise FtRuntimeException(ExceptionType.INVALID_PARAMS, f"assistant name {msg.name} does not match its tool call {fn.name}")
            rendered.append(_format_tool_call_block(fn.name, _canonicalize_tool_arguments(fn.arguments)))
        return rendered

    def _build_message_header(self, role: str, msg: ChatMessage, all_messages: Sequence[ChatMessage]) -> str:
        rtok = _ROLE_TOKENS[role]
        if role == "tool":
            return rtok + self._resolve_tool_header_name(msg, all_messages)
        if role == "assistant" and msg.name:
            return rtok + msg.name
        return rtok

    def _render_single_message(
        self, msg: ChatMessage, all_messages: Sequence[ChatMessage], urls: List[str],
        mm_types: List[MMUrlType], preprocess_configs: List[MMPreprocessConfig],
    ) -> List[str]:
        role = msg.role.value
        rtok = self._build_message_header(role, msg, all_messages)
        is_assistant = role == "assistant"
        parts_out: List[str] = []
        if is_assistant and msg.reasoning_content:
            parts_out.append(f"{rtok}{CONTENT_THINKING_TOKEN}{msg.reasoning_content}{END_MESSAGE_TOKEN}")
        content = msg.content
        if type(content) is str:
            if content or not (is_assistant and bool(msg.tool_calls or msg.reasoning_content)):
                parts_out.append(f"{rtok}{CONTENT_TEXT_TOKEN}{content}{END_MESSAGE_TOKEN}")
        elif type(content) is list and content:
            parts_out.extend(self._render_content_parts(role, rtok, content, urls, mm_types, preprocess_configs))
        if is_assistant:
            parts_out.extend(self._render_assistant_tool_calls(msg))
            parts_out.append(EOS_TOKEN)
        return parts_out

    def _needs_structured_content_prefix(self, request: ChatCompletionRequest) -> bool:
        if self.resolve_thinking_mode(request) != ThinkingMode.DISABLED:
            return False
        if request.json_format:
            return True
        rf = request.response_format
        return rf is not None and rf.type != "text"

    def _prepare_prompt_and_mm(self, request: ChatCompletionRequest) -> Tuple[str, PromptWithMMInput]:
        effort = self._resolve_reasoning_effort(request)
        tools = self._effective_tool_dicts(request)
        out: List[str] = [_format_tool_declare_block(tools)] if tools else []
        urls: List[str] = []
        mm_types: List[MMUrlType] = []
        preprocess_configs: List[MMPreprocessConfig] = []
        effort_emitted = False
        for msg in request.messages:
            role = msg.role.value
            if role not in _ROLE_TOKENS:
                raise FtRuntimeException(ExceptionType.INVALID_PARAMS, f"Unknown message role: {role}")
            if not effort_emitted and role != "system":
                out.append(_format_thinking_effort_block(effort))
                effort_emitted = True
            out.extend(self._render_single_message(msg, request.messages, urls, mm_types, preprocess_configs))
        if not effort_emitted:
            out.append(_format_thinking_effort_block(effort))
        if self._needs_structured_content_prefix(request):
            out.append(f"{MESSAGE_MODEL_TOKEN}{CONTENT_TEXT_TOKEN}")
        prompt = "".join(out)
        return prompt, PromptWithMMInput(prompt=prompt, urls=urls, mm_types=mm_types, preprocess_configs=preprocess_configs)

    @override
    def _build_prompt(self, request: ChatCompletionRequest) -> str:
        return self._prepare_prompt_and_mm(request)[0]

    @override
    def render_chat(self, request: ChatCompletionRequest) -> RenderedInputs:
        prompt, mm_input = self._prepare_prompt_and_mm(request)
        try:
            input_ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        except TypeError:
            input_ids = self.tokenizer.encode(prompt)
        return RenderedInputs(
            input_ids=list(input_ids), input_urls=mm_input.urls, rendered_prompt=prompt,
            input_urls_type=mm_input.mm_types, preprocess_configs=mm_input.preprocess_configs,
        )

    @override
    async def _create_status_list(self, n: int, request: ChatCompletionRequest) -> List[StreamStatus]:
        stage = _ParseStage.IN_CONTENT if self._needs_structured_content_prefix(request) else _ParseStage.SEEK_OPEN
        return [Inkling2StreamStatus(request, initial_stage=stage) for _ in range(n)]

    def _count_text_tokens(self, text: str) -> int:
        if not text:
            return 0
        try:
            return len(self.tokenizer.tokenize(text))
        except AttributeError:
            try:
                return len(self.tokenizer.encode(text, add_special_tokens=False))
            except TypeError:
                return len(self.tokenizer.encode(text))

    @override
    def _split_reasoning_text_and_content(self, item: OutputDelta, think_status: Any) -> DeltaMessage:
        if type(item.output_str) is not DeltaMessage:
            return DeltaMessage(content=item.output_str or None)
        msg = item.output_str
        if think_status.enable_think_mode and msg.reasoning_content:
            if not think_status.is_streaming:
                c = self._count_text_tokens(msg.reasoning_content)
                think_status.think_tokens = (
                    min(item.output_length, think_status.think_tokens + c)
                    if item.output_length > 0
                    else think_status.think_tokens + c
                )
            elif not msg.content and not msg.tool_calls:
                think_status.think_tokens = (
                    max(think_status.think_tokens, item.output_length)
                    if item.output_length > 0
                    else think_status.think_tokens + self._count_text_tokens(msg.reasoning_content)
                )
            else:
                c = self._count_text_tokens(msg.reasoning_content)
                think_status.think_tokens = (
                    max(think_status.think_tokens, min(item.output_length, think_status.think_tokens + c))
                    if item.output_length > 0
                    else think_status.think_tokens + c
                )
        return msg

    @staticmethod
    def _events_to_delta_message(status: Inkling2StreamStatus, events: List[Inkling2StreamEvent]) -> DeltaMessage:
        content_parts = [e.text for e in events if e.kind == "content"]
        reasoning_parts = [e.text for e in events if e.kind == "reasoning"]
        tool_calls = [
            ToolCall(
                index=e.tool_index, id=f"call_{status.call_prefix}_{e.tool_index}", type="function",
                function=FunctionCall(name=e.tool_name, arguments=e.tool_arguments or "{}"),
            )
            for e in events if e.kind == "tool_call"
        ]
        return DeltaMessage(content="".join(content_parts) or None, reasoning_content="".join(reasoning_parts) or None, tool_calls=tool_calls or None)

    @override
    async def _process_single_token_delta(
        self, status: StreamStatus, delta_text: str, output: GenerateOutput,
        stop_words_str: List[str], stop_word_slice_list: List[str], is_streaming: bool,
    ) -> Optional[OutputDelta]:
        st = cast(Inkling2StreamStatus, status)
        if st.compact_logprobs:
            st.reasoning_logprob_text += delta_text
        raw_text = st.delta_output_string + delta_text
        original_len = len(raw_text)
        text, should_buffer = self._process_stop_words(raw_text, stop_words_str, stop_word_slice_list, is_streaming, st)
        if st.compact_logprobs and len(text) < original_len:
            removed = original_len - len(text)
            st.reasoning_logprob_text = st.reasoning_logprob_text[:-removed]
            st.reasoning_logprob_stopped = True
        if should_buffer:
            st.delta_output_string = text
            return None
        st.delta_output_string = ""
        events = st.parser.feed(text)
        if st.parser.stopped and st.finish_reason is None:
            st.finish_reason = FinisheReason.stop
        if not events:
            return None
        if st.compact_logprobs:
            st.reasoning_logprob_ready_text = st.reasoning_logprob_text
        aux = output.aux_info
        return OutputDelta(
            output_str=self._events_to_delta_message(st, events),
            logprobs=(None if st.compact_logprobs else await self._generate_log_probs(st, output)),
            input_length=aux.input_len, output_length=aux.output_len, reuse_length=aux.reuse_len, multimodal_lengths=aux.multimodal_lengths,
        )

    @override
    async def _flush_buffer(self, buffer_list: List[StreamStatus], stop_words_str: List[str], is_streaming: bool, think_status_list: List[Any]):
        items: List[OutputDelta] = []
        for status in buffer_list:
            st = cast(Inkling2StreamStatus, status)
            if st.output is None:
                raise RuntimeError("last output should not be None")
            pending, st.delta_output_string = st.delta_output_string, ""
            if st.request.logprobs and not pending and len(st.output_ids) > len(st.last_output_ids):
                decoded_string, _ = self._prepare_decoded_string_for_emit(
                    st,
                    self.tokenizer.decode(st.tokens_to_decode),
                    is_streaming,
                    is_final=True,
                )
                pending = decoded_string[len(self.tokenizer.decode(st.prev_token_id)) :]
                if st.compact_logprobs and pending:
                    st.reasoning_logprob_text += pending
            if pending:
                raw_len = len(pending)
                pending, _ = self._process_stop_words(pending, stop_words_str, [], False, st)
                if st.compact_logprobs and len(pending) < raw_len:
                    st.reasoning_logprob_text = st.reasoning_logprob_text[: -(raw_len - len(pending))]
            events = st.parser.feed(pending) + st.parser.finish()
            if st.parser.stopped and st.finish_reason is None:
                st.finish_reason = FinisheReason.stop
            has_any = bool(events)
            if st.compact_logprobs:
                if has_any and st.reasoning_logprob_text:
                    st.reasoning_logprob_ready_text = st.reasoning_logprob_text
                logprobs = self._take_reasoning_compact_logprobs(st) if has_any else None
            else:
                logprobs = await self._generate_log_probs(st, st.output) if has_any else None
            aux = st.output.aux_info
            items.append(OutputDelta(
                output_str=self._events_to_delta_message(st, events), logprobs=logprobs,
                input_length=aux.input_len, output_length=aux.output_len, reuse_length=aux.reuse_len, multimodal_lengths=aux.multimodal_lengths,
            ))
        return await self._generate_stream_response(items, think_status_list)

    @override
    async def _generate_final(self, buffer_list: List[StreamStatus], request: ChatCompletionRequest, think_status_list: List[Any]):
        for status in buffer_list:
            st = cast(Inkling2StreamStatus, status)
            if st.parser.has_tool_calls and st.finish_reason in (None, FinisheReason.stop):
                st.finish_reason = FinisheReason.tool_calls
        return await super()._generate_final(buffer_list, request, think_status_list)


register_renderer("inkling2", Inkling2Renderer)
register_renderer("inkling2_loop", Inkling2Renderer)

__all__ = [
    "BEGIN_OF_TEXT_TOKEN", "CONTENT_IMAGE_TOKEN", "CONTENT_INVOKE_TOOL_JSON_TOKEN", "CONTENT_INVOKE_TOOL_TEXT_TOKEN",
    "CONTENT_TEXT_TOKEN", "CONTENT_THINKING_TOKEN", "CONTENT_TOOL_ERROR_TOKEN", "CONTENT_XML_TOKEN",
    "END_MESSAGE_TOKEN", "END_MESSAGE_TOKEN_ID", "EOS_TOKEN", "EOS_TOKEN_ID",
    "IMAGE_PLACEHOLDER_TOKEN", "IMAGE_PLACEHOLDER_TOKEN_ID",
    "Inkling2Renderer", "Inkling2StreamEvent", "Inkling2StreamParser", "Inkling2StreamStatus",
    "MESSAGE_MODEL_TOKEN", "MESSAGE_SYSTEM_TOKEN", "MESSAGE_TOOL_TOKEN", "MESSAGE_USER_TOKEN",
]
