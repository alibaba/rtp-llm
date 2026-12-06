import json
import logging
import re
import uuid
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, AsyncGenerator, Dict, List, Mapping, Optional

from typing_extensions import override

from rtp_llm.config.exceptions import ExceptionType, FtRuntimeException
from rtp_llm.config.generate_config import (
    GenerateConfig,
    ThinkingMode,
    thinking_mode_from_value,
)
from rtp_llm.config.grammar_constraint import GrammarConstraint
from rtp_llm.config.response_format_compiler import ReasoningFormat
from rtp_llm.config.thinking_mode import THINK_MODE_VALUES
from rtp_llm.models.kimi_k3.kimi_k3_request_contract import (
    RESPONSE_CLOSE,
    THINK_TO_RESPONSE,
    apply_kimi_k3_request_contract,
    kimi_k3_pending_prompt_token_ids,
    validate_kimi_k3_tool_history,
)
from rtp_llm.openai.api_datatype import (
    ChatCompletionRequest,
    ChatCompletionTokenLogprob,
    DeltaMessage,
    FinisheReason,
    FunctionCall,
    ToolCall,
    get_tool_choice_function_name,
)
from rtp_llm.openai.renderer_factory_register import register_renderer
from rtp_llm.openai.renderers.basic_renderer import PromptWithMMInput
from rtp_llm.openai.renderers.custom_renderer import (
    CustomChatRenderer,
    OutputDelta,
    RenderedInputs,
    StreamResponseObject,
    StreamStatus,
    ThinkStatus,
)
from rtp_llm.ops import MMPreprocessConfig
from rtp_llm.utils.base_model_datatypes import MMUrlType
from rtp_llm.utils.word_util import truncate_response_with_stop_words

_K3_THINKING_EFFORTS = ("low", "high", "max")
_K3_MAX_CONSTRAINED_PARALLEL_TOOL_CALLS = 8


def _normalize_reasoning_effort(effort: str) -> str:
    if type(effort) is not str:
        raise FtRuntimeException(
            ExceptionType.INVALID_PARAMS, "'reasoning_effort' must be a string"
        )
    normalized = effort.strip().lower()
    if normalized not in _K3_THINKING_EFFORTS:
        allowed = ", ".join(repr(value) for value in _K3_THINKING_EFFORTS)
        raise FtRuntimeException(
            ExceptionType.INVALID_PARAMS,
            f"'reasoning_effort' must be one of: {allowed}",
        )
    return normalized


def _chat_template_kwargs(request: ChatCompletionRequest) -> Dict[str, Any]:
    kwargs = dict(request.chat_template_kwargs or {})
    if request.extra_configs is not None:
        kwargs.update(request.extra_configs.chat_template_kwargs or {})
    return kwargs


def _resolve_thinking_enabled(
    request: ChatCompletionRequest,
    template_kwargs: Mapping[str, Any],
) -> bool:
    """Resolve K3 thinking controls in request-precedence order."""

    def template_bool(name: str) -> bool:
        value = template_kwargs[name]
        if type(value) is not bool:
            raise FtRuntimeException(
                ExceptionType.INVALID_PARAMS,
                f"Kimi K3 chat_template_kwargs.{name} must be a boolean",
            )
        return value

    if request.thinking_budget == 0:
        return False
    if (
        request.extra_configs is not None
        and request.extra_configs.max_thinking_tokens == 0
    ):
        return False

    if request.thinking is not None:
        return request.thinking.type == "enabled"
    if request.enable_thinking is not None:
        return request.enable_thinking

    if "thinking" in template_kwargs:
        return template_bool("thinking")
    if "enable_thinking" in template_kwargs:
        return template_bool("enable_thinking")

    mode = (
        request.extra_configs.thinking_mode
        if request.extra_configs is not None
        else ThinkingMode.UNSPECIFIED
    )
    if mode == ThinkingMode.UNSPECIFIED and "thinking_mode" in template_kwargs:
        value = template_kwargs["thinking_mode"]
        if value not in THINK_MODE_VALUES:
            raise FtRuntimeException(
                ExceptionType.INVALID_PARAMS,
                "Kimi K3 chat_template_kwargs.thinking_mode must be one of "
                "disabled, adaptive, enabled",
            )
        mode = thinking_mode_from_value(value)
    # The K3 tokenizer opens a fixed channel. Keep K3's automatic choice for
    # adaptive mode, which has no corresponding native tokenizer control.
    if mode in (ThinkingMode.DISABLED, ThinkingMode.ENABLED):
        return mode == ThinkingMode.ENABLED

    if type(request.reasoning_effort) is str:
        return True

    # Forced tool calls clear response_format/json_format constraints, so they
    # should not suppress thinking on their own.
    if not KimiK3Renderer._tool_choice_forces_tool(request):
        response_format = request.response_format
        if response_format is not None and response_format.type != "text":
            return False
        if request.json_format:
            return False
    return True


def effective_thinking_enabled(request: ChatCompletionRequest) -> bool:
    """Single canonical check for whether Kimi K3 opens its think channel."""
    return _resolve_thinking_enabled(request, _chat_template_kwargs(request))


@dataclass(frozen=True)
class K3RequestOptions:
    """Canonical, immutable view of K3 request-level rendering controls."""

    thinking: bool
    template_kwargs: Mapping[str, Any]

    @classmethod
    def from_request(cls, request: ChatCompletionRequest) -> "K3RequestOptions":
        normalized_reasoning_effort = (
            _normalize_reasoning_effort(request.reasoning_effort)
            if request.reasoning_effort is not None
            else None
        )
        thinking_effort = (
            request.thinking.effort if request.thinking is not None else None
        )
        if thinking_effort is not None and (
            type(thinking_effort) is not str
            or thinking_effort not in _K3_THINKING_EFFORTS
        ):
            raise FtRuntimeException(
                ExceptionType.INVALID_PARAMS,
                "'thinking.effort' must be one of: 'low', 'high', 'max'",
            )
        template_kwargs = _chat_template_kwargs(request)

        thinking = _resolve_thinking_enabled(request, template_kwargs)
        effort: Optional[str] = None
        if thinking:
            if thinking_effort is not None:
                effort = thinking_effort
            elif normalized_reasoning_effort is not None:
                effort = normalized_reasoning_effort

        template_kwargs["thinking"] = thinking
        template_kwargs.pop("enable_thinking", None)
        template_kwargs.pop("thinking_mode", None)
        if effort is None:
            template_kwargs.pop("thinking_effort", None)
        else:
            template_kwargs["thinking_effort"] = effort
        return cls(
            thinking=thinking,
            template_kwargs=MappingProxyType(template_kwargs),
        )


@dataclass(frozen=True)
class K3ParsedDelta:
    delta: DeltaMessage
    content_logprobs: List[ChatCompletionTokenLogprob]


@dataclass
class _K3OutputDelta(OutputDelta):
    @classmethod
    def from_parsed(
        cls, source: OutputDelta, parsed: K3ParsedDelta
    ) -> "_K3OutputDelta":
        return cls(
            output_str=parsed.delta,
            logprobs=parsed.content_logprobs or None,
            input_length=source.input_length,
            output_length=source.output_length,
            reuse_length=source.reuse_length,
            multimodal_lengths=source.multimodal_lengths,
            extra_outputs=source.extra_outputs,
            output_ids=source.output_ids,
            think_tokens=source.think_tokens,
        )


@dataclass(frozen=True)
class _K3XtmlSpan:
    was_in_reasoning: bool
    now_in_reasoning: bool
    was_response_closed: bool
    now_response_closed: bool
    marker_tail_len: int
    content_text: str
    pending_text: str


class K3XtmlDecoder:
    """Own all per-choice XTML state and decode one engine delta atomically."""

    def __init__(self, thinking: bool, request: ChatCompletionRequest):
        self.xtml_pending = ""
        self.in_reasoning = thinking
        self.response_closed = False
        self.tools_pending = ""
        self.in_tools = False
        self.tool_calls_seen = 0
        self._logprobs_pending: List[ChatCompletionTokenLogprob] = []
        self.next_tool_id_index = 0
        self.used_tool_ids: set[str] = set()
        self.used_tool_hex: set[str] = set()
        for message in request.messages:
            for call in message.tool_calls or []:
                name = call.function.name
                call_id = call.id
                if type(name) is not str or type(call_id) is not str:
                    continue
                self.used_tool_ids.add(call_id)
                prefix = re.escape(name)
                modern = re.fullmatch(
                    rf"{prefix}_(?P<index>[0-9]+)_(?P<hex>[0-9a-fA-F]{{8}})",
                    call_id,
                )
                legacy = re.fullmatch(
                    rf"(?:functions\.)?{prefix}:(?P<index>[0-9]+)",
                    call_id,
                )
                if legacy is None:
                    legacy = re.fullmatch(rf"{prefix}_(?P<index>[0-9]+)", call_id)
                if modern:
                    self.used_tool_hex.add(modern.group("hex").lower())
                match = modern or legacy
                if match:
                    self.next_tool_id_index = max(
                        self.next_tool_id_index, int(match.group("index")) + 1
                    )

    def new_tool_call_id(self, name: str) -> str:
        while True:
            suffix = uuid.uuid4().hex[:8]
            call_id = f"{name}_{self.next_tool_id_index}_{suffix}"
            if suffix not in self.used_tool_hex and call_id not in self.used_tool_ids:
                break
        self.used_tool_hex.add(suffix)
        self.used_tool_ids.add(call_id)
        self.next_tool_id_index += 1
        return call_id

    def decode(
        self,
        text: str,
        logprobs: Optional[
            ChatCompletionTokenLogprob | List[ChatCompletionTokenLogprob]
        ],
        *,
        flush: bool = False,
        compact_logprobs: bool = False,
    ) -> K3ParsedDelta:
        # Drive content and logprobs from the single XTML state machine so
        # partial-marker holdbacks and emitted response tokens stay atomic.
        if type(logprobs) is ChatCompletionTokenLogprob:
            logprobs = [logprobs]
        delta, span = KimiK3Renderer._decode_xtml_text_with_span(
            self, text, flush=flush
        )
        content_logprobs = KimiK3Renderer._align_content_logprobs(
            self,
            text,
            logprobs,
            span,
            flush=flush,
            compact_logprobs=compact_logprobs,
        )
        return K3ParsedDelta(delta=delta, content_logprobs=content_logprobs)


class _KimiK3StreamStatus(StreamStatus):
    """Per-choice state for parsing K3's generated XTML channels."""

    def __init__(self, request: ChatCompletionRequest, *, thinking: bool):
        super().__init__(request)
        self.xtml_decoder = K3XtmlDecoder(thinking, request)
        self.reasoning_tokens = 0


class KimiK3Renderer(CustomChatRenderer):
    """Render Kimi K3's Python-defined XTML and collect image inputs.

    K3 deliberately has no Jinja ``chat_template``.  Its remote tokenizer
    renders a sequence of trusted structural segments and untrusted text
    segments, then encodes the two with different special-token policies.
    Calling ``encode`` on the final debug string would lose that distinction,
    so this renderer consumes the tokenizer's tokenized result directly.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.add_extra_stop_words(["<|end_of_msg|>"])
        self._think_transition_ids = list(
            self.tokenizer.encode(self._THINK_TO_RESPONSE)
        )
        self._think_transition_start_id = self._think_transition_ids[0]
        self._media_pad_id = self._resolve_media_pad_id(self.tokenizer)

    @staticmethod
    def _resolve_media_pad_id(tokenizer: Any) -> Optional[int]:
        try:
            media_pad_id = tokenizer.convert_tokens_to_ids("<|media_pad|>")
        except AttributeError:
            return None
        if type(media_pad_id) is not int or media_pad_id < 0:
            return None
        try:
            unk_id = tokenizer.unk_token_id
        except AttributeError:
            unk_id = None
        if unk_id is not None and media_pad_id == unk_id:
            return None
        try:
            decoded = tokenizer.decode([media_pad_id], skip_special_tokens=False)
        except TypeError:
            decoded = tokenizer.decode([media_pad_id])
        except AttributeError:
            return media_pad_id
        return media_pad_id if decoded == "<|media_pad|>" else None

    _TOOLS_OPEN = "<|open|>tools<|sep|>"
    _TOOLS_CLOSE = "<|close|>tools<|sep|>"
    _THINK_TO_RESPONSE = THINK_TO_RESPONSE
    _RESPONSE_CLOSE = RESPONSE_CLOSE
    _XTML_CALL_RE = re.compile(
        r"<\|open\|>call tool=\"(?P<tool>[^\"]*)\" index=\"(?P<index>\d+)\"<\|sep\|>"
        r"(?P<body>.*?)<\|close\|>call<\|sep\|>",
        re.S,
    )
    _XTML_JSON_RE = re.compile(
        r"<\|open\|>json(?: type=\"[^\"]*\")?<\|sep\|>(?P<body>.*?)<\|close\|>json<\|sep\|>",
        re.S,
    )
    _XTML_ARG_RE = re.compile(
        r"<\|open\|>argument key=\"(?P<key>[^\"]*)\" type=\"(?P<type>[^\"]*)\"<\|sep\|>"
        r"(?P<body>.*?)<\|close\|>argument<\|sep\|>",
        re.S,
    )
    _XTML_CONTROL_TOKENS = {"<|open|>", "<|close|>"}
    _XTML_CHANNEL_TAGS = {"think", "response", "tools", "message"}

    @override
    def resolve_thinking_mode(self, request: ChatCompletionRequest) -> ThinkingMode:
        return (
            ThinkingMode.ENABLED
            if effective_thinking_enabled(request)
            else ThinkingMode.DISABLED
        )

    @override
    def get_reasoning_format(self) -> ReasoningFormat:
        return ReasoningFormat(
            tag_begin="",
            tag_end=self._THINK_TO_RESPONSE,
            no_think_excludes=(self._THINK_TO_RESPONSE,),
        )

    @staticmethod
    def _pending_prompt_token_count(tokenizer, thinking: bool) -> int:
        """Count the open generation channel excluded from tokenism usage."""

        return len(kimi_k3_pending_prompt_token_ids(tokenizer, thinking))

    @staticmethod
    def _subtract_pending_prompt_tokens(
        response: StreamResponseObject, pending_tokens: int
    ) -> None:
        usage = response.usage
        if usage is None:
            return
        if usage.prompt_tokens < pending_tokens or usage.total_tokens < pending_tokens:
            raise RuntimeError(
                "Kimi K3 usage is shorter than its pending generation prompt: "
                f"prompt={usage.prompt_tokens}, total={usage.total_tokens}, "
                f"pending={pending_tokens}"
            )
        usage.prompt_tokens -= pending_tokens
        usage.total_tokens -= pending_tokens
        details = usage.prompt_tokens_details
        if details is not None and details.cached_tokens is not None:
            details.cached_tokens = min(details.cached_tokens, usage.prompt_tokens)

    @override
    async def _generate_final(
        self,
        buffer_list: List[StreamStatus],
        request: ChatCompletionRequest,
        think_status_list: List[ThinkStatus],
    ) -> StreamResponseObject:
        # A non-streaming response may receive the entire tools channel in one
        # merged output. Its finish reason is still unset while XTML is parsed;
        # the base finalizer would otherwise default it to "stop".
        for status in buffer_list:
            if (
                type(status) is _KimiK3StreamStatus
                and status.xtml_decoder.tool_calls_seen > 0
                and status.finish_reason in (None, FinisheReason.stop)
            ):
                status.finish_reason = FinisheReason.tool_calls
        response = await super()._generate_final(
            buffer_list, request, think_status_list
        )
        if request.stream:
            for choice in response.choices:
                choice.delta = DeltaMessage()
        return response

    @classmethod
    def _align_content_logprobs(
        cls,
        decoder: K3XtmlDecoder,
        text: str,
        logprobs: Optional[List[ChatCompletionTokenLogprob]],
        span: _K3XtmlSpan,
        *,
        flush: bool = False,
        compact_logprobs: bool = False,
    ) -> List[ChatCompletionTokenLogprob]:
        """Emit logprobs atomically with the visible response text.

        Aligns strictly on pure-ASCII XTML markers rather than counting decoded
        character lengths so multi-token UTF-8 sequences (multiple ``\\ufffd``
        token pieces for one decoded character) and BPE tokens straddling ``<``
        never drop content logprobs or leak closing XTML markers.
        """
        del text
        incoming = [item for item in (logprobs or []) if item.token != "<|end_of_msg|>"]
        if span.was_response_closed or span.now_in_reasoning:
            decoder._logprobs_pending.clear()
            return []

        if (
            span.was_in_reasoning
            and not compact_logprobs
            and span.marker_tail_len > 0
            and incoming
        ):
            marker_in_chunk = cls._THINK_TO_RESPONSE[
                len(cls._THINK_TO_RESPONSE) - span.marker_tail_len :
            ]
            joined = "".join(item.token for item in incoming)
            pos = (
                0
                if span.marker_tail_len < len(cls._THINK_TO_RESPONSE)
                and joined.startswith(marker_in_chunk)
                else (
                    joined.find(marker_in_chunk)
                    if span.marker_tail_len == len(cls._THINK_TO_RESPONSE)
                    else -1
                )
            )
            if pos >= 0:
                end = pos + len(marker_in_chunk)
                offset = 0
                idx = 0
                while idx < len(incoming) and offset < end:
                    token_len = len(incoming[idx].token)
                    if offset + token_len > end:
                        break
                    offset += token_len
                    idx += 1
                incoming = incoming[idx:]

        pool = decoder._logprobs_pending + incoming
        decoder._logprobs_pending = []
        if not pool:
            return []

        if span.now_response_closed:
            joined_pool = "".join(item.token for item in pool)
            close_pos = joined_pool.find(cls._RESPONSE_CLOSE)
            if close_pos >= 0:
                emitted: List[ChatCompletionTokenLogprob] = []
                offset = 0
                for item in pool:
                    if offset >= close_pos:
                        break
                    emitted.append(item)
                    offset += len(item.token)
                return emitted
            return pool if span.content_text else []

        if not flush and span.pending_text:
            pending_target = span.pending_text
            tail = ""
            split_idx = len(pool)
            while split_idx > 0 and len(tail) < len(pending_target):
                split_idx -= 1
                tail = pool[split_idx].token + tail
            if tail.endswith(pending_target):
                decoder._logprobs_pending = pool[split_idx:]
                return pool[:split_idx]
        return pool

    @override
    async def render_response_stream(
        self,
        output_generator,
        request: ChatCompletionRequest,
        generate_config: GenerateConfig,
    ) -> AsyncGenerator[StreamResponseObject, None]:
        pending_tokens = self._pending_prompt_token_count(
            self.tokenizer, bool(generate_config.in_think_mode)
        )
        async for response in super().render_response_stream(
            output_generator, request, generate_config
        ):
            self._subtract_pending_prompt_tokens(response, pending_tokens)
            yield response

    @staticmethod
    def _split_marker_prefix(text: str, marker: str) -> tuple[str, str]:
        """Keep the longest suffix that may be a split XTML marker."""

        max_prefix = min(len(text), len(marker) - 1)
        for length in range(max_prefix, 0, -1):
            if text.endswith(marker[:length]):
                return text[:-length], text[-length:]
        return text, ""

    @classmethod
    def _decode_xtml_text(
        cls, decoder: K3XtmlDecoder, text: str, flush: bool = False
    ) -> DeltaMessage:
        delta, _ = cls._decode_xtml_text_with_span(decoder, text, flush=flush)
        return delta

    @classmethod
    def _decode_xtml_text_with_span(
        cls, decoder: K3XtmlDecoder, text: str, flush: bool = False
    ) -> tuple[DeltaMessage, _K3XtmlSpan]:
        """Split K3 reasoning/content channels and remove their XTML envelope.

        In thinking mode the generation prompt has already opened the
        ``think`` channel. The model then emits this transition before the
        visible answer::

            <|close|>think<|sep|><|open|>response<|sep|>

        Both thinking and non-thinking modes finish the visible channel with
        ``<|close|>response<|sep|>``. Tool calls follow in a separate
        ``<|open|>tools<|sep|> ... <|close|>tools<|sep|>`` channel.
        ``<|end_of_msg|>`` is removed by the generic stop path, but the
        other XTML tokens are ordinary generated tokens. Parse the exact
        channel boundaries here so they never leak into OpenAI ``content``,
        the reasoning text is exposed through ``reasoning_content``, and the
        tools channel is surfaced as ``tool_calls``. Partial markers are
        buffered across streaming chunks.
        """
        was_in_reasoning = decoder.in_reasoning
        was_response_closed = decoder.response_closed
        if decoder.response_closed:
            tool_calls = cls._parse_tools_delta(decoder, text, flush)
            return DeltaMessage(tool_calls=tool_calls), _K3XtmlSpan(
                was_in_reasoning=was_in_reasoning,
                now_in_reasoning=False,
                was_response_closed=True,
                now_response_closed=True,
                marker_tail_len=0,
                content_text="",
                pending_text="",
            )

        think_to_response = cls._THINK_TO_RESPONSE
        response_closure = cls._RESPONSE_CLOSE
        prev_pending_len = len(decoder.xtml_pending)
        combined = decoder.xtml_pending + text
        decoder.xtml_pending = ""
        reasoning = ""
        content = ""
        tool_calls: Optional[List[ToolCall]] = None
        marker_tail_len = 0

        if decoder.in_reasoning:
            transition_at = combined.find(think_to_response)
            if transition_at < 0:
                if flush:
                    reasoning = combined
                else:
                    reasoning, decoder.xtml_pending = cls._split_marker_prefix(
                        combined, think_to_response
                    )
                return DeltaMessage(reasoning_content=reasoning or None), _K3XtmlSpan(
                    was_in_reasoning=True,
                    now_in_reasoning=True,
                    was_response_closed=False,
                    now_response_closed=False,
                    marker_tail_len=0,
                    content_text="",
                    pending_text=decoder.xtml_pending,
                )
            reasoning = combined[:transition_at]
            marker_end = transition_at + len(think_to_response)
            marker_tail_len = min(
                len(think_to_response), max(0, marker_end - prev_pending_len)
            )
            combined = combined[marker_end:]
            decoder.in_reasoning = False

        closure_at = combined.find(response_closure)
        if closure_at >= 0:
            content = combined[:closure_at]
            decoder.response_closed = True
            remainder = combined[closure_at + len(response_closure) :]
            tool_calls = cls._parse_tools_delta(decoder, remainder, flush)
        elif flush:
            content = combined
        else:
            content, decoder.xtml_pending = cls._split_marker_prefix(
                combined, response_closure
            )

        return DeltaMessage(
            reasoning_content=reasoning or None,
            content=content or None,
            tool_calls=tool_calls,
        ), _K3XtmlSpan(
            was_in_reasoning=was_in_reasoning,
            now_in_reasoning=False,
            was_response_closed=was_response_closed,
            now_response_closed=decoder.response_closed,
            marker_tail_len=marker_tail_len,
            content_text=content,
            pending_text=decoder.xtml_pending,
        )

    @classmethod
    def _parse_tools_delta(
        cls, decoder: K3XtmlDecoder, text: str, flush: bool = False
    ) -> Optional[List[ToolCall]]:
        """Buffer the XTML tools channel and emit complete tool calls.

        Tool call blocks are small, so buffer until the channel closes (or
        the stream flushes) and parse the whole block at once.
        """

        decoder.tools_pending += text
        buf = decoder.tools_pending

        if not decoder.in_tools:
            open_at = buf.find(cls._TOOLS_OPEN)
            if open_at < 0:
                if flush:
                    # Stream ended without a tools channel; drop leftovers
                    # (e.g. stray channel tokens must not surface as content).
                    decoder.tools_pending = ""
                return None
            decoder.in_tools = True
            buf = buf[open_at + len(cls._TOOLS_OPEN) :]

        close_at = buf.find(cls._TOOLS_CLOSE)
        if close_at < 0 and not flush:
            decoder.tools_pending = buf
            return None
        block = buf[:close_at] if close_at >= 0 else buf
        decoder.tools_pending = (
            buf[close_at + len(cls._TOOLS_CLOSE) :] if close_at >= 0 else ""
        )

        calls = cls._parse_tools_block(decoder, block)
        if calls:
            decoder.tool_calls_seen += len(calls)
        return calls or None

    @staticmethod
    def _unescape_attr(value: str) -> str:
        # Mirror of the tokenizer's _escape_attr_value
        return value.replace("&quot;", '"').replace("&amp;", "&")

    @staticmethod
    def _coerce_argument(value_type: str, body: str) -> Any:
        if value_type in ("number", "boolean", "null", "object", "array"):
            try:
                return json.loads(body)
            except ValueError:
                return body
        return body

    @classmethod
    def _parse_tools_block(cls, decoder: K3XtmlDecoder, block: str) -> List[ToolCall]:
        calls: List[ToolCall] = []
        for match in cls._XTML_CALL_RE.finditer(block):
            name = cls._unescape_attr(match.group("tool"))
            body = match.group("body")
            json_match = cls._XTML_JSON_RE.search(body)
            if json_match:
                try:
                    arguments = json.loads(json_match.group("body"))
                except ValueError:
                    arguments = {}
            else:
                arguments = {}
                for arg_match in cls._XTML_ARG_RE.finditer(body):
                    key = cls._unescape_attr(arg_match.group("key"))
                    arguments[key] = cls._coerce_argument(
                        arg_match.group("type"), arg_match.group("body")
                    )
            calls.append(
                ToolCall(
                    index=max(0, int(match.group("index")) - 1),
                    id=decoder.new_tool_call_id(name),
                    type="function",
                    function=FunctionCall(
                        name=name,
                        arguments=json.dumps(arguments, ensure_ascii=False),
                    ),
                )
            )
        return calls

    @override
    async def _create_status_list(
        self, n: int, request: ChatCompletionRequest
    ) -> List[StreamStatus]:
        return [
            _KimiK3StreamStatus(request, thinking=self.in_think_mode(request))
            for _ in range(n)
        ]

    def _count_reasoning_tokens(
        self, status: _KimiK3StreamStatus, trailing_text: str = ""
    ) -> int:
        ids = status.output_ids
        decoder = status.xtml_decoder
        if decoder.in_reasoning and not decoder.xtml_pending:
            return len(ids)

        text = status.responded_string + trailing_text
        if decoder.in_reasoning:
            marker = decoder.xtml_pending
            # Only the trailing partial marker tokens at the end of `ids` are
            # held in `xtml_pending`. Bound decoding to a small suffix window so
            # ordinary `<` characters in long streaming reasoning stay O(1) on
            # the event loop.
            window_start = max(0, len(ids) - len(marker) - 4)
            for index in range(len(ids) - 1, window_start - 1, -1):
                if self.tokenizer.decode(ids[index:]) == marker:
                    return index
            # Fallback if a single BPE token straddles the marker boundary.
            for index in range(len(ids) - 1, window_start - 1, -1):
                if self.tokenizer.decode(ids[index:]).endswith(marker):
                    return index
            return window_start
        else:
            marker = self._THINK_TO_RESPONSE
            reasoning, _, _ = text.partition(marker)
            start = 0

        # The close control token anchors the boundary even when the text
        # tokens inside the marker use different BPE merges.
        for index in range(start, len(ids)):
            if ids[index] == self._think_transition_start_id:
                suffix = self.tokenizer.decode(ids[index : index + len(marker)])
                if (
                    suffix.startswith(marker)
                    and self.tokenizer.decode(ids[:index]) == reasoning
                ):
                    return index
        return self._count_generated_prefix(ids, reasoning)

    def _count_generated_prefix(self, ids: List[int], text: str) -> int:
        # The generated IDs can use different BPE merges from encode(text).
        # Find the shortest generated prefix covering the parser's reasoning.
        start, end = 0, len(ids)
        while start < end:
            mid = (start + end) // 2
            if self.tokenizer.decode(ids[:mid]).startswith(text):
                end = mid
            else:
                start = mid + 1
        # Partial UTF-8 may decode to the same replacement character as the
        # complete sequence. Count all generated IDs before the marker.
        while start < len(ids) and self.tokenizer.decode(ids[: start + 1]) == text:
            start += 1
        return start

    @override
    async def _update_single_status(
        self,
        status: StreamStatus,
        output,
        max_new_tokens: int,
        stop_words_str: List[str],
        stop_word_slice_list: List[str],
        is_streaming: bool,
    ) -> OutputDelta:
        delta = await super()._update_single_status(
            status,
            output,
            max_new_tokens,
            stop_words_str,
            stop_word_slice_list,
            is_streaming,
        )
        if type(status) is not _KimiK3StreamStatus:
            return delta
        if type(delta.output_str) is str and delta.output_str:
            flush = bool(output.finished) or status.finish_reason is not None
            was_reasoning = status.xtml_decoder.in_reasoning
            parsed = status.xtml_decoder.decode(
                delta.output_str,
                delta.logprobs,
                flush=flush,
                compact_logprobs=status.compact_logprobs,
            )
            if was_reasoning:
                status.reasoning_tokens = self._count_reasoning_tokens(status)
            delta.think_tokens = status.reasoning_tokens
            # The engine only knows stop/length; report tool_calls when the
            # tools channel produced at least one call.
            if (
                status.finish_reason == FinisheReason.stop
                and status.xtml_decoder.tool_calls_seen > 0
            ):
                status.finish_reason = FinisheReason.tool_calls
            return _K3OutputDelta.from_parsed(delta, parsed)
        return delta

    @override
    async def _flush_buffer(
        self,
        buffer_list: List[StreamStatus],
        stop_words_str: List[str],
        is_streaming: bool,
        think_status_list: List[ThinkStatus],
    ):
        if any(type(buffer) is not _KimiK3StreamStatus for buffer in buffer_list):
            return await super()._flush_buffer(
                buffer_list, stop_words_str, is_streaming, think_status_list
            )
        items = []
        for buffer, think_status in zip(buffer_list, think_status_list):
            if buffer.output is None:
                raise ValueError("K3 flush requires a final model output")
            aux = buffer.output.aux_info
            pending_text = buffer.delta_output_string
            if not pending_text and len(buffer.output_ids) > len(
                buffer.last_output_ids
            ):
                decoded_string, _ = self._prepare_decoded_string_for_emit(
                    buffer,
                    self.tokenizer.decode(buffer.tokens_to_decode),
                    is_streaming,
                    is_final=True,
                )
                pending_text = decoded_string[
                    len(self.tokenizer.decode(buffer.prev_token_id)) :
                ]
            if not think_status.decision_made:
                pending_text = think_status.think_buffer + pending_text
                think_status.decision_made = True
                think_status.in_think_mode = False
                think_status.think_buffer = ""
                think_status.decision_token_ids = []
            raw_pending = pending_text
            pending_text = truncate_response_with_stop_words(
                pending_text, stop_words_str, is_streaming
            )
            if (
                len(pending_text) < len(raw_pending)
                and buffer.matched_stop_sequence is None
            ):
                buffer.matched_stop_sequence = self._match_user_stop_sequence(
                    buffer.request, raw_pending, len(pending_text)
                )
            if buffer.compact_logprobs:
                self._trim_compact_logprobs(buffer, pending_text)
                pending_probs = self._take_compact_logprobs(buffer)
            else:
                pending_probs = (
                    await self._generate_log_probs(buffer, buffer.output)
                    if pending_text
                    else None
                )
            was_reasoning = buffer.xtml_decoder.in_reasoning
            parsed = buffer.xtml_decoder.decode(
                pending_text,
                pending_probs,
                flush=True,
                compact_logprobs=buffer.compact_logprobs,
            )
            if was_reasoning:
                buffer.reasoning_tokens = self._count_reasoning_tokens(
                    buffer, pending_text
                )
            items.append(
                _K3OutputDelta.from_parsed(
                    OutputDelta(
                        pending_text,
                        None,
                        aux.input_len,
                        aux.output_len,
                        aux.reuse_len,
                        multimodal_lengths=aux.multimodal_lengths,
                        think_tokens=buffer.reasoning_tokens,
                    ),
                    parsed,
                )
            )
        return await self._generate_stream_response(items, think_status_list)

    @override
    def _split_reasoning_text_and_content(
        self, item: OutputDelta, think_status: ThinkStatus
    ) -> DeltaMessage:
        delta = super()._split_reasoning_text_and_content(item, think_status)
        if type(item) is _K3OutputDelta and item.think_tokens is not None:
            think_status.think_tokens = item.think_tokens
        return delta

    @override
    def should_process_think(self, request: ChatCompletionRequest) -> bool:
        del request
        # K3XtmlDecoder separates the channels; the generic <think> tag parser
        # must not process the output again.
        return False

    @staticmethod
    def _collect_and_rewrite(
        messages: List[Dict[str, Any]],
    ) -> tuple[List[Dict[str, Any]], PromptWithMMInput]:
        urls: List[str] = []
        types: List[MMUrlType] = []
        preprocess_configs: List[MMPreprocessConfig] = []
        rewritten: List[Dict[str, Any]] = []
        for message in messages:
            role = message["role"] if "role" in message else None
            content = message["content"] if "content" in message else None
            if type(content) is not list:
                rewritten.append(message)
                continue

            new_parts: List[Dict[str, Any]] = []
            for part in content:
                if type(part) is not dict:
                    raise FtRuntimeException(
                        ExceptionType.INVALID_PARAMS,
                        "Kimi K3 message content parts must be objects",
                    )
                part_type = part["type"] if "type" in part else None
                if part_type == "text":
                    text_value = part["text"] if "text" in part else None
                    new_parts.append({"type": "text", "text": text_value})
                elif part_type == "image_url":
                    if role != "user":
                        raise FtRuntimeException(
                            ExceptionType.INVALID_PARAMS,
                            "Kimi K3 supports image_url content only in user "
                            f"messages; got role {role!r}",
                        )
                    image_url = part["image_url"] if "image_url" in part else None
                    url = (
                        image_url["url"]
                        if type(image_url) is dict and "url" in image_url
                        else None
                    )
                    if type(url) is not str or not url:
                        raise FtRuntimeException(
                            ExceptionType.INVALID_PARAMS,
                            "Kimi K3 image_url content requires a non-empty URL",
                        )
                    urls.append(url)
                    types.append(MMUrlType.IMAGE)
                    config = (
                        part["preprocess_config"]
                        if "preprocess_config" in part
                        else None
                    ) or {}
                    preprocess_configs.append(
                        MMPreprocessConfig(
                            mm_timeout_ms=(
                                config["mm_timeout_ms"]
                                if "mm_timeout_ms" in config
                                else -1
                            )
                        )
                    )
                    new_parts.append({"type": "image", "image": url})
                else:
                    raise FtRuntimeException(
                        ExceptionType.INVALID_PARAMS,
                        "Kimi K3 supports only text and image_url content parts; "
                        f"got {part_type!r}",
                    )

            new_message = dict(message)
            new_message["content"] = new_parts
            rewritten.append(new_message)

        return rewritten, PromptWithMMInput(
            prompt="", urls=urls, mm_types=types, preprocess_configs=preprocess_configs
        )

    @staticmethod
    def _tools(request: ChatCompletionRequest) -> List[Dict[str, Any]]:
        if request.tools:
            return [
                tool.model_dump(exclude_none=True, mode="json")
                for tool in request.tools
            ]
        return [
            {
                "type": "function",
                "function": function.model_dump(exclude_none=True, mode="json"),
            }
            for function in request.functions or []
        ]

    @staticmethod
    def _tool_choice_name(request: ChatCompletionRequest) -> Optional[str]:
        return get_tool_choice_function_name(request.tool_choice)

    @classmethod
    def _tool_choice_forces_tool(cls, request: ChatCompletionRequest) -> bool:
        return (
            request.tool_choice == "required"
            or cls._tool_choice_name(request) is not None
        )

    @classmethod
    def _active_tools(cls, request: ChatCompletionRequest) -> List[Dict[str, Any]]:
        tools = cls._tools(request)
        name = cls._tool_choice_name(request)
        if name is None:
            return tools

        selected = [tool for tool in tools if tool["function"]["name"] == name]
        if not selected:
            raise FtRuntimeException(
                ExceptionType.INVALID_PARAMS,
                f"tool_choice function {name!r} is not in tools",
            )
        return selected

    @staticmethod
    def _escape_xtml_attr(value: str) -> str:
        return value.replace("&", "&amp;").replace('"', "&quot;")

    @classmethod
    def _build_tool_call_structural_tag(
        cls, request: ChatCompletionRequest
    ) -> Optional[Dict[str, Any]]:
        if not cls._tool_choice_forces_tool(request):
            return None

        tools = cls._active_tools(request)
        if not tools:
            raise FtRuntimeException(
                ExceptionType.INVALID_PARAMS,
                "tool_choice requires at least one tool",
            )

        def call_tags(index: int) -> List[Dict[str, Any]]:
            tags = []
            for tool in tools:
                function = tool["function"]
                name = cls._escape_xtml_attr(function["name"])
                tags.append(
                    {
                        "type": "tag",
                        "begin": (
                            f'<|open|>call tool="{name}" index="{index}"<|sep|>'
                            '<|open|>json type="object"<|sep|>'
                        ),
                        "content": {
                            "type": "json_schema",
                            "json_schema": (
                                function["parameters"]
                                if "parameters" in function
                                else None
                            )
                            or {},
                        },
                        "end": "<|close|>json<|sep|><|close|>call<|sep|>",
                    }
                )
            return tags

        if request.parallel_tool_calls is not False:
            # XTML embeds a one-based call index in each opening tag. Build a
            # bounded sequence so the grammar enforces consecutive indices
            # while retaining each selected tool's argument schema.
            def call_choice(index: int) -> Dict[str, Any]:
                tags = call_tags(index)
                return tags[0] if len(tags) == 1 else {"type": "or", "elements": tags}

            content: Dict[str, Any] = call_choice(
                _K3_MAX_CONSTRAINED_PARALLEL_TOOL_CALLS
            )
            for index in range(_K3_MAX_CONSTRAINED_PARALLEL_TOOL_CALLS - 1, 0, -1):
                content = {
                    "type": "sequence",
                    "elements": [
                        call_choice(index),
                        {"type": "optional", "content": content},
                    ],
                }
        else:
            content = {
                "type": "tags_with_separator",
                "tags": call_tags(1),
                "separator": "",
                "at_least_one": True,
                "stop_after_first": True,
            }

        return {
            "type": "structural_tag",
            "format": {
                "type": "tag",
                "begin": cls._RESPONSE_CLOSE + cls._TOOLS_OPEN,
                "content": content,
                "end": cls._TOOLS_CLOSE,
            },
        }

    @staticmethod
    def _grammar_constraint_fields(config: GenerateConfig) -> List[str]:
        fields = [
            constraint.name
            for constraint in GrammarConstraint.collect_from_config(config)
        ]
        if config.json_format:
            fields.append("json_format")
        if GrammarConstraint.from_response_format(config.response_format) is not None:
            fields.append("response_format")
        return fields

    @staticmethod
    def _clear_response_format_constraint(
        request: ChatCompletionRequest, config: GenerateConfig
    ) -> None:
        response_format = request.response_format
        if (
            response_format is None or response_format.type == "text"
        ) and not request.json_format:
            # Text has no final constraint to combine with the tool grammar.
            config.response_format = None
            return

        # A required tool call has no assistant content for response_format to
        # constrain. Its arguments are constrained by the tool schema instead.
        config.json_format = False
        config.json_schema = None
        config.regex = None
        config.ebnf = None
        config.response_format = None

    @staticmethod
    def _template_kwargs(
        options: K3RequestOptions, request: ChatCompletionRequest
    ) -> Dict[str, Any]:
        kwargs = dict(options.template_kwargs)
        conflicts = kwargs.keys() & {
            "self",
            "messages",
            "conversation",
            "tools",
            "tokenize",
            "add_generation_prompt",
            "image_prompts",
        }
        if conflicts:
            raise FtRuntimeException(
                ExceptionType.INVALID_PARAMS,
                "Kimi K3 chat_template_kwargs cannot set renderer arguments "
                + ", ".join(sorted(conflicts)),
            )
        kwargs.update(
            request.model_dump(
                include={"tool_choice", "response_format"},
                exclude_none=True,
                mode="json",
            )
        )
        return kwargs

    @staticmethod
    def _as_token_ids(value: Any) -> List[int]:
        try:
            to_list = value.tolist
        except AttributeError:
            pass
        else:
            value = to_list()
        if type(value) is list and value and type(value[0]) is list:
            if len(value) != 1:
                raise ValueError(
                    "Kimi K3 renderer expected one conversation, got a token batch"
                )
            value = value[0]
        if type(value) is not list or not all(
            type(token_id) is int for token_id in value
        ):
            raise TypeError(
                "Kimi K3 tokenizer.apply_chat_template must return List[int] "
                f"for a single request, got {type(value).__name__}"
            )
        return value

    def _render_with_image_placeholders(
        self,
        options: K3RequestOptions,
        request: ChatCompletionRequest,
        messages: List[Dict[str, Any]],
        mm_input: PromptWithMMInput,
    ) -> RenderedInputs:
        # The ViT owns image download, size-dependent prompt construction and
        # the corresponding text embeddings. Keep one stable token per image in
        # the frontend so URL-based ViT cache routing remains possible.
        image_prompts = ["<|media_pad|>"] * len(mm_input.urls)
        tools = self._tools(request) or None
        template_kwargs = self._template_kwargs(options, request)

        input_ids = self.tokenizer.apply_chat_template(
            messages,
            tools=tools,
            tokenize=True,
            add_generation_prompt=True,
            image_prompts=image_prompts,
            **template_kwargs,
        )
        token_ids = self._as_token_ids(input_ids)
        if self._media_pad_id is not None:
            actual_media_pads = token_ids.count(self._media_pad_id)
            if actual_media_pads != len(mm_input.urls):
                raise FtRuntimeException(
                    ExceptionType.INVALID_PARAMS,
                    f"Kimi K3 prompt media placeholder count mismatch: expected "
                    f"{len(mm_input.urls)}, got {actual_media_pads}",
                )
        logging.debug("Kimi K3 rendered %d XTML prompt tokens", len(token_ids))
        # Leave rendered_prompt empty: both endpoints decode input_ids on demand
        # for debug output, avoiding a second expensive XTML template pass.
        return RenderedInputs(
            input_ids=token_ids,
            input_urls=mm_input.urls,
            input_urls_type=mm_input.mm_types,
            preprocess_configs=mm_input.preprocess_configs,
        )

    @override
    def render_chat(self, request: ChatCompletionRequest) -> RenderedInputs:
        validate_kimi_k3_tool_history(request.messages)
        options = K3RequestOptions.from_request(request)
        request_dict = request.model_dump(
            include={"messages"}, exclude_none=True, mode="json"
        )
        messages, mm_input = self._collect_and_rewrite(request_dict["messages"])
        return self._render_with_image_placeholders(
            options, request, messages, mm_input
        )

    @override
    def apply_chat_completion_constraints(
        self, request: ChatCompletionRequest, generate_config: GenerateConfig
    ) -> None:
        # The common endpoint treats non-positive max_completion_tokens as an
        # absent value. Reject explicit K3 limits before that fallback can
        # silently replace an invalid request with the model default budget.
        limits = (
            ("max_completion_tokens", request.max_completion_tokens),
            ("max_tokens", request.max_tokens),
        )
        for name, value in limits:
            if value is not None and value <= 0:
                raise FtRuntimeException(
                    ExceptionType.INVALID_PARAMS,
                    f"invalid {name}: {value}; must be greater than 0",
                )
        sampling = (
            ("temperature", request.temperature),
            ("top_p", request.top_p),
            ("presence_penalty", request.presence_penalty),
            ("frequency_penalty", request.frequency_penalty),
            ("n", request.n),
        )
        specified_fields = request.model_fields_set.intersection(
            name for name, value in (*limits, *sampling) if value is not None
        )
        if request.extra_configs is not None and (
            "max_new_tokens" in request.extra_configs.model_fields_set
        ):
            specified_fields.add("max_new_tokens")
        if "temperature" in specified_fields and request.temperature is not None:
            generate_config.temperature = request.temperature
        if "top_p" in specified_fields and request.top_p is not None:
            generate_config.top_p = request.top_p
        if (
            "presence_penalty" in specified_fields
            and request.presence_penalty is not None
        ):
            generate_config.presence_penalty = request.presence_penalty
        if (
            "frequency_penalty" in specified_fields
            and request.frequency_penalty is not None
        ):
            generate_config.frequency_penalty = request.frequency_penalty
        if "n" in specified_fields and request.n is not None:
            generate_config.num_return_sequences = request.n
        apply_kimi_k3_request_contract(
            generate_config,
            specified_fields=specified_fields,
            thinking=self.in_think_mode(request),
        )

        if generate_config.in_think_mode:
            generate_config.begin_think_token_ids = kimi_k3_pending_prompt_token_ids(
                self.tokenizer, True
            )
            generate_config.end_think_token_ids = list(self._think_transition_ids)

        structural_tag = self._build_tool_call_structural_tag(request)
        if structural_tag is not None:
            self._clear_response_format_constraint(request, generate_config)
            conflicts = self._grammar_constraint_fields(generate_config)
            if conflicts:
                raise FtRuntimeException(
                    ExceptionType.INVALID_PARAMS,
                    "tool_choice forced tool-call decoding conflicts with existing "
                    f"grammar constraint(s): {', '.join(conflicts)}",
                )

            generate_config.structural_tag = structural_tag


register_renderer("kimi_k3", KimiK3Renderer)
register_renderer("kimi_k31", KimiK3Renderer)
