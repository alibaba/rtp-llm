import json
from typing import Optional

from typing_extensions import override

from rtp_llm.openai.api_datatype import ChatCompletionRequest, DeltaMessage
from rtp_llm.openai.renderer_factory_register import register_renderer
from rtp_llm.openai.renderers.chatglm45_renderer import ChatGlm45Renderer
from rtp_llm.openai.renderers.custom_renderer import (
    OutputDelta,
    StreamStatus,
    ThinkStatus,
)
from rtp_llm.openai.renderers.reasoning_tool_base_renderer import (
    ReasoningToolStreamStatus,
)
from rtp_llm.openai.renderers.sglang_helpers.entrypoints.openai.protocol import Tool
from rtp_llm.openai.renderers.sglang_helpers.function_call.base_format_detector import (
    BaseFormatDetector,
)
from rtp_llm.openai.renderers.sglang_helpers.function_call.core_types import (
    StreamingParseResult,
)
from rtp_llm.openai.renderers.sglang_helpers.function_call.glm47_moe_detector import (
    Glm47MoeDetector,
)
from rtp_llm.utils.word_util import truncate_response_with_stop_words


class ChatGlm47Renderer(ChatGlm45Renderer):
    """ChatGLM45Renderer 使用 GLM4MoeDetector 进行工具调用解析"""

    @override
    def _create_detector(
        self, request: ChatCompletionRequest
    ) -> Optional[BaseFormatDetector]:
        """创建GLM47检测器"""
        if request.tools:
            return Glm47MoeDetector()
        else:
            return None


class _Glm54ToolCallDetector(Glm47MoeDetector):
    @override
    def parse_streaming_increment(
        self, new_text: str, tools: list[Tool]
    ) -> StreamingParseResult:
        previous_call_id = self.current_tool_id
        result = super().parse_streaming_increment(new_text, tools)
        # A buffered stop prefix can release several calls in one delta.
        # Continue only past a finished call, including on malformed input.
        while self.current_tool_id > previous_call_id:
            prefix, marker, buffered_call = self._buffer.partition(self.bot_token)
            if not marker or self.eot_token not in buffered_call:
                break
            previous_call_id = self.current_tool_id
            parsed = super().parse_streaming_increment("", tools)
            result.normal_text += prefix
            if self.current_tool_id > previous_call_id:
                result.calls.extend(parsed.calls)
        return result

    def finish_stream(self) -> str:
        # Keep literal text held for a possible tool marker, including text
        # following a completed call. An active call may already have sent
        # structured deltas, so discard its remaining raw XML.
        normal_text = self._buffer.partition(self.bot_token)[0]
        self._buffer = ""
        return normal_text


class ChatGlm54TextRenderer(ChatGlm47Renderer):
    @override
    def _build_prompt(self, request: ChatCompletionRequest) -> str:
        # The native template iterates function fields in insertion order.
        # Pydantic's normal dump instead uses declaration order.
        if request.tools:
            kwargs = dict(request.chat_template_kwargs or {})
            kwargs.setdefault(
                "tools",
                [
                    {
                        **tool.model_dump(exclude_none=True, mode="json"),
                        "function": tool.function.template_dict(),
                    }
                    for tool in request.tools
                ],
            )
            request = request.model_copy(update={"chat_template_kwargs": kwargs})
        return super()._build_prompt(request)

    @override
    def _customize_jinja_env(self, env) -> None:
        # Native GLM tool schemas serialize string values too. The legacy GLM
        # filter passes strings through and produces different prompt tokens.
        def tojson(
            value, ensure_ascii=False, indent=None, separators=None, sort_keys=False
        ):
            return json.dumps(
                value,
                ensure_ascii=ensure_ascii,
                indent=indent,
                separators=separators,
                sort_keys=sort_keys,
            )

        env.filters["tojson"] = tojson

    @override
    def _create_detector(
        self, request: ChatCompletionRequest
    ) -> Optional[BaseFormatDetector]:
        return _Glm54ToolCallDetector() if request.tools else None

    async def _flush_parser_tail(
        self, status: ReasoningToolStreamStatus, stop_words_str: list[str]
    ) -> Optional[OutputDelta]:
        output = status.output
        if output is None:
            return None

        # At EOS only a complete stop word should truncate this text. It was
        # held upstream of the reasoning/tool parsers as a possible stop.
        status.delta_output_string = truncate_response_with_stop_words(
            status.delta_output_string, stop_words_str
        )
        deltas = []
        if status.delta_output_string:
            parsed = await self._process_reasoning_and_tool_calls(
                status, output, is_streaming=True
            )
            if parsed is not None:
                deltas.append(parsed)
                # The structured delta already includes any visible text.
                status.delta_output_string = ""

        visible_tail = status.delta_output_string
        status.delta_output_string = ""
        if isinstance(status.detector, _Glm54ToolCallDetector):
            visible_tail += status.detector.finish_stream()
        if visible_tail:
            aux_info = output.aux_info
            deltas.append(
                OutputDelta(
                    output_str=visible_tail,
                    logprobs=None,
                    input_length=aux_info.input_len,
                    output_length=aux_info.output_len,
                    reuse_length=aux_info.reuse_len,
                )
            )
        return self._merge_deltas(deltas)

    @override
    async def _flush_buffer(
        self,
        buffer_list: list[StreamStatus],
        stop_words_str: list[str],
        is_streaming: bool,
        think_status_list: list[ThinkStatus],
    ):
        parser_tails: dict[int, DeltaMessage] = {}
        if is_streaming:
            for index, status in enumerate(buffer_list):
                if not isinstance(status, ReasoningToolStreamStatus):
                    continue
                delta = await self._flush_parser_tail(status, stop_words_str)
                if delta is not None:
                    parser_tails[index] = self._split_reasoning_text_and_content(
                        delta, think_status_list[index]
                    )
        response = await super()._flush_buffer(
            buffer_list, stop_words_str, is_streaming, think_status_list
        )
        for choice in response.choices:
            if tail := parser_tails.get(choice.index):
                self._merge_delta_messages(tail, choice.delta)
                choice.delta = tail
        return response


register_renderer("glm47_moe", ChatGlm47Renderer)
register_renderer("glm4_moe_lite", ChatGlm47Renderer)
register_renderer("glm5_4_loop_text", ChatGlm54TextRenderer)
