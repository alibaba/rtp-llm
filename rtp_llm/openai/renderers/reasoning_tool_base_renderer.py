import copy
import functools
import json
import logging
import os
from abc import ABC
from typing import List, Optional, Tuple

from jinja2 import BaseLoader, Environment
from typing_extensions import override

from rtp_llm.frontend.tokenizer_factory.tokenizers import BaseTokenizer
from rtp_llm.openai.api_datatype import (
    ChatCompletionRequest,
    DeltaMessage,
    FinisheReason,
    GPTToolDefinition,
    RoleEnum,
    ToolCall,
)
from rtp_llm.openai.renderers.custom_renderer import (
    CustomChatRenderer,
    OutputDelta,
    RenderedInputs,
    RendererParams,
    StreamResponseObject,
    StreamStatus,
    ThinkStatus,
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
from rtp_llm.openai.renderers.sglang_helpers.reasoning_parser import ReasoningParser
from rtp_llm.openai.renderers.sglang_helpers.token_normalizer import (
    _MAX_UTF8_WINDOW,
    TokenNormalizer,
    expand_prev_window,
)
from rtp_llm.utils.base_model_datatypes import GenerateOutput
from rtp_llm.utils.word_util import truncate_response_with_stop_words


class ReasoningToolStreamStatus(StreamStatus):
    generating_tool_call: bool = False
    detector: Optional[BaseFormatDetector] = None
    reasoning_parser: Optional[ReasoningParser] = None

    def __init__(
        self,
        request: ChatCompletionRequest,
        detector: Optional[BaseFormatDetector],
        reasoning_parser: Optional[ReasoningParser],
    ):
        super().__init__(request)
        self.generating_tool_call = False
        self.detector = detector
        self.reasoning_parser = reasoning_parser


class ReasoningToolBaseRenderer(CustomChatRenderer, ABC):
    """
    工具调用渲染器基类
    提供工具调用的通用逻辑，子类需要实现具体的检测器创建逻辑
    """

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
        super().__init__(
            tokenizer,
            renderer_params,
            generate_env_config,
            render_config,
            ckpt_path,
            misc_config,
            vit_config,
        )
        self._setup_stop_words()
        self._setup_chat_template()

    def _setup_stop_words(self):
        """设置额外的停止词，子类可以重写"""

    def _create_detector(
        self, request: ChatCompletionRequest
    ) -> Optional[BaseFormatDetector]:
        """创建Tools解析器，子类可选实现"""
        return None

    def _create_reasoning_parser(
        self, request: ChatCompletionRequest
    ) -> Optional[ReasoningParser]:
        """创建Resoning解析器，子类可选实现"""
        return None

    def _effective_tools(
        self, request: ChatCompletionRequest
    ) -> Optional[List[GPTToolDefinition]]:
        return request.tools

    def _filter_extracted_tool_calls(
        self,
        request: ChatCompletionRequest,
        tool_calls: Optional[List[ToolCall]],
    ) -> Optional[List[ToolCall]]:
        return tool_calls

    def _flush_reasoning_content(
        self,
        reasoning_parser: Optional[ReasoningParser],
    ) -> Tuple[str, str]:
        if not reasoning_parser:
            return "", ""
        flush_fn = getattr(reasoning_parser, "flush_stream", None)
        if not callable(flush_fn):
            return "", ""
        try:
            return flush_fn()
        except Exception as e:
            logging.error(f"推理文本刷新失败: {e}")
            return "", ""

    async def _flush_tool_calls_content(
        self,
        detector: Optional[BaseFormatDetector],
        tools: Optional[List[GPTToolDefinition]],
        text: str,
    ) -> Tuple[Optional[List[ToolCall]], str]:
        if not detector:
            return None, text
        finish_fn = getattr(detector, "finish", None)
        if not tools:
            if callable(finish_fn):
                try:
                    parse_result = (
                        detector.parse_streaming_increment(text, [])
                        if text
                        else StreamingParseResult()
                    )
                    finish_result = finish_fn([])
                    combined = StreamingParseResult(
                        normal_text=(parse_result.normal_text or "")
                        + (finish_result.normal_text or ""),
                        calls=[],
                    )
                    _, remaining = streaming_parse_result_to_tool_calls(combined)
                    return None, remaining
                except Exception as e:
                    logging.error(f"工具调用刷新失败: {e}, 当前文本: {text}")
                    return None, text
            remaining_buf = detector._buffer if getattr(detector, "_buffer", "") else ""
            detector._buffer = ""
            return None, remaining_buf + text

        sglang_tools = rtp_tools_to_sglang_tools(tools)
        try:
            normal_parts: List[str] = []
            calls = []
            if text:
                inc_result = detector.parse_streaming_increment(text, sglang_tools)
                if inc_result.normal_text:
                    normal_parts.append(inc_result.normal_text)
                if inc_result.calls:
                    calls.extend(inc_result.calls)
            if callable(finish_fn):
                finish_result = finish_fn(sglang_tools)
                if finish_result.normal_text:
                    normal_parts.append(finish_result.normal_text)
                if finish_result.calls:
                    calls.extend(finish_result.calls)
            if not normal_parts and not calls:
                return None, ""
            tool_calls, remaining_text = streaming_parse_result_to_tool_calls(
                StreamingParseResult(
                    normal_text="".join(normal_parts),
                    calls=calls,
                )
            )
            return tool_calls or None, remaining_text
        except Exception as e:
            logging.error(f"工具调用刷新失败: {e}, 当前文本: {text}")
            return None, text

    @override
    async def _flush_buffer(
        self,
        buffer_list: List[StreamStatus],
        stop_words_str: List[str],
        is_streaming: bool,
        think_status_list: List[ThinkStatus],
    ):
        has_stream_parsers = is_streaming and any(
            isinstance(buf, ReasoningToolStreamStatus)
            and (buf.detector is not None or buf.reasoning_parser is not None)
            for buf in buffer_list
        )
        if not has_stream_parsers:
            return await super()._flush_buffer(
                buffer_list, stop_words_str, is_streaming, think_status_list
            )

        output_items: List[OutputDelta] = []
        for buffer, think_status in zip(buffer_list, think_status_list):
            if buffer.output is None:
                raise Exception("last output should not be None")
            aux_info = buffer.output.aux_info
            pending_output = buffer.delta_output_string
            buffer.delta_output_string = ""
            if (
                buffer.request.logprobs
                and not pending_output
                and len(buffer.output_ids) > len(buffer.last_output_ids)
            ):
                decoded_string, _ = self._prepare_decoded_string_for_emit(
                    buffer,
                    self.tokenizer.decode(buffer.tokens_to_decode),
                    is_streaming,
                    is_final=True,
                )
                pending_output = decoded_string[
                    len(self.tokenizer.decode(buffer.prev_token_id)) :
                ]
            if not think_status.decision_made:
                pending_output = think_status.think_buffer + pending_output
                think_status.decision_made = True
                think_status.in_think_mode = False
                think_status.think_buffer = ""
                think_status.decision_token_ids = []

            if isinstance(buffer, ReasoningToolStreamStatus) and (
                buffer.detector is not None or buffer.reasoning_parser is not None
            ):
                trunc_pending = truncate_response_with_stop_words(
                    pending_output, stop_words_str, is_streaming
                )
                if len(trunc_pending) < len(pending_output):
                    buffer.finish_reason = FinisheReason.stop
                    if buffer.matched_stop_sequence is None:
                        buffer.matched_stop_sequence = self._match_user_stop_sequence(
                            buffer.request, pending_output, len(trunc_pending)
                        )

                chunk_r, chunk_n = (
                    self._extract_reasoning_content(
                        buffer.reasoning_parser, trunc_pending, is_streaming=True
                    )
                    if trunc_pending
                    else ("", "")
                )
                flush_r, flush_n = self._flush_reasoning_content(
                    buffer.reasoning_parser
                )
                flushed_r = chunk_r + flush_r
                after_reasoning = chunk_n + flush_n

                tool_calls, remaining_after_tools = (
                    await self._flush_tool_calls_content(
                        buffer.detector,
                        self._effective_tools(buffer.request),
                        after_reasoning,
                    )
                )
                tool_calls = self._filter_extracted_tool_calls(
                    buffer.request, tool_calls
                )
                trunc_normal = truncate_response_with_stop_words(
                    remaining_after_tools, stop_words_str, is_streaming
                )
                if len(trunc_normal) < len(remaining_after_tools):
                    buffer.finish_reason = FinisheReason.stop
                    if buffer.matched_stop_sequence is None:
                        buffer.matched_stop_sequence = self._match_user_stop_sequence(
                            buffer.request,
                            remaining_after_tools,
                            len(trunc_normal),
                        )

                self._trim_compact_logprobs(buffer, trunc_normal)
                if tool_calls:
                    buffer.generating_tool_call = True

                has_any_output = bool(flushed_r or tool_calls or trunc_normal)
                if flushed_r or tool_calls:
                    output_val = DeltaMessage(
                        content=trunc_normal or None,
                        tool_calls=tool_calls or None,
                        reasoning_content=flushed_r or None,
                    )
                else:
                    output_val = trunc_normal

                output_items.append(
                    OutputDelta(
                        output_val,
                        (
                            self._take_compact_logprobs(buffer)
                            if buffer.compact_logprobs
                            else (
                                await self._generate_log_probs(buffer, buffer.output)
                                if has_any_output
                                else None
                            )
                        ),
                        aux_info.input_len,
                        aux_info.output_len,
                        aux_info.reuse_len,
                        multimodal_lengths=aux_info.multimodal_lengths,
                    )
                )
                continue

            trunc_string = truncate_response_with_stop_words(
                pending_output, stop_words_str, is_streaming
            )
            self._trim_compact_logprobs(buffer, trunc_string)
            if (
                len(trunc_string) < len(pending_output)
                and buffer.matched_stop_sequence is None
            ):
                buffer.matched_stop_sequence = self._match_user_stop_sequence(
                    buffer.request, pending_output, len(trunc_string)
                )
            output_items.append(
                OutputDelta(
                    trunc_string,
                    (
                        self._take_compact_logprobs(buffer)
                        if buffer.compact_logprobs
                        else (
                            await self._generate_log_probs(buffer, buffer.output)
                            if trunc_string
                            else None
                        )
                    ),
                    aux_info.input_len,
                    aux_info.output_len,
                    aux_info.reuse_len,
                    multimodal_lengths=aux_info.multimodal_lengths,
                )
            )
        return await self._generate_stream_response(output_items, think_status_list)

    @override
    def should_process_think(self, request: ChatCompletionRequest):
        # 避免在父类中也处理Think
        return False

    @override
    async def _create_status_list(
        self, n: int, request: ChatCompletionRequest
    ) -> List[StreamStatus]:
        """创建状态列表"""
        if (request.tools or self.in_think_mode(request)) and not request.logprobs:
            return [
                ReasoningToolStreamStatus(
                    request,
                    self._create_detector(request),
                    self._create_reasoning_parser(request),
                )
                for _ in range(n)
            ]
        else:
            return [StreamStatus(request) for _ in range(n)]

    @override
    def render_chat(self, request: ChatCompletionRequest) -> RenderedInputs:
        """渲染聊天请求"""
        prompt: str = self._build_prompt(request)
        input_ids: List[int] = self.tokenizer.encode(prompt)
        return RenderedInputs(input_ids=input_ids, rendered_prompt=prompt)

    def _build_prompt(self, request: ChatCompletionRequest) -> str:
        """
        构建提示文本
        Args:
            request: 聊天完成请求
        Returns:
            str: 格式化后的提示文本
        """
        context = request.model_dump(exclude_none=True, mode="json")

        # 默认添加生成提示
        context["add_generation_prompt"] = True

        messages = self._preprocess_messages(context["messages"])
        context.update({"messages": messages})

        # 合并chat_template_kwargs
        if request.chat_template_kwargs is not None:
            context.update(request.chat_template_kwargs)

        if (
            request.extra_configs is not None
            and request.extra_configs.chat_template_kwargs is not None
            and isinstance(request.extra_configs.chat_template_kwargs, dict)
        ):
            context.update(request.extra_configs.chat_template_kwargs)

        # 创建Jinja2环境
        env = Environment(
            loader=BaseLoader(),
            trim_blocks=True,
            lstrip_blocks=True,
            extensions=["jinja2.ext.do", "jinja2.ext.loopcontrols"],
        )

        # 允许子类自定义环境
        self._customize_jinja_env(env)

        try:
            template = env.from_string(self.chat_template)
            rendered_prompt = template.render(**context)
            return rendered_prompt
        except Exception as e:
            logging.error(f"构建提示文本失败: {str(e)}")
            raise ValueError(f"Error rendering prompt template: {str(e)}")

    def _preprocess_messages(self, messages: List[dict]) -> List[dict]:
        """
        预处理消息，子类可以重写
        """
        return messages

    def _customize_jinja_env(self, env: Environment) -> None:
        """
        自定义Jinja2环境，子类可以重写此方法来添加自定义过滤器、函数等

        Args:
            env: Jinja2环境对象
            request: 聊天完成请求
            context: 模板渲染上下文
        """

        # 设置默认的tojson过滤器
        # 透传 json.dumps 支持的关键字参数（如 separators / indent / ensure_ascii），
        # Kimi-K2 等模板会调用 `tojson(separators=(',', ':'))`。
        def _tojson(value, **kwargs):
            if isinstance(value, str):
                return value
            kwargs.setdefault("sort_keys", False)
            kwargs.setdefault("ensure_ascii", False)
            return json.dumps(value, **kwargs)

        env.filters["tojson"] = _tojson

    async def _process_single_token_delta(
        self,
        status: StreamStatus,
        delta_text: str,
        output: GenerateOutput,
        stop_words_str: List[str],
        stop_word_slice_list: List[str],
        is_streaming: bool,
    ) -> Optional[OutputDelta]:
        """
        Process a single token's decoded text delta through stop words and detector.

        Returns OutputDelta if content is ready, None if buffering.
        """
        if status.compact_logprobs:
            status.reasoning_logprob_text += delta_text
        delta_text = status.delta_output_string + delta_text
        status.delta_output_string = delta_text

        status.delta_output_string, should_buffer = self._process_stop_words(
            status.delta_output_string,
            stop_words_str,
            stop_word_slice_list,
            is_streaming,
            status,
        )
        if status.compact_logprobs and len(status.delta_output_string) < len(
            delta_text
        ):
            removed = len(delta_text) - len(status.delta_output_string)
            status.reasoning_logprob_text = status.reasoning_logprob_text[:-removed]
            status.reasoning_logprob_stopped = True

        if should_buffer:
            return None

        if not status.delta_output_string and status.finish_reason:
            return None

        if isinstance(status, ReasoningToolStreamStatus) and (
            status.detector or status.reasoning_parser
        ):
            tool_delta = await self._process_reasoning_and_tool_calls(
                status, output, is_streaming
            )
            if tool_delta is not None:
                if status.compact_logprobs:
                    status.reasoning_logprob_ready_text = status.reasoning_logprob_text
                # _process_reasoning_and_tool_calls may include remaining normal text
                # in DeltaMessage.content (streaming mode). Clear delta_output_string
                # to avoid re-prepending already-emitted content in subsequent tokens.
                # In non-streaming mode we intentionally keep delta_output_string so
                # that the final flush can emit the remaining normal content.
                if is_streaming:
                    status.delta_output_string = ""
                return tool_delta

        if status.delta_output_string:
            if status.compact_logprobs:
                status.reasoning_logprob_ready_text = status.reasoning_logprob_text
            delta = OutputDelta(
                output_str=status.delta_output_string,
                logprobs=(
                    None
                    if status.compact_logprobs
                    else await self._generate_log_probs(status, output)
                ),
                input_length=output.aux_info.input_len,
                output_length=output.aux_info.output_len,
                reuse_length=output.aux_info.reuse_len,
            )
            status.delta_output_string = ""
            return delta

        return None

    def _take_reasoning_compact_logprobs(self, status: StreamStatus):
        emitted = copy.copy(status)
        emitted.last_output_ids = status.reasoning_logprob_context_ids
        ready_text = status.reasoning_logprob_ready_text

        def decode_visible(ids):
            text = self.tokenizer.decode(ids)
            # The normalizer can emit the next valid token without an orphan byte's replacement character.
            return text if "\ufffd" in ready_text else text.replace("\ufffd", "")

        self._trim_compact_logprobs(emitted, ready_text, decode=decode_visible)
        positions = set(emitted.pending_logprob_positions)
        if positions:
            context_ids = status.output_ids[: max(positions) + 1]
            consumed_text = len(decode_visible(context_ids)) - len(
                decode_visible(status.reasoning_logprob_context_ids)
            )
            status.reasoning_logprob_text = status.reasoning_logprob_text[
                consumed_text:
            ]
            status.reasoning_logprob_context_ids = context_ids
        status.reasoning_logprob_ready_text = ""
        pending = [
            (position, record)
            for position, record in zip(
                status.pending_logprob_positions, status.pending_logprobs
            )
            if position not in positions and status.finish_reason is None
        ]
        status.pending_logprob_positions = [position for position, _ in pending]
        status.pending_logprobs = [record for _, record in pending]
        return self._take_compact_logprobs(emitted)

    def _merge_deltas(self, deltas: List[OutputDelta]) -> Optional[OutputDelta]:
        """
        Merge multiple OutputDeltas into a single delta.

        Combines tool calls, normal text, and reasoning content from multiple token deltas.
        """
        if not deltas:
            return None

        merged = deltas[0]
        if len(deltas) == 1:
            return merged

        for delta in deltas[1:]:
            self._merge_output_str(merged, delta)
            if delta.logprobs is not None:
                merged.logprobs = delta.logprobs if merged.logprobs is None else (merged.logprobs_list() or []) + (delta.logprobs_list() or [])

        return merged

    def _merge_output_str(self, merged: OutputDelta, delta: OutputDelta) -> None:
        """Merge output_str from delta into merged (mutates merged in place)."""
        merged_str = merged.output_str
        delta_str = delta.output_str

        if isinstance(merged_str, DeltaMessage) and isinstance(delta_str, DeltaMessage):
            self._merge_delta_messages(merged_str, delta_str)
        elif isinstance(merged_str, str) and isinstance(delta_str, str):
            # Type checker: both are strings here
            merged.output_str = merged_str + delta_str
        elif isinstance(merged_str, str) and isinstance(delta_str, DeltaMessage):
            merged.output_str = DeltaMessage(
                content=merged_str + (delta_str.content or ""),
                tool_calls=delta_str.tool_calls,
                reasoning_content=delta_str.reasoning_content,
            )
        elif isinstance(merged_str, DeltaMessage) and isinstance(delta_str, str):
            merged_str.content = (merged_str.content or "") + delta_str

    def _merge_delta_messages(self, merged: DeltaMessage, delta: DeltaMessage) -> None:
        """Merge DeltaMessage fields (mutates merged in place)."""
        if delta.content:
            merged.content = (merged.content or "") + delta.content

        if delta.tool_calls:
            if merged.tool_calls:
                for new_tool in delta.tool_calls:
                    existing_tool = next(
                        (t for t in merged.tool_calls if t.index == new_tool.index),
                        None,
                    )
                    if existing_tool:
                        self._merge_tool_calls(existing_tool, new_tool)
                    else:
                        merged.tool_calls.append(new_tool)
            else:
                merged.tool_calls = delta.tool_calls

        if delta.reasoning_content:
            merged.reasoning_content = (
                merged.reasoning_content or ""
            ) + delta.reasoning_content

    def _merge_tool_calls(self, existing: ToolCall, new: ToolCall) -> None:
        """Merge new tool call into existing (mutates existing in place)."""
        if new.id and not existing.id:
            existing.id = new.id
        if new.type and not existing.type:
            existing.type = new.type

        if new.function:
            if not existing.function:
                existing.function = new.function
            else:
                if new.function.name and not existing.function.name:
                    existing.function.name = new.function.name
                if new.function.arguments:
                    existing.function.arguments = (
                        existing.function.arguments or ""
                    ) + new.function.arguments

    @override
    def _should_yield_stream_response(
        self, response: StreamResponseObject, is_final: bool = False
    ) -> bool:
        # EOS may have no text but still carry the requested cached logits or
        # other final tensors. Dropping it leaves callers with an earlier step.
        if is_final or response.extra_outputs is not None:
            return True

        for choice in response.choices:
            if choice.finish_reason is not None or choice.logprobs is not None:
                return True

            delta = choice.delta
            if (
                delta.role is not None
                or delta.function_call is not None
                or delta.tool_calls
                or delta.content
                or delta.reasoning_content
            ):
                return True

        return False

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
        if status.finish_reason != None:
            return await self._create_empty_delta(status.output.aux_info)
        self._update_status_output(
            status,
            output,
            functools.partial(self._check_finish_reason, max_new_tokens=max_new_tokens),
            self._remove_stop_word_ids,
        )

        # NOTE: With multi-token stop words (e.g., tokenized from extra_stop_words),
        # `_remove_stop_word_ids()` may truncate `status.output_ids` to an earlier position
        # once a stop-word sequence completes. If we have already advanced `last_output_ids`
        # past a buffered stop-word prefix, `output_ids` can become shorter than
        # `last_output_ids`. In this case we must:
        # 1) realign `last_output_ids` to the truncated output,
        # 2) drop any buffered stop-word prefix from `delta_output_string`,
        # otherwise `_flush_buffer()` may leak partial stop words.
        if len(status.output_ids) < len(status.last_output_ids):
            status.finish_reason = FinisheReason.stop
            status.last_output_ids = status.output_ids
            if stop_word_slice_list and status.delta_output_string:
                longest_suffix = ""
                for slice_candidate in stop_word_slice_list:
                    if not slice_candidate:
                        continue
                    if status.delta_output_string.endswith(slice_candidate) and len(
                        slice_candidate
                    ) > len(longest_suffix):
                        longest_suffix = slice_candidate
                if longest_suffix:
                    status.delta_output_string = status.delta_output_string[
                        : -len(longest_suffix)
                    ]
                    if status.compact_logprobs:
                        status.reasoning_logprob_text = status.reasoning_logprob_text[
                            : -len(longest_suffix)
                        ]
            flushed = await self._process_single_token_delta(
                status,
                "",
                output,
                stop_words_str,
                stop_word_slice_list,
                is_streaming,
            )
            if status.compact_logprobs:
                logprobs = self._take_reasoning_compact_logprobs(status)
                if flushed is not None:
                    flushed.logprobs = logprobs
            if flushed is not None:
                return flushed
            status.delta_output_string = ""
            return await self._create_empty_delta(output.aux_info)

        # Extract new token IDs from this iteration
        new_token_ids = status.output_ids[len(status.last_output_ids) :]
        normalizer = TokenNormalizer(self.tokenizer)

        collected_deltas, normalizer_yielded = await self._process_normalized_tokens(
            normalizer,
            status,
            new_token_ids,
            output,
            stop_words_str,
            stop_word_slice_list,
            is_streaming,
        )
        if status.compact_logprobs:
            logprobs = self._take_reasoning_compact_logprobs(status)
            if collected_deltas:
                collected_deltas[-1].logprobs = logprobs

        # Update last_output_ids based on what the NORMALIZER yielded, not what we emitted.
        # If normalizer yielded content but detector buffered it (collected_deltas empty),
        # we still consumed the tokens and should update.
        # If normalizer didn't yield anything (buffered for \uFFFD resolution),
        # don't update so next iteration has full context for sliding window.
        if normalizer_yielded and new_token_ids:
            status.last_token_length = len(new_token_ids) if is_streaming else min(len(new_token_ids), _MAX_UTF8_WINDOW)
            status.last_output_ids = status.output_ids
            status.last_token_length = expand_prev_window(
                self.tokenizer, status.last_output_ids, status.last_token_length
            )

        if collected_deltas:
            merged_delta = self._merge_deltas(collected_deltas)
            return merged_delta or await self._create_empty_delta(output.aux_info)

        return await self._create_empty_delta(output.aux_info)

    async def _process_normalized_tokens(
        self,
        normalizer: TokenNormalizer,
        status: StreamStatus,
        new_token_ids: List[int],
        output: GenerateOutput,
        stop_words_str: List[str],
        stop_word_slice_list: List[str],
        is_streaming: bool,
    ) -> Tuple[List[OutputDelta], bool]:
        """Normalize tokens and feed them through the detector pipeline.

        Returns:
            (collected_deltas, normalizer_yielded): the output deltas and whether
            the normalizer emitted any text (used to decide state advancement).
        """
        normalizer_yielded = False

        if status.request.logprobs and not status.compact_logprobs and any(stop_words_str):
            prev = self.tokenizer.decode(status.prev_token_id)
            dec = self.tokenizer.decode(status.prev_token_id + new_token_ids)
            terminal = status.finish_reason is not None or bool(output.finished)
            incomplete = dec.endswith("\ufffd")
            if incomplete and is_streaming and not terminal:
                return [], False
            dec = dec.rstrip("\ufffd") if incomplete else dec
            pending = status.delta_output_string
            raw_text = pending + dec[len(prev) :]
            text, should_buffer = self._process_stop_words(raw_text, stop_words_str, stop_word_slice_list, is_streaming and not terminal, status)
            if should_buffer:
                status.delta_output_string = text
                return [], bool(new_token_ids)
            if len(text) < len(raw_text) or incomplete:
                self._rewind_output_ids_to_visible(status, [], 0, len(self.tokenizer.decode(status.last_output_ids)) - len(pending) + len(text))
            status.delta_output_string = ""
            if not text:
                return [], False
            delta = await self._process_single_token_delta(status, text, output, [], [], is_streaming=is_streaming)
            return ([delta] if delta is not None else []), True

        if is_streaming:
            collected_deltas = []
            for delta_text in normalizer.normalize_tokens(
                status.prev_token_id, new_token_ids
            ):
                normalizer_yielded = True
                token_delta = await self._process_single_token_delta(
                    status,
                    delta_text,
                    output,
                    stop_words_str,
                    stop_word_slice_list,
                    is_streaming=True,
                )
                if token_delta is not None:
                    collected_deltas.append(token_delta)
                if status.compact_logprobs and status.reasoning_logprob_stopped:
                    break
            return collected_deltas, normalizer_yielded

        # Non-streaming: decode all tokens cleanly in O(N) without O(N^2) prefix slicing
        all_text = normalizer.normalize_tokens_joined(
            status.prev_token_id, new_token_ids
        )
        if not all_text:
            return [], False

        complete_delta = await self._process_single_token_delta(
            status,
            all_text,
            output,
            stop_words_str,
            stop_word_slice_list,
            is_streaming=False,
        )
        return ([complete_delta] if complete_delta is not None else []), True

    async def _process_reasoning_and_tool_calls(
        self,
        status: ReasoningToolStreamStatus,
        output: GenerateOutput,
        is_streaming: bool,
    ) -> Optional[OutputDelta]:
        """
        Process reasoning text and tool calls from delta_output_string.

        Extracts reasoning content and tool calls, updates status.delta_output_string
        with remaining text, and returns OutputDelta if anything was parsed.

        Returns None if no reasoning/tool content found (caller uses default logic).
        """
        reasoning_text, remaining_after_reasoning = self._extract_reasoning_content(
            status.reasoning_parser, status.delta_output_string, is_streaming
        )

        tool_calls, remaining_after_tools = await self._extract_tool_calls_content(
            status.detector,
            self._effective_tools(status.request),
            remaining_after_reasoning,
            is_streaming,
        )

        status.delta_output_string = remaining_after_tools

        has_reasoning = bool(reasoning_text)
        has_tool_calls = tool_calls and len(tool_calls) > 0

        if not has_reasoning and not has_tool_calls:
            return None

        if has_tool_calls:
            status.generating_tool_call = True

        remaining_content = (
            remaining_after_tools if is_streaming and remaining_after_tools else None
        )

        return OutputDelta(
            output_str=DeltaMessage(
                content=remaining_content,
                tool_calls=tool_calls if has_tool_calls else None,
                reasoning_content=reasoning_text if has_reasoning else None,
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

    def _extract_reasoning_content(
        self,
        reasoning_parser: Optional[ReasoningParser],
        text: str,
        is_streaming: bool,
    ) -> Tuple[str, str]:
        """
        Extract reasoning content from text.

        Returns (reasoning_text, remaining_text).
        """
        if not reasoning_parser:
            return "", text

        try:
            if is_streaming:
                return reasoning_parser.parse_stream_chunk(text)
            else:
                return reasoning_parser.parse_non_stream(text)
        except Exception as e:
            logging.error(f"推理文本解析失败: {e}")
            return "", text

    async def _extract_tool_calls_content(
        self,
        detector: Optional[BaseFormatDetector],
        tools: Optional[List[GPTToolDefinition]],
        text: str,
        is_streaming: bool,
    ) -> tuple[Optional[List[ToolCall]], str]:
        """
        Extract tool calls from text.

        Returns (tool_calls, remaining_text).
        """
        if not detector or not tools:
            return None, text

        # 转换工具格式
        sglang_tools = rtp_tools_to_sglang_tools(tools)

        try:
            if is_streaming:
                parse_result = detector.parse_streaming_increment(text, sglang_tools)
            else:
                cleaned_text = self._clean_stop_words(text)
                parse_result = detector.detect_and_parse(cleaned_text, sglang_tools)

            tool_calls, remaining_text = streaming_parse_result_to_tool_calls(
                parse_result
            )

            if not is_streaming:
                for i, tool_call in enumerate(tool_calls):
                    tool_call.index = i

            return tool_calls, remaining_text
        except Exception as e:
            logging.error(f"工具调用解析失败: {e}, 当前文本: {text}")
            return None, text

    def _clean_stop_words(self, text: str) -> str:
        """Clean stop words from text (default: no cleaning)."""
        return text
