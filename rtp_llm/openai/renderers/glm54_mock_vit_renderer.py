import copy
import json
import re
from uuid import uuid4

from jinja2 import Environment
from typing_extensions import override

from rtp_llm.multimodal.glm54_mock_vit_input import (
    GLM54_MOCK_IMAGE_TOKEN,
    UNSUPPORTED_IMAGE_OPTIONS,
    reject_image_option,
    validate_image_url,
    validate_pixel_bounds,
)
from rtp_llm.multimodal.mm_error_messages import MMErr, raise_mm
from rtp_llm.openai.api_datatype import (
    ChatCompletionRequest,
    ContentPart,
    ContentPartTypeEnum,
    MMPreprocessConfigPart,
)
from rtp_llm.openai.renderer_factory_register import register_renderer
from rtp_llm.openai.renderers.chatglm45_renderer import ChatGlm45Renderer
from rtp_llm.openai.renderers.custom_renderer import (
    RenderedInputs,
    StreamStatus,
    ThinkStatus,
)
from rtp_llm.openai.renderers.reasoning_tool_base_renderer import (
    ReasoningToolStreamStatus,
)
from rtp_llm.openai.renderers.sglang_helpers.reasoning_parser import ReasoningParser
from rtp_llm.ops import MMPreprocessConfig
from rtp_llm.utils.base_model_datatypes import MMUrlType


class _Glm54DirectAnswerParser(ReasoningParser):
    """Parse the first reasoning block and discard orphaned closing markers."""

    _OPEN = "<think>"
    _CLOSE = "</think>"
    _TOOL_OPEN = "<tool_call>"
    _TOOL_CLOSE = "</tool_call>"

    def __init__(self, preserve_tool_calls: bool = False):
        super().__init__(model_type="glm45")
        self._preserve_tool_calls = preserve_tool_calls
        tool_markers = (
            (self._TOOL_OPEN, self._TOOL_CLOSE) if preserve_tool_calls else ()
        )
        markers = (self._OPEN, self._CLOSE) + tool_markers
        self._markers = re.compile("|".join(map(re.escape, markers)))
        self._marker_prefixes = {
            marker[:end] for marker in markers for end in range(1, len(marker))
        }
        self._tool_marker_prefixes = tuple(
            marker[:end] for marker in tool_markers for end in range(1, len(marker))
        )
        self._max_marker_prefix = max(map(len, markers)) - 1
        self._visible_tail = ""
        self._pending_marker = ""
        self._leading_space = ""
        self._at_start = True
        self._saw_reasoning = False
        self._in_reasoning = False
        self.in_tool_call = False
        self._reasoning_text_started = False
        self._literal_depth = 0

    def _emit_text(self, text: str, reasoning: list[str], content: list[str]) -> None:
        if self._in_reasoning:
            if not self._reasoning_text_started and text.strip():
                self._reasoning_text_started = True
            reasoning.append(text)
            return
        if self._at_start:
            body = text.lstrip()
            self._leading_space += text[: len(text) - len(body)]
            if not body:
                return
            content.append(self._leading_space)
            self._leading_space = ""
            self._at_start = False
            text = body
        if self._preserve_tool_calls:
            span = self._max_marker_prefix
            self._visible_tail = (self._visible_tail + text[-span:])[-span:]
        content.append(text)

    def parse_non_stream(self, full_text: str) -> tuple[str, str]:
        parser = type(self)(preserve_tool_calls=self._preserve_tool_calls)
        reasoning, content = parser.parse_stream_chunk(full_text)
        tail_reasoning, tail_content = parser.finish_stream()
        return reasoning + tail_reasoning, content + tail_content

    def parse_stream_chunk(self, chunk_text: str) -> tuple[str, str]:
        text = self._pending_marker + chunk_text
        self._pending_marker = ""
        # A token delta can end in part of a marker, even after visible text.
        for size in range(min(len(text), self._max_marker_prefix), 0, -1):
            suffix = text[-size:]
            if suffix in self._marker_prefixes:
                self._pending_marker = suffix
                text = text[:-size]
                break

        # Interpret markers only in the original text. Output text next to a
        # discarded marker can happen to spell a tag and must stay literal.
        reasoning, content = [], []
        offset = 0
        for match in self._markers.finditer(text):
            self._emit_text(text[offset : match.start()], reasoning, content)
            marker = match[0]
            if self.in_tool_call or (
                marker == self._TOOL_OPEN and not self._in_reasoning
            ):
                # GLM's tool detector consumes the original delimiter and values.
                self.in_tool_call = marker != self._TOOL_CLOSE
                self._emit_text(marker, reasoning, content)
            elif marker == self._OPEN:
                if not self._saw_reasoning:
                    self._saw_reasoning = True
                    self._in_reasoning = True
                    self._at_start = False
                    self._leading_space = ""
                elif self._in_reasoning:
                    # GLM may echo an opening marker before its reasoning text.
                    if self._reasoning_text_started:
                        reasoning.append(marker)
                else:
                    self._emit_text(marker, reasoning, content)
                    self._literal_depth += 1
            elif marker == self._CLOSE:
                # Removing a delimiter after a partial tool marker can create
                # a tool call from visible text on either side.
                keep_marker = self._visible_tail.endswith(self._tool_marker_prefixes)
                if self._in_reasoning:
                    self._in_reasoning = False
                elif self._literal_depth:
                    self._literal_depth -= 1
                    keep_marker = True
                elif self._at_start:
                    self._leading_space = ""
                if keep_marker:
                    self._emit_text(marker, reasoning, content)
            else:
                self._emit_text(marker, reasoning, content)
            offset = match.end()
        self._emit_text(text[offset:], reasoning, content)
        return "".join(reasoning), "".join(content)

    def finish_stream(self) -> tuple[str, str]:
        # EOF makes an incomplete marker ordinary text in its current channel.
        pending = self._leading_space + self._pending_marker
        self._leading_space = ""
        self._pending_marker = ""
        return (pending, "") if self._in_reasoning else ("", pending)


class Glm54MockVitRenderer(ChatGlm45Renderer):
    """Flash-template renderer for the GLM5.4 mock image checkpoint."""

    @override
    def _customize_jinja_env(self, env: Environment) -> None:
        # The GLM-5.3 checkpoint serializes individual tool fields with tojson.
        # Strings must retain JSON quotes and escaping in those fields.
        env.filters["tojson"] = lambda value, **kwargs: json.dumps(
            value, sort_keys=False, ensure_ascii=kwargs.get("ensure_ascii", False)
        )

    @override
    def in_think_mode(self, request: ChatCompletionRequest) -> bool:
        # This checkpoint's template unconditionally opens every generated
        # assistant turn with ``<think>``; it does not consume
        # ``enable_thinking``.  Keep the parser installed even when a caller
        # asks to disable thinking, otherwise the hidden preamble and literal
        # ``</think>`` leak into ``content``.
        return True

    @override
    def _build_prompt(self, request: ChatCompletionRequest) -> str:
        prompt = super()._build_prompt(request)
        if request.disable_thinking() and prompt.endswith("<think>"):
            # GLM-5.3-Flash's checkpoint template always opens the generated
            # assistant turn with <think> and does not consume
            # enable_thinking.  Close only that final generation prefix so an
            # explicit opt-out starts on the direct-answer path.  If a newer
            # checkpoint template already handles the flag, leave it intact.
            prompt += "</think>"
        return prompt

    @override
    def _create_reasoning_parser(
        self, request: ChatCompletionRequest
    ) -> ReasoningParser | None:
        if request.disable_thinking():
            return _Glm54DirectAnswerParser(
                preserve_tool_calls=bool(self._effective_tools(request))
            )
        return super()._create_reasoning_parser(request)

    @override
    async def _flush_buffer(
        self,
        buffer_list: list[StreamStatus],
        stop_words_str: list[str],
        is_streaming: bool,
        think_status_list: list[ThinkStatus],
    ):
        reasoning_tails = {}
        tool_tails = {}
        content_tails = {}
        for index, status in enumerate(buffer_list):
            if not isinstance(status, ReasoningToolStreamStatus) or not isinstance(
                status.reasoning_parser, _Glm54DirectAnswerParser
            ):
                continue
            parser = status.reasoning_parser
            content = status.delta_output_string
            if is_streaming:
                # A partial stop word can hold raw text upstream of the parser.
                pending_output = content
                reasoning, content = parser.parse_stream_chunk(pending_output)
                tail_reasoning, tail_content = parser.finish_stream()
                if reasoning := reasoning + tail_reasoning:
                    reasoning_tails[index] = reasoning
                if pending_output:
                    tool_calls, content = await self._extract_tool_calls_content(
                        status.detector,
                        self._effective_tools(status.request),
                        content + tail_content,
                        is_streaming,
                    )
                    if tool_calls:
                        tool_tails[index] = tool_calls
                        status.generating_tool_call = True
                elif not parser.in_tool_call:
                    # The tool detector owns any unfinished tool call.
                    content += tail_content
            # Stop words were matched against the original text before parsing.
            # Matching them again could stop on text joined by removing a marker.
            content_tails[index] = content
            status.delta_output_string = ""
        response = await super()._flush_buffer(
            buffer_list, stop_words_str, is_streaming, think_status_list
        )
        for choice in response.choices:
            if content := content_tails.get(choice.index):
                choice.delta.content = (choice.delta.content or "") + content
            if reasoning := reasoning_tails.get(choice.index):
                choice.delta.reasoning_content = reasoning + (
                    choice.delta.reasoning_content or ""
                )
            if tool_calls := tool_tails.get(choice.index):
                choice.delta.tool_calls = tool_calls
        return response

    @staticmethod
    def _preprocess_config(
        config: MMPreprocessConfigPart | None,
    ) -> MMPreprocessConfig:
        if config is None:
            return MMPreprocessConfig()
        for name, _ in UNSUPPORTED_IMAGE_OPTIONS:
            if getattr(config, name) not in (None, -1):
                reject_image_option(name)
        if config.crop_positions:
            reject_image_option("crop_positions")

        min_pixels = -1 if config.min_pixels is None else config.min_pixels
        max_pixels = -1 if config.max_pixels is None else config.max_pixels
        validate_pixel_bounds(min_pixels, max_pixels)
        if not -(2**31) <= config.mm_timeout_ms < 2**31:
            raise_mm("mm_timeout_ms must fit in a 32-bit integer")
        return MMPreprocessConfig(
            min_pixels=min_pixels,
            max_pixels=max_pixels,
            mm_timeout_ms=config.mm_timeout_ms or -1,
        )

    @override
    def render_chat(self, request: ChatCompletionRequest) -> RenderedInputs:
        request = copy.deepcopy(request)
        marker_prefix = None
        images_by_marker = {}
        urls = []
        preprocess_configs = []

        for message in request.messages:
            if not isinstance(message.content, list):
                continue
            rewritten = []
            for part in message.content:
                if part.type == ContentPartTypeEnum.image_url:
                    if part.image_url is None:
                        raise_mm(MMErr.URL_INVALID)
                    validate_image_url(part.image_url.url)
                    if marker_prefix is None:
                        marker_prefix = f"__RTPLLM_IMAGE_{uuid4().hex}_"
                    marker = f"{marker_prefix}{len(images_by_marker)}__"
                    images_by_marker[marker] = (
                        part.image_url.url,
                        self._preprocess_config(part.preprocess_config),
                    )
                    rewritten.append(
                        ContentPart(
                            type=ContentPartTypeEnum.text,
                            text=marker + "\n",
                        )
                    )
                elif part.type == ContentPartTypeEnum.text:
                    if part.text is None:
                        raise_mm("Text content requires a text field")
                    rewritten.append(part)
                else:
                    raise_mm(
                        f"GLM5.4 mock ViT does not support {part.type.value} content"
                    )
            message.content = rewritten

        prompt = self._build_prompt(request)
        if GLM54_MOCK_IMAGE_TOKEN in prompt:
            raise_mm("GLM5.4 mock ViT image placeholders are reserved for image inputs")

        def restore_image(match: re.Match[str]) -> str:
            image = images_by_marker.pop(match[0], None)
            if image is None:
                raise_mm("GLM5.4 mock ViT template repeated an image placeholder")
            url, preprocess_config = image
            urls.append(url)
            preprocess_configs.append(preprocess_config)
            return GLM54_MOCK_IMAGE_TOKEN

        # The Flash template can reorder tool results. Use their rendered order
        # to associate the image embeddings with the corresponding placeholders.
        if marker_prefix is not None:
            prompt = re.sub(
                re.escape(marker_prefix) + r"[0-9]+__", restore_image, prompt
            )
        if images_by_marker:
            raise_mm("GLM5.4 mock ViT image placeholders do not match the image inputs")
        return RenderedInputs(
            input_ids=self.tokenizer.encode(prompt),
            input_urls=urls,
            rendered_prompt=prompt,
            input_urls_type=[MMUrlType.IMAGE] * len(urls),
            preprocess_configs=preprocess_configs,
        )


register_renderer("glm5_4_mock_vit", Glm54MockVitRenderer)
