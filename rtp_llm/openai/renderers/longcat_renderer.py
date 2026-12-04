"""OpenAI thinking and tool-call renderer for LongCat-2.5."""

from __future__ import annotations

import ast
import json
import logging
import os
import re
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Tuple

from jinja2 import BaseLoader, Environment
from typing_extensions import override

from rtp_llm.config.exceptions import ExceptionType, FtRuntimeException
from rtp_llm.frontend.tokenizer_factory.tokenizers import BaseTokenizer
from rtp_llm.openai.api_datatype import ChatCompletionRequest, ChatMessage, ContentPartTypeEnum
from rtp_llm.openai.renderer_factory_register import register_renderer
from rtp_llm.openai.renderers.basic_renderer import PromptWithMMInput
from rtp_llm.openai.renderers.custom_renderer import RenderedInputs, RendererParams, StreamStatus
from rtp_llm.openai.renderers.llava_renderer import get_preprocess_config
from rtp_llm.openai.renderers.reasoning_tool_base_renderer import (
    ReasoningToolBaseRenderer,
    ReasoningToolStreamStatus,
)
from rtp_llm.openai.renderers.sglang_helpers.entrypoints.openai.protocol import Tool
from rtp_llm.openai.renderers.sglang_helpers.function_call.base_format_detector import (
    BaseFormatDetector,
    _forward_unknown_tools,
)
from rtp_llm.openai.renderers.sglang_helpers.function_call.core_types import (
    StreamingParseResult,
    ToolCallItem,
    _GetInfoFunc,
)
from rtp_llm.openai.renderers.sglang_helpers.function_call.utils import infer_type_from_json_schema
from rtp_llm.openai.renderers.sglang_helpers.reasoning_parser import BaseReasoningFormatDetector, ReasoningParser
from rtp_llm.ops import MMPreprocessConfig
from rtp_llm.utils.base_model_datatypes import MMUrlType

logger = logging.getLogger(__name__)

_EOS_STOP_WORD = "</longcat_s>"
_THINK_START, _THINK_END = "<longcat_think>", "</longcat_think>"
_TOOL_START, _TOOL_END = "<longcat_tool_call>", "</longcat_tool_call>"
_ARG_KEY_START, _ARG_KEY_END = "<longcat_arg_key>", "</longcat_arg_key>"
_ARG_VALUE_START, _ARG_VALUE_END = "<longcat_arg_value>", "</longcat_arg_value>"
_IMG_PLACEHOLDER = "<longcat_img_start><longcat_img_end>"
_VIDEO_PLACEHOLDER = "<longcat_video_start><longcat_video_end>"


class _XmlStreamState(str, Enum):
    INIT = "INIT"
    BETWEEN = "BETWEEN"
    IN_KEY = "IN_KEY"
    WAITING_VALUE = "WAITING_VALUE"
    IN_VALUE = "IN_VALUE"


def _longest_suffix_prefix_len(buf: str, tag: str) -> int:
    """Return length of longest non-empty suffix of ``buf`` matching a prefix of ``tag``."""
    max_len = min(len(buf), len(tag) - 1)
    for k in range(max_len, 0, -1):
        if buf.endswith(tag[:k]):
            return k
    return 0


class LongCatReasoningDetector(BaseReasoningFormatDetector):
    """Reasoning format detector for LongCat ``<longcat_think>...</longcat_think>``."""

    def __init__(self, stream_reasoning: bool = True, force_reasoning: bool = False):
        super().__init__(_THINK_START, _THINK_END, force_reasoning=force_reasoning, stream_reasoning=stream_reasoning)


class LongCatReasoningParser(ReasoningParser):
    """``ReasoningParser`` adapter using ``LongCatReasoningDetector``."""

    def __init__(self, stream_reasoning: bool = True, force_reasoning: bool = False):
        self.detector = LongCatReasoningDetector(stream_reasoning=stream_reasoning, force_reasoning=force_reasoning)


def _get_argument_type(func_name: str, arg_key: str, defined_tools: List[Tool]) -> Optional[str]:
    for tool in defined_tools:
        if tool.function.name != func_name:
            continue
        params = tool.function.parameters
        if type(params) is not dict or "properties" not in params:
            return None
        props = params["properties"]
        if type(props) is not dict or arg_key not in props:
            return None
        spec = props[arg_key]
        return infer_type_from_json_schema(spec) if type(spec) is dict else None
    return None


def _convert_to_number(value: str) -> Any:
    try:
        return float(value) if ("." in value or "e" in value.lower()) else int(value)
    except (ValueError, AttributeError):
        return value


_MAX_LITERAL_LEN = 8192
_MAX_LITERAL_DEPTH = 64


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Unsupported JSON constant: {token!r}")


def _exceeds_bracket_depth(raw_value: str, max_depth: int) -> bool:
    depth = 0
    quote: Optional[str] = None
    escaped = False
    for ch in raw_value:
        if quote is not None:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == quote:
                quote = None
            continue
        if ch in ('"', "'"):
            quote = ch
        elif ch in ("(", "[", "{"):
            depth += 1
            if depth > max_depth:
                return True
        elif ch in (")", "]", "}") and depth > 0:
            depth -= 1
    return False


def _safe_literal_eval(raw_value: str) -> Tuple[Any, bool]:
    if len(raw_value) > _MAX_LITERAL_LEN or _exceeds_bracket_depth(raw_value, _MAX_LITERAL_DEPTH):
        return raw_value, False
    try:
        parsed = ast.literal_eval(raw_value)
    except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
        return raw_value, False
    try:
        json.dumps(parsed, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError):
        return raw_value, False
    return parsed, True


def _parse_xml_argument_value(raw_value: str, arg_type: Optional[str] = None) -> Tuple[Any, bool]:
    if arg_type == "string":
        if len(raw_value) >= 2 and raw_value.startswith('"') and raw_value.endswith('"'):
            try:
                parsed = json.loads(raw_value, parse_constant=_reject_json_constant)
                if type(parsed) is str:
                    return parsed, True
            except (json.JSONDecodeError, ValueError):
                pass
        return raw_value, True
    for loader in (
        lambda s: json.loads(s, parse_constant=_reject_json_constant),
        lambda s: json.loads(
            json.loads('{"tmp": "' + s + '"}', parse_constant=_reject_json_constant)["tmp"],
            parse_constant=_reject_json_constant,
        ),
    ):
        try:
            parsed = loader(raw_value)
            if arg_type in ("number", "integer") and type(parsed) is str:
                parsed = _convert_to_number(parsed)
            json.dumps(parsed, ensure_ascii=False, allow_nan=False)
            return parsed, True
        except (json.JSONDecodeError, ValueError, TypeError, KeyError, RecursionError):
            pass
    return _safe_literal_eval(raw_value)


class LongCatToolDetector(BaseFormatDetector):
    """Streaming and non-streaming detector for LongCat XML tool calls."""

    def __init__(self) -> None:
        super().__init__()
        self._tool_indices: Optional[Dict[str, int]] = None
        self.bot_token, self.eot_token = _TOOL_START, _TOOL_END
        self.arg_key_start, self.arg_key_end = _ARG_KEY_START, _ARG_KEY_END
        self.arg_value_start, self.arg_value_end = _ARG_VALUE_START, _ARG_VALUE_END
        self.func_call_regex = re.compile(re.escape(self.bot_token) + r".*?" + re.escape(self.eot_token), re.DOTALL)
        self.func_detail_regex = re.compile(
            re.escape(self.bot_token) + r"(.*?)(" + re.escape(self.arg_key_start) + r".*?)?" + re.escape(self.eot_token),
            re.DOTALL,
        )
        self.func_arg_regex = re.compile(
            re.escape(self.arg_key_start) + r"(.*?)" + re.escape(self.arg_key_end) + r"(?:\\n|\s)*"
            + re.escape(self.arg_value_start) + r"(.*?)" + re.escape(self.arg_value_end),
            re.DOTALL,
        )
        self.partial_call_regex = re.compile(
            re.escape(self.bot_token) + r"(.*?)(?:(<longcat_arg_key.*?))?(?:(" + re.escape(self.eot_token) + r")|$)",
            re.DOTALL,
        )
        self._last_arguments = ""
        self._streamed_raw_length = 0
        self._reset_streaming_state()

    def _reset_streaming_state(self) -> None:
        self._stream_state = _XmlStreamState.INIT
        self._current_key = ""
        self._current_value = ""
        self._xml_tag_buffer = ""
        self._is_first_param = True
        self._value_started = False
        self._cached_value_type: Optional[str] = None
        self._tool_call_completed = False
        self._sent_empty_object = False

    def has_tool_call(self, text: str) -> bool:
        return self.bot_token in text

    def _parse_argument_pairs(self, pairs: List[Tuple[str, str]], func_name: str, tools: List[Tool]) -> Dict[str, Any]:
        arguments: Dict[str, Any] = {}
        for arg_key, arg_value in pairs:
            arg_key, arg_value = arg_key.strip(), arg_value.strip()
            arg_type = _get_argument_type(func_name, arg_key, tools)
            parsed_value, is_good = _parse_xml_argument_value(arg_value, arg_type)
            if arg_type == "string":
                if type(parsed_value) is str:
                    arguments[arg_key] = parsed_value
                elif type(parsed_value) in (dict, list):
                    arguments[arg_key] = json.dumps(parsed_value, ensure_ascii=False)
                else:
                    arguments[arg_key] = str(parsed_value)
            else:
                arguments[arg_key] = parsed_value if is_good else arg_value
        return arguments

    @override
    def detect_and_parse(self, text: str, tools: List[Tool]) -> StreamingParseResult:
        if self.bot_token not in text:
            return StreamingParseResult(normal_text=text, calls=[])
        normal_parts: List[str] = []
        last_end = 0
        matches = list(self.func_call_regex.finditer(text))
        for match in matches:
            if match.start() > last_end:
                normal_parts.append(text[last_end : match.start()])
            last_end = match.end()
        if last_end < len(text):
            normal_parts.append(text[last_end:])
        normal_text = "".join(normal_parts).strip()
        calls: List[ToolCallItem] = []
        try:
            for match in matches:
                detail = self.func_detail_regex.search(match.group(0))
                if detail is None:
                    continue
                func_name = (detail.group(1) or "").strip().removesuffix("\n")
                func_args = detail.group(2) or ""
                arguments = self._parse_argument_pairs(self.func_arg_regex.findall(func_args), func_name, tools) if func_args else {}
                calls.extend(self.parse_base_json({"name": func_name, "parameters": arguments}, tools, start_index=len(calls)))
            return StreamingParseResult(normal_text=normal_text, calls=calls)
        except Exception as exc:
            logger.error(f"Error in LongCatToolDetector.detect_and_parse: {exc}")
            return StreamingParseResult(normal_text=text)

    def _format_value_complete(self, value: str, value_type: str) -> str:
        if value_type == "string":
            return json.dumps(value, ensure_ascii=False)
        if value_type in ("number", "integer"):
            num = _convert_to_number(value.strip() if value else "")
            if type(num) in (int, float):
                return str(num)
            return json.dumps(str(value) if value else "", ensure_ascii=False)
        raw_s = value.strip() if value else ""
        if not raw_s:
            return json.dumps("", ensure_ascii=False)
        parsed_val, is_good = _parse_xml_argument_value(raw_s, value_type)
        return json.dumps(parsed_val if is_good else raw_s, ensure_ascii=False, allow_nan=False)

    def _process_xml_to_json_streaming(self, raw_increment: str, func_name: str, tools: List[Tool]) -> str:
        json_output = ""
        key_end_len, val_end_len = len(self.arg_key_end), len(self.arg_value_end)
        for char in raw_increment:
            self._xml_tag_buffer += char
            if self._stream_state in (_XmlStreamState.INIT, _XmlStreamState.BETWEEN):
                if self._xml_tag_buffer.endswith(self.arg_key_start):
                    self._stream_state = _XmlStreamState.IN_KEY
                    self._current_key = ""
                    self._xml_tag_buffer = ""
                    json_output += "{" if self._is_first_param else ", "
                    self._is_first_param = False
            elif self._stream_state == _XmlStreamState.IN_KEY:
                if self._xml_tag_buffer.endswith(self.arg_key_end):
                    self._current_key = self._xml_tag_buffer[:-key_end_len].strip()
                    self._xml_tag_buffer = ""
                    self._stream_state = _XmlStreamState.WAITING_VALUE
                    json_output += json.dumps(self._current_key, ensure_ascii=False) + ": "
            elif self._stream_state == _XmlStreamState.WAITING_VALUE:
                if self._xml_tag_buffer.endswith(self.arg_value_start):
                    self._stream_state = _XmlStreamState.IN_VALUE
                    self._current_value = ""
                    self._xml_tag_buffer = ""
                    self._value_started = False
                    self._cached_value_type = _get_argument_type(func_name, self._current_key, tools)
            elif self._stream_state == _XmlStreamState.IN_VALUE:
                if self._xml_tag_buffer.endswith(self.arg_value_end):
                    final_value = self._xml_tag_buffer[:-val_end_len]
                    self._current_value += final_value
                    value_type = self._cached_value_type
                    if value_type is None:
                        raw_s = self._current_value.strip()
                        parsed_val, is_good = _parse_xml_argument_value(raw_s, None)
                        json_output += json.dumps(
                            parsed_val if is_good else raw_s, ensure_ascii=False, allow_nan=False
                        )
                    elif self._value_started:
                        if final_value:
                            json_output += json.dumps(final_value, ensure_ascii=False)[1:-1] if value_type == "string" else final_value
                        if value_type == "string":
                            json_output += '"'
                    else:
                        json_output += self._format_value_complete(self._current_value, value_type)
                    self._xml_tag_buffer = ""
                    self._stream_state = _XmlStreamState.BETWEEN
                    self._current_value = ""
                    self._value_started = False
                    self._cached_value_type = None
                elif not (len(self._xml_tag_buffer) <= val_end_len and self.arg_value_end.startswith(self._xml_tag_buffer)):
                    keep = _longest_suffix_prefix_len(self._xml_tag_buffer, self.arg_value_end)
                    emit_len = len(self._xml_tag_buffer) - keep
                    content = self._xml_tag_buffer[:emit_len]
                    self._xml_tag_buffer = self._xml_tag_buffer[emit_len:]
                    value_type = self._cached_value_type
                    if value_type is None or value_type != "string":
                        if content:
                            self._current_value += content
                    else:
                        if not self._value_started:
                            json_output += '"'
                            self._value_started = True
                        if content:
                            json_output += json.dumps(content, ensure_ascii=False)[1:-1]
                            self._current_value += content
        return json_output

    def _finalize_tool_call(
        self, func_name: str, func_args_raw: str, tools: List[Tool], match_end_pos: int, current_text: str
    ) -> List[ToolCallItem]:
        calls: List[ToolCallItem] = []
        suffix = (
            "{}"
            if (self._is_first_param and not self._sent_empty_object)
            else ("}" if not self._sent_empty_object else "")
        )
        if suffix:
            calls.append(ToolCallItem(tool_index=self.current_tool_id, name=None, parameters=suffix))
            self._last_arguments += suffix
            self.streamed_args_for_tool[self.current_tool_id] += suffix
            self._sent_empty_object = True
        if func_args_raw:
            try:
                pairs = self.func_arg_regex.findall(func_args_raw)
                if pairs:
                    self.prev_tool_call_arr[self.current_tool_id]["arguments"] = self._parse_argument_pairs(pairs, func_name, tools)
            except Exception as exc:
                logger.debug(f"Failed to finalize LongCat tool arguments: {exc}")
        self._buffer = current_text[match_end_pos:]
        self._tool_call_completed = True
        self.current_tool_id += 1
        self._last_arguments = ""
        self.current_tool_name_sent = False
        self._streamed_raw_length = 0
        self._reset_streaming_state()
        return calls

    @override
    def parse_streaming_increment(self, new_text: str, tools: List[Tool]) -> StreamingParseResult:
        if self._discarding_unknown_tool:
            self._buffer += new_text
            eot_pos = self._buffer.find(self.eot_token)
            if eot_pos == -1:
                return StreamingParseResult()
            remaining = self._buffer[eot_pos + len(self.eot_token) :]
            self._buffer, self._discarding_unknown_tool = "", False
            return self.parse_streaming_increment(remaining, tools) if remaining else StreamingParseResult()

        self._buffer += new_text
        if self._tool_indices is None:
            self._tool_indices = self._get_tool_indices(tools)

        normal_parts: List[str] = []
        all_calls: List[ToolCallItem] = []

        while self._buffer:
            current_text = self._buffer
            first_bot = current_text.find(self.bot_token)
            if first_bot == -1:
                partial_len = self._ends_with_partial_token(current_text, self.bot_token)
                if partial_len == 0:
                    out_text = current_text.replace(self.eot_token, "")
                    self._buffer = ""
                    if self.current_tool_id > 0:
                        out_text = out_text.lstrip()
                    if out_text:
                        normal_parts.append(out_text)
                elif len(current_text) > partial_len:
                    normal_parts.append(current_text[:-partial_len])
                    self._buffer = current_text[-partial_len:]
                break

            if first_bot > 0:
                normal_parts.append(current_text[:first_bot])
                current_text = self._buffer = current_text[first_bot:]

            partial_match = self.partial_call_regex.search(current_text)
            if not partial_match:
                break

            func_name = (partial_match.group(1) or "").strip().removesuffix("\n")
            func_args_raw = partial_match.group(2) or ""
            is_tool_end = partial_match.group(3) or ""
            is_func_name_complete = ("<longcat_arg_key" in current_text) or (is_tool_end == self.eot_token)

            if is_func_name_complete and func_name and (func_name not in self._tool_indices and not _forward_unknown_tools()):
                logger.warning(f"Model attempted to call undefined function: {func_name}")
                self._discarding_unknown_tool = True
                self.current_tool_name_sent = False
                self._streamed_raw_length = 0
                self._reset_streaming_state()
                eot_pos = current_text.find(self.eot_token)
                if eot_pos == -1:
                    break
                self._buffer = current_text[eot_pos + len(self.eot_token) :]
                self._discarding_unknown_tool = False
                continue

            if self.current_tool_id == -1:
                self.current_tool_id, self.prev_tool_call_arr, self.streamed_args_for_tool = 0, [], [""]
                self._streamed_raw_length, self.current_tool_name_sent = 0, False
                self._reset_streaming_state()

            while len(self.prev_tool_call_arr) <= self.current_tool_id:
                self.prev_tool_call_arr.append({})
            while len(self.streamed_args_for_tool) <= self.current_tool_id:
                self.streamed_args_for_tool.append("")

            if not self.current_tool_name_sent:
                if not is_func_name_complete or not func_name:
                    break
                self.current_tool_name_sent = True
                self._streamed_raw_length = 0
                self._reset_streaming_state()
                self.prev_tool_call_arr[self.current_tool_id] = {"name": func_name, "arguments": {}}
                all_calls.append(ToolCallItem(tool_index=self.current_tool_id, name=func_name, parameters=""))

            if self.current_tool_name_sent:
                current_raw_len = len(func_args_raw)
                if current_raw_len > self._streamed_raw_length:
                    json_inc = self._process_xml_to_json_streaming(func_args_raw[self._streamed_raw_length :], func_name, tools)
                    self._streamed_raw_length = current_raw_len
                    if json_inc:
                        self._last_arguments += json_inc
                        self.streamed_args_for_tool[self.current_tool_id] += json_inc
                        all_calls.append(ToolCallItem(tool_index=self.current_tool_id, name=None, parameters=json_inc))
                if is_tool_end == self.eot_token and not self._tool_call_completed:
                    all_calls.extend(self._finalize_tool_call(func_name, func_args_raw, tools, partial_match.end(), current_text))
                    continue
            break

        return StreamingParseResult(normal_text="".join(normal_parts), calls=all_calls)

    def finish(self, tools: List[Tool]) -> StreamingParseResult:
        """Drain residual buffered text outside an open tool call at stream EOF."""
        del tools
        leftover = ""
        if not self._discarding_unknown_tool and self._buffer and self.bot_token not in self._buffer:
            leftover = self._buffer.replace(self.eot_token, "")
            if self.current_tool_id > 0:
                leftover = leftover.lstrip()
        self._buffer = ""
        self._discarding_unknown_tool = False
        return StreamingParseResult(normal_text=leftover)

    def supports_structural_tag(self) -> bool:
        return False

    def structure_info(self) -> _GetInfoFunc:
        raise NotImplementedError()


class LongCatRenderer(ReasoningToolBaseRenderer):
    """OpenAI chat renderer for LongCat-2.5 (thinking, tools, chat templates)."""

    def __init__(self, tokenizer: BaseTokenizer, renderer_params: RendererParams, generate_env_config,
                 render_config=None, ckpt_path=None, misc_config=None, vit_config=None):
        super().__init__(tokenizer, renderer_params, generate_env_config, render_config, ckpt_path, misc_config, vit_config)

    @override
    def _setup_stop_words(self) -> None:
        self.add_extra_stop_words([_EOS_STOP_WORD])

    @override
    def _setup_chat_template(self, template_file_name: str = "chat_template.jinja") -> None:
        try:
            self.chat_template = self.tokenizer.chat_template
        except AttributeError:
            self.chat_template = None
        if not self.chat_template:
            try:
                tokenizer_path = self.tokenizer.path
            except AttributeError:
                tokenizer_path = None
            if tokenizer_path and os.path.exists(tokenizer_path):
                template_path = os.path.join(tokenizer_path, template_file_name)
                if os.path.exists(template_path):
                    with open(template_path, "r") as f:
                        self.chat_template = f.read()

    @override
    def _create_detector(self, request: ChatCompletionRequest) -> Optional[BaseFormatDetector]:
        return LongCatToolDetector() if (request.tools and request.tool_choice != "none") else None

    @override
    def _create_reasoning_parser(self, request: ChatCompletionRequest) -> Optional[ReasoningParser]:
        if not self.in_think_mode(request):
            return None
        force_reasoning = False
        try:
            force_reasoning = self._build_prompt(request).endswith(_THINK_START)
        except Exception as exc:
            logger.error(f"Failed to build prompt in _create_reasoning_parser: {exc}")
        return LongCatReasoningParser(stream_reasoning=True, force_reasoning=force_reasoning)

    @override
    async def _create_status_list(self, n: int, request: ChatCompletionRequest) -> List[StreamStatus]:
        detector = self._create_detector(request)
        reasoning_parser = self._create_reasoning_parser(request)
        if detector is not None or reasoning_parser is not None:
            return [ReasoningToolStreamStatus(request, detector, reasoning_parser) for _ in range(n)]
        return [StreamStatus(request) for _ in range(n)]

    @override
    def _clean_stop_words(self, text: str) -> str:
        return text.replace(_EOS_STOP_WORD, "").strip() if text else text

    @staticmethod
    def _parse_tool_call_arguments(arguments: Any) -> Dict[str, Any]:
        if type(arguments) is dict:
            return arguments
        if type(arguments) is str:
            try:
                parsed = json.loads(arguments)
                if type(parsed) is dict:
                    return parsed
            except json.JSONDecodeError:
                pass
        return {}

    @override
    def _preprocess_messages(self, messages: List[dict]) -> List[dict]:
        processed: List[dict] = []
        for msg in messages:
            item = msg.copy()
            if ("role" in item and item["role"] == "tool") and ("name" not in item or item["name"] is None):
                item["name"] = ""
            if "tool_calls" in item and item["tool_calls"]:
                new_tcs = []
                for tc in item["tool_calls"]:
                    tc_copy = tc.copy()
                    fn = tc_copy["function"] if "function" in tc_copy else None
                    if type(fn) is dict:
                        fn_copy = fn.copy()
                        fn_args = fn_copy["arguments"] if "arguments" in fn_copy else None
                        fn_copy["arguments"] = self._parse_tool_call_arguments(fn_args)
                        tc_copy["function"] = fn_copy
                    new_tcs.append(tc_copy)
                item["tool_calls"] = new_tcs
            processed.append(item)
        return processed

    def _collect_and_rewrite(self, messages: Sequence[ChatMessage]) -> Tuple[List[dict], PromptWithMMInput]:
        urls: List[str] = []
        mm_types: List[MMUrlType] = []
        preprocess_configs: List[MMPreprocessConfig] = []
        rewritten: List[dict] = []
        for msg in messages:
            msg_dict = msg.model_dump(exclude_none=True, mode="json")
            if type(msg.content) is list:
                new_parts: List[dict] = []
                for part in msg.content:
                    if part.type == ContentPartTypeEnum.text:
                        new_parts.append({"type": "text", "text": part.text or ""})
                    elif part.type in (ContentPartTypeEnum.image_url, ContentPartTypeEnum.video_url):
                        is_img = part.type == ContentPartTypeEnum.image_url
                        media = part.image_url if is_img else part.video_url
                        if media is None:
                            raise FtRuntimeException(
                                ExceptionType.INVALID_PARAMS,
                                f"Missing {'image_url' if is_img else 'video_url'} in content part.",
                            )
                        urls.append(media.url)
                        mm_types.append(MMUrlType.IMAGE if is_img else MMUrlType.VIDEO)
                        preprocess_configs.append(get_preprocess_config(part.preprocess_config) if part.preprocess_config is not None else MMPreprocessConfig())
                        key = "image_url" if is_img else "video_url"
                        new_parts.append({"type": key, key: {"url": ""}})
                    else:
                        new_parts.append({"type": part.type.value})
                msg_dict["content"] = new_parts
            rewritten.append(msg_dict)
        return rewritten, PromptWithMMInput(prompt="", urls=urls, mm_types=mm_types, preprocess_configs=preprocess_configs)

    @staticmethod
    def _flatten_fallback_content(content: Any) -> str:
        if content is None:
            return ""
        if type(content) is str:
            return content
        if type(content) is not list:
            return str(content)
        chunks: List[str] = []
        for part in content:
            if type(part) is str:
                chunks.append(part)
            elif type(part) is dict:
                ptype = part["type"] if "type" in part else None
                if ptype == "text":
                    chunks.append((part["text"] if "text" in part else "") or "")
                elif ptype == "image_url" or "image_url" in part:
                    chunks.append(_IMG_PLACEHOLDER)
                elif ptype == "video_url" or "video_url" in part:
                    chunks.append(_VIDEO_PLACEHOLDER)
        return "".join(chunks)

    def _render_fallback_prompt(self, context: Dict[str, Any]) -> str:
        """Fallback prompt formatter when tokenizer lacks a Jinja ``chat_template``."""
        def _opt(mapping: dict, key: str, default=None):
            return mapping[key] if key in mapping else default

        parts: List[str] = []
        tools = _opt(context, "tools") or []
        if tools and _opt(context, "tool_choice", "auto") != "none":
            parts.append("<longcat_tool_declare>\n# Tools\nYou have access to the following tools:\n\n")
            seen_types: List[str] = []
            for tool in tools:
                ttype = _opt(tool, "type", "function")
                if ttype not in seen_types:
                    seen_types.append(ttype)
                    parts.append(f"## Tool namespace: {ttype}\n\n")
                fn = _opt(tool, "function") or {}
                parts.append(f"### Tool name: {_opt(fn, 'name', '')}\nDescription: {_opt(fn, 'description', '')}\n\n")
                parts.append(f"InputSchema: {json.dumps(_opt(fn, 'parameters') or {}, ensure_ascii=False)}\n\n")
            parts.append(
                "**Note**: For each function call, output the function name and arguments within the following XML format:\n"
                "<longcat_tool_call>{function-name}\n<longcat_arg_key>{arg-key-1}</longcat_arg_key>\n"
                "<longcat_arg_value>{arg-value-1}</longcat_arg_value>\n...\n</longcat_tool_call>\n</longcat_tool_declare>"
            )

        enable_thinking = bool(_opt(context, "enable_thinking", False))
        thinking_budget = _opt(context, "thinking_budget")
        messages = _opt(context, "messages") or []
        prev_role: Optional[str] = None
        for msg in messages:
            role, text = _opt(msg, "role", "user"), self._flatten_fallback_content(_opt(msg, "content"))
            if role == "system":
                parts.append(f"<longcat_system>{text}")
            elif role == "user":
                parts.append(f"<longcat_user>{text}")
            elif role == "assistant":
                parts.append("<longcat_assistant>")
                reasoning = (_opt(msg, "reasoning_content") or "").strip()
                if enable_thinking:
                    parts.append(f"{_THINK_START}\n{reasoning}\n{_THINK_END}\n" if reasoning else f"{_THINK_START}\n\n{_THINK_END}\n")
                if text:
                    parts.append(text)
                for tc in _opt(msg, "tool_calls") or []:
                    fn = _opt(tc, "function") or {}
                    parts.append(f"{_TOOL_START}{_opt(fn, 'name', '')}\n")
                    for k, v in self._parse_tool_call_arguments(_opt(fn, "arguments")).items():
                        val_str = v if type(v) is str else json.dumps(v, ensure_ascii=False)
                        parts.append(f"{_ARG_KEY_START}{k}{_ARG_KEY_END}\n{_ARG_VALUE_START}{val_str}{_ARG_VALUE_END}\n")
                    parts.append(f"{_TOOL_END}\n")
                parts.append(_EOS_STOP_WORD)
            elif role == "tool":
                if prev_role != "tool":
                    parts.append("<longcat_observation>")
                parts.append(f"<longcat_tool_response>{_opt(msg, 'name', '')}\n{text}</longcat_tool_response>")
            prev_role = role

        if _opt(context, "add_generation_prompt", True):
            think_prefix = ""
            if not (messages and _opt(messages[-1], "role") == "assistant"):
                if enable_thinking:
                    think_prefix = " /think_on" + (f"\nthinking_budget: < {max(int(thinking_budget), 1024)}." if thinking_budget else "") + " "
                else:
                    think_prefix = " /think_off "
            parts.append(
                f"{think_prefix}<longcat_assistant>{_THINK_START}" if enable_thinking
                else f"{think_prefix}<longcat_assistant>{_THINK_START}\n\n{_THINK_END}\n"
            )
        return "".join(parts)

    def _prepare_prompt_and_mm(self, request: ChatCompletionRequest) -> Tuple[str, PromptWithMMInput]:
        context = request.model_dump(exclude={"messages"}, exclude_none=True, mode="json")
        context["add_generation_prompt"] = True
        rewritten_msgs, mm_input = self._collect_and_rewrite(request.messages)
        context["messages"] = self._preprocess_messages(rewritten_msgs)
        if request.chat_template_kwargs is not None:
            context.update(request.chat_template_kwargs)
        if request.extra_configs is not None and type(request.extra_configs.chat_template_kwargs) is dict:
            context.update(request.extra_configs.chat_template_kwargs)
        context.setdefault("enable_thinking", self.in_think_mode(request))
        if self.chat_template:
            env = Environment(loader=BaseLoader(), trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.do", "jinja2.ext.loopcontrols"])
            self._customize_jinja_env(env)
            try:
                return env.from_string(self.chat_template).render(**context), mm_input
            except Exception as exc:
                logger.error(f"Failed to render LongCat chat template: {exc}")
                raise ValueError(f"Error rendering LongCat prompt template: {exc}")
        return self._render_fallback_prompt(context), mm_input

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
            input_ids=input_ids, input_urls=mm_input.urls, input_urls_type=mm_input.mm_types,
            preprocess_configs=mm_input.preprocess_configs, rendered_prompt=prompt,
        )


register_renderer("longcat_2_5", LongCatRenderer)
