"""OpenAI chat renderer, reasoning parser, and XML tool-call detector for Hy4-Flash."""
from enum import Enum
import json
import logging
import os
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple
from jinja2 import BaseLoader, Environment
from typing_extensions import override
from rtp_llm.config.exceptions import ExceptionType, FtRuntimeException
from rtp_llm.config.generate_config import GenerateConfig, ThinkingMode
from rtp_llm.config.response_format_compiler import ReasoningFormat
from rtp_llm.frontend.tokenizer_factory.tokenizers import BaseTokenizer
from rtp_llm.openai.api_datatype import (ChatCompletionRequest, ChatMessage, ContentPartTypeEnum, DeltaMessage,
    FinisheReason, GPTToolDefinition,)
from rtp_llm.openai.reasoning_effort import normalize_hy4_reasoning_effort
from rtp_llm.openai.renderer_factory_register import register_renderer
from rtp_llm.openai.renderers.basic_renderer import PromptWithMMInput
from rtp_llm.openai.renderers.custom_renderer import (OutputDelta, RenderedInputs, RendererParams, StreamStatus,
    truncate_response_with_stop_words,)
from rtp_llm.openai.renderers.llava_renderer import get_preprocess_config
from rtp_llm.openai.renderers.reasoning_tool_base_renderer import (ReasoningToolBaseRenderer,)
from rtp_llm.openai.renderers.sglang_helpers.entrypoints.openai.protocol import Tool
from rtp_llm.openai.renderers.sglang_helpers.format_convert_helper import (rtp_tools_to_sglang_tools,
    streaming_parse_result_to_tool_calls,)
from rtp_llm.openai.renderers.sglang_helpers.function_call.base_format_detector import (BaseFormatDetector,
    _forward_unknown_tools,)
from rtp_llm.openai.renderers.sglang_helpers.function_call.core_types import (
    StreamingParseResult as ToolStreamingParseResult, ToolCallItem, _GetInfoFunc,)
from rtp_llm.openai.renderers.sglang_helpers.reasoning_parser import (BaseReasoningFormatDetector, ReasoningParser,
    StreamingParseResult as ReasoningStreamingParseResult,)
from rtp_llm.ops import MMPreprocessConfig
from rtp_llm.utils.base_model_datatypes import MMUrlType
logger = logging.getLogger(__name__)
_HYTK = ":opensource"
_HY_START = f"<｜hy_start{_HYTK}｜>"
_HY_MIDDLE = f"<｜hy_middle{_HYTK}｜>"
_HY_END = f"<｜hy_end{_HYTK}｜>"
_IMG_PLACEHOLDER = (f"<｜hy_image▁start{_HYTK}｜><｜hy_image▁pad{_HYTK}｜><｜hy_image▁end{_HYTK}｜>")
_VIDEO_PLACEHOLDER = (f"<｜hy_video▁start{_HYTK}｜><｜hy_video▁pad{_HYTK}｜><｜hy_video▁end{_HYTK}｜>")
_THINK_START = f"<think{_HYTK}>"
_THINK_END = f"</think{_HYTK}>"
_TOOLCALLS_START = f"<tool_calls{_HYTK}>"
_TOOLCALLS_END = f"</tool_calls{_HYTK}>"
_TOOL_START = f"<tool_call{_HYTK}>"
_TOOL_END = f"</tool_call{_HYTK}>"
_ARG_KEY_START = f"<arg_key{_HYTK}>"
_ARG_KEY_END = f"</arg_key{_HYTK}>"
_ARG_VALUE_START = f"<arg_value{_HYTK}>"
_ARG_VALUE_END = f"</arg_value{_HYTK}>"
_TOOLRESPONSE_START = f"<tool_response{_HYTK}>"
_TOOLRESPONSE_END = f"</tool_response{_HYTK}>"
_REASONING_MODE_PREFIX = f"<｜reasoning_mode{_HYTK}｜>reasoning_effort:"
_HY4_MODEL_TYPES = ("hy_v4_flash", "hy_v4_flash_dfly", "hy_v4", "hy_v4_dfly", "hy_v4_vl",)
def _longest_tag_prefix_suffix(text: str, tags: Sequence[str]) -> int:
    """Return length of longest non-empty suffix of ``text`` that is a strict prefix of any tag."""
    if not text:
        return 0
    max_hold = 0
    text_len = len(text)
    for tag in tags:
        limit = min(text_len, len(tag) - 1)
        for length in range(limit, max_hold, -1):
            if tag.startswith(text[-length:]):
                max_hold = length
                break
    return max_hold
def _parse_json_dict(raw: Any) -> Dict[str, Any]:
    match raw:
        case dict():
            return raw
        case str():
            try:
                parsed = json.loads(raw)
                match parsed:
                    case dict():
                        return parsed
            except json.JSONDecodeError:
                pass
    return {}
def _schema_param_types(func_name: str, arg_key: str, tools: Sequence[Tool]) -> List[str]:
    for tool in tools:
        if tool.function.name != func_name:
            continue
        params = tool.function.parameters
        match params:
            case dict():
                properties = params["properties"] if "properties" in params else None
            case _:
                return []
        match properties:
            case dict():
                spec = properties[arg_key] if arg_key in properties else None
            case _:
                return []
        match spec:
            case dict():
                raw_type = spec["type"] if "type" in spec else None
                match raw_type:
                    case str():
                        return [raw_type.lower()]
                    case list():
                        return [t.lower() for t in raw_type if t is not None]
        return []
    return []
def _convert_typed_value(raw_value: str, param_type: str) -> Tuple[Any, bool]:
    s = raw_value.strip()
    if param_type in ("string", "str", "text"):
        return raw_value, True
    if param_type in ("integer", "int"):
        try:
            return int(s), True
        except ValueError:
            return raw_value, False
    if param_type in ("number", "float"):
        try:
            parsed = float(s)
            return (int(parsed) if parsed.is_integer() and "." not in raw_value else parsed), True
        except ValueError:
            return raw_value, False
    if param_type in ("boolean", "bool"):
        low = s.lower()
        return (True, True) if low in ("true", "1") else ((False, True) if low in ("false", "0") else (raw_value, False))
    if param_type in ("null", "none"):
        return (None, True) if s.lower() == "null" else (raw_value, False)
    if param_type in ("object", "array"):
        try:
            return json.loads(raw_value), True
        except json.JSONDecodeError:
            return raw_value, False
    return raw_value, False
def _convert_hy4_arg_value(raw_value: str, func_name: str, arg_key: str, tools: Sequence[Tool]) -> Any:
    param_types = _schema_param_types(func_name, arg_key, tools)
    if param_types:
        for param_type in param_types:
            converted, ok = _convert_typed_value(raw_value, param_type)
            if ok:
                return converted
    stripped = raw_value.strip()
    if not stripped:
        return raw_value
    try:
        parsed = json.loads(stripped)
        match parsed:
            case dict() | list() | bool() | int() | float() | None:
                return parsed
    except json.JSONDecodeError:
        pass
    return raw_value
class _ToolStreamState(str, Enum):
    OUTSIDE = "OUTSIDE"
    BETWEEN_CALLS = "BETWEEN_CALLS"
    WAIT_NAME = "WAIT_NAME"
    IN_ARGS = "IN_ARGS"
class Hy4ReasoningDetector(BaseReasoningFormatDetector):
    """Reasoning parser for ``<think:opensource>...</think:opensource>`` with partial-tag buffering."""
    def __init__(self, stream_reasoning: bool = True, force_reasoning: bool = False):
        super().__init__(_THINK_START, _THINK_END, force_reasoning=force_reasoning, stream_reasoning=stream_reasoning,
            )
    @override
    def detect_and_parse(self, text: str) -> ReasoningStreamingParseResult:
        res = super().detect_and_parse(text)
        if self.think_end_token in text:
            self._in_reasoning = False
        return res
    @override
    def parse_streaming_increment(self, new_text: str) -> ReasoningStreamingParseResult:
        self._buffer += new_text
        current = self._buffer
        if not self._in_reasoning:
            if _THINK_START in current:
                start_idx = current.find(_THINK_START)
                prefix = current[:start_idx]
                after_start = current[start_idx + len(_THINK_START) :]
                self.stripped_think_start = True
                self._in_reasoning = True
                if _THINK_END in after_start:
                    end_idx = after_start.find(_THINK_END)
                    self._in_reasoning = False
                    self._buffer = ""
                    return ReasoningStreamingParseResult(
                        normal_text=prefix + after_start[end_idx + len(_THINK_END) :],
                        reasoning_text=after_start[:end_idx],)
                hold = _longest_tag_prefix_suffix(after_start, (_THINK_END,))
                emit_len = len(after_start) - hold
                self._buffer = (after_start[emit_len:] if self.stream_reasoning else after_start)
                reasoning = after_start[:emit_len] if self.stream_reasoning else ""
                return ReasoningStreamingParseResult(normal_text=prefix, reasoning_text=reasoning)
            if not self.stripped_think_start:
                hold = _longest_tag_prefix_suffix(current, (_THINK_START,))
            else:
                hold = 0
            emit_len = len(current) - hold
            self._buffer = current[emit_len:]
            return ReasoningStreamingParseResult(normal_text=current[:emit_len])
        if _THINK_END in current:
            end_idx = current.find(_THINK_END)
            reasoning_text = current[:end_idx]
            normal_text = current[end_idx + len(_THINK_END) :]
            self._buffer = ""
            self._in_reasoning = False
            return ReasoningStreamingParseResult(normal_text=normal_text, reasoning_text=reasoning_text)
        hold = _longest_tag_prefix_suffix(current, (_THINK_END,))
        if self.stream_reasoning:
            emit_len = len(current) - hold
            self._buffer = current[emit_len:]
            return ReasoningStreamingParseResult(reasoning_text=current[:emit_len])
        return ReasoningStreamingParseResult()
    def flush(self, pending_text: str = "") -> ReasoningStreamingParseResult:
        """Drain any buffered text at stream EOF."""
        tail = self._buffer + pending_text
        self._buffer = ""
        if not tail:
            return ReasoningStreamingParseResult()
        if self._in_reasoning and _THINK_END in tail:
            end_idx = tail.find(_THINK_END)
            self._in_reasoning = False
            return ReasoningStreamingParseResult(normal_text=tail[end_idx + len(_THINK_END) :],
                reasoning_text=tail[:end_idx],)
        if self._in_reasoning:
            self._in_reasoning = False
            return ReasoningStreamingParseResult(reasoning_text=tail)
        return ReasoningStreamingParseResult(normal_text=tail)
class Hy4ReasoningParser(ReasoningParser):
    """``ReasoningParser`` wrapper backed by ``Hy4ReasoningDetector``."""
    def __init__(self, stream_reasoning: bool = True, force_reasoning: bool = False):
        self.detector = Hy4ReasoningDetector(stream_reasoning=stream_reasoning, force_reasoning=force_reasoning,)
    def flush(self, pending_text: str = "") -> Tuple[str, str]:
        ret = self.detector.flush(pending_text)
        return ret.reasoning_text, ret.normal_text
class Hy4ToolDetector(BaseFormatDetector):
    """Streaming and non-streaming detector for Hy4 ``<tool_calls:opensource>`` XML blocks."""
    def __init__(self):
        super().__init__()
        self.bot_token = _TOOLCALLS_START
        self.eot_token = _TOOLCALLS_END
        self._state = _ToolStreamState.OUTSIDE
        self._has_outer_wrapper = False
        self._cur_tool_name = ""
        self._cur_tool_valid = False
        self._cur_args: Dict[str, Any] = {}
        self._arg_pair_regex = re.compile(re.escape(_ARG_KEY_START) + r"(.*?)" + re.escape(_ARG_KEY_END) + r"\s*"
            + re.escape(_ARG_VALUE_START) + r"(.*?)" + re.escape(_ARG_VALUE_END), re.DOTALL,)
        self._call_regex = re.compile(re.escape(_TOOL_START) + r"(.*?)" + re.escape(_TOOL_END), re.DOTALL,)
        self._calls_block_regex = re.compile(re.escape(_TOOLCALLS_START) + r"(.*?)" + re.escape(_TOOLCALLS_END),
            re.DOTALL,)
    @override
    def has_tool_call(self, text: str) -> bool:
        return _TOOLCALLS_START in text or _TOOL_START in text
    def _parse_single_call_body(self, body: str, tools: Sequence[Tool]) -> Tuple[str, Dict[str, Any]]:
        first_arg = body.find(_ARG_KEY_START)
        raw_name = body if first_arg == -1 else body[:first_arg]
        func_name = raw_name.strip()
        args: Dict[str, Any] = {}
        for key_match, val_match in self._arg_pair_regex.findall(body):
            key = key_match.strip()
            args[key] = _convert_hy4_arg_value(val_match, func_name, key, tools)
        return func_name, args
    @override
    def detect_and_parse(self, text: str, tools: List[Tool]) -> ToolStreamingParseResult:
        if not self.has_tool_call(text):
            return ToolStreamingParseResult(normal_text=text, calls=[])
        tool_indices = self._get_tool_indices(tools)
        forward_unknown = _forward_unknown_tools()
        calls: List[ToolCallItem] = []
        stripped_parts: List[str] = []
        last_end = 0
        blocks_found = list(self._calls_block_regex.finditer(text))
        if blocks_found:
            for block in blocks_found:
                if block.start() > last_end:
                    stripped_parts.append(text[last_end : block.start()])
                last_end = block.end()
                for call_match in self._call_regex.finditer(block.group(1)):
                    func_name, args = self._parse_single_call_body(call_match.group(1), tools)
                    if func_name and (func_name in tool_indices or forward_unknown):
                        calls.append(ToolCallItem(tool_index=len(calls), name=func_name,
                            parameters=json.dumps(args, ensure_ascii=False),))
            if last_end < len(text):
                stripped_parts.append(text[last_end:])
        else:
            for call_match in self._call_regex.finditer(text):
                if call_match.start() > last_end:
                    stripped_parts.append(text[last_end : call_match.start()])
                last_end = call_match.end()
                func_name, args = self._parse_single_call_body(call_match.group(1), tools)
                if func_name and (func_name in tool_indices or forward_unknown):
                    calls.append(ToolCallItem(tool_index=len(calls), name=func_name,
                        parameters=json.dumps(args, ensure_ascii=False),))
            if last_end < len(text):
                stripped_parts.append(text[last_end:])
        normal_text = "".join(stripped_parts)
        normal_text = normal_text.replace(_TOOLCALLS_START, "").replace(_TOOLCALLS_END, "")
        return ToolStreamingParseResult(normal_text=normal_text.strip(), calls=calls)
    def _begin_call(self) -> None:
        self._cur_tool_name = ""
        self._cur_tool_valid = False
        self._cur_args = {}
    def _step_outside(self, normal_chunks: List[str]) -> bool:
        pos_calls = self._buffer.find(_TOOLCALLS_START)
        pos_call = self._buffer.find(_TOOL_START)
        pos_end = self._buffer.find(_TOOLCALLS_END)
        candidates = [(pos, kind) for pos, kind in ((pos_calls, "calls"), (pos_call, "call"), (pos_end, "end"),)
            if pos != -1]
        if not candidates:
            hold = _longest_tag_prefix_suffix(self._buffer, (_TOOLCALLS_START, _TOOL_START, _TOOLCALLS_END))
            emit_len = len(self._buffer) - hold
            if emit_len > 0:
                normal_chunks.append(self._buffer[:emit_len])
                self._buffer = self._buffer[emit_len:]
            return False
        idx, kind = min(candidates, key=lambda item: item[0])
        if idx > 0:
            normal_chunks.append(self._buffer[:idx])
        if kind == "calls":
            self._buffer = self._buffer[idx + len(_TOOLCALLS_START) :]
            self._has_outer_wrapper = True
            self._state = _ToolStreamState.BETWEEN_CALLS
        elif kind == "call":
            self._buffer = self._buffer[idx + len(_TOOL_START) :]
            self._has_outer_wrapper = False
            self._begin_call()
            self._state = _ToolStreamState.WAIT_NAME
        else:
            self._buffer = self._buffer[idx + len(_TOOLCALLS_END) :]
        return True
    def _step_between_calls(self, normal_chunks: List[str]) -> bool:
        pos_call = self._buffer.find(_TOOL_START)
        pos_end = self._buffer.find(_TOOLCALLS_END)
        candidates = [(pos, kind) for pos, kind in ((pos_call, "call"), (pos_end, "end")) if pos != -1]
        if not candidates:
            hold = _longest_tag_prefix_suffix(self._buffer, (_TOOL_START, _TOOLCALLS_END))
            non_ws = self._buffer[: len(self._buffer) - hold].strip()
            if non_ws:
                normal_chunks.append(non_ws)
            self._buffer = self._buffer[len(self._buffer) - hold :]
            return False
        idx, kind = min(candidates, key=lambda item: item[0])
        non_ws = self._buffer[:idx].strip()
        if non_ws:
            normal_chunks.append(non_ws)
        if kind == "call":
            self._buffer = self._buffer[idx + len(_TOOL_START) :]
            self._begin_call()
            self._state = _ToolStreamState.WAIT_NAME
        else:
            self._buffer = self._buffer[idx + len(_TOOLCALLS_END) :]
            self._has_outer_wrapper = False
            self._state = _ToolStreamState.OUTSIDE
        return True
    def _step_wait_name(self, tool_indices: Dict[str, int], forward_unknown: bool, calls: List[ToolCallItem],
        ) -> bool:
        pos_key = self._buffer.find(_ARG_KEY_START)
        pos_end = self._buffer.find(_TOOL_END)
        pos_outer = self._buffer.find(_TOOLCALLS_END) if self._has_outer_wrapper else -1
        candidates = [p for p in (pos_key, pos_end, pos_outer) if p != -1]
        if not candidates:
            return False
        idx = min(candidates)
        func_name = self._buffer[:idx].strip()
        self._buffer = self._buffer[idx:]
        self._cur_tool_name = func_name
        self._cur_tool_valid = bool(func_name and (func_name in tool_indices or forward_unknown))
        if self._cur_tool_valid:
            self.current_tool_id += 1
            while len(self.streamed_args_for_tool) <= self.current_tool_id:
                self.streamed_args_for_tool.append("")
            while len(self.prev_tool_call_arr) <= self.current_tool_id:
                self.prev_tool_call_arr.append({})
            self.current_tool_name_sent = True
            self.prev_tool_call_arr[self.current_tool_id] = {"name": func_name, "arguments": {},}
            calls.append(ToolCallItem(tool_index=self.current_tool_id, name=func_name, parameters="",))
        self._state = _ToolStreamState.IN_ARGS
        return True
    def _emit_cur_tool_args(self, calls: List[ToolCallItem]) -> None:
        if self._cur_tool_valid:
            args_json = json.dumps(self._cur_args, ensure_ascii=False)
            self.prev_tool_call_arr[self.current_tool_id] = {"name": self._cur_tool_name,
                "arguments": dict(self._cur_args),}
            self.streamed_args_for_tool[self.current_tool_id] = args_json
            calls.append(ToolCallItem(tool_index=self.current_tool_id, name=None, parameters=args_json,))
    def _step_in_args(self, tools: List[Tool], calls: List[ToolCallItem]) -> bool:
        pos_key = self._buffer.find(_ARG_KEY_START)
        pos_end = self._buffer.find(_TOOL_END)
        pos_outer = self._buffer.find(_TOOLCALLS_END) if (pos_end == -1 and self._has_outer_wrapper) else -1
        stop_pos = pos_end if pos_end != -1 else pos_outer
        if pos_key != -1 and (stop_pos == -1 or pos_key < stop_pos):
            key_body_start = pos_key + len(_ARG_KEY_START)
            pos_key_end = self._buffer.find(_ARG_KEY_END, key_body_start)
            next_key = self._buffer.find(_ARG_KEY_START, key_body_start)
            if next_key != -1 and (pos_key_end == -1 or next_key < pos_key_end) and (stop_pos == -1 or next_key < stop_pos):
                self._buffer = self._buffer[next_key:]
                return True
            if pos_key_end == -1 or (stop_pos != -1 and pos_key_end > stop_pos):
                if stop_pos != -1:
                    self._buffer = self._buffer[stop_pos:]
                    return True
                return False
            after_key = pos_key_end + len(_ARG_KEY_END)
            pos_val_start = self._buffer.find(_ARG_VALUE_START, after_key)
            next_key_after = self._buffer.find(_ARG_KEY_START, after_key)
            if next_key_after != -1 and (pos_val_start == -1 or next_key_after < pos_val_start) and (stop_pos == -1 or next_key_after < stop_pos):
                self._buffer = self._buffer[next_key_after:]
                return True
            if pos_val_start == -1 or (stop_pos != -1 and pos_val_start > stop_pos):
                if stop_pos != -1:
                    self._buffer = self._buffer[stop_pos:]
                    return True
                return False
            val_body_start = pos_val_start + len(_ARG_VALUE_START)
            pos_val_end = self._buffer.find(_ARG_VALUE_END, val_body_start)
            if pos_val_end == -1 or (stop_pos != -1 and pos_val_end > stop_pos):
                if stop_pos != -1:
                    self._buffer = self._buffer[stop_pos:]
                    return True
                return False
            arg_key = self._buffer[key_body_start:pos_key_end].strip()
            raw_val = self._buffer[val_body_start:pos_val_end]
            if self._cur_tool_valid and arg_key:
                self._cur_args[arg_key] = _convert_hy4_arg_value(raw_val, self._cur_tool_name, arg_key, tools)
            self._buffer = self._buffer[pos_val_end + len(_ARG_VALUE_END) :]
            return True
        if pos_end != -1:
            self._emit_cur_tool_args(calls)
            self._buffer = self._buffer[pos_end + len(_TOOL_END) :]
            self._state = (_ToolStreamState.BETWEEN_CALLS if self._has_outer_wrapper else _ToolStreamState.OUTSIDE)
            return True
        if pos_outer != -1:
            self._emit_cur_tool_args(calls)
            self._buffer = self._buffer[pos_outer:]
            self._state = _ToolStreamState.BETWEEN_CALLS
            return True
        return False
    @override
    def parse_streaming_increment(self, new_text: str, tools: List[Tool]) -> ToolStreamingParseResult:
        self._buffer += new_text
        normal_chunks: List[str] = []
        calls: List[ToolCallItem] = []
        tool_indices = self._get_tool_indices(tools)
        forward_unknown = _forward_unknown_tools()
        while self._buffer:
            if self._state == _ToolStreamState.OUTSIDE:
                progressed = self._step_outside(normal_chunks)
            elif self._state == _ToolStreamState.BETWEEN_CALLS:
                progressed = self._step_between_calls(normal_chunks)
            elif self._state == _ToolStreamState.WAIT_NAME:
                progressed = self._step_wait_name(tool_indices, forward_unknown, calls)
            else:
                progressed = self._step_in_args(tools, calls)
            if not progressed:
                break
        return ToolStreamingParseResult(normal_text="".join(normal_chunks), calls=calls)
    def flush(self, pending_text: str, tools: List[Tool]) -> ToolStreamingParseResult:
        """Drain residual buffered text at stream EOF."""
        res = self.parse_streaming_increment(pending_text, tools)
        calls = list(res.calls)
        leftover = ""
        if self._state == _ToolStreamState.OUTSIDE and self._buffer:
            leftover = self._buffer.replace(_TOOLCALLS_END, "")
            self._buffer = ""
        elif self._state == _ToolStreamState.BETWEEN_CALLS and self._buffer:
            self._buffer = ""
        elif self._state == _ToolStreamState.IN_ARGS:
            if self._cur_tool_valid and self.current_tool_id >= 0 and not self.streamed_args_for_tool[self.current_tool_id]:
                self._emit_cur_tool_args(calls)
            self._buffer = ""
            self._has_outer_wrapper = False
            self._state = _ToolStreamState.OUTSIDE
        elif self._state == _ToolStreamState.WAIT_NAME:
            self._buffer = ""
            self._has_outer_wrapper = False
            self._state = _ToolStreamState.OUTSIDE
        combined = res.normal_text + leftover
        return ToolStreamingParseResult(normal_text=combined, calls=calls)
    @override
    def supports_structural_tag(self) -> bool:
        return False
    @override
    def structure_info(self) -> _GetInfoFunc:
        raise NotImplementedError()
class Hy4FlashRenderer(ReasoningToolBaseRenderer):
    """OpenAI chat renderer for Tencent Hy4-Flash (text, thinking, XML tools, image/video URLs)."""
    def __init__(self, tokenizer: BaseTokenizer, renderer_params: RendererParams, generate_env_config,
        render_config=None, ckpt_path=None, misc_config=None, vit_config=None,):
        super().__init__(tokenizer, renderer_params, generate_env_config, render_config, ckpt_path, misc_config,
            vit_config,)
    @override
    def _setup_stop_words(self) -> None:
        self.add_extra_stop_words([_HY_END])
    @override
    def _setup_chat_template(self, template_file_name: str = "chat_template.jinja") -> None:
        self.chat_template = None
        try:
            self.chat_template = self.tokenizer.chat_template
        except AttributeError:
            pass
        if self.chat_template:
            return
        candidate_dirs: List[str] = []
        try:
            tok_path = self.tokenizer.path
            if tok_path:
                candidate_dirs.append(tok_path)
        except AttributeError:
            pass
        if self.ckpt_path:
            candidate_dirs.append(self.ckpt_path)
        for directory in candidate_dirs:
            template_path = os.path.join(directory, template_file_name)
            if os.path.exists(template_path):
                with open(template_path, "r") as handle:
                    self.chat_template = handle.read()
                return
    @override
    def get_reasoning_format(self) -> ReasoningFormat:
        return ReasoningFormat(tag_begin=_THINK_START, tag_end=_THINK_END, suffix="",)
    @override
    def _effective_tools(self, request: ChatCompletionRequest) -> Optional[List[GPTToolDefinition]]:
        if request.tool_choice == "none":
            return None
        if request.tools:
            return request.tools
        if request.functions:
            return [GPTToolDefinition(type="function", function=fn) for fn in request.functions]
        return None
    @override
    def apply_chat_completion_constraints(self, request: ChatCompletionRequest, generate_config: GenerateConfig
        ) -> None:
        try:
            self._resolve_reasoning_effort(request)
        except ValueError as exc:
            raise FtRuntimeException(ExceptionType.INVALID_PARAMS, str(exc)) from exc
    def _resolve_reasoning_effort(self, request: ChatCompletionRequest) -> str:
        ctk = request.get_chat_template_kwargs() or {}
        if request.disable_thinking():
            return "no_think"
        if request.thinking is not None and request.thinking.type == "disabled":
            return "no_think"
        if "thinking_mode" in ctk and ctk["thinking_mode"] == "disabled":
            return "no_think"
        ctk_thinking = ctk["thinking"] if "thinking" in ctk else None
        match ctk_thinking:
            case dict() if "type" in ctk_thinking and ctk_thinking["type"] == "disabled":
                return "no_think"
        raw_effort: Any = request.reasoning_effort
        if raw_effort is None and "reasoning_effort" in ctk:
            raw_effort = ctk["reasoning_effort"]
        if raw_effort is not None:
            return normalize_hy4_reasoning_effort(raw_effort)
        if request.thinking is not None and request.thinking.type == "enabled":
            return "high"
        match ctk_thinking:
            case dict() if "type" in ctk_thinking and ctk_thinking["type"] == "enabled":
                return "high"
        if request.enable_thinking is True or ("enable_thinking" in ctk and ctk["enable_thinking"] is True):
            return "high"
        if "thinking_mode" in ctk and ctk["thinking_mode"] == "enabled":
            return "high"
        if (request.extra_configs is not None and "thinking_mode" in request.extra_configs.model_fields_set
            and request.extra_configs.thinking_mode != ThinkingMode.UNSPECIFIED):
            return ("no_think" if request.extra_configs.thinking_mode == ThinkingMode.DISABLED else "high")
        return ("no_think" if self.default_thinking_mode == ThinkingMode.DISABLED else "high")
    @override
    def resolve_thinking_mode(self, request: ChatCompletionRequest) -> ThinkingMode:
        try:
            effort = self._resolve_reasoning_effort(request)
        except ValueError as exc:
            raise FtRuntimeException(ExceptionType.INVALID_PARAMS, str(exc)) from exc
        return ThinkingMode.DISABLED if effort == "no_think" else ThinkingMode.ENABLED
    @override
    def in_think_mode(self, request: ChatCompletionRequest) -> bool:
        return self.resolve_thinking_mode(request) == ThinkingMode.ENABLED
    @override
    def _create_detector(self, request: ChatCompletionRequest) -> Optional[BaseFormatDetector]:
        if self._effective_tools(request):
            return Hy4ToolDetector()
        return None
    @override
    def _create_reasoning_parser(self, request: ChatCompletionRequest) -> Optional[ReasoningParser]:
        if not self.in_think_mode(request):
            return None
        force_reasoning = False
        try:
            force_reasoning = self._build_prompt(request).rstrip().endswith(_THINK_START)
        except Exception as exc:
            logger.error(f"Failed to build prompt in _create_reasoning_parser: {exc}")
        return Hy4ReasoningParser(stream_reasoning=True, force_reasoning=force_reasoning)
    @override
    async def _create_status_list(self, n: int, request: ChatCompletionRequest) -> List[StreamStatus]:
        from rtp_llm.openai.renderers.reasoning_tool_base_renderer import (ReasoningToolStreamStatus,)
        detector = self._create_detector(request)
        reasoning_parser = self._create_reasoning_parser(request)
        if detector is not None or reasoning_parser is not None:
            return [ReasoningToolStreamStatus(request=request, detector=detector,
                reasoning_parser=reasoning_parser,) for _ in range(n)]
        return [StreamStatus(request) for _ in range(n)]
    @override
    def _clean_stop_words(self, text: str) -> str:
        if not text:
            return text
        return text.replace(_HY_END, "").strip()
    @override
    def _customize_jinja_env(self, env: Environment) -> None:
        def _tojson(value, **kwargs):
            kwargs.setdefault("sort_keys", False)
            kwargs.setdefault("ensure_ascii", False)
            return json.dumps(value, **kwargs)
        def _raise_exception(message: str):
            raise FtRuntimeException(ExceptionType.INVALID_PARAMS, str(message))
        env.filters["tojson"] = _tojson
        env.globals["raise_exception"] = _raise_exception
    @override
    def _preprocess_messages(self, messages: List[dict]) -> List[dict]:
        processed: List[dict] = []
        for msg in messages:
            item = msg.copy()
            tool_calls = item["tool_calls"] if "tool_calls" in item else None
            if tool_calls:
                new_tcs = []
                for tc in tool_calls:
                    tc_copy = tc.copy()
                    fn = tc_copy["function"] if "function" in tc_copy else None
                    match fn:
                        case dict():
                            fn_copy = fn.copy()
                            fn_args = fn_copy["arguments"] if "arguments" in fn_copy else None
                            fn_copy["arguments"] = _parse_json_dict(fn_args)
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
            content = msg.content
            is_system = msg.role.value == "system"
            match content:
                case list():
                    new_parts: List[dict] = []
                    for part in content:
                        if part.type == ContentPartTypeEnum.text:
                            new_parts.append({"type": "text", "text": part.text or ""})
                        elif part.type == ContentPartTypeEnum.image_url:
                            if is_system:
                                raise FtRuntimeException(ExceptionType.INVALID_PARAMS,
                                    "System message cannot contain images.",)
                            if part.image_url is None:
                                raise FtRuntimeException(
                                    ExceptionType.INVALID_PARAMS,
                                    "Missing image_url in content part.",
                                )
                            urls.append(part.image_url.url)
                            mm_types.append(MMUrlType.IMAGE)
                            preprocess_configs.append(get_preprocess_config(part.preprocess_config)
                                if part.preprocess_config is not None else MMPreprocessConfig())
                            new_parts.append({"type": "image_url", "image_url": {"url": ""}})
                        elif part.type == ContentPartTypeEnum.video_url:
                            if is_system:
                                raise FtRuntimeException(ExceptionType.INVALID_PARAMS,
                                    "System message cannot contain videos.",)
                            if part.video_url is None:
                                raise FtRuntimeException(
                                    ExceptionType.INVALID_PARAMS,
                                    "Missing video_url in content part.",
                                )
                            urls.append(part.video_url.url)
                            mm_types.append(MMUrlType.VIDEO)
                            preprocess_configs.append(get_preprocess_config(part.preprocess_config)
                                if part.preprocess_config is not None else MMPreprocessConfig())
                            new_parts.append({"type": "video_url", "video_url": {"url": ""}})
                        else:
                            new_parts.append({"type": part.type.value})
                    msg_dict["content"] = new_parts
            rewritten.append(msg_dict)
        return rewritten, PromptWithMMInput(prompt="", urls=urls, mm_types=mm_types,
            preprocess_configs=preprocess_configs,)
    @staticmethod
    def _fallback_tool_json(tool: Dict[str, Any]) -> str:
        raw_fn = tool["function"] if "function" in tool else None
        raw = raw_fn if type(raw_fn) is dict else tool
        return json.dumps({k: v for k, v in raw.items() if k not in ("defer_loading", "strict") and v is not None}, ensure_ascii=False)
    @classmethod
    def _fallback_render_content(cls, content: Any) -> str:
        if content is None or type(content) is str:
            return content or ""
        if type(content) is not list:
            return str(content)
        chunks: List[str] = []
        for item in content:
            if type(item) is str:
                chunks.append(item)
            elif type(item) is dict:
                t = item["type"] if "type" in item else None
                if t == "text":
                    chunks.append((item["text"] if "text" in item else "") or "")
                elif t == "image_url" or "image_url" in item:
                    chunks.append(_IMG_PLACEHOLDER)
                elif t == "video_url" or "video_url" in item:
                    chunks.append(_VIDEO_PLACEHOLDER)
        return "".join(chunks)
    @classmethod
    def _fallback_tools_header(cls, tools: Sequence[Dict[str, Any]]) -> str:
        def _is_deferred(t: Dict[str, Any]) -> bool:
            fn = (t["function"] if "function" in t else None) or t
            return bool(fn["defer_loading"] if "defer_loading" in fn else False)
        tool_lines = [cls._fallback_tool_json(t) for t in tools if not _is_deferred(t)]
        return ("# Tools\n\nYou may call one or more functions to assist with the user query."
            "\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
            + "\n".join(tool_lines) + "\n</tools>\n\n"
            + f"For function call returns, you should first print {_TOOLCALLS_START}\nFor each function call, you should return object like:\n"
            + f"{_TOOL_START}{{function-name}}{_ARG_KEY_START}{{arg-key-1}}{_ARG_KEY_END}{_ARG_VALUE_START}{{arg-value-1}}{_ARG_VALUE_END}"
            + f"{_ARG_KEY_START}{{arg-key-2}}{_ARG_KEY_END}{_ARG_VALUE_START}{{arg-value-2}}{_ARG_VALUE_END}...{_TOOL_END}"
            + f"\nAt the end of function call returns, you should print {_TOOLCALLS_END}")
    @classmethod
    def _fallback_render_assistant(cls, msg: Dict[str, Any], *, idx: int, last_user_index: int, reasoning_effort: str, preserved_thinking: bool) -> str:
        content_body = cls._fallback_render_content(msg["content"] if "content" in msg else None)
        r_text = (
            (msg["reasoning"] if "reasoning" in msg else None)
            or (msg["reasoning_content"] if "reasoning_content" in msg else None)
            or ""
        )
        keep_r = reasoning_effort != "no_think" and (preserved_thinking or idx > last_user_index) and bool(r_text)
        think_block = f"{_THINK_START}{r_text}{_THINK_END}" if keep_r else f"{_THINK_START}{_THINK_END}"
        chunks = [_HY_START, "assistant", _HY_MIDDLE, think_block, content_body]
        if "tool_calls" in msg and msg["tool_calls"]:
            chunks.append(_TOOLCALLS_START)
            for tc in msg["tool_calls"]:
                fn = (tc["function"] if "function" in tc else None) or tc
                chunks.append(_TOOL_START + ((fn["name"] if "name" in fn else None) or ""))
                for k, v in _parse_json_dict(fn["arguments"] if "arguments" in fn else None).items():
                    val_str = v if type(v) is str else json.dumps(v, ensure_ascii=False)
                    chunks.append(f"{_ARG_KEY_START}{k}{_ARG_KEY_END}{_ARG_VALUE_START}{val_str}{_ARG_VALUE_END}")
                chunks.append(_TOOL_END)
            chunks.append(_TOOLCALLS_END)
        chunks.append(_HY_END)
        return "".join(chunks)
    @classmethod
    def _fallback_render_prompt(cls, context: Dict[str, Any]) -> str:
        messages = (context["messages"] if "messages" in context else None) or []
        tools = (context["tools"] if "tools" in context else None) or []
        effort = context["reasoning_effort"] if "reasoning_effort" in context else "high"
        preserved = context["preserved_thinking"] if "preserved_thinking" in context else bool(tools)
        tools_header = cls._fallback_tools_header(tools) if tools else ""
        last_user = max((i for i, m in enumerate(messages) if "role" in m and m["role"] == "user"), default=-1)
        parts: List[str] = []
        if not (messages and "role" in messages[0] and messages[0]["role"] == "system"):
            parts.append(f"{_HY_START}system{_HY_MIDDLE}{tools_header}{_REASONING_MODE_PREFIX}{effort}{_HY_END}")
        idx = 0
        while idx < len(messages):
            msg = messages[idx]
            role = msg["role"] if "role" in msg else ""
            if role == "system":
                sys_c = cls._fallback_render_content(msg["content"] if "content" in msg else None)
                sep = "\n\n" if (tools_header and sys_c) else ""
                body = f"{tools_header}{sep}{sys_c}{_REASONING_MODE_PREFIX}{effort}" if idx == 0 else sys_c
                parts.append(f"{_HY_START}system{_HY_MIDDLE}{body}{_HY_END}")
            elif role == "assistant":
                parts.append(cls._fallback_render_assistant(msg, idx=idx, last_user_index=last_user, reasoning_effort=effort, preserved_thinking=preserved))
            elif role == "tool":
                tchunks = [f"{_HY_START}tool{_HY_MIDDLE}"]
                while idx < len(messages) and "role" in messages[idx] and messages[idx]["role"] == "tool":
                    tc_msg = messages[idx]
                    tchunks.append(
                        f"{_TOOLRESPONSE_START}{cls._fallback_render_content(tc_msg['content'] if 'content' in tc_msg else None)}{_TOOLRESPONSE_END}"
                    )
                    idx += 1
                tchunks.append(_HY_END)
                parts.append("".join(tchunks))
                continue
            else:
                parts.append(
                    f"{_HY_START}{role}{_HY_MIDDLE}{cls._fallback_render_content(msg['content'] if 'content' in msg else None)}{_HY_END}"
                )
            idx += 1
        add_gen = context["add_generation_prompt"] if "add_generation_prompt" in context else True
        if add_gen and not (messages and "role" in messages[-1] and messages[-1]["role"] == "assistant"):
            think_suffix = f"{_THINK_START}{_THINK_END}" if effort == "no_think" else _THINK_START
            parts.append(f"{_HY_START}assistant{_HY_MIDDLE}{think_suffix}")
        return "".join(parts)
    def _prepare_prompt_and_mm(self, request: ChatCompletionRequest) -> Tuple[str, PromptWithMMInput]:
        context = request.model_dump(exclude={"messages"}, exclude_none=True, mode="json")
        context["add_generation_prompt"] = True
        effective_tools = self._effective_tools(request)
        if effective_tools:
            context["tools"] = [tool.model_dump(exclude_none=True, mode="json") for tool in effective_tools]
        else:
            context.pop("tools", None)
        rewritten_msgs, mm_input = self._collect_and_rewrite(request.messages)
        context["messages"] = self._preprocess_messages(rewritten_msgs)
        if request.chat_template_kwargs is not None:
            context.update(request.chat_template_kwargs)
        if (request.extra_configs is not None and request.extra_configs.chat_template_kwargs is not None):
            match request.extra_configs.chat_template_kwargs:
                case dict():
                    context.update(request.extra_configs.chat_template_kwargs)
        try:
            context["reasoning_effort"] = self._resolve_reasoning_effort(request)
        except ValueError as exc:
            raise FtRuntimeException(ExceptionType.INVALID_PARAMS, str(exc)) from exc
        if self.chat_template:
            env = Environment(loader=BaseLoader(), trim_blocks=True, lstrip_blocks=True,
                extensions=["jinja2.ext.do", "jinja2.ext.loopcontrols"],)
            self._customize_jinja_env(env)
            try:
                prompt = env.from_string(self.chat_template).render(**context)
                return prompt, mm_input
            except FtRuntimeException:
                raise
            except Exception as exc:
                logger.error(f"Failed to render Hy4 chat template: {exc}")
                raise ValueError(f"Error rendering Hy4 prompt template: {exc}") from exc
        return self._fallback_render_prompt(context), mm_input
    @override
    def _build_prompt(self, request: ChatCompletionRequest) -> str:
        prompt, _ = self._prepare_prompt_and_mm(request)
        return prompt
    @override
    def render_chat(self, request: ChatCompletionRequest) -> RenderedInputs:
        prompt, mm_input = self._prepare_prompt_and_mm(request)
        try:
            input_ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        except TypeError:
            input_ids = self.tokenizer.encode(prompt)
        return RenderedInputs(input_ids=input_ids, input_urls=mm_input.urls, input_urls_type=mm_input.mm_types,
            preprocess_configs=mm_input.preprocess_configs, rendered_prompt=prompt,)
    @override
    async def _flush_buffer(self, buffer_list: List[StreamStatus], stop_words_str: List[str], is_streaming: bool,
        think_status_list: List[Any],):
        if not is_streaming:
            return await super()._flush_buffer(buffer_list, stop_words_str, is_streaming, think_status_list)
        output_items: List[OutputDelta] = []
        for status in buffer_list:
            if status.output is None:
                raise RuntimeError("last output should not be None")
            aux_info = status.output.aux_info
            pending = status.delta_output_string
            status.delta_output_string = ""
            if status.request.logprobs and not pending and len(status.output_ids) > len(status.last_output_ids):
                decoded_string, _ = self._prepare_decoded_string_for_emit(
                    status,
                    self.tokenizer.decode(status.tokens_to_decode),
                    is_streaming,
                    is_final=True,
                )
                pending = decoded_string[len(self.tokenizer.decode(status.prev_token_id)) :]
                if status.compact_logprobs and pending:
                    status.reasoning_logprob_text += pending
            trunc_pending = truncate_response_with_stop_words(pending, stop_words_str, is_streaming=False)
            if len(trunc_pending) < len(pending):
                status.finish_reason = FinisheReason.stop
                if status.matched_stop_sequence is None:
                    status.matched_stop_sequence = self._match_user_stop_sequence(
                        status.request, pending, len(trunc_pending),
                    )
                if status.compact_logprobs:
                    status.reasoning_logprob_text = status.reasoning_logprob_text[: -(len(pending) - len(trunc_pending))]
            try:
                reasoning_parser = status.reasoning_parser
                detector = status.detector
            except AttributeError:
                reasoning_parser = None
                detector = None
            reasoning_text = ""
            remaining = trunc_pending
            if reasoning_parser is not None:
                match reasoning_parser:
                    case Hy4ReasoningParser():
                        reasoning_text, remaining = reasoning_parser.flush(remaining)
                    case _:
                        r_res, remaining = self._extract_reasoning_content(
                            reasoning_parser, remaining, is_streaming=False)
                        reasoning_text = r_res
            tool_calls = None
            effective_tools = self._effective_tools(status.request)
            if detector is not None and effective_tools:
                sglang_tools = rtp_tools_to_sglang_tools(effective_tools)
                match detector:
                    case Hy4ToolDetector():
                        parse_res = detector.flush(remaining, sglang_tools)
                    case _:
                        parse_res = detector.detect_and_parse(remaining, sglang_tools)
                tool_calls, remaining = streaming_parse_result_to_tool_calls(parse_res)
                if tool_calls:
                    status.generating_tool_call = True
            trunc_normal = truncate_response_with_stop_words(remaining, stop_words_str, is_streaming=False)
            if len(trunc_normal) < len(remaining):
                status.finish_reason = FinisheReason.stop
                if status.matched_stop_sequence is None:
                    status.matched_stop_sequence = self._match_user_stop_sequence(
                        status.request, remaining, len(trunc_normal),
                    )
            has_any_output = bool(reasoning_text or tool_calls or trunc_normal)
            if reasoning_text or tool_calls:
                delta_out: Any = DeltaMessage(content=trunc_normal if trunc_normal else None,
                    tool_calls=tool_calls if tool_calls else None,
                    reasoning_content=reasoning_text if reasoning_text else None,)
            else:
                delta_out = trunc_normal
            if status.compact_logprobs:
                if has_any_output and status.reasoning_logprob_text:
                    status.reasoning_logprob_ready_text = status.reasoning_logprob_text
                    logprobs = self._take_reasoning_compact_logprobs(status)
                elif has_any_output:
                    self._trim_compact_logprobs(status, trunc_normal)
                    logprobs = self._take_compact_logprobs(status)
                else:
                    logprobs = None
            else:
                logprobs = await self._generate_log_probs(status, status.output) if has_any_output else None
            output_items.append(OutputDelta(delta_out, logprobs,
                aux_info.input_len, aux_info.output_len, aux_info.reuse_len,
                multimodal_lengths=aux_info.multimodal_lengths,))
        return await self._generate_stream_response(output_items, think_status_list)
for _model_type in _HY4_MODEL_TYPES:
    register_renderer(_model_type, Hy4FlashRenderer)
