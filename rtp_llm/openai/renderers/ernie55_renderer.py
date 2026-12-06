"""OpenAI chat, reasoning, and tool-call renderer for ERNIE-5.5 models."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import logging
import math
import os
import re
import sys
import types
import uuid
from dataclasses import dataclass
from enum import Enum
from typing import Any, AsyncGenerator, Dict, List, Optional, Sequence, Tuple

from typing_extensions import override

from rtp_llm.config.exceptions import ExceptionType, FtRuntimeException
from rtp_llm.config.generate_config import GenerateConfig, ThinkingMode
from rtp_llm.config.response_format_compiler import ReasoningFormat
from rtp_llm.frontend.tokenizer_factory.tokenizers import BaseTokenizer
from rtp_llm.openai.api_datatype import (ChatCompletionRequest, ChatMessage, DeltaMessage, FinisheReason,
    FunctionCall, RendererInfo, ToolCall, get_tool_choice_function_name,
)
from rtp_llm.openai.reasoning_effort import normalize_ernie55_reasoning_effort
from rtp_llm.openai.renderer_factory_register import register_renderer
from rtp_llm.openai.renderers.basic_renderer import BasicRenderer
from rtp_llm.openai.renderers.custom_renderer import (OutputDelta, RenderedInputs, RendererParams,
    StreamResponseObject, StreamStatus,
)
from rtp_llm.openai.renderers.reasoning_tool_base_renderer import (ReasoningToolBaseRenderer,)
from rtp_llm.utils.base_model_datatypes import GenerateOutput, GenerateOutputs

logger = logging.getLogger(__name__)

ERNIE_MASK_TOKEN = "<|ERNIE_MASK|>"
ERNIE_START_TOKEN = "<|ernie:im_start|>"
ERNIE_END_TOKEN = "<|ernie:im_end|>"
ERNIE_THINK_START = "<ernie:think>"
ERNIE_THINK_END = "</ernie:think>"
ERNIE_CALL_START = "<ernie:tool_call>"
ERNIE_CALL_END = "</ernie:tool_call>"
ERNIE_INVOKE_PREFIX = "<invoke"
ERNIE_INVOKE_END = "</invoke>"
ERNIE_PARAM_PREFIX = "<parameter"
ERNIE_PARAM_END = "</parameter>"

_INVOKE_OPEN_RE = re.compile(r'<invoke\s+name="([^"]+)">')
_PARAM_OPEN_RE = re.compile(r'<parameter\s+name="([^"]+)"\s*>')
_CLOSED_INVOKE_CALL_END_RE = re.compile(re.escape(ERNIE_INVOKE_END) + r"\s*" + re.escape(ERNIE_CALL_END))
_FALSY_SWITCH_VALUES = (False, 0, "false", "False")
_TRUTHY_SWITCH_VALUES = (True, 1, "true", "True")
_THINKING_MODE_OFF_VALUES = ("close", "false", "False")
_NULL_WORDS = ("null", "none", "nil")
_BOOL_WORDS: Dict[str, bool] = {"true": True, "yes": True, "on": True, "false": False, "no": False, "off": False}
_SCHEMA_COMBINATORS = ("anyOf", "oneOf", "allOf")
_STOP_MARKERS: Tuple[str, ...] = (ERNIE_END_TOKEN, ERNIE_MASK_TOKEN)
_PROTO_MODULE_CACHE: Dict[str, Tuple[Any, Any]] = {}

def _load_ernie_protocol_modules(proto_dir: str) -> Tuple[Any, Any]:
    real_dir = os.path.realpath(proto_dir)
    if real_dir in _PROTO_MODULE_CACHE:
        return _PROTO_MODULE_CACHE[real_dir]
    pkg_name = f"_rtp_ernie55_chat_proto_{hashlib.sha256(real_dir.encode('utf-8')).hexdigest()[:12]}"
    if pkg_name not in sys.modules:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [real_dir]
        pkg.__package__ = pkg_name
        sys.modules[pkg_name] = pkg

    def _exec_submodule(sub_name: str, file_name: str) -> Any:
        full_name = f"{pkg_name}.{sub_name}"
        if full_name in sys.modules:
            return sys.modules[full_name]
        file_path = os.path.join(real_dir, file_name)
        spec = importlib.util.spec_from_file_location(full_name, file_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load ERNIE protocol module from {file_path}")
        mod = importlib.util.module_from_spec(spec)
        mod.__package__ = pkg_name
        sys.modules[full_name] = mod
        try:
            spec.loader.exec_module(mod)
        except Exception:
            sys.modules.pop(full_name, None)
            raise
        return mod

    mods = (_exec_submodule("encoding_ernie", "encoding_ernie.py"), _exec_submodule("decoding_ernie", "decoding_ernie.py"))
    _PROTO_MODULE_CACHE[real_dir] = mods
    return mods

def _has_chat_protocol_files(directory: str) -> bool:
    return bool(
        directory and os.path.isfile(os.path.join(directory, "encoding_ernie.py"))
        and os.path.isfile(os.path.join(directory, "decoding_ernie.py"))
    )

def _longest_suffix_prefix_len(text: str, markers: Sequence[str]) -> int:
    best, text_len = 0, len(text)
    for marker in markers:
        for k in range(min(len(marker) - 1, text_len), best, -1):
            if text.endswith(marker[:k]):
                best = k
                break
    return best

def _find_earliest_marker(text: str, markers: Sequence[str], start: int = 0) -> Tuple[int, str]:
    best_pos, best_marker = -1, ""
    for marker in markers:
        pos = text.find(marker, start)
        if pos >= 0 and (best_pos < 0 or pos < best_pos):
            best_pos, best_marker = pos, marker
    return best_pos, best_marker


def _trim_trailing_partial_control_tag(text: str, markers: Sequence[str]) -> str:
    hold = _longest_suffix_prefix_len(text, markers)
    if hold >= 3 or (hold == 2 and text[-hold:] in ("<|", "</")):
        return text[:-hold]
    return text

def _encode_segments_fallback(segments: Sequence[Any], tokenizer: BaseTokenizer) -> List[int]:
    logger.warning("Tokenizer %s lacks encode_segments; falling back to per-segment encode", type(tokenizer).__name__)
    warned_no_split = False
    ids: List[int] = []
    for seg in segments:
        if not seg.text:
            continue
        if seg.allow_special:
            ids.extend(tokenizer.encode(seg.text, add_special_tokens=False))
        else:
            try:
                ids.extend(tokenizer.encode(seg.text, add_special_tokens=False, split_special_tokens=True))
            except TypeError:
                if not warned_no_split:
                    logger.warning(
                        "Tokenizer %s lacks split_special_tokens=True in encode(); special-token isolation unavailable",
                        type(tokenizer).__name__,
                    )
                    warned_no_split = True
                ids.extend(tokenizer.encode(seg.text, add_special_tokens=False))
    return ids

def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant not allowed: {token!r}")

def _lookup_json_pointer(root: Any, ref: str) -> Any:
    if not ref.startswith("#"):
        return None
    if ref == "#":
        return root
    node = root
    for part in ref[1:].split("/")[1:]:
        part = part.replace("~1", "/").replace("~0", "~")
        if type(node) is dict:
            node = node[part] if part in node else None
        elif type(node) is list and part.isdigit() and int(part) < len(node):
            node = node[int(part)]
        else:
            return None
    return node

def _resolve_schema_refs(schema: Any, root: Any, seen: Tuple[str, ...] = ()) -> Any:
    if type(schema) is not dict:
        return schema
    ref = schema["$ref"] if "$ref" in schema else None
    if type(ref) is str and ref.startswith("#") and ref not in seen:
        target = _lookup_json_pointer(root, ref)
        if type(target) is dict:
            merged = {**target, **{k: v for k, v in schema.items() if k != "$ref"}}
            return _resolve_schema_refs(merged, root, seen + (ref,))
    resolved = dict(schema)
    for kw in _SCHEMA_COMBINATORS:
        branches = schema[kw] if kw in schema else None
        if type(branches) is list:
            resolved[kw] = [_resolve_schema_refs(b, root, seen) for b in branches]
    return resolved

def _extract_schema_properties(schema: Any, root: Any) -> Dict[str, Any]:
    resolved = _resolve_schema_refs(schema, root)
    if type(resolved) is not dict:
        return {}
    if "properties" in resolved and type(resolved["properties"]) is dict:
        return resolved["properties"]
    merged: Dict[str, Any] = {}
    for kw in _SCHEMA_COMBINATORS:
        branches = resolved[kw] if kw in resolved else None
        if type(branches) is list:
            for b in branches:
                for k, v in _extract_schema_properties(b, root).items():
                    merged.setdefault(k, v)
    return merged

def _extract_schema_types(schema: Any) -> Tuple[str, ...]:
    if type(schema) is not dict:
        return ()
    found: List[str] = []
    raw_type = schema["type"] if "type" in schema else None
    if type(raw_type) is str:
        found.append(raw_type.lower())
    elif type(raw_type) is list:
        for item in raw_type:
            if type(item) is str and item.lower() not in found:
                found.append(item.lower())
    for kw in _SCHEMA_COMBINATORS:
        branches = schema[kw] if kw in schema else None
        if type(branches) is list:
            for b in branches:
                for t in _extract_schema_types(b):
                    if t not in found:
                        found.append(t)
    return tuple(found)

def _find_tool_parameters_schema(tools: Optional[List[Dict[str, Any]]], tool_name: str) -> Dict[str, Any]:
    for tool in tools or ():
        if type(tool) is not dict:
            continue
        raw_fn = tool["function"] if "function" in tool else None
        fn = raw_fn if type(raw_fn) is dict else tool
        if "name" in fn and fn["name"] == tool_name:
            params = fn["parameters"] if "parameters" in fn else None
            return params if type(params) is dict else {}
    return {}

def _coerce_param_value(raw_value: str, field_schema: Any) -> Any:
    stripped = raw_value.strip()
    lower = stripped.lower()
    if lower in _NULL_WORDS:
        return None
    types_allowed = _extract_schema_types(field_schema)
    if not types_allowed:
        return raw_value
    non_null = tuple(t for t in types_allowed if t != "null")
    if non_null == ("string",):
        return raw_value
    if ("boolean" in non_null or "bool" in non_null) and lower in _BOOL_WORDS:
        return _BOOL_WORDS[lower]
    if "integer" in non_null:
        try:
            return int(stripped)
        except ValueError:
            pass
    if "number" in non_null:
        if "." not in stripped and "e" not in lower:
            try:
                return int(stripped)
            except ValueError:
                pass
        try:
            num = float(stripped)
            if math.isfinite(num):
                return num
        except ValueError:
            pass
    if "object" in non_null or "array" in non_null:
        try:
            parsed = json.loads(stripped, parse_constant=_reject_json_constant)
        except (ValueError, TypeError):
            parsed = None
        if ("object" in non_null and type(parsed) is dict) or ("array" in non_null and type(parsed) is list):
            return parsed
    return raw_value

def _coerce_tool_arguments(tool_name: str, raw_args: Dict[str, Any], tools: Optional[List[Dict[str, Any]]]) -> Dict[str, Any]:
    root_schema = _find_tool_parameters_schema(tools, tool_name)
    props = _extract_schema_properties(root_schema, root_schema)
    return {
        k: _coerce_param_value(v, _resolve_schema_refs(props[k] if k in props else None, root_schema)) if type(v) is str else v
        for k, v in raw_args.items()
    }

class _ParseStage(str, Enum):
    IN_THINK = "in_think"
    IN_CONTENT = "in_content"
    IN_TOOL_CALL = "in_tool_call"
    AFTER_TOOLS = "after_tools"
    FINISHED = "finished"

class _ToolParseState(str, Enum):
    SEEK_INVOKE = "seek_invoke"
    IN_INVOKE = "in_invoke"
    IN_PARAM = "in_param"

@dataclass(frozen=True)
class Ernie55StreamEvent:
    kind: str
    text: str = ""
    tool_index: int = -1
    tool_name: Optional[str] = None
    tool_arguments: Optional[str] = None

class Ernie55StreamParser:
    """Streaming and complete parser for ERNIE-5.5 chat protocol completions."""

    def __init__(self, *, start_in_think: bool, tools: Optional[List[Dict[str, Any]]], decoding_mod: Any) -> None:
        self._stage = _ParseStage.IN_THINK if start_in_think else _ParseStage.IN_CONTENT
        self._tools = tools
        self._decoding_mod = decoding_mod
        self._buf = ""
        self._tool_index = -1
        self._emitted_in_think = False
        self._after_tools_leading_ws = True
        self._tool_state = _ToolParseState.SEEK_INVOKE
        self._cur_invoke_parts: List[str] = []
        self._cur_param_open_tag = ""
        self._cur_param_val_parts: List[str] = []
        self.stopped = False
        self._closed = False

    @property
    def has_tool_calls(self) -> bool:
        return self._tool_index >= 0

    def _reset_tool_state(self) -> None:
        self._tool_state = _ToolParseState.SEEK_INVOKE
        self._cur_invoke_parts = []
        self._cur_param_open_tag = ""
        self._cur_param_val_parts = []

    def _emit_invoke_block(self, invoke_xml: str, events: List[Ernie55StreamEvent]) -> None:
        raw = invoke_xml.strip()
        if not raw:
            return
        used_raw_fallback = False
        try:
            parsed_calls = self._decoding_mod._parse_calls(raw, self._tools, "schema")
        except Exception:
            used_raw_fallback = True
            try:
                parsed_calls = self._decoding_mod._parse_calls(raw, self._tools, "raw")
            except (self._decoding_mod.CompletionParseError, ValueError, TypeError) as exc:
                logger.warning("Ernie55StreamParser failed to parse invoke block (%s): %r", exc, raw[:200])
                return
        for call in parsed_calls:
            fn = (call["function"] if "function" in call else None) or {}
            name = (fn["name"] if "name" in fn else None) or ""
            arguments = fn["arguments"] if "arguments" in fn else None
            if arguments is None:
                arguments = "{}"
            if used_raw_fallback and type(arguments) is str:
                try:
                    raw_args = json.loads(arguments)
                except (ValueError, TypeError):
                    raw_args = None
                if type(raw_args) is dict:
                    arguments = json.dumps(_coerce_tool_arguments(name, raw_args, self._tools), ensure_ascii=False, allow_nan=False)
            self._tool_index += 1
            events.append(Ernie55StreamEvent(kind="tool_call", tool_index=self._tool_index, tool_name=name, tool_arguments=arguments))

    def _step_in_think(self, events: List[Ernie55StreamEvent]) -> bool:
        if not self._emitted_in_think:
            stripped = self._buf.lstrip()
            if not stripped:
                return False
            if stripped.startswith(ERNIE_THINK_START):
                self._buf = stripped[len(ERNIE_THINK_START) :]
            elif ERNIE_THINK_START.startswith(stripped):
                return False
        watch = (ERNIE_THINK_END, ERNIE_END_TOKEN, ERNIE_MASK_TOKEN)
        pos, marker = _find_earliest_marker(self._buf, watch)
        if pos >= 0:
            if pos > 0:
                events.append(Ernie55StreamEvent(kind="reasoning", text=self._buf[:pos]))
                self._emitted_in_think = True
            self._buf = self._buf[pos + len(marker) :]
            if marker == ERNIE_THINK_END:
                self._stage = _ParseStage.IN_CONTENT
            else:
                self.stopped, self._stage = True, _ParseStage.FINISHED
            return True
        emit_len = len(self._buf) - _longest_suffix_prefix_len(self._buf, watch)
        if emit_len > 0:
            events.append(Ernie55StreamEvent(kind="reasoning", text=self._buf[:emit_len]))
            self._buf = self._buf[emit_len:]
            self._emitted_in_think = True
        return False

    def _step_in_content(self, events: List[Ernie55StreamEvent]) -> bool:
        watch = (ERNIE_CALL_START, ERNIE_END_TOKEN, ERNIE_MASK_TOKEN)
        pos, marker = _find_earliest_marker(self._buf, watch)
        if pos >= 0:
            if pos > 0:
                events.append(Ernie55StreamEvent(kind="content", text=self._buf[:pos]))
            self._buf = self._buf[pos + len(marker) :]
            if marker == ERNIE_CALL_START:
                self._reset_tool_state()
                self._stage = _ParseStage.IN_TOOL_CALL
            else:
                self.stopped, self._stage = True, _ParseStage.FINISHED
            return True
        emit_len = len(self._buf) - _longest_suffix_prefix_len(self._buf, watch)
        if emit_len > 0:
            events.append(Ernie55StreamEvent(kind="content", text=self._buf[:emit_len]))
            self._buf = self._buf[emit_len:]
        return False

    def _resync_tool_buf(self, markers: Tuple[str, ...], prefix_tag: str, ctx: str) -> Optional[bool]:
        if any(m.startswith(self._buf) for m in markers) or (self._buf.startswith(prefix_tag) and ">" not in self._buf):
            return False
        resync_pos, _ = _find_earliest_marker(self._buf, markers, start=1)
        if resync_pos >= 0:
            logger.warning("Ernie55StreamParser skipping unexpected text inside %s: %r", ctx, self._buf[: min(resync_pos, 120)])
            self._buf = self._buf[resync_pos:]
            return True
        hold = _longest_suffix_prefix_len(self._buf, markers)
        if len(self._buf) > hold:
            self._buf = self._buf[len(self._buf) - hold :]
        return False

    def _step_in_tool_call(self, events: List[Ernie55StreamEvent]) -> bool:
        if self._tool_state == _ToolParseState.SEEK_INVOKE:
            self._buf = self._buf.lstrip()
            if not self._buf:
                return False
            if self._buf.startswith(ERNIE_CALL_END):
                self._buf = self._buf[len(ERNIE_CALL_END) :]
                self._reset_tool_state()
                self._after_tools_leading_ws = True
                self._stage = _ParseStage.AFTER_TOOLS
                return True
            for stop_tok in _STOP_MARKERS:
                if self._buf.startswith(stop_tok):
                    self._buf = self._buf[len(stop_tok) :]
                    self._reset_tool_state()
                    self.stopped, self._stage = True, _ParseStage.FINISHED
                    return True
            m = _INVOKE_OPEN_RE.match(self._buf)
            if m is not None:
                self._cur_invoke_parts = [m.group(0)]
                self._buf = self._buf[m.end() :]
                self._tool_state = _ToolParseState.IN_INVOKE
                return True
            return bool(self._resync_tool_buf((ERNIE_INVOKE_PREFIX, ERNIE_CALL_END, ERNIE_END_TOKEN, ERNIE_MASK_TOKEN), ERNIE_INVOKE_PREFIX, "tool_call block"))

        if self._tool_state == _ToolParseState.IN_INVOKE:
            self._buf = self._buf.lstrip()
            if not self._buf:
                return False
            if self._buf.startswith(ERNIE_INVOKE_END):
                self._buf = self._buf[len(ERNIE_INVOKE_END) :]
                self._cur_invoke_parts.append(ERNIE_INVOKE_END)
                invoke_xml = "".join(self._cur_invoke_parts)
                self._reset_tool_state()
                self._emit_invoke_block(invoke_xml, events)
                return True
            m = _PARAM_OPEN_RE.match(self._buf)
            if m is not None:
                self._cur_param_open_tag, self._cur_param_val_parts = m.group(0), []
                self._buf = self._buf[m.end() :]
                self._tool_state = _ToolParseState.IN_PARAM
                return True
            if self._buf.startswith(ERNIE_CALL_END):
                logger.warning("Ernie55StreamParser discarding unclosed <invoke> before </ernie:tool_call>")
                self._buf = self._buf[len(ERNIE_CALL_END) :]
                self._reset_tool_state()
                self._after_tools_leading_ws = True
                self._stage = _ParseStage.AFTER_TOOLS
                return True
            for stop_tok in _STOP_MARKERS:
                if self._buf.startswith(stop_tok):
                    logger.warning("Ernie55StreamParser discarding truncated <invoke> at stop token")
                    self._buf = self._buf[len(stop_tok) :]
                    self._reset_tool_state()
                    self.stopped, self._stage = True, _ParseStage.FINISHED
                    return True
            return bool(self._resync_tool_buf((ERNIE_PARAM_PREFIX, ERNIE_INVOKE_END, ERNIE_CALL_END, ERNIE_END_TOKEN, ERNIE_MASK_TOKEN), ERNIE_PARAM_PREFIX, "<invoke>"))

        param_watch = (ERNIE_PARAM_END, ERNIE_END_TOKEN, ERNIE_MASK_TOKEN)
        pos, marker = _find_earliest_marker(self._buf, param_watch)
        if pos >= 0:
            if marker == ERNIE_PARAM_END:
                self._cur_param_val_parts.append(self._buf[:pos])
                self._cur_invoke_parts.append(self._cur_param_open_tag + "".join(self._cur_param_val_parts) + ERNIE_PARAM_END)
                self._cur_param_open_tag, self._cur_param_val_parts = "", []
                self._buf = self._buf[pos + len(ERNIE_PARAM_END) :]
                self._tool_state = _ToolParseState.IN_INVOKE
                return True
            logger.warning("Ernie55StreamParser discarding truncated <parameter> at stop token")
            self._buf = self._buf[pos + len(marker) :]
            self._reset_tool_state()
            self.stopped, self._stage = True, _ParseStage.FINISHED
            return True
        emit_len = len(self._buf) - _longest_suffix_prefix_len(self._buf, param_watch)
        if emit_len > 0:
            self._cur_param_val_parts.append(self._buf[:emit_len])
            self._buf = self._buf[emit_len:]
        return False

    def _step_after_tools(self) -> bool:
        if self._after_tools_leading_ws:
            self._buf = self._buf.lstrip()
            if not self._buf:
                return False
        for stop_tok in _STOP_MARKERS:
            if self._buf.startswith(stop_tok):
                self._buf, self.stopped, self._stage = "", True, _ParseStage.FINISHED
                return True
        if self._buf.startswith(ERNIE_CALL_START):
            self._buf = self._buf[len(ERNIE_CALL_START) :]
            self._reset_tool_state()
            self._stage = _ParseStage.IN_TOOL_CALL
            return True
        if any(m.startswith(self._buf) for m in (ERNIE_CALL_START, ERNIE_END_TOKEN, ERNIE_MASK_TOKEN)):
            return False
        self._after_tools_leading_ws = False
        self._stage = _ParseStage.IN_CONTENT
        return True

    def feed(self, text: str) -> List[Ernie55StreamEvent]:
        if self._closed or self._stage == _ParseStage.FINISHED or not text:
            return []
        self._buf += text
        events: List[Ernie55StreamEvent] = []
        while self._buf and self._stage != _ParseStage.FINISHED:
            if self._stage == _ParseStage.IN_THINK:
                progressed = self._step_in_think(events)
            elif self._stage == _ParseStage.IN_CONTENT:
                progressed = self._step_in_content(events)
            elif self._stage == _ParseStage.IN_TOOL_CALL:
                progressed = self._step_in_tool_call(events)
            else:
                progressed = self._step_after_tools()
            if not progressed:
                break
        return self._merge_events(events)

    def finish(self) -> List[Ernie55StreamEvent]:
        if self._closed:
            return []
        self._closed = True
        events: List[Ernie55StreamEvent] = []
        while self._buf and self._stage == _ParseStage.IN_TOOL_CALL and self._step_in_tool_call(events):
            pass
        if self._stage == _ParseStage.IN_TOOL_CALL:
            unclosed_param_tail = (
                "".join(self._cur_param_val_parts) + self._buf
                if self._tool_state == _ToolParseState.IN_PARAM
                else ""
            )
            if self._tool_state != _ToolParseState.SEEK_INVOKE:
                logger.warning("Ernie55StreamParser dropping truncated tool call at EOF (state=%s)", self._tool_state.value)
            self._reset_tool_state()
            close_match = _CLOSED_INVOKE_CALL_END_RE.search(unclosed_param_tail) if unclosed_param_tail else None
            if close_match is not None:
                self._buf = unclosed_param_tail[close_match.end() :]
                self._after_tools_leading_ws = True
                self._stage = _ParseStage.AFTER_TOOLS
                while self._buf and self._stage != _ParseStage.FINISHED:
                    progressed = (
                        self._step_after_tools()
                        if self._stage == _ParseStage.AFTER_TOOLS
                        else (
                            self._step_in_content(events)
                            if self._stage == _ParseStage.IN_CONTENT
                            else (
                                self._step_in_tool_call(events)
                                if self._stage == _ParseStage.IN_TOOL_CALL
                                else False
                            )
                        )
                    )
                    if not progressed:
                        break
        if self._stage == _ParseStage.IN_THINK and self._buf:
            if not self._emitted_in_think:
                stripped = self._buf.lstrip()
                if stripped.startswith(ERNIE_THINK_START):
                    self._buf = stripped[len(ERNIE_THINK_START) :]
                elif ERNIE_THINK_START.startswith(stripped) and len(stripped) >= 3:
                    self._buf = ""
            cleaned = _trim_trailing_partial_control_tag(
                self._buf, (ERNIE_THINK_END, ERNIE_END_TOKEN, ERNIE_MASK_TOKEN)
            )
            if cleaned:
                events.append(Ernie55StreamEvent(kind="reasoning", text=cleaned))
        elif self._stage == _ParseStage.IN_CONTENT and self._buf:
            cleaned = _trim_trailing_partial_control_tag(
                self._buf, (ERNIE_CALL_START, ERNIE_END_TOKEN, ERNIE_MASK_TOKEN)
            )
            if cleaned:
                events.append(Ernie55StreamEvent(kind="content", text=cleaned))
        elif self._stage == _ParseStage.AFTER_TOOLS and self._buf:
            tail = self._buf.lstrip() if self._after_tools_leading_ws else self._buf
            tail = _trim_trailing_partial_control_tag(
                tail, (ERNIE_CALL_START, ERNIE_END_TOKEN, ERNIE_MASK_TOKEN)
            )
            if any(m.startswith(tail) for m in (ERNIE_CALL_START, ERNIE_END_TOKEN, ERNIE_MASK_TOKEN)):
                tail = ""
            if tail and tail not in _STOP_MARKERS:
                events.append(Ernie55StreamEvent(kind="content", text=tail))
        elif self._stage == _ParseStage.IN_TOOL_CALL:
            self._reset_tool_state()
        self._buf = ""
        return self._merge_events(events)

    @staticmethod
    def _merge_events(events: List[Ernie55StreamEvent]) -> List[Ernie55StreamEvent]:
        merged: List[Ernie55StreamEvent] = []
        for event in events:
            if merged and event.kind in ("reasoning", "content") and merged[-1].kind == event.kind:
                prev = merged.pop()
                event = Ernie55StreamEvent(kind=event.kind, text=prev.text + event.text)
            merged.append(event)
        return merged

class _Ernie55StreamStatus(StreamStatus):
    def __init__(self, request: ChatCompletionRequest, *, start_in_think: bool, tools: Optional[List[Dict[str, Any]]], decoding_mod: Any) -> None:
        super().__init__(request)
        self.call_prefix = uuid.uuid4().hex[:16]
        self.parser = Ernie55StreamParser(start_in_think=start_in_think, tools=tools, decoding_mod=decoding_mod)

def _as_dict(value: Any) -> Dict[str, Any]:
    if value is None:
        return {}
    if type(value) is dict:
        return dict(value)
    try:
        return dict(value)
    except (TypeError, ValueError):
        return {}

def _read_optional_request_field(request: Any, key: str) -> Any:
    try:
        if key == "parallel_tool_calls":
            return request.parallel_tool_calls
        if key == "continue_final_message":
            return request.continue_final_message
    except AttributeError:
        pass
    try:
        extra = request.model_extra
    except AttributeError:
        extra = None
    return extra[key] if type(extra) is dict and key in extra else None

def _convert_content(content: Any) -> Any:
    if content is None or type(content) is str:
        return content
    blocks: List[Dict[str, Any]] = []
    for part in content:
        try:
            blocks.append(part.model_dump(mode="json", exclude_none=True))
        except AttributeError:
            try:
                blocks.append(dict(part))
            except (TypeError, ValueError):
                blocks.append({"type": "text", "text": str(part)})
    return blocks

def _convert_message(msg: ChatMessage) -> Dict[str, Any]:
    if type(msg) is dict:
        raw_role = msg["role"] if "role" in msg else ""
        content_raw = msg["content"] if "content" in msg else None
        out: Dict[str, Any] = {"role": "system" if str(raw_role) == "developer" else str(raw_role), "content": _convert_content(content_raw)}
        for k in ("name", "tool_call_id", "reasoning_content"):
            if k in msg and msg[k] is not None:
                out[k] = msg[k]
        raw_tcs = msg["tool_calls"] if "tool_calls" in msg else None
    else:
        try:
            raw_role = msg.role.value
        except AttributeError:
            raw_role = msg.role
        out = {"role": "system" if str(raw_role) == "developer" else str(raw_role), "content": _convert_content(msg.content)}
        for k, v in (("name", msg.name), ("tool_call_id", msg.tool_call_id), ("reasoning_content", msg.reasoning_content)):
            if v is not None:
                out[k] = v
        raw_tcs = msg.tool_calls
    if raw_tcs:
        calls: List[Dict[str, Any]] = []
        for tc in raw_tcs:
            try:
                tc_dict = tc.model_dump(mode="json", exclude_none=True)
            except AttributeError:
                tc_dict = dict(tc)
            fn = tc_dict["function"] if "function" in tc_dict else None
            if fn is not None and ("arguments" not in fn or not fn["arguments"]):
                fn["arguments"] = "{}"
            calls.append(tc_dict)
        out["tool_calls"] = calls
    return out

class Ernie55Renderer(ReasoningToolBaseRenderer):
    """OpenAI renderer for ``ernie5_5`` and ``ernie5_5_moe`` models."""

    def __init__(self, tokenizer: BaseTokenizer, renderer_params: RendererParams, generate_env_config: Any,
        render_config: Any = None, ckpt_path: Optional[str] = None, misc_config: Any = None, vit_config: Any = None,
    ) -> None:
        ckpt_cand = ckpt_path or renderer_params.ckpt_path or ""
        try:
            tok_dir = tokenizer.path or ""
        except AttributeError:
            tok_dir = ""
        proto_dir = ckpt_cand if _has_chat_protocol_files(ckpt_cand) else (tok_dir if _has_chat_protocol_files(tok_dir) else "")
        self._proto_dir = proto_dir
        self._is_chat_protocol = bool(proto_dir)
        self._encoding_mod, self._decoding_mod = _load_ernie_protocol_modules(proto_dir) if proto_dir else (None, None)
        self._base_renderer: Optional[BasicRenderer] = None
        super().__init__(tokenizer, renderer_params, generate_env_config, render_config, ckpt_path, misc_config, vit_config)
        if not self._is_chat_protocol:
            self._base_renderer = BasicRenderer(tokenizer, renderer_params, generate_env_config, render_config, ckpt_path, misc_config, vit_config)
            self.chat_template = self._base_renderer.chat_template

    @override
    def _setup_stop_words(self) -> None:
        if self._is_chat_protocol:
            self.add_extra_stop_words([ERNIE_END_TOKEN, ERNIE_MASK_TOKEN])

    @override
    def _setup_chat_template(self, template_file_name: str = "chat_template.jinja") -> None:
        if self._is_chat_protocol:
            self.chat_template = None
        else:
            super()._setup_chat_template(template_file_name)

    @override
    def get_all_extra_stop_word_ids_list(self) -> List[List[int]]:
        return self._base_renderer.get_all_extra_stop_word_ids_list() if self._base_renderer is not None else super().get_all_extra_stop_word_ids_list()

    @override
    def get_renderer_info(self) -> RendererInfo:
        return self._base_renderer.get_renderer_info() if self._base_renderer is not None else super().get_renderer_info()

    def _resolve_end_think_token_ids(self) -> List[int]:
        try:
            unk_id = self.tokenizer.unk_token_id
        except AttributeError:
            unk_id = None
        try:
            token_id = self.tokenizer.convert_tokens_to_ids(ERNIE_THINK_END)
        except AttributeError:
            token_id = None
        if type(token_id) is int and token_id >= 0 and token_id != unk_id:
            return [token_id]
        try:
            return list(self.tokenizer.encode(ERNIE_THINK_END, add_special_tokens=False))
        except TypeError:
            return list(self.tokenizer.encode(ERNIE_THINK_END))

    @override
    def apply_chat_completion_constraints(self, request: ChatCompletionRequest, generate_config: GenerateConfig) -> None:
        if self._base_renderer is not None:
            self._base_renderer.apply_chat_completion_constraints(request, generate_config)
            return
        self._validate_tool_choice(request)
        ctk = self._merged_chat_template_kwargs(request)
        self._validate_reasoning_effort(request, ctk)
        thinking_enabled = (
            generate_config.in_think_mode or generate_config.thinking_mode == ThinkingMode.ENABLED
            or (generate_config.thinking_mode == ThinkingMode.UNSPECIFIED and self.in_think_mode(request))
        )
        if not thinking_enabled:
            return
        env_end_id = -1
        if self.generate_env_config is not None:
            try:
                env_end_id = self.generate_env_config.think_end_token_id
            except AttributeError:
                env_end_id = -1
        if env_end_id == -1:
            end_ids = self._resolve_end_think_token_ids()
            if end_ids:
                generate_config.end_think_token_ids = end_ids

    @override
    def get_reasoning_format(self) -> ReasoningFormat:
        if self._base_renderer is not None:
            return self._base_renderer.get_reasoning_format()
        return ReasoningFormat(tag_begin="", tag_end=ERNIE_THINK_END, suffix="")

    @staticmethod
    def _merged_chat_template_kwargs(request: ChatCompletionRequest) -> Dict[str, Any]:
        merged = _as_dict(request.extra_configs.chat_template_kwargs) if request.extra_configs is not None else {}
        merged.update(_as_dict(request.chat_template_kwargs))
        return merged

    @staticmethod
    def _resolve_continue_final_message(request: ChatCompletionRequest, ctk: Dict[str, Any]) -> bool:
        raw = _read_optional_request_field(request, "continue_final_message")
        if raw is None and "continue_final_message" in ctk:
            raw = ctk["continue_final_message"]
        return False if (raw is None or raw in _FALSY_SWITCH_VALUES) else bool(raw)

    @staticmethod
    def _normalize_options(request: ChatCompletionRequest, ctk: Dict[str, Any]) -> Dict[str, Any]:
        options = _as_dict(ctk["options"] if "options" in ctk else None)
        if "thinking_mode" in options and options["thinking_mode"] == "False":
            options["thinking_mode"] = "false"
        raw_parallel = _read_optional_request_field(request, "parallel_tool_calls")
        if raw_parallel is None and "parallel_tool_calls" in ctk:
            raw_parallel = ctk["parallel_tool_calls"]
        if raw_parallel is not None:
            if raw_parallel in _FALSY_SWITCH_VALUES:
                options["parallel_tool_calls"] = False
            elif raw_parallel in _TRUTHY_SWITCH_VALUES:
                options["parallel_tool_calls"] = True
            else:
                options["parallel_tool_calls"] = raw_parallel
        elif "parallel_tool_calls" in options and options["parallel_tool_calls"] == "False":
            options["parallel_tool_calls"] = False
        return options

    def _resolve_enable_thinking(self, request: ChatCompletionRequest, ctk: Dict[str, Any]) -> bool:
        options = _as_dict(ctk["options"] if "options" in ctk else None)
        raw_effort = (
            request.reasoning_effort
            if request.reasoning_effort is not None
            else (ctk["reasoning_effort"] if "reasoning_effort" in ctk else None)
        )
        ctk_enable = ctk["enable_thinking"] if "enable_thinking" in ctk else None
        ctk_mode = ctk["thinking_mode"] if "thinking_mode" in ctk else None
        opt_mode = options["thinking_mode"] if "thinking_mode" in options else None
        if (
            request.disable_thinking() or (request.thinking is not None and request.thinking.type == "disabled")
            or ctk_enable in _FALSY_SWITCH_VALUES or ctk_mode == "disabled"
            or opt_mode in _THINKING_MODE_OFF_VALUES or raw_effort == "none"
        ):
            return False
        if (
            request.enable_thinking is True or ctk_enable in (True, "true", "True")
            or (request.thinking is not None and request.thinking.type == "enabled")
        ):
            return True
        explicit = request.get_explicit_thinking_mode()
        return explicit != ThinkingMode.DISABLED if explicit is not None else True

    def _validate_reasoning_effort(self, request: ChatCompletionRequest, ctk: Dict[str, Any]) -> Optional[str]:
        raw_effort = (
            request.reasoning_effort
            if request.reasoning_effort is not None
            else (ctk["reasoning_effort"] if "reasoning_effort" in ctk else None)
        )
        if raw_effort is None:
            return None
        try:
            return normalize_ernie55_reasoning_effort(raw_effort)
        except ValueError as exc:
            raise FtRuntimeException(ExceptionType.INVALID_PARAMS, str(exc)) from exc

    def _resolve_reasoning_effort(self, request: ChatCompletionRequest, ctk: Dict[str, Any], enable_thinking: bool) -> Any:
        norm = self._validate_reasoning_effort(request, ctk)
        return self._encoding_mod.MISSING if (not enable_thinking or norm is None or norm == "none") else norm

    @staticmethod
    def _raw_tools(request: ChatCompletionRequest) -> List[Dict[str, Any]]:
        if request.tools:
            return [t.model_dump(mode="json", exclude_none=True) for t in request.tools]
        if request.functions:
            return [{"type": "function", "function": f.model_dump(mode="json", exclude_none=True)} for f in request.functions]
        return []

    @classmethod
    def _validate_tool_choice(cls, request: ChatCompletionRequest) -> None:
        tc = request.tool_choice
        if tc is None or tc in ("auto", "none"):
            return
        try:
            chosen_name = get_tool_choice_function_name(tc)
        except ValueError as exc:
            raise FtRuntimeException(ExceptionType.INVALID_PARAMS, str(exc)) from exc
        raw_tools = cls._raw_tools(request)
        if tc == "required":
            if not raw_tools:
                raise FtRuntimeException(ExceptionType.INVALID_PARAMS, "tool_choice='required' requires non-empty tools")
            return
        if not raw_tools:
            raise FtRuntimeException(ExceptionType.INVALID_PARAMS, "tool_choice function requires non-empty tools")
        if not any(
            (fn := ((t["function"] if "function" in t else None) or {})) and "name" in fn and fn["name"] == chosen_name
            for t in raw_tools
        ):
            raise FtRuntimeException(ExceptionType.INVALID_PARAMS, f"tool_choice function {chosen_name!r} is not in tools")

    @classmethod
    def _effective_tools(cls, request: ChatCompletionRequest) -> Optional[List[Dict[str, Any]]]:
        cls._validate_tool_choice(request)
        if request.tool_choice == "none":
            return None
        raw_tools = cls._raw_tools(request)
        if not raw_tools:
            return None
        chosen = get_tool_choice_function_name(request.tool_choice)
        return (
            raw_tools
            if chosen is None
            else [
                t
                for t in raw_tools
                if (fn := ((t["function"] if "function" in t else None) or {}))
                and "name" in fn
                and fn["name"] == chosen
            ]
        )

    @override
    def resolve_thinking_mode(self, request: ChatCompletionRequest) -> ThinkingMode:
        if self._base_renderer is not None:
            return self._base_renderer.resolve_thinking_mode(request)
        return ThinkingMode.ENABLED if self.in_think_mode(request) else ThinkingMode.DISABLED

    @override
    def in_think_mode(self, request: ChatCompletionRequest) -> bool:
        if self._base_renderer is not None:
            return self._base_renderer.in_think_mode(request)
        return self._resolve_enable_thinking(request, self._merged_chat_template_kwargs(request))

    @override
    def should_process_think(self, request: ChatCompletionRequest) -> bool:
        return self._base_renderer.should_process_think(request) if self._base_renderer is not None else False

    @override
    def render_chat(self, request: ChatCompletionRequest) -> RenderedInputs:
        if self._base_renderer is not None:
            return self._base_renderer.render_chat(request)
        ctk = self._merged_chat_template_kwargs(request)
        enable_thinking = self._resolve_enable_thinking(request, ctk)
        reasoning_effort = self._resolve_reasoning_effort(request, ctk, enable_thinking)
        continue_final = self._resolve_continue_final_message(request, ctk)
        add_gen = (
            ctk["add_generation_prompt"] not in _FALSY_SWITCH_VALUES and bool(ctk["add_generation_prompt"])
            if "add_generation_prompt" in ctk and ctk["add_generation_prompt"] is not None
            else not continue_final
        )
        normalized_options = self._normalize_options(request, ctk)
        forward_ctk = {k: v for k, v in ctk.items() if k != "options"}
        try:
            rendered = self._encoding_mod.render_chat([_convert_message(m) for m in request.messages],
                tools=self._effective_tools(request), add_generation_prompt=add_gen,
                continue_final_message=continue_final, enable_thinking=enable_thinking,
                reasoning_effort=reasoning_effort,
                system_settings=ctk["system_settings"] if "system_settings" in ctk else None,
                agent_storage=ctk["agent_storage"] if "agent_storage" in ctk else None,
                examples=ctk["examples"] if "examples" in ctk else None,
                options=normalized_options or None, chat_template_kwargs=forward_ctk or None,
            )
        except (ValueError, TypeError) as exc:
            raise FtRuntimeException(ExceptionType.INVALID_PARAMS, str(exc)) from exc
        try:
            input_ids = list(self.tokenizer.tokenizer.encode_segments(rendered.segments))
        except AttributeError:
            input_ids = _encode_segments_fallback(rendered.segments, self.tokenizer)
        return RenderedInputs(input_ids=input_ids, rendered_prompt=rendered.text)

    @override
    async def render_response_stream(self, output_generator: AsyncGenerator[GenerateOutputs, None],
        request: ChatCompletionRequest, generate_config: GenerateConfig,
    ) -> AsyncGenerator[StreamResponseObject, None]:
        gen = (
            self._base_renderer.render_response_stream(output_generator, request, generate_config)
            if self._base_renderer is not None
            else super().render_response_stream(output_generator, request, generate_config)
        )
        async for chunk in gen:
            yield chunk

    @override
    async def _create_status_list(self, n: int, request: ChatCompletionRequest) -> List[StreamStatus]:
        ctk = self._merged_chat_template_kwargs(request)
        start_think = self._resolve_enable_thinking(request, ctk) and not self._resolve_continue_final_message(request, ctk)
        tools = self._effective_tools(request)
        return [_Ernie55StreamStatus(request, start_in_think=start_think, tools=tools, decoding_mod=self._decoding_mod) for _ in range(n)]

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
                think_status.think_tokens = min(item.output_length, think_status.think_tokens + c) if item.output_length > 0 else think_status.think_tokens + c
            elif not msg.content and not msg.tool_calls:
                think_status.think_tokens = max(think_status.think_tokens, item.output_length) if item.output_length > 0 else think_status.think_tokens + self._count_text_tokens(msg.reasoning_content)
            else:
                c = self._count_text_tokens(msg.reasoning_content)
                think_status.think_tokens = max(think_status.think_tokens, min(item.output_length, think_status.think_tokens + c)) if item.output_length > 0 else think_status.think_tokens + c
        return msg

    @staticmethod
    def _events_to_delta_message(status: _Ernie55StreamStatus, events: List[Ernie55StreamEvent]) -> DeltaMessage:
        content_parts, reasoning_parts, tool_calls = [], [], []
        for ev in events:
            if ev.kind == "content":
                content_parts.append(ev.text)
            elif ev.kind == "reasoning":
                reasoning_parts.append(ev.text)
            elif ev.kind == "tool_call":
                tool_calls.append(ToolCall(index=ev.tool_index, id=f"call_{status.call_prefix}_{ev.tool_index}", type="function", function=FunctionCall(name=ev.tool_name, arguments=ev.tool_arguments or "{}")))
        return DeltaMessage(content="".join(content_parts) or None, reasoning_content="".join(reasoning_parts) or None, tool_calls=tool_calls or None)

    @override
    async def _process_single_token_delta(
        self, status: Any, delta_text: str, output: GenerateOutput, stop_words_str: List[str], stop_word_slice_list: List[str], is_streaming: bool
    ) -> Optional[OutputDelta]:
        if status.compact_logprobs:
            status.reasoning_logprob_text += delta_text
        raw_text = status.delta_output_string + delta_text
        original_len = len(raw_text)
        text, should_buffer = self._process_stop_words(raw_text, stop_words_str, stop_word_slice_list, is_streaming, status)
        if status.compact_logprobs and len(text) < original_len:
            removed = original_len - len(text)
            status.reasoning_logprob_text = status.reasoning_logprob_text[:-removed]
            status.reasoning_logprob_stopped = True
        if should_buffer:
            status.delta_output_string = text
            return None
        status.delta_output_string = ""
        events = status.parser.feed(text)
        if status.parser.stopped and status.finish_reason is None:
            status.finish_reason = FinisheReason.stop
        if not events:
            return None
        if status.compact_logprobs:
            status.reasoning_logprob_ready_text = status.reasoning_logprob_text
        return OutputDelta(output_str=self._events_to_delta_message(status, events),
            logprobs=(None if status.compact_logprobs else await self._generate_log_probs(status, output)),
            input_length=output.aux_info.input_len,
            output_length=output.aux_info.output_len, reuse_length=output.aux_info.reuse_len,
            multimodal_lengths=output.aux_info.multimodal_lengths,
        )

    @override
    async def _flush_buffer(self, buffer_list: List[Any], stop_words_str: List[str], is_streaming: bool, think_status_list: List[Any]):
        items: List[OutputDelta] = []
        for status in buffer_list:
            if status.output is None:
                raise RuntimeError("last output should not be None")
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
            if pending:
                raw_len = len(pending)
                pending, _ = self._process_stop_words(pending, stop_words_str, [], False, status)
                if status.compact_logprobs and len(pending) < raw_len:
                    status.reasoning_logprob_text = status.reasoning_logprob_text[: -(raw_len - len(pending))]
            events = status.parser.feed(pending) + status.parser.finish()
            if status.parser.stopped and status.finish_reason is None:
                status.finish_reason = FinisheReason.stop
            has_any = bool(events)
            if status.compact_logprobs:
                if has_any and status.reasoning_logprob_text:
                    status.reasoning_logprob_ready_text = status.reasoning_logprob_text
                logprobs = self._take_reasoning_compact_logprobs(status) if has_any else None
            else:
                logprobs = await self._generate_log_probs(status, status.output) if has_any else None
            aux = status.output.aux_info
            items.append(OutputDelta(output_str=self._events_to_delta_message(status, events), logprobs=logprobs, input_length=aux.input_len, output_length=aux.output_len, reuse_length=aux.reuse_len, multimodal_lengths=aux.multimodal_lengths))
        return await self._generate_stream_response(items, think_status_list)

    @override
    async def _generate_final(self, buffer_list: List[Any], request: ChatCompletionRequest, think_status_list: List[Any]):
        for status in buffer_list:
            if status.parser.has_tool_calls and status.finish_reason in (None, FinisheReason.stop):
                status.finish_reason = FinisheReason.tool_calls
        return await super()._generate_final(buffer_list, request, think_status_list)

register_renderer("ernie5_5", Ernie55Renderer)
register_renderer("ernie5_5_moe", Ernie55Renderer)

__all__ = ["ERNIE_CALL_END", "ERNIE_CALL_START", "ERNIE_END_TOKEN", "ERNIE_INVOKE_END", "ERNIE_INVOKE_PREFIX",
    "ERNIE_MASK_TOKEN", "ERNIE_PARAM_END", "ERNIE_PARAM_PREFIX", "ERNIE_START_TOKEN", "ERNIE_THINK_END",
    "ERNIE_THINK_START", "Ernie55Renderer", "Ernie55StreamEvent", "Ernie55StreamParser",
]
