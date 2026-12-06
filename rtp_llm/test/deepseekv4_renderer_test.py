import copy
import importlib.util
import json
import os
from pathlib import Path
from unittest import IsolatedAsyncioTestCase, TestCase, main, skipUnless
from unittest.mock import AsyncMock, Mock

import torch

from rtp_llm.config.exceptions import ExceptionType, FtRuntimeException
from rtp_llm.config.generate_config import GenerateConfig, ThinkingMode
from rtp_llm.config.py_config_modules import GenerateEnvConfig
from rtp_llm.openai.api_datatype import (
    ChatCompletionRequest,
    ChatCompletionResponseStreamChoice,
    ContentPart,
    ContentPartTypeEnum,
    DeltaMessage,
    FinisheReason,
    FunctionCall,
    GPTFunctionDefinition,
    GPTToolDefinition,
    ImageURL,
    RoleEnum,
    ToolCall,
)
from rtp_llm.openai.renderers.custom_renderer import (
    CustomChatRenderer,
    RendererParams,
    StreamResponseObject,
)
from rtp_llm.openai.renderers.deepseekv4_renderer import DeepseekV4Renderer
from rtp_llm.openai.renderers.reasoning_tool_base_renderer import (
    ReasoningToolStreamStatus,
)
from rtp_llm.openai.renderers.sglang_helpers.entrypoints.openai.protocol import (
    Function,
    Tool,
)
from rtp_llm.openai.renderers.sglang_helpers.function_call.deepseekv4_detector import (
    DeepSeekV4Detector,
)
from rtp_llm.openai.renderers.sglang_helpers.reasoning_parser import ReasoningParser
from rtp_llm.utils.base_model_datatypes import AuxInfo, GenerateOutput, GenerateOutputs

DSV4_ENCODING_PATH = Path(
    os.environ.get(
        "DSV4_ENCODING_PATH",
        "/mnt/nas1/hf/DeepSeek-V4-Flash/encoding/encoding_dsv4.py",
    )
)
VLLM_DSV4_ENCODING_PATH = Path(
    os.environ.get(
        "VLLM_DSV4_ENCODING_PATH",
        "/data0/baowending.bwd/vllm/vllm/tokenizers/deepseek_v4_encoding.py",
    )
)


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeTokenizer:
    eos_token_id = 1

    def __init__(self):
        self.encode_calls = []

    def encode(self, prompt: str, **kwargs):
        self.encode_calls.append((prompt, kwargs))
        return [ord(ch) for ch in prompt]

    def decode(self, token_ids, **kwargs):
        if isinstance(token_ids, int):
            token_ids = [token_ids]
        return "".join(chr(token_id) for token_id in token_ids)


def _make_renderer(encoding_module):
    renderer = DeepseekV4Renderer.__new__(DeepseekV4Renderer)
    renderer.encoding_module = encoding_module
    renderer.tokenizer = FakeTokenizer()
    renderer.think_mode = False
    renderer.default_thinking_mode = ThinkingMode.DISABLED
    return renderer


def _tool_dicts():
    return [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather for a city",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }
    ]


def _rtp_tools():
    return [
        GPTToolDefinition(
            type="function",
            function=GPTFunctionDefinition(**tool["function"]),
        )
        for tool in _tool_dicts()
    ]


def _rtp_two_tools():
    tools = _tool_dicts() + [
        {
            "type": "function",
            "function": {
                "name": "search",
                "description": "Search documents",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                },
            },
        }
    ]
    return [
        GPTToolDefinition(
            type="function",
            function=GPTFunctionDefinition(**tool["function"]),
        )
        for tool in tools
    ]


def _rtp_messages_with_tools(messages, tools):
    expected_messages = copy.deepcopy(messages)
    if not tools:
        return expected_messages

    has_system = False
    for message in expected_messages:
        if message["role"] == "system":
            message["tools"] = copy.deepcopy(tools)
            has_system = True
            break
    if not has_system:
        expected_messages.insert(
            0, {"role": "system", "content": "", "tools": copy.deepcopy(tools)}
        )
    return expected_messages


def _normalize_effort(effort):
    if not isinstance(effort, str) or effort == "none":
        return None
    if effort in ("low", "medium"):
        return None
    return "max" if effort == "xhigh" else effort


def _rtp_expected_prompt(
    encoding_module,
    messages,
    tools=None,
    thinking_mode="chat",
    reasoning_effort=None,
    drop_thinking=True,
    add_default_bos_token=True,
):
    return encoding_module.encode_messages(
        _rtp_messages_with_tools(messages, tools),
        thinking_mode=thinking_mode,
        drop_thinking=drop_thinking,
        add_default_bos_token=add_default_bos_token,
        reasoning_effort=_normalize_effort(reasoning_effort),
    )


class DeepseekV4ToolChoiceConstraintTest(TestCase):
    def setUp(self):
        self.renderer = DeepseekV4Renderer.__new__(DeepseekV4Renderer)

    def test_named_tool_choice_filters_structural_tag_tools(self):
        request = ChatCompletionRequest(
            messages=[{"role": "user", "content": "Search docs"}],
            tools=_rtp_two_tools(),
            tool_choice={"type": "function", "function": {"name": "search"}},
        )
        config = GenerateConfig()

        self.renderer.apply_chat_completion_constraints(request, config)

        tag = json.loads(config.structural_tag)
        invoke_info = DeepSeekV4Detector().structure_info()("search")
        self.assertEqual(tag["type"], "structural_tag")
        self.assertEqual(
            [item["begin"] for item in tag["format"]["content"]["tags"]],
            [invoke_info.begin],
        )
        self.assertIs(tag["format"]["content"]["stop_after_first"], True)

    def test_required_tool_choice_keeps_all_tools_and_allows_multiple_calls(self):
        request = ChatCompletionRequest(
            messages=[{"role": "user", "content": "Search weather"}],
            tools=_rtp_two_tools(),
            tool_choice="required",
        )
        config = GenerateConfig()

        self.renderer.apply_chat_completion_constraints(request, config)

        tag = json.loads(config.structural_tag)
        get_info = DeepSeekV4Detector().structure_info()
        self.assertEqual(tag["type"], "structural_tag")
        self.assertEqual(
            [item["begin"] for item in tag["format"]["content"]["tags"]],
            [get_info("get_weather").begin, get_info("search").begin],
        )
        self.assertIs(tag["format"]["content"]["stop_after_first"], False)

    def test_forced_tool_choice_rejects_existing_grammar_constraints(self):
        request = ChatCompletionRequest(
            messages=[{"role": "user", "content": "Weather?"}],
            tools=_rtp_tools(),
            tool_choice="required",
        )
        cases = [
            GenerateConfig(json_format=True),
            GenerateConfig(json_schema={"type": "object"}),
            GenerateConfig(regex=".*"),
            GenerateConfig(ebnf='root ::= "x"'),
            GenerateConfig(structural_tag={"format": {"type": "tag"}}),
            GenerateConfig(response_format={"type": "json_object"}),
        ]

        for config in cases:
            with self.subTest(config=config):
                with self.assertRaisesRegex(
                    FtRuntimeException,
                    "tool_choice forced tool-call decoding conflicts",
                ):
                    self.renderer.apply_chat_completion_constraints(request, config)


@skipUnless(
    DSV4_ENCODING_PATH.exists(),
    "DeepSeek V4 encoding reference file is not available",
)
class DeepseekV4RendererTest(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.encoding = _load_module("rtp_dsv4_encoding_for_test", DSV4_ENCODING_PATH)

    def setUp(self):
        self.renderer = _make_renderer(self.encoding)

    def test_default_renderer_behavior_is_unchanged(self):
        messages = [{"role": "user", "content": "Hello"}]
        request = ChatCompletionRequest(messages=messages)

        rendered = self.renderer.render_chat(request)
        expected = _rtp_expected_prompt(self.encoding, messages)

        self.assertEqual(rendered.rendered_prompt, expected)
        self.assertEqual(self.renderer.tokenizer.encode_calls[-1], (expected, {}))
        self.assertEqual(self.renderer.tokenizer.decode(rendered.input_ids), expected)

    def test_existing_think_mode_env_path_is_unchanged(self):
        # The real renderer constructor derives both fields from THINK_MODE.
        self.renderer.think_mode = True
        self.renderer.default_thinking_mode = ThinkingMode.ENABLED
        messages = [{"role": "user", "content": "Hello"}]
        request = ChatCompletionRequest(messages=messages)

        rendered = self.renderer.render_chat(request)
        expected = _rtp_expected_prompt(
            self.encoding,
            messages,
            thinking_mode="thinking",
        )

        self.assertEqual(rendered.rendered_prompt, expected)

    def test_enable_thinking_behavior_is_unchanged(self):
        messages = [{"role": "user", "content": "Hello"}]
        request = ChatCompletionRequest(
            messages=messages,
            chat_template_kwargs={"enable_thinking": True},
        )

        rendered = self.renderer.render_chat(request)
        expected = _rtp_expected_prompt(
            self.encoding,
            messages,
            thinking_mode="thinking",
        )

        self.assertEqual(rendered.rendered_prompt, expected)

    def test_zero_max_thinking_tokens_disables_thinking_render(self):
        messages = [{"role": "user", "content": "Hello"}]
        request = ChatCompletionRequest(
            messages=messages,
            extra_configs=GenerateConfig(max_thinking_tokens=0),
            enable_thinking=True,
            chat_template_kwargs={"thinking_mode": "enabled"},
        )

        rendered = self.renderer.render_chat(request)
        expected = _rtp_expected_prompt(self.encoding, messages, thinking_mode="chat")

        self.assertEqual(rendered.rendered_prompt, expected)

    def test_enabled_thinking_mode_maps_to_thinking_encoding_prompt(self):
        messages = [{"role": "user", "content": "Hello"}]
        request = ChatCompletionRequest(
            messages=messages,
            chat_template_kwargs={"thinking_mode": "enabled"},
        )

        rendered = self.renderer.render_chat(request)
        expected = _rtp_expected_prompt(
            self.encoding,
            messages,
            thinking_mode="thinking",
        )

        self.assertEqual(rendered.rendered_prompt, expected)

    def test_adaptive_thinking_uses_chat_encoding_prompt(self):
        messages = [{"role": "user", "content": "Hello"}]
        request = ChatCompletionRequest(
            messages=messages,
            chat_template_kwargs={"thinking_mode": "adaptive"},
        )

        rendered = self.renderer.render_chat(request)
        expected = _rtp_expected_prompt(
            self.encoding,
            messages,
            thinking_mode="chat",
        )

        self.assertEqual(rendered.rendered_prompt, expected)

    def test_reasoning_effort_is_applied_without_changing_thinking_mode(self):
        messages = [{"role": "user", "content": "Hello"}]
        for effort, mapped in (
            ("max", "max"),
            ("xhigh", "max"),
            ("high", "high"),
            ("medium", None),
            ("low", None),
            ("none", None),
            (None, None),
        ):
            with self.subTest(effort=effort):
                request = ChatCompletionRequest(
                    messages=messages,
                    reasoning_effort=effort,
                    chat_template_kwargs={"thinking_mode": "enabled"},
                )
                rendered = self.renderer.render_chat(request)
                expected = _rtp_expected_prompt(
                    self.encoding,
                    messages,
                    thinking_mode="thinking",
                    reasoning_effort=mapped,
                )
                self.assertEqual(rendered.rendered_prompt, expected)

    def test_reasoning_effort_can_come_from_chat_template_kwargs(self):
        messages = [{"role": "user", "content": "Hello"}]
        request = ChatCompletionRequest(
            messages=messages,
            chat_template_kwargs={
                "thinking_mode": "enabled",
                "reasoning_effort": "xhigh",
            },
        )

        rendered = self.renderer.render_chat(request)
        expected = _rtp_expected_prompt(
            self.encoding,
            messages,
            thinking_mode="thinking",
            reasoning_effort="max",
        )

        self.assertEqual(rendered.rendered_prompt, expected)

    def test_invalid_reasoning_effort_uses_dashscope_enum_message(self):
        for effort in ("minimum", "turbo"):
            with self.subTest(effort=effort):
                request = ChatCompletionRequest(
                    messages=[{"role": "user", "content": "Hello"}],
                    reasoning_effort=effort,
                    chat_template_kwargs={"thinking_mode": "enabled"},
                )

                with self.assertRaises(FtRuntimeException) as ctx:
                    self.renderer.render_chat(request)
                self.assertEqual(
                    ctx.exception.exception_type, ExceptionType.INVALID_PARAMS
                )
                self.assertIn(
                    "'reasoning_effort' must be one of: "
                    "'low', 'medium', 'high', 'xhigh', 'max'",
                    str(ctx.exception),
                )

    def test_clear_thinking_controls_drop_thinking_in_real_encoding(self):
        messages = [
            {"role": "user", "content": "First question"},
            {
                "role": "assistant",
                "content": "First answer",
                "reasoning_content": "HISTORICAL_REASONING",
            },
            {"role": "user", "content": "Second question"},
        ]

        def _make_req(clear_thinking):
            return ChatCompletionRequest(
                messages=messages,
                enable_thinking=True,
                clear_thinking=clear_thinking,
            )

        rendered_default = self.renderer.render_chat(_make_req(None))
        rendered_true = self.renderer.render_chat(_make_req(True))
        rendered_false = self.renderer.render_chat(_make_req(False))

        self.assertNotIn("HISTORICAL_REASONING", rendered_default.rendered_prompt)
        self.assertNotIn("HISTORICAL_REASONING", rendered_true.rendered_prompt)
        self.assertIn("HISTORICAL_REASONING", rendered_false.rendered_prompt)
        self.assertEqual(
            rendered_false.rendered_prompt,
            _rtp_expected_prompt(
                self.encoding,
                messages,
                thinking_mode="thinking",
                drop_thinking=False,
            ),
        )

    def test_extra_config_still_overrides_request_chat_template_kwargs(self):
        messages = [{"role": "user", "content": "Hello"}]
        request = ChatCompletionRequest(
            messages=messages,
            reasoning_effort="high",
            chat_template_kwargs={"thinking_mode": "enabled"},
            extra_configs=GenerateConfig(
                chat_template_kwargs={
                    "thinking_mode": "disabled",
                    "reasoning_effort": "max",
                }
            ),
        )

        rendered = self.renderer.render_chat(request)
        expected = _rtp_expected_prompt(
            self.encoding,
            messages,
            thinking_mode="chat",
            reasoning_effort="max",
        )

        self.assertEqual(rendered.rendered_prompt, expected)

    def test_request_tools_keep_original_rtp_system_message_placement(self):
        messages = [{"role": "user", "content": "Weather?"}]
        request = ChatCompletionRequest(messages=messages, tools=_rtp_tools())

        rendered = self.renderer.render_chat(request)
        expected = _rtp_expected_prompt(
            self.encoding,
            messages,
            tools=_tool_dicts(),
        )

        self.assertEqual(rendered.rendered_prompt, expected)

    def test_existing_system_message_receives_tools(self):
        messages = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Weather?"},
        ]
        request = ChatCompletionRequest(messages=messages, tools=_rtp_tools())

        rendered = self.renderer.render_chat(request)
        expected = _rtp_expected_prompt(
            self.encoding,
            messages,
            tools=_tool_dicts(),
        )

        self.assertEqual(rendered.rendered_prompt, expected)

    def test_tool_choice_none_does_not_expose_tools_to_dsv4_prompt(self):
        messages = [{"role": "user", "content": "Weather?"}]
        request = ChatCompletionRequest(
            messages=messages,
            tools=_rtp_tools(),
            tool_choice="none",
        )

        rendered = self.renderer.render_chat(request)
        expected = _rtp_expected_prompt(self.encoding, messages)

        self.assertEqual(rendered.rendered_prompt, expected)
        self.assertIsNone(self.renderer._create_detector(request))

    def test_named_tool_choice_filters_prompt_and_structural_tag(self):
        messages = [{"role": "user", "content": "Search docs"}]
        request = ChatCompletionRequest(
            messages=messages,
            tools=_rtp_two_tools(),
            tool_choice={"type": "function", "function": {"name": "search"}},
        )
        config = GenerateConfig()

        rendered = self.renderer.render_chat(request)
        self.renderer.apply_chat_completion_constraints(request, config)
        tag = json.loads(config.structural_tag)

        self.assertIn("search", rendered.rendered_prompt)
        self.assertNotIn("get_weather", rendered.rendered_prompt)
        invoke_info = DeepSeekV4Detector().structure_info()("search")
        self.assertEqual(
            [item["begin"] for item in tag["format"]["content"]["tags"]],
            [invoke_info.begin],
        )

    def test_history_tool_call_arguments_dict_is_encoded_as_json(self):
        request_messages = [
            {"role": "user", "content": "Call the tool"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": {"city": "杭州"},
                        },
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "sunny"},
        ]
        expected_messages = copy.deepcopy(request_messages)
        expected_messages[1]["tool_calls"][0]["function"]["arguments"] = json.dumps(
            {"city": "杭州"}, ensure_ascii=False
        )
        request = ChatCompletionRequest(
            messages=request_messages,
            tools=_rtp_tools(),
        )

        rendered = self.renderer.render_chat(request)
        expected = _rtp_expected_prompt(
            self.encoding,
            expected_messages,
            tools=_tool_dicts(),
        )

        self.assertEqual(rendered.rendered_prompt, expected)

    def test_openai_tool_call_history_messages_are_rendered(self):
        request_messages = [
            {
                "role": "system",
                "content": "你是一个严谨的助手。在回答用户之前，你可以调用工具获取外部数据。",
            },
            {
                "role": "user",
                "content": "帮我查一下上海和北京的天气。",
            },
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_sh_001",
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": '{"city": "上海"}',
                        },
                    },
                    {
                        "id": "call_bj_002",
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": '{"city": "北京"}',
                        },
                    },
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_sh_001",
                "name": "get_weather",
                "content": '{"temperature": "26C", "status": "晴"}',
            },
            {
                "role": "tool",
                "tool_call_id": "call_bj_002",
                "name": "get_weather",
                "content": '{"temperature": "18C", "status": "多云"}',
            },
        ]
        request = ChatCompletionRequest(
            messages=request_messages,
            tools=_rtp_tools(),
        )

        self.assertEqual(request.messages[3].name, "get_weather")
        self.assertEqual(request.messages[3].tool_call_id, "call_sh_001")
        self.assertEqual(request.messages[4].name, "get_weather")
        self.assertEqual(request.messages[4].tool_call_id, "call_bj_002")

        rendered = self.renderer.render_chat(request)
        expected = _rtp_expected_prompt(
            self.encoding,
            request_messages,
            tools=_tool_dicts(),
        )

        self.assertEqual(rendered.rendered_prompt, expected)
        self.assertEqual(
            rendered.rendered_prompt.count('<｜DSML｜invoke name="get_weather">'),
            2,
        )
        self.assertIn(
            '<tool_result>{"temperature": "26C", "status": "晴"}</tool_result>',
            rendered.rendered_prompt,
        )
        self.assertIn(
            '<tool_result>{"temperature": "18C", "status": "多云"}</tool_result>',
            rendered.rendered_prompt,
        )


class DeepseekV4DetectorTest(TestCase):
    def _tools(self):
        return [
            Tool(
                type="function",
                function=Function(
                    name="get_weather",
                    parameters={
                        "type": "object",
                        "properties": {
                            "city": {"type": "string"},
                            "count": {"type": "integer"},
                            "enabled": {"type": "boolean"},
                        },
                    },
                ),
            ),
            Tool(
                type="function",
                function=Function(
                    name="calculate_area",
                    parameters={
                        "type": "object",
                        "properties": {
                            "dimensions": {"type": "object"},
                            "precision": {"type": "integer"},
                        },
                    },
                ),
            ),
        ]

    def test_v4_tool_calls_block_is_parsed(self):
        detector = DeepSeekV4Detector()
        text = (
            "Let me check. "
            "<｜DSML｜tool_calls>\n"
            '<｜DSML｜invoke name="get_weather">\n'
            '<｜DSML｜parameter name="city" string="true">杭州</｜DSML｜parameter>\n'
            "</｜DSML｜invoke>\n"
            "</｜DSML｜tool_calls>"
        )

        result = detector.detect_and_parse(text, self._tools())

        self.assertEqual(result.normal_text, "Let me check. ")
        self.assertEqual(len(result.calls), 1)
        self.assertEqual(result.calls[0].name, "get_weather")
        self.assertEqual(json.loads(result.calls[0].parameters), {"city": "杭州"})

    def test_v4_tool_parser_matches_vllm_schema_conversion_and_wrapper_repair(self):
        detector = DeepSeekV4Detector()
        text = (
            "<｜DSML｜tool_calls>\n"
            '<｜DSML｜invoke name="get_weather">\n'
            '<｜DSML｜parameter name="enabled" string="false">true</｜DSML｜parameter>\n'
            '<｜DSML｜parameter name="count" string="false">42</｜DSML｜parameter>\n'
            "</｜DSML｜invoke>\n"
            '<｜DSML｜invoke name="calculate_area">\n'
            '<｜DSML｜parameter name="arguments" string="false">'
            '{"dimensions":{"w":3,"h":4},"precision":2}'
            "</｜DSML｜parameter>\n"
            "</｜DSML｜invoke>\n"
            "</｜DSML｜tool_calls>"
        )

        result = detector.detect_and_parse(text, self._tools())

        self.assertEqual(len(result.calls), 2)
        self.assertEqual(
            json.loads(result.calls[0].parameters), {"enabled": True, "count": 42}
        )
        self.assertEqual(
            json.loads(result.calls[1].parameters),
            {"dimensions": {"w": 3, "h": 4}, "precision": 2},
        )

    def test_detector_does_not_use_full_completion_parser_for_dsml_block(self):
        class FailingEncoding:
            def parse_message_from_completion_text(self, text, thinking_mode):
                raise AssertionError("full parser should not be used for DSML blocks")

        detector = DeepSeekV4Detector(
            encoding_module=FailingEncoding(), thinking_mode="thinking"
        )
        text = (
            "<｜DSML｜tool_calls>\n"
            '<｜DSML｜invoke name="get_weather">\n'
            '<｜DSML｜parameter name="city" string="true">杭州</｜DSML｜parameter>\n'
            '<｜DSML｜parameter name="count" string="false">2</｜DSML｜parameter>\n'
            "</｜DSML｜invoke>\n"
            "</｜DSML｜tool_calls>"
        )

        result = detector.detect_and_parse(text, self._tools())

        self.assertEqual(result.normal_text, "")
        self.assertEqual(len(result.calls), 1)
        self.assertEqual(
            json.loads(result.calls[0].parameters), {"city": "杭州", "count": 2}
        )

    def test_v32_function_calls_block_is_not_accepted(self):
        detector = DeepSeekV4Detector()
        text = (
            "<｜DSML｜function_calls>"
            '<｜DSML｜invoke name="search">'
            '<｜DSML｜parameter name="query" string="true">vllm</｜DSML｜parameter>'
            "</｜DSML｜invoke>"
            "</｜DSML｜function_calls>"
        )

        result = detector.detect_and_parse(text, [])

        self.assertEqual(result.normal_text, text)
        self.assertEqual(result.calls, [])


class DeepseekV4ReasoningToolPipelineTest(IsolatedAsyncioTestCase):
    def _output(self):
        aux_info = AuxInfo()
        aux_info.input_len = 10
        aux_info.output_len = 20
        aux_info.reuse_len = 0
        output = Mock(spec=GenerateOutput)
        output.aux_info = aux_info
        return output

    async def test_tool_calls_after_unclosed_thinking_are_not_swallowed(self):
        renderer = _make_renderer(None)
        renderer._generate_log_probs = AsyncMock(return_value=None)

        request = ChatCompletionRequest(
            messages=[{"role": "user", "content": "Weather?"}],
            tools=_rtp_tools(),
            chat_template_kwargs={"enable_thinking": True},
        )
        status = ReasoningToolStreamStatus(
            request,
            DeepSeekV4Detector(),
            ReasoningParser(model_type="deepseek-v3", force_reasoning=True),
        )
        status.delta_output_string = (
            "Let me inspect the request.\n\n"
            "<｜DSML｜tool_calls>\n"
            '<｜DSML｜invoke name="get_weather">\n'
            '<｜DSML｜parameter name="city" string="true">杭州</｜DSML｜parameter>\n'
            "</｜DSML｜invoke>\n"
            "</｜DSML｜tool_calls>"
        )

        delta = await renderer._process_reasoning_and_tool_calls(
            status, self._output(), is_streaming=False
        )

        self.assertIsNotNone(delta)
        self.assertEqual(
            delta.output_str.reasoning_content, "Let me inspect the request."
        )
        self.assertIsNone(delta.output_str.content)
        self.assertEqual(len(delta.output_str.tool_calls), 1)
        self.assertEqual(delta.output_str.tool_calls[0].function.name, "get_weather")
        self.assertEqual(
            json.loads(delta.output_str.tool_calls[0].function.arguments),
            {"city": "杭州"},
        )
        self.assertEqual(status.delta_output_string, "")

    async def test_non_streaming_full_completion_parser_handles_reasoning_and_tools(
        self,
    ):
        class FullCompletionEncoding:
            def __init__(self):
                self.calls = []

            def parse_message_from_completion_text(self, text, thinking_mode):
                self.calls.append((text, thinking_mode))
                return {
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": "Let me inspect the request.",
                    "tool_calls": [
                        {
                            "type": "function",
                            "function": {
                                "name": "get_weather",
                                "arguments": '{"city": "杭州"}',
                            },
                        }
                    ],
                }

        encoding = FullCompletionEncoding()
        renderer = _make_renderer(encoding)
        renderer._generate_log_probs = AsyncMock(return_value=None)

        request = ChatCompletionRequest(
            messages=[{"role": "user", "content": "Weather?"}],
            tools=_rtp_tools(),
            chat_template_kwargs={"enable_thinking": True},
        )
        status = ReasoningToolStreamStatus(
            request,
            DeepSeekV4Detector(),
            ReasoningParser(model_type="deepseek-v3", force_reasoning=True),
        )
        raw_text = (
            "Let me inspect the request.</think>\n\n"
            "<｜DSML｜tool_calls>\n"
            '<｜DSML｜invoke name="get_weather">\n'
            '<｜DSML｜parameter name="city" string="true">杭州</｜DSML｜parameter>\n'
            "</｜DSML｜invoke>\n"
            "</｜DSML｜tool_calls><｜end▁of▁sentence｜>"
        )
        status.delta_output_string = raw_text

        delta = await renderer._process_reasoning_and_tool_calls(
            status, self._output(), is_streaming=False
        )

        self.assertEqual(encoding.calls, [(raw_text, "thinking")])
        self.assertIsNotNone(delta)
        self.assertEqual(
            delta.output_str.reasoning_content, "Let me inspect the request."
        )
        self.assertEqual(len(delta.output_str.tool_calls), 1)
        self.assertEqual(delta.output_str.tool_calls[0].function.name, "get_weather")
        self.assertEqual(
            json.loads(delta.output_str.tool_calls[0].function.arguments),
            {"city": "杭州"},
        )
        self.assertEqual(status.delta_output_string, "")

    async def test_full_completion_parser_splits_content_left_in_reasoning(
        self,
    ):
        class FullCompletionEncoding:
            def parse_message_from_completion_text(self, text, thinking_mode):
                return {
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": "Let me compare.</think>9.9更大。",
                }

        renderer = _make_renderer(FullCompletionEncoding())
        renderer._generate_log_probs = AsyncMock(return_value=None)
        request = ChatCompletionRequest(
            messages=[{"role": "user", "content": "9.9和9.11哪个大"}],
            chat_template_kwargs={"enable_thinking": True},
        )
        status = ReasoningToolStreamStatus(
            request,
            None,
            ReasoningParser(model_type="deepseek-v3", force_reasoning=True),
        )
        status.delta_output_string = "Let me compare.</think>9.9更大。"

        delta = await renderer._process_reasoning_and_tool_calls(
            status, self._output(), is_streaming=False
        )

        self.assertIsNotNone(delta)
        self.assertEqual(delta.output_str.reasoning_content, "Let me compare.")
        self.assertEqual(delta.output_str.content, "9.9更大。")

    async def test_full_completion_parser_drops_repeated_leading_think_end(
        self,
    ):
        class FullCompletionEncoding:
            def parse_message_from_completion_text(self, text, thinking_mode):
                return {
                    "role": "assistant",
                    "content": "</think></think>春天来了。",
                    "reasoning_content": "短思考",
                }

        renderer = _make_renderer(FullCompletionEncoding())
        renderer._generate_log_probs = AsyncMock(return_value=None)
        request = ChatCompletionRequest(
            messages=[{"role": "user", "content": "写春天"}],
            chat_template_kwargs={"enable_thinking": True},
        )
        status = ReasoningToolStreamStatus(
            request,
            None,
            ReasoningParser(model_type="deepseek-v3", force_reasoning=True),
        )
        status.delta_output_string = "短思考</think></think>春天来了。"

        delta = await renderer._process_reasoning_and_tool_calls(
            status, self._output(), is_streaming=False
        )

        self.assertIsNotNone(delta)
        self.assertEqual(delta.output_str.reasoning_content, "短思考")
        self.assertEqual(delta.output_str.content, "春天来了。")

    async def test_full_completion_parser_parses_dsml_left_in_reasoning(
        self,
    ):
        class FullCompletionEncoding:
            def parse_message_from_completion_text(self, text, thinking_mode):
                return {
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": text,
                }

        renderer = _make_renderer(FullCompletionEncoding())
        renderer._generate_log_probs = AsyncMock(return_value=None)
        request = ChatCompletionRequest(
            messages=[{"role": "user", "content": "Weather?"}],
            tools=_rtp_tools(),
            chat_template_kwargs={"enable_thinking": True},
        )
        status = ReasoningToolStreamStatus(
            request,
            DeepSeekV4Detector(),
            ReasoningParser(model_type="deepseek-v3", force_reasoning=True),
        )
        status.delta_output_string = (
            "Need weather.\n"
            "<｜DSML｜tool_calls>\n"
            '<｜DSML｜invoke name="get_weather">\n'
            '<｜DSML｜parameter name="city" string="true">杭州</｜DSML｜parameter>\n'
            "</｜DSML｜invoke>\n"
            "</｜DSML｜tool_calls>"
        )

        delta = await renderer._process_reasoning_and_tool_calls(
            status, self._output(), is_streaming=False
        )

        self.assertIsNotNone(delta)
        self.assertEqual(delta.output_str.reasoning_content, "Need weather.")
        self.assertIsNone(delta.output_str.content)
        self.assertEqual(len(delta.output_str.tool_calls), 1)
        self.assertEqual(delta.output_str.tool_calls[0].function.name, "get_weather")
        self.assertEqual(
            json.loads(delta.output_str.tool_calls[0].function.arguments),
            {"city": "杭州"},
        )
        self.assertEqual(status.delta_output_string, "")

    async def test_streaming_split_think_and_dsml_tags_do_not_leak(self):
        renderer = _make_renderer(None)
        renderer._generate_log_probs = AsyncMock(return_value=None)

        request = ChatCompletionRequest(
            messages=[{"role": "user", "content": "Weather?"}],
            tools=_rtp_tools(),
            chat_template_kwargs={"enable_thinking": True},
        )
        status = ReasoningToolStreamStatus(
            request,
            DeepSeekV4Detector(),
            ReasoningParser(model_type="deepseek-v3", force_reasoning=True),
        )
        output = self._output()

        chunks = [
            "Let me inspect</thi",
            "nk>",
            "\n\n",
            "<｜DS",
            "ML｜tool_calls>\n",
            '<｜DSML｜invoke name="get_weather">\n',
            '<｜DSML｜parameter name="city" string="true">杭',
            "州</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>",
        ]

        reasoning_parts = []
        content_parts = []
        tool_names = {}
        tool_args = {}
        for chunk in chunks:
            delta = await renderer._process_single_token_delta(
                status,
                chunk,
                output,
                stop_words_str=[],
                stop_word_slice_list=[],
                is_streaming=True,
            )
            if delta is None:
                continue
            message = delta.output_str
            if message.reasoning_content:
                reasoning_parts.append(message.reasoning_content)
            if message.content:
                content_parts.append(message.content)
            for tool_call in message.tool_calls or []:
                tool_names.setdefault(tool_call.index, tool_call.function.name)
                tool_args[tool_call.index] = tool_args.get(tool_call.index, "") + (
                    tool_call.function.arguments or ""
                )

        self.assertEqual("".join(reasoning_parts), "Let me inspect")
        self.assertEqual(content_parts, [])
        self.assertEqual(tool_names, {0: "get_weather"})
        self.assertEqual(json.loads(tool_args[0]), {"city": "杭州"})
        self.assertNotIn("</think>", "".join(reasoning_parts + content_parts))
        self.assertNotIn("<｜DSML｜", "".join(reasoning_parts + content_parts))


class DeepseekV4StreamResponseTest(TestCase):
    def _response(self, delta: DeltaMessage, finish_reason=None):
        return StreamResponseObject(
            choices=[
                ChatCompletionResponseStreamChoice(
                    index=0, delta=delta, finish_reason=finish_reason
                )
            ]
        )

    def test_empty_intermediate_stream_chunks_are_suppressed(self):
        renderer = _make_renderer(None)

        self.assertFalse(
            renderer._should_yield_stream_response(
                self._response(DeltaMessage(content=""))
            )
        )
        self.assertTrue(
            renderer._should_yield_stream_response(
                self._response(DeltaMessage(role=RoleEnum.assistant, content=""))
            )
        )
        self.assertTrue(
            renderer._should_yield_stream_response(
                self._response(
                    DeltaMessage(
                        tool_calls=[
                            ToolCall(
                                index=0,
                                type="function",
                                function=FunctionCall(name="get_weather", arguments=""),
                            )
                        ]
                    )
                )
            )
        )
        self.assertTrue(
            renderer._should_yield_stream_response(
                self._response(
                    DeltaMessage(content=""), finish_reason=FinisheReason.tool_calls
                )
            )
        )


def _dsml_param(name: str, val: str, string: str = "true") -> str:
    return f'<｜DSML｜parameter name="{name}" string="{string}">{val}</｜DSML｜parameter>\n'


def _dsml_invoke(name: str, *params: str, body: str = "") -> str:
    return f'<｜DSML｜invoke name="{name}">\n{"".join(params)}{body}</｜DSML｜invoke>\n'


def _dsml_block(*invokes: str, prefix: str = "", suffix: str = "") -> str:
    return (
        f"{prefix}<｜DSML｜tool_calls>\n{''.join(invokes)}</｜DSML｜tool_calls>{suffix}"
    )


def _collect_responses(responses):
    content, reasoning, tool_names, tool_args, finish_reasons = [], [], {}, {}, []
    for resp in responses:
        ch = resp.choices[0]
        if ch.finish_reason is not None:
            finish_reasons.append(ch.finish_reason)
        if ch.delta.content:
            content.append(ch.delta.content)
        if ch.delta.reasoning_content:
            reasoning.append(ch.delta.reasoning_content)
        for tc in ch.delta.tool_calls or []:
            if tc.function.name:
                tool_names[tc.index] = tc.function.name
            if tc.function.arguments:
                tool_args[tc.index] = (
                    tool_args.get(tc.index, "") + tc.function.arguments
                )
    return "".join(content), "".join(reasoning), tool_names, tool_args, finish_reasons


class DeepSeekV4DetectorStreamingTest(TestCase):
    def _make_tools(self):
        def _t(name, props):
            return Tool(
                type="function",
                function=Function(
                    name=name, parameters={"type": "object", "properties": props}
                ),
            )

        return [
            _t(
                "Write",
                {
                    "file_path": {"type": "string"},
                    "content": {"type": "string"},
                    "overwrite": {"type": "boolean"},
                    "line": {"type": "integer"},
                    "ratio": {"type": "number"},
                    "items": {"type": "array"},
                    "obj": {"type": "object"},
                },
            ),
            _t(
                "get_weather", {"city": {"type": "string"}, "extra": {"type": "string"}}
            ),
            _t("get_time", {}),
        ]

    def _stream_collect(
        self, text: str, chunk_size: int, tools=None, finish: bool = False
    ):
        detector = DeepSeekV4Detector()
        tools = self._make_tools() if tools is None else tools
        normal_parts, names, arg_parts = [], {}, {}

        def _acc(res):
            if res.normal_text:
                normal_parts.append(res.normal_text)
            for c in res.calls:
                if c.name:
                    names[c.tool_index] = c.name
                if c.parameters:
                    arg_parts.setdefault(c.tool_index, []).append(c.parameters)

        for i in range(0, len(text), chunk_size):
            _acc(detector.parse_streaming_increment(text[i : i + chunk_size], tools))
        if finish:
            _acc(detector.finish(tools))
        parsed_args = {idx: json.loads("".join(p)) for idx, p in arg_parts.items()}
        return "".join(normal_parts), names, parsed_args

    def test_streaming_typed_parameters_never_corrupt_json(self):
        text = _dsml_block(
            _dsml_invoke(
                "Write",
                _dsml_param("file_path", "/tmp/test.py"),
                _dsml_param("overwrite", "false", "false"),
                _dsml_param("line", "42", "false"),
                _dsml_param("ratio", "3.5", "false"),
                _dsml_param("items", '["alpha", "beta", "a"]', "false"),
                _dsml_param("obj", '{"a": 1, "b": "hello"}', "false"),
            )
        )
        expected = {
            "file_path": "/tmp/test.py",
            "overwrite": False,
            "line": 42,
            "ratio": 3.5,
            "items": ["alpha", "beta", "a"],
            "obj": {"a": 1, "b": "hello"},
        }
        for chunk_size in (1, 2, 4):
            normal, names, args = self._stream_collect(text, chunk_size=chunk_size)
            self.assertEqual((normal, names, args[0]), ("", {0: "Write"}, expected))

    def test_streaming_strings_preserve_tag_like_suffixes_and_escapes(self):
        content_val = (
            'Line1 "quoted" and \\backslash\\\n<div>html</div> & 杭州\t'
            "ends_with_parameter\nends_with_DSML\nends_with_</\nends_with_</｜DSML｜"
        )
        text = _dsml_block(
            _dsml_invoke(
                "Write",
                _dsml_param("content", content_val),
                _dsml_param("file_path", "parameter"),
            ),
            prefix="Leading text\n",
            suffix="\nTrailing text",
        )
        for chunk_size in (1, 2, 3, len(text)):
            normal, names, args = self._stream_collect(text, chunk_size=chunk_size)
            self.assertEqual(normal, "Leading text\n\nTrailing text")
            self.assertEqual(names, {0: "Write"})
            self.assertEqual(
                args[0], {"content": content_val, "file_path": "parameter"}
            )

    def test_streaming_bare_invoke_split_across_chunks_without_bot_token(self):
        text = "Intro\n" + _dsml_invoke(
            "get_weather", _dsml_param("city", "Tokyo")
        ).rstrip("\n")
        for chunk_size in (2, 5):
            normal, names, args = self._stream_collect(text, chunk_size=chunk_size)
            self.assertEqual(
                (normal, names, args),
                ("Intro\n", {0: "get_weather"}, {0: {"city": "Tokyo"}}),
            )

    def test_streaming_direct_json_zero_param_and_multi_invoke(self):
        text = _dsml_block(
            _dsml_invoke("get_time"),
            _dsml_invoke("get_weather", body='{"city": "San Francisco"}\n'),
            _dsml_invoke("Write", _dsml_param("overwrite", "true", "false")),
        )
        for chunk_size in (1, 3):
            normal, names, args = self._stream_collect(text, chunk_size=chunk_size)
            self.assertEqual(normal, "")
            self.assertEqual(names, {0: "get_time", 1: "get_weather", 2: "Write"})
            self.assertEqual(
                args, {0: {}, 1: {"city": "San Francisco"}, 2: {"overwrite": True}}
            )

    def test_streaming_wrapper_repair_and_malformed_tag_recovery(self):
        for label, text, exp_name, exp_args in (
            (
                "wrapped",
                _dsml_block(
                    _dsml_invoke(
                        "get_weather", _dsml_param("arguments", '{"city": "NYC"}')
                    )
                ),
                "get_weather",
                {"city": "NYC"},
            ),
            (
                "non_wrapped",
                _dsml_block(
                    _dsml_invoke(
                        "get_weather",
                        _dsml_param("input", '{"city": "NYC"}'),
                        _dsml_param("extra", "ok"),
                    )
                ),
                "get_weather",
                {"input": '{"city": "NYC"}', "extra": "ok"},
            ),
            (
                "malformed_missing_close",
                '<｜DSML｜tool_calls>\n<｜DSML｜invoke name="get_weather">\n'
                '<｜DSML｜parameter name="city" string="true">Paris</｜DSML｜invoke>\n</｜DSML｜tool_calls>',
                "get_weather",
                {"city": "Paris"},
            ),
        ):
            with self.subTest(label=label):
                _, names, args = self._stream_collect(text, chunk_size=2)
                self.assertEqual((names, args[0]), ({0: exp_name}, exp_args))

        # Trailing "<", "</", and prose "<｜DSML｜invoke" without name="..." flush at EOS.
        for prose in (
            "Check <",
            "Check </",
            "Use <｜DSML｜invoke> to call",
            "Truncated <｜DSML｜invoke",
        ):
            with self.subTest(prose=prose):
                normal, names, args = self._stream_collect(
                    prose, chunk_size=2, finish=True
                )
                self.assertEqual((normal, names, args), (prose, {}, {}))

        # Partial invoke tag containing '<' in an attribute value is not wiped before '>'.
        lt_tools = self._make_tools() + [
            Tool(
                type="function",
                function=Function(
                    name="a<b",
                    parameters={
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                    },
                ),
            )
        ]
        det = DeepSeekV4Detector()
        p1 = det.parse_streaming_increment(
            "<｜DSML｜tool_calls>\n<｜DSML｜invoke", lt_tools
        )
        p2 = det.parse_streaming_increment(' name="a<', lt_tools)
        p3 = det.parse_streaming_increment(
            'b">\n'
            + _dsml_param("city", "NYC")
            + "</｜DSML｜invoke>\n</｜DSML｜tool_calls>",
            lt_tools,
        )
        self.assertEqual(p1.normal_text, "")
        self.assertEqual(
            [c.name for r in (p1, p2, p3) for c in r.calls if c.name], ["a<b"]
        )
        self.assertEqual(
            "".join(
                c.parameters for r in (p1, p2, p3) for c in r.calls if c.parameters
            ),
            '{"city": "NYC"}',
        )
        self.assertNotIn("a<b", p2.normal_text + p3.normal_text)

        # Truncated IN_INVOKE / IN_STRING_PARAM / IN_BUFFERED_PARAM / IN_DIRECT_JSON finish cleanly.
        for label, payload, exp_name, exp_args in (
            (
                "truncated_in_invoke",
                '<｜DSML｜tool_calls>\n<｜DSML｜invoke name="get_time">\n',
                "get_time",
                {},
            ),
            (
                "truncated_string_param",
                '<｜DSML｜tool_calls>\n<｜DSML｜invoke name="get_weather">\n<｜DSML｜parameter name="city" string="true">Paris<',
                "get_weather",
                {"city": "Paris<"},
            ),
            (
                "truncated_buffered_param",
                '<｜DSML｜tool_calls>\n<｜DSML｜invoke name="Write">\n<｜DSML｜parameter name="overwrite" string="false">true',
                "Write",
                {"overwrite": True},
            ),
            (
                "truncated_direct_json",
                '<｜DSML｜tool_calls>\n<｜DSML｜invoke name="get_weather">\n{"city": "Tokyo"}',
                "get_weather",
                {"city": "Tokyo"},
            ),
        ):
            with self.subTest(label=label):
                _, names, args = self._stream_collect(
                    payload, chunk_size=3, finish=True
                )
                self.assertEqual((names, args[0]), ({0: exp_name}, exp_args))

    def test_streaming_large_43kb_tool_call_is_linear_time(self):
        import time

        payload = ("x = 1234567890 # padding line with 'quotes' and \\slash\n") * 860
        self.assertGreater(len(payload), 43000)
        text = _dsml_block(
            _dsml_invoke(
                "Write",
                _dsml_param("file_path", "/tmp/big.py"),
                _dsml_param("content", payload),
                _dsml_param("overwrite", "true", "false"),
            )
        )
        start = time.monotonic()
        _, names, args = self._stream_collect(text, chunk_size=4)
        self.assertLess(time.monotonic() - start, 1.0)
        self.assertEqual(names, {0: "Write"})
        self.assertEqual(
            args[0], {"file_path": "/tmp/big.py", "content": payload, "overwrite": True}
        )

    def test_renderer_runs_render_chat_in_thread_and_skips_double_render(self):
        from types import SimpleNamespace
        from unittest import mock

        self.assertTrue(DeepseekV4Renderer.render_chat_in_thread)
        renderer, request = _make_renderer(None), SimpleNamespace()
        for think_mode, expect_parser in ((True, True), (False, False)):
            with (
                mock.patch.object(
                    renderer, "render_chat", side_effect=AssertionError("called")
                ),
                mock.patch.object(renderer, "in_think_mode", return_value=think_mode),
            ):
                parser = renderer._create_reasoning_parser(request)
                if expect_parser:
                    self.assertIsInstance(parser, ReasoningParser)
                else:
                    self.assertIsNone(parser)


class _WordPieceMockTokenizer:
    """Tokenizer mapping integer IDs to multi-char tokens, including </think>."""

    eos_token_id = 0

    def __init__(self, special_tokens=None):
        self._id_to_tok = {0: "<｜end▁of▁sentence｜>"}
        self._tok_to_id = {"<｜end▁of▁sentence｜>": 0}
        self._next_id = 100
        for tok in special_tokens or []:
            self._register(tok)

    def _register(self, tok: str) -> int:
        if tok not in self._tok_to_id:
            tid = self._next_id
            self._next_id += 1
            self._tok_to_id[tok] = tid
            self._id_to_tok[tid] = tok
        return self._tok_to_id[tok]

    def encode(self, text: str, **kwargs):
        ids, i = [], 0
        registered = sorted(self._tok_to_id.keys(), key=len, reverse=True)
        while i < len(text):
            matched = next((t for t in registered if t and text.startswith(t, i)), None)
            if matched is not None:
                ids.append(self._tok_to_id[matched])
                i += len(matched)
            else:
                ids.append(self._register(text[i]))
                i += 1
        return ids

    def decode(self, token_ids, **kwargs):
        if isinstance(token_ids, int):
            token_ids = [token_ids]
        return "".join(self._id_to_tok[tid] for tid in token_ids)

    def tokenize(self, text: str, **kwargs):
        return [self._id_to_tok[tid] for tid in self.encode(text)]


async def _token_stream(chunks_of_ids, input_len=10):
    total = 0
    for idx, step_ids in enumerate(chunks_of_ids):
        total += len(step_ids)
        aux = AuxInfo()
        aux.input_len, aux.output_len, aux.reuse_len = input_len, total, 0
        yield GenerateOutputs(
            generate_outputs=[
                GenerateOutput(
                    output_ids=torch.tensor([step_ids], dtype=torch.int),
                    finished=torch.tensor(
                        [idx == len(chunks_of_ids) - 1], dtype=torch.bool
                    ),
                    aux_info=aux,
                )
            ]
        )


def _make_full_dsv4_renderer(
    encoding_module=None, tokenizer=None, think_end_tag="</think>"
):
    env_config = GenerateEnvConfig()
    env_config.think_mode = 0
    env_config.think_start_tag = "<think>"
    env_config.think_end_tag = think_end_tag
    renderer = DeepseekV4Renderer.__new__(DeepseekV4Renderer)
    renderer.encoding_module = encoding_module
    renderer.tokenizer = tokenizer or FakeTokenizer()
    renderer.think_mode = 0
    renderer.default_thinking_mode = ThinkingMode.DISABLED
    renderer.generate_env_config = env_config
    renderer.think_start_tag = "<think>"
    renderer.think_end_tag = think_end_tag
    renderer.model_type = "deepseek_v4"
    renderer.max_seq_len = 4096
    renderer.eos_token_id = getattr(renderer.tokenizer, "eos_token_id", 0)
    renderer.stop_words_id_list = []
    renderer.stop_words_str_list = []
    renderer.extra_stop_words = []
    renderer.extra_stop_word_ids_list = []
    renderer.render_config = None
    renderer.ckpt_path = ""
    return renderer


class DeepseekV4PromptControlTest(TestCase):
    def test_clear_thinking_wires_drop_thinking_and_respects_overrides(self):
        captured = []

        class CaptureEncoding:
            def encode_messages(self, messages, **kwargs):
                captured.append(kwargs["drop_thinking"])
                return "prompt"

        renderer = _make_renderer(CaptureEncoding())
        msgs = [{"role": "user", "content": "Hello"}]
        cases = [
            (None, {}),
            (True, {}),
            (False, {}),
            (False, {"chat_template_kwargs": {"drop_thinking": True}}),
            (
                False,
                {
                    "chat_template_kwargs": {"drop_thinking": True},
                    "extra_configs": GenerateConfig(
                        chat_template_kwargs={"drop_thinking": False}
                    ),
                },
            ),
            (None, {"chat_template_kwargs": {"clear_thinking": False}}),
        ]
        for clear_thinking, extra in cases:
            renderer.render_chat(
                ChatCompletionRequest(
                    messages=msgs,
                    enable_thinking=True,
                    clear_thinking=clear_thinking,
                    **extra,
                )
            )
        self.assertEqual(captured, [True, True, False, True, False, False])


class DeepseekV4ParallelToolCallsTest(IsolatedAsyncioTestCase):
    @staticmethod
    def _multi_dsml_text():
        return _dsml_block(
            _dsml_invoke("get_weather", _dsml_param("city", "杭州")),
            _dsml_invoke("search", _dsml_param("query", "weather")),
            _dsml_invoke("get_weather", _dsml_param("city", "北京")),
            prefix="Checking.\n",
        )

    def test_auto_tool_choice_with_parallel_false_does_not_conflict_with_thinking(self):
        renderer = _make_full_dsv4_renderer()
        req = ChatCompletionRequest(
            messages=[{"role": "user", "content": "Weather?"}],
            tools=_rtp_two_tools(),
            tool_choice="auto",
            parallel_tool_calls=False,
            enable_thinking=True,
        )
        config = GenerateConfig()
        renderer.apply_chat_completion_constraints(req, config)
        self.assertIsNone(config.structural_tag)

    async def test_non_streaming_official_parser_enforces_parallel_tool_calls_false(
        self,
    ):
        class OfficialMultiToolEncoding:
            def parse_message_from_completion_text(self, text, thinking_mode):
                return {
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": "Let me check.",
                    "tool_calls": [
                        {
                            "type": "function",
                            "function": {
                                "name": "get_weather",
                                "arguments": '{"city": "杭州"}',
                            },
                        },
                        {
                            "type": "function",
                            "function": {
                                "name": "search",
                                "arguments": '{"query": "weather"}',
                            },
                        },
                    ],
                }

        renderer = _make_full_dsv4_renderer(encoding_module=OfficialMultiToolEncoding())
        renderer._generate_log_probs = AsyncMock(return_value=None)
        req = ChatCompletionRequest(
            messages=[{"role": "user", "content": "Weather?"}],
            tools=_rtp_two_tools(),
            tool_choice="auto",
            parallel_tool_calls=False,
            enable_thinking=True,
        )
        status = ReasoningToolStreamStatus(
            req, renderer._create_detector(req), renderer._create_reasoning_parser(req)
        )
        status.delta_output_string = "dummy"
        aux = AuxInfo()
        aux.input_len, aux.output_len = 10, 20
        output = Mock(spec=GenerateOutput)
        output.aux_info = aux

        delta = await renderer._process_reasoning_and_tool_calls(
            status, output, is_streaming=False
        )
        self.assertIsNotNone(delta)
        self.assertEqual(len(delta.output_str.tool_calls), 1)
        tc = delta.output_str.tool_calls[0]
        self.assertEqual(
            (tc.index, tc.function.name, json.loads(tc.function.arguments)),
            (0, "get_weather", {"city": "杭州"}),
        )
        self.assertTrue(status.generating_tool_call)

    async def test_streaming_and_non_streaming_enforce_parallel_tool_calls_false(self):
        dsml_text = self._multi_dsml_text()
        for tool_choice in ("auto", None):
            for is_streaming in (True, False):
                for parallel_flag in (False, True, None):
                    with self.subTest(
                        tool_choice=tool_choice,
                        is_streaming=is_streaming,
                        parallel_tool_calls=parallel_flag,
                    ):
                        tokenizer = FakeTokenizer()
                        renderer = _make_full_dsv4_renderer(tokenizer=tokenizer)
                        req = ChatCompletionRequest(
                            messages=[{"role": "user", "content": "Weather?"}],
                            tools=_rtp_two_tools(),
                            tool_choice=tool_choice,
                            parallel_tool_calls=parallel_flag,
                            stream=is_streaming,
                        )
                        all_ids = tokenizer.encode(dsml_text)
                        chunks = (
                            [all_ids[i : i + 7] for i in range(0, len(all_ids), 7)]
                            if is_streaming
                            else [all_ids]
                        )
                        cfg = GenerateConfig(
                            is_streaming=is_streaming,
                            thinking_mode=ThinkingMode.DISABLED,
                        )
                        resps = [
                            r
                            async for r in renderer.render_response_stream(
                                _token_stream(chunks), req, cfg
                            )
                        ]
                        content, _, names, args, finish_reasons = _collect_responses(
                            resps
                        )
                        for r in resps:
                            for tc in r.choices[0].delta.tool_calls or []:
                                self.assertIsNotNone(tc.index)
                                if parallel_flag is False:
                                    self.assertEqual(tc.index, 0)
                        self.assertEqual(content, "Checking.\n")
                        self.assertNotIn("<｜DSML｜", content)
                        self.assertEqual(finish_reasons[-1], FinisheReason.tool_calls)
                        if parallel_flag is False:
                            self.assertEqual(names, {0: "get_weather"})
                            self.assertEqual(list(args.keys()), [0])
                            self.assertEqual(json.loads(args[0]), {"city": "杭州"})
                        else:
                            self.assertEqual(
                                names, {0: "get_weather", 1: "search", 2: "get_weather"}
                            )
                            self.assertEqual(
                                {k: json.loads(v) for k, v in args.items()},
                                {
                                    0: {"city": "杭州"},
                                    1: {"query": "weather"},
                                    2: {"city": "北京"},
                                },
                            )


class ThinkTokensAccuracyTest(IsolatedAsyncioTestCase):
    @staticmethod
    def _make_custom_renderer(tokenizer, think_end_tag="</think>"):
        env_config = GenerateEnvConfig()
        env_config.think_mode = 1
        env_config.think_start_tag = "<think>"
        env_config.think_end_tag = think_end_tag
        return CustomChatRenderer(
            tokenizer=tokenizer,
            renderer_params=RendererParams(
                model_type="qwen",
                max_seq_len=4096,
                eos_token_id=tokenizer.eos_token_id,
                stop_word_ids_list=[],
            ),
            generate_env_config=env_config,
        )

    async def test_custom_renderer_streaming_think_tokens_excludes_end_tag_and_content(
        self,
    ):
        req = ChatCompletionRequest(
            messages=[{"role": "user", "content": "hi"}],
            enable_thinking=True,
            stream=True,
        )
        for think_end_tag, end_pieces in (
            ("</think>", ["</think>"]),
            ("</think>\n\n", ["</think>", "\n\n"]),
        ):
            with self.subTest(think_end_tag=think_end_tag):
                tok = _WordPieceMockTokenizer(
                    special_tokens=["</think>", "\n\n", "answer"]
                )
                renderer = self._make_custom_renderer(tok, think_end_tag=think_end_tag)
                think_ids = [tok._register(f"t{i:02d}") for i in range(40)]
                end_ids = [tok.encode(p)[0] for p in end_pieces]
                content_ids = tok.encode("answer")
                for is_stream, chunks, check_total in (
                    (True, [[tid] for tid in think_ids + end_ids + content_ids], True),
                    (
                        True,
                        [[tid] for tid in think_ids[:-1]]
                        + [[think_ids[-1]] + end_ids + content_ids],
                        False,
                    ),
                    (False, [think_ids + end_ids + content_ids], False),
                ):
                    cfg = GenerateConfig(
                        is_streaming=is_stream, thinking_mode=ThinkingMode.ENABLED
                    )
                    resps = [
                        r
                        async for r in renderer.render_response_stream(
                            _token_stream(chunks), req, cfg
                        )
                    ]
                    self.assertEqual(
                        resps[-1].usage.completion_tokens_details.reasoning_tokens, 40
                    )
                    if check_total:
                        self.assertEqual(
                            resps[-1].usage.completion_tokens,
                            40 + len(end_ids) + len(content_ids),
                        )

    async def test_deepseekv4_streaming_and_mtp_think_tokens_excludes_end_tag(self):
        tok = _WordPieceMockTokenizer(special_tokens=["</think>", "answer"])
        renderer = _make_full_dsv4_renderer(tokenizer=tok, think_end_tag="</think>")
        think_tokens = [f"r{i:02d}" for i in range(40)]
        think_ids = [tok._register(t) for t in think_tokens]
        end_id, content_id = tok.encode("</think>")[0], tok.encode("answer")[0]
        req = ChatCompletionRequest(
            messages=[{"role": "user", "content": "hi"}],
            enable_thinking=True,
            stream=True,
        )

        for label, chunks in (
            ("single_token", [[tid] for tid in think_ids + [end_id, content_id]]),
            (
                "mtp_last_think_with_end",
                [[tid] for tid in think_ids[:-1]]
                + [[think_ids[-1], end_id], [content_id]],
            ),
            (
                "mtp_cross_end_and_content",
                [[tid] for tid in think_ids[:-1]]
                + [[think_ids[-1], end_id, content_id]],
            ),
            ("non_streaming", [think_ids + [end_id, content_id]]),
        ):
            with self.subTest(label=label):
                cfg = GenerateConfig(
                    is_streaming=(label != "non_streaming"),
                    thinking_mode=ThinkingMode.ENABLED,
                )
                resps = [
                    r
                    async for r in renderer.render_response_stream(
                        _token_stream(chunks), req, cfg
                    )
                ]
                content, reasoning, _, _, _ = _collect_responses(resps)
                self.assertEqual(
                    resps[-1].usage.completion_tokens_details.reasoning_tokens, 40
                )
                self.assertEqual(
                    (reasoning, content), ("".join(think_tokens), "answer")
                )


@skipUnless(
    DSV4_ENCODING_PATH.exists(),
    f"DSV4 encoding module not found at {DSV4_ENCODING_PATH}",
)
class DeepseekV4ContentPartNormalizationTest(TestCase):
    def test_tool_and_chat_messages_with_content_part_lists(self):
        renderer = _make_renderer(
            _load_module("encoding_dsv4_content_test", DSV4_ENCODING_PATH)
        )
        renderer.think_mode, renderer.default_thinking_mode = True, ThinkingMode.ENABLED
        txt = lambda s: ContentPart(type=ContentPartTypeEnum.text, text=s)
        img = lambda u: ContentPart(
            type=ContentPartTypeEnum.image_url, image_url=ImageURL(url=u)
        )
        req = ChatCompletionRequest(
            messages=[
                {"role": "system", "content": [txt("sys prompt")]},
                {
                    "role": "user",
                    "content": [
                        txt("inspect image"),
                        img("data:image/png;base64,AAAA"),
                    ],
                },
                {
                    "role": "assistant",
                    "content": [txt("reading")],
                    "tool_calls": [
                        ToolCall(
                            id="call_1",
                            type="function",
                            function=FunctionCall(
                                name="Read", arguments='{"file":"x.png"}'
                            ),
                        )
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_1",
                    "content": [
                        txt("file metadata"),
                        img("data:image/png;base64,BBBB"),
                    ],
                },
            ]
        )
        prompt = renderer._build_prompt(req)
        self.assertIn("sys prompt", prompt)
        self.assertIn("inspect image\n\n[Unsupported image_url]", prompt)
        self.assertIn(
            "<tool_result>file metadata\n\n[Unsupported image_url]</tool_result>",
            prompt,
        )

    def test_normalize_message_content_preserves_string_and_none(self):
        self.assertEqual(
            DeepseekV4Renderer._normalize_message_content(RoleEnum.user, "hello"),
            "hello",
        )
        self.assertIsNone(
            DeepseekV4Renderer._normalize_message_content(RoleEnum.tool, None)
        )


class DeepseekV4AdaptiveAndEosFlushTest(IsolatedAsyncioTestCase):
    def test_adaptive_thinking_collapses_consistently_with_tools_and_schema(self):
        captured = []

        class CaptureEncoding:
            def encode_messages(self, messages, **kwargs):
                captured.append(kwargs.get("thinking_mode"))
                return "prompt"

        for default_mode, exp_resolved, exp_think, exp_prompt in (
            (ThinkingMode.DISABLED, ThinkingMode.DISABLED, False, "chat"),
            (ThinkingMode.ENABLED, ThinkingMode.ENABLED, True, "thinking"),
        ):
            with self.subTest(default_mode=default_mode):
                captured.clear()
                renderer = _make_full_dsv4_renderer(encoding_module=CaptureEncoding())
                renderer.default_thinking_mode = default_mode
                renderer.think_mode = default_mode == ThinkingMode.ENABLED
                req = ChatCompletionRequest(
                    messages=[{"role": "user", "content": "Solve cleanly"}],
                    tools=_rtp_tools(),
                    response_format={
                        "type": "json_schema",
                        "json_schema": {"name": "ans", "schema": {"type": "object"}},
                    },
                    extra_configs=GenerateConfig(thinking_mode=ThinkingMode.ADAPTIVE),
                )
                self.assertEqual(renderer.resolve_thinking_mode(req), exp_resolved)
                self.assertIs(renderer.in_think_mode(req), exp_think)
                self.assertEqual(
                    renderer._create_reasoning_parser(req) is not None, exp_think
                )
                renderer.render_chat(req)
                kw_req = ChatCompletionRequest(
                    messages=[{"role": "user", "content": "Solve cleanly"}],
                    chat_template_kwargs={"thinking_mode": "adaptive"},
                )
                self.assertEqual(renderer.resolve_thinking_mode(kw_req), exp_resolved)
                self.assertIs(renderer.in_think_mode(kw_req), exp_think)
                renderer.render_chat(kw_req)
                self.assertEqual(captured, [exp_prompt, exp_prompt])

    def test_active_tools_errors_raise_ft_invalid_params(self):
        renderer = _make_full_dsv4_renderer()
        msg = [{"role": "user", "content": "hi"}]
        cases = [
            (
                "missing_fn",
                ChatCompletionRequest.model_construct(
                    messages=msg,
                    tools=_rtp_tools(),
                    tool_choice={
                        "type": "function",
                        "function": {"name": "missing_fn"},
                    },
                ),
                renderer._active_tools_for_request,
            ),
            (
                "unsupported_mode",
                ChatCompletionRequest.model_construct(
                    messages=msg, tools=_rtp_tools(), tool_choice="unsupported_mode"
                ),
                renderer._active_tools_for_request,
            ),
            (
                "empty_tools",
                ChatCompletionRequest.model_construct(
                    messages=msg,
                    tools=[],
                    tool_choice={
                        "type": "function",
                        "function": {"name": "get_weather"},
                    },
                ),
                lambda r: renderer.apply_chat_completion_constraints(
                    r, GenerateConfig()
                ),
            ),
        ]
        for label, req, fn in cases:
            with self.subTest(label=label):
                with self.assertRaises(FtRuntimeException) as ctx:
                    fn(req)
                self.assertEqual(
                    ctx.exception.exception_type, ExceptionType.INVALID_PARAMS
                )

    async def test_streaming_eos_flush_reasoning_and_tool_detector(self):
        cfg_think = GenerateConfig(
            is_streaming=True, thinking_mode=ThinkingMode.ENABLED
        )
        # 1. Trailing '<' after </think> with tools active must flush via _flush_buffer.
        tok1 = _WordPieceMockTokenizer(special_tokens=["</think>"])
        r1 = _make_full_dsv4_renderer(tokenizer=tok1, think_end_tag="</think>")
        ids1 = tok1.encode("r1") + [tok1.encode("</think>")[0], tok1.encode("<")[0]]
        req1 = ChatCompletionRequest(
            messages=[{"role": "user", "content": "hi"}],
            tools=_rtp_tools(),
            enable_thinking=True,
            stream=True,
        )
        resps1 = [
            r
            async for r in r1.render_response_stream(
                _token_stream([[t] for t in ids1]), req1, cfg_think
            )
        ]
        content1, reasoning1, _, _, _ = _collect_responses(resps1)
        self.assertEqual((reasoning1, content1), ("r1", "<"))

        # 2. Unclosed </ prefix inside thinking flushes reasoning suffix cleanly at EOS.
        tok2 = _WordPieceMockTokenizer()
        r2 = _make_full_dsv4_renderer(tokenizer=tok2, think_end_tag="</think>")
        req2 = ChatCompletionRequest(
            messages=[{"role": "user", "content": "hi"}],
            enable_thinking=True,
            stream=True,
        )
        resps2 = [
            r
            async for r in r2.render_response_stream(
                _token_stream([[t] for t in tok2.encode("abc</")]), req2, cfg_think
            )
        ]
        _, reasoning2, _, _, _ = _collect_responses(resps2)
        self.assertEqual(reasoning2, "abc</")

        # 3. Truncated DSML parameter at EOS flushes complete valid tool call + finish_reason.
        tok3 = _WordPieceMockTokenizer()
        r3 = _make_full_dsv4_renderer(tokenizer=tok3)
        ids3 = tok3.encode(
            '<｜DSML｜tool_calls>\n<｜DSML｜invoke name="get_weather">\n<｜DSML｜parameter name="city" string="true">Hangzhou'
        )
        req3 = ChatCompletionRequest(
            messages=[{"role": "user", "content": "Weather?"}],
            tools=_rtp_tools(),
            enable_thinking=False,
            stream=True,
        )
        cfg3 = GenerateConfig(is_streaming=True, thinking_mode=ThinkingMode.DISABLED)
        resps3 = [
            r
            async for r in r3.render_response_stream(
                _token_stream([ids3[i : i + 5] for i in range(0, len(ids3), 5)]),
                req3,
                cfg3,
            )
        ]
        _, _, names3, args3, fr3 = _collect_responses(resps3)
        self.assertEqual(
            (names3, json.loads(args3[0]), fr3[-1]),
            ({0: "get_weather"}, {"city": "Hangzhou"}, FinisheReason.tool_calls),
        )

    async def test_matched_stop_sequence_preserved_when_token_id_overlaps_model_stops(
        self,
    ):
        from rtp_llm.openai.renderers.custom_renderer import StreamStatusSync

        for is_dsv4, is_multi_token in (
            (False, False),
            (False, True),
            (True, False),
            (True, True),
        ):
            with self.subTest(is_dsv4=is_dsv4, is_multi_token=is_multi_token):
                stop_tok = "STOP"
                tok = _WordPieceMockTokenizer(
                    special_tokens=(
                        ["Hello", "ST", "OP"] if is_multi_token else ["Hello", "STOP"]
                    )
                )
                stop_ids = tok.encode(stop_tok)
                if is_dsv4:
                    renderer = _make_full_dsv4_renderer(tokenizer=tok)
                    renderer.stop_words_id_list = [stop_ids]
                else:
                    renderer = CustomChatRenderer(
                        tokenizer=tok,
                        renderer_params=RendererParams(
                            model_type="qwen",
                            max_seq_len=4096,
                            eos_token_id=tok.eos_token_id,
                            stop_word_ids_list=[stop_ids],
                        ),
                        generate_env_config=GenerateEnvConfig(),
                    )
                req = ChatCompletionRequest(
                    messages=[{"role": "user", "content": "hi"}],
                    stop=[stop_tok],
                    stream=True,
                )
                cfg = GenerateConfig(
                    is_streaming=True,
                    thinking_mode=ThinkingMode.DISABLED,
                    stop_words_str=[stop_tok],
                    stop_words_list=[stop_ids],
                )
                all_ids = tok.encode("Hello") + stop_ids
                resps = [
                    r
                    async for r in renderer.render_response_stream(
                        _token_stream([[t] for t in all_ids]), req, cfg
                    )
                ]
                content, _, _, _, _ = _collect_responses(resps)
                self.assertEqual(content, "Hello")
                self.assertEqual(resps[-1].choices[0].finish_reason, FinisheReason.stop)
                self.assertEqual(resps[-1].choices[0].matched_stop_sequence, stop_tok)

                if not is_dsv4:
                    sync_status = StreamStatusSync(req)
                    delta = renderer._update_single_status_sync(
                        sync_status,
                        input_len=10,
                        output_len=len(all_ids),
                        reuse_len=0,
                        all_probs=None,
                        output_ids=torch.tensor(all_ids, dtype=torch.int),
                        max_new_tokens=64,
                        stop_words_str=[stop_tok],
                        stop_word_slice_list=[],
                        is_streaming=False,
                    )
                    self.assertEqual(
                        (
                            delta.output_str,
                            sync_status.finish_reason,
                            sync_status.matched_stop_sequence,
                        ),
                        ("Hello", FinisheReason.stop, stop_tok),
                    )


if __name__ == "__main__":
    main()
