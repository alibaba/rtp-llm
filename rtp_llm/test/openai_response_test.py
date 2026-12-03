import asyncio
import copy
import functools
import json
import os
from contextlib import asynccontextmanager, contextmanager
from typing import Any, AsyncGenerator, Callable, List
from unittest import IsolatedAsyncioTestCase, main

import torch
from typing_extensions import override

from rtp_llm.config.exceptions import ExceptionType, FtRuntimeException
from rtp_llm.config.generate_config import (
    GenerateConfig,
    ReturnAllProbsMode,
    RoleAddr,
    RoleType,
    ThinkingMode,
)
from rtp_llm.config.model_config import ModelConfig
from rtp_llm.config.py_config_modules import (
    GenerateEnvConfig,
    ModelArgs,
    PyEnvConfigs,
    PyMiscellaneousConfig,
    RenderConfig,
    VitConfig,
)
from rtp_llm.config.response_format import normalize_think_tag
from rtp_llm.frontend.tokenizer_factory.tokenizer_factory import TokenizerFactory
from rtp_llm.frontend.tokenizer_factory.tokenizers import BaseTokenizer
from rtp_llm.frontend.tokenizer_factory.tokenizers.tokenization_qwen import (
    QWenTokenizer,
)
from rtp_llm.models.base_model import BaseModel
from rtp_llm.openai.api_datatype import (
    ChatCompletionExtraOutputs,
    ChatCompletionRequest,
    ChatCompletionStreamResponse,
    ChatMessage,
    DebugInfo,
    DeltaMessage,
    FinisheReason,
    FunctionCall,
    GPTFunctionDefinition,
    GPTToolDefinition,
    RoleEnum,
    ToolCall,
)
from rtp_llm.openai.openai_endpoint import OpenaiEndpoint
from rtp_llm.openai.renderer_factory import ChatRendererFactory, RendererParams
from rtp_llm.openai.renderers import custom_renderer
from rtp_llm.openai.renderers.chatglm45_renderer import ChatGlm45Renderer
from rtp_llm.openai.renderers.deepseekv31_renderer import DeepseekV31Renderer
from rtp_llm.openai.renderers.kimik2_renderer import KimiK2Renderer
from rtp_llm.openai.renderers.qwen3_code_renderer import Qwen3CoderRenderer
from rtp_llm.openai.renderers.qwen_reasoning_tool_renderer import (
    QwenReasoningToolRenderer,
)
from rtp_llm.ops import PDSepConfig, SpecialTokens
from rtp_llm.server.backend_rpc_server_visitor import BackendRPCServerVisitor
from rtp_llm.server.host_service import HostServiceArgs
from rtp_llm.test.utils.stream_util import (
    is_valid_tool_call_chunk,
    merge_stream_responses,
)
from rtp_llm.utils.base_model_datatypes import (
    AuxInfo,
    GenerateInput,
    GenerateOutput,
    GenerateOutputs,
)


async def fake_output_generator(
    output_ids: List[int],
    max_seq_len: int,
    eos_id: int,
    seq_len: int,
    output_gen: Callable[..., GenerateOutput] = GenerateOutput,
) -> AsyncGenerator[GenerateOutputs, None]:
    # 流式的返回结果
    for i in range(0, len(output_ids)):
        output_tensor = torch.full((1, 1), eos_id, dtype=torch.int)

        output_tensor[0, 0] = torch.tensor(output_ids[i : i + 1], dtype=torch.int)
        finished = torch.full((1,), (i == (len(output_ids) - 1)), dtype=torch.bool)
        outputs = GenerateOutputs()
        aux = AuxInfo()
        aux.input_len = seq_len
        aux.output_len = i + 1
        outputs.generate_outputs.append(
            output_gen(
                hidden_states=None,
                output_ids=output_tensor,
                finished=finished,
                aux_info=aux,
                loss=None,
                logits=None,
            )
        )
        yield outputs


async def fake_output_generator_mtp(
    output_ids: List[int],
    max_seq_len: int,
    eos_id: int,
    seq_len: int,
    tokens_per_chunk: int = 3,
    output_gen: Callable[..., GenerateOutput] = GenerateOutput,
) -> AsyncGenerator[GenerateOutputs, None]:
    """
    Simulates MTP (Multiple Token Prediction) where multiple tokens are generated at once.

    Args:
        output_ids: List of token IDs to generate
        max_seq_len: Maximum sequence length
        eos_id: End of sequence token ID
        seq_len: Input sequence length
        tokens_per_chunk: Number of tokens to generate per chunk (default 3)
        output_gen: Generator function for creating output objects
    """
    for i in range(0, len(output_ids), tokens_per_chunk):
        # Get chunk of tokens (up to tokens_per_chunk)
        chunk_end = min(i + tokens_per_chunk, len(output_ids))
        chunk_size = chunk_end - i
        chunk_ids = output_ids[i:chunk_end]

        # Create output tensor with multiple tokens
        output_tensor = torch.full((1, chunk_size), eos_id, dtype=torch.int)
        output_tensor[0, :chunk_size] = torch.tensor(chunk_ids, dtype=torch.int)

        finished = torch.full((1,), (chunk_end == len(output_ids)), dtype=torch.bool)
        outputs = GenerateOutputs()
        aux = AuxInfo()
        aux.input_len = seq_len
        aux.output_len = chunk_end
        outputs.generate_outputs.append(
            output_gen(
                hidden_states=None,
                output_ids=output_tensor,
                finished=finished,
                aux_info=aux,
                loss=None,
                logits=None,
            )
        )
        yield outputs


async def fake_output_generator_once(
    output_ids: List[int],
    max_seq_len: int,
    eos_id: int,
    seq_len: int,
    output_gen: Callable[..., GenerateOutput] = GenerateOutput,
) -> AsyncGenerator[GenerateOutputs, None]:
    # 创建包含所有token的完整输出张量, 模拟非流式的返回
    output_tensor = torch.full((1, len(output_ids)), eos_id, dtype=torch.int)
    output_tensor[0, : len(output_ids)] = torch.tensor(output_ids, dtype=torch.int)

    # 标记为已完成
    finished = torch.full((1,), True, dtype=torch.bool)

    outputs = GenerateOutputs()
    aux = AuxInfo()
    aux.input_len = seq_len
    aux.output_len = len(output_ids)

    outputs.generate_outputs.append(
        output_gen(
            hidden_states=None,
            output_ids=output_tensor,
            finished=finished,
            aux_info=aux,
            loss=None,
            logits=None,
        )
    )

    yield outputs


async def fake_output_generator_without_aux_info(
    output_ids: List[int], num_choices: int, input_ids: torch.Tensor
) -> AsyncGenerator[GenerateOutputs, None]:
    """Simulate the engine response when aux_info collection is disabled."""
    for output_len, token_id in enumerate(output_ids, start=1):
        outputs = GenerateOutputs()
        for _ in range(num_choices):
            outputs.generate_outputs.append(
                GenerateOutput(
                    output_ids=torch.tensor([[token_id]], dtype=torch.int),
                    finished=output_len == len(output_ids),
                    input_ids=input_ids,
                    aux_info=None,
                )
            )
        yield outputs


MAX_SEQ_LEN = 1024


class BaseToolCallTestSuite:
    """工具调用测试的基类，包含通用的测试逻辑"""

    def __init__(self, parent_test: "OpenaiResponseTest"):
        self.parent = parent_test

    # 抽象方法 - 子类必须实现
    def _get_model_type(self):
        """获取模型类型 - 子类必须实现"""
        raise NotImplementedError("子类必须实现 _get_model_type 方法")

    def _get_tokenizer_path(self):
        """获取tokenizer路径 - 子类必须实现"""
        raise NotImplementedError("子类必须实现 _get_tokenizer_path 方法")

    def _get_test_data(self, include_stop_word=False):
        """获取测试数据 - 子类必须实现"""
        raise NotImplementedError("子类必须实现 _get_test_data 方法")

    def _assert_tool_call_response(self, response_delta, expected_content=""):
        """断言工具调用响应的内容 - 子类必须实现"""
        raise NotImplementedError("子类必须实现 _assert_tool_call_response 方法")

    # 可选重写的方法

    def _create_tokenizer(self, tokenizer_path):
        """创建tokenizer - 子类可以重写"""
        return BaseTokenizer(tokenizer_path)

    def _create_render_params(self, tokenizer):
        """创建渲染参数 - 子类可以重写"""
        return RendererParams(
            model_type=self._get_model_type(),
            max_seq_len=1024,
            eos_token_id=tokenizer.eos_token_id or 0,
            stop_word_ids_list=[],
        )

    def _create_test_functions_and_tools(self):
        """创建测试用的函数和工具定义 - 子类可以重写"""
        functions = [
            GPTFunctionDefinition(
                **{
                    "name": "get_current_weather",
                    "description": "Get the current weather in a given location.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "location": {
                                "type": "string",
                                "description": "The city and state, e.g. San Francisco, CA",
                            },
                            "unit": {
                                "type": "string",
                                "enum": ["celsius", "fahrenheit"],
                            },
                        },
                        "required": ["location"],
                    },
                }
            )
        ]
        tools = [GPTToolDefinition(function=functions[0])]
        return functions, tools

    def _validate_renderer(self, chat_renderer):
        """验证renderer类型 - 子类可以重写"""

    def _validate_stream_chunk(self, chunk, stream):
        """验证流式chunk - 子类可以重写"""

    def _setup_environment(self):
        tokenizer_path = f"{self.parent.test_data_path}/{self._get_tokenizer_path()}"
        tokenizer = self._create_tokenizer(tokenizer_path)

        self.parent.tokenizer = tokenizer
        # Create minimal configs for test
        generate_env_config = GenerateEnvConfig()
        render_config = RenderConfig()
        misc_config = PyMiscellaneousConfig()
        vit_config = VitConfig()
        special_tokens = self.parent.model_config.special_tokens

        # Create ModelConfig object for OpenaiEndpoint
        model_config = ModelConfig()
        model_config.generate_env_config = generate_env_config
        model_config.render_config = render_config
        model_config.special_tokens = special_tokens
        model_config.max_seq_len = self.parent.model_config.max_seq_len
        model_config.template_type = None
        model_config.model_name = ""
        model_config.ckpt_path = ""

        pd_sep_config = PDSepConfig()
        backend_rpc_server_visitor = BackendRPCServerVisitor(
            max_seq_len=self.parent.model_config.max_seq_len,
            seq_size_per_block=64,
            pd_sep_config=pd_sep_config,
            addresses=["localhost:8080"],  # Default test address
        )
        self.parent.endpoint = OpenaiEndpoint(
            model_config=model_config,
            misc_config=misc_config,
            vit_config=vit_config,
            tokenizer=self.parent.tokenizer,
            backend_rpc_server_visitor=backend_rpc_server_visitor,
        )

        return tokenizer

    def _create_generate_config(self, stream: bool):
        return GenerateConfig(is_streaming=stream)

    def _create_generate_output(self, *args: Any, **kwargs: Any):
        return GenerateOutput(*args, **kwargs)

    async def _run_tool_call_test(
        self,
        stream=True,
        include_stop_word=False,
        stop_words_str=None,
        think_mode=0,
        tokens_per_chunk=None,
    ):
        """运行工具调用测试的通用方法

        Args:
            stream: 是否使用流式模式
            include_stop_word: 是否包含停止词
            stop_words_str: 停止词字符串
            think_mode: 思考模式
            tokens_per_chunk: 如果设置，模拟MTP（多token预测）（每次返回多个token）
        """
        tokenizer = self._setup_environment()
        test_ids = self._get_test_data(include_stop_word)
        render_params = self._create_render_params(tokenizer)

        generate_env_config = GenerateEnvConfig()
        generate_env_config.think_mode = think_mode
        render_config = RenderConfig()
        chat_renderer = ChatRendererFactory.get_renderer(
            tokenizer,
            render_params,
            generate_env_config=generate_env_config,
            render_config=render_config,
        )

        # 子类特定的renderer验证
        self._validate_renderer(chat_renderer)

        functions, tools = self._create_test_functions_and_tools()
        request = ChatCompletionRequest(
            messages=[ChatMessage(role=RoleEnum.user, content="hello")],
            tools=tools,
            stream=stream,
        )

        seq_len_no_use = 314

        if not stream:
            id_generator = fake_output_generator_once(
                test_ids,
                MAX_SEQ_LEN,
                tokenizer.eos_token_id or 0,
                seq_len_no_use,
                self._create_generate_output,
            )
        elif tokens_per_chunk:
            # Use MTP (Multiple Token Prediction) generator
            id_generator = fake_output_generator_mtp(
                test_ids,
                MAX_SEQ_LEN,
                tokenizer.eos_token_id or 0,
                seq_len_no_use,
                tokens_per_chunk=tokens_per_chunk,
                output_gen=self._create_generate_output,
            )
        else:
            id_generator = fake_output_generator(
                test_ids,
                MAX_SEQ_LEN,
                tokenizer.eos_token_id or 0,
                seq_len_no_use,
                self._create_generate_output,
            )

        generate_config = self._create_generate_config(stream)
        if stop_words_str:
            generate_config.stop_words_str = stop_words_str

        stream_generator = chat_renderer.render_response_stream(
            id_generator, request, generate_config=generate_config
        )
        generate = self.parent.endpoint._complete_stream_response(
            stream_generator, None
        )

        chunk_list = []
        async for chunk in generate:
            self._validate_stream_chunk(chunk, stream)
            chunk_list.append(chunk)

        return chunk_list

    def _validate_merged_result(self, merged_result):
        """验证合并后的结果 - 通用验证逻辑"""
        choice = merged_result.choices[0]
        assert (
            choice.finish_reason == FinisheReason.tool_calls
        ), f"got finish_reason: {choice.finish_reason}\nFull merged_result: {merged_result}"
        delta = choice.delta
        assert (
            delta.role == RoleEnum.assistant
        ), f"Expected role: {RoleEnum.assistant}, got: {delta.role}\nFull delta: {delta}"
        self._assert_tool_call_response(delta)

    async def test_streaming_case(self, stop_words_str=None, think_mode=0):
        """测试工具调用流式场景"""
        chunk_list = await self._run_tool_call_test(
            stream=True,
            stop_words_str=stop_words_str,
            think_mode=think_mode,
        )

        merged_result: ChatCompletionStreamResponse = merge_stream_responses(chunk_list)
        self._validate_merged_result(merged_result)

    async def test_streaming_mtp(
        self, stop_words_str=None, think_mode=0, tokens_per_chunk=3
    ):
        """测试工具调用流式场景（投机采样，多token预测）

        Args:
            stop_words_str: 停止词
            think_mode: 思考模式
            tokens_per_chunk: 每次返回的token数量，模拟MTP (Multiple Token Prediction)
        """
        chunk_list = await self._run_tool_call_test(
            stream=True,
            stop_words_str=stop_words_str,
            think_mode=think_mode,
            tokens_per_chunk=tokens_per_chunk,
        )

        merged_result: ChatCompletionStreamResponse = merge_stream_responses(chunk_list)
        self._validate_merged_result(merged_result)

    async def test_no_stream(self, stop_words_str=None, think_mode=0):
        """测试工具调用非流式场景"""
        chunk_list = await self._run_tool_call_test(
            stream=False,
            stop_words_str=stop_words_str,
            think_mode=think_mode,
        )

        # 验证合并结果
        merged_result: ChatCompletionStreamResponse = merge_stream_responses(chunk_list)
        self._validate_merged_result(merged_result)


class QwenTestTokenizer(BaseTokenizer):
    def init_tokenizer(self, tokenizer_path: str, config_json={}):
        self.tokenizer = QWenTokenizer(tokenizer_path)
        self.im_start_id = self.tokenizer.im_start_id
        self.im_end_id = self.tokenizer.im_end_id


class OpenaiResponseTest(IsolatedAsyncioTestCase):
    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.test_data_path = os.path.join(
            os.getcwd(), "rtp_llm/test/model_test/fake_test/testdata"
        )
        self.model_config = ModelConfig()
        self.model_config.attn_config.head_num = 1024
        self.model_config.attn_config.size_per_head = 1024
        self.model_config.num_layers = 1024
        self.model_config.max_seq_len = 1024
        self.model_config.vocab_size = 1024
        self.model_config.special_tokens = SpecialTokens()

    def _create_adaptive_qwen_renderer(self, think_mode="disabled"):
        tokenizer = QwenTestTokenizer(
            f"{self.test_data_path}/qwen_7b/tokenizer/qwen.tiktoken"
        )
        generate_env_config = GenerateEnvConfig()
        generate_env_config.think_mode = think_mode
        generate_env_config.think_start_tag = "<think>"
        generate_env_config.think_end_tag = "</think>"
        renderer = ChatRendererFactory.get_renderer(
            tokenizer,
            RendererParams(
                model_type="qwen",
                max_seq_len=MAX_SEQ_LEN,
                eos_token_id=tokenizer.eos_token_id or 0,
                stop_word_ids_list=[],
            ),
            generate_env_config=generate_env_config,
            render_config=RenderConfig(),
        )
        return tokenizer, renderer

    def _create_base_thinking_endpoint(self, think_mode):
        tokenizer = QwenTestTokenizer(
            f"{self.test_data_path}/qwen_7b/tokenizer/qwen.tiktoken"
        )
        generate_env_config = GenerateEnvConfig()
        generate_env_config.think_mode = think_mode
        generate_env_config.think_start_tag = "<think>"
        generate_env_config.think_end_tag = "</think>"
        renderer = custom_renderer.CustomChatRenderer(
            tokenizer,
            RendererParams(
                model_type="thinking_test",
                max_seq_len=MAX_SEQ_LEN,
                eos_token_id=tokenizer.eos_token_id or 0,
                stop_word_ids_list=[],
            ),
            generate_env_config=generate_env_config,
            render_config=RenderConfig(),
        )
        endpoint = object.__new__(OpenaiEndpoint)
        endpoint.tokenizer = tokenizer
        endpoint.chat_renderer = renderer
        endpoint.generate_env_config = generate_env_config
        endpoint.stop_words_id_list = []
        endpoint.stop_words_str_list = []
        return tokenizer, renderer, endpoint

    def test_logprobs_selects_compact_or_legacy_backend_contract(self):
        _, renderer, endpoint = self._create_base_thinking_endpoint("disabled")
        cases = [
            ({}, True, ReturnAllProbsMode.NONE),
            ({"logprobs_mode": "default"}, False, ReturnAllProbsMode.DEFAULT),
            ({"n": 2}, False, ReturnAllProbsMode.DEFAULT),
            (
                {
                    "extra_configs": GenerateConfig(
                        return_all_probs=ReturnAllProbsMode.ORIGINAL
                    )
                },
                False,
                ReturnAllProbsMode.ORIGINAL,
            ),
        ]
        for overrides, compact, legacy in cases:
            with self.subTest(overrides=overrides):
                request = ChatCompletionRequest(
                    messages=[ChatMessage(role=RoleEnum.user, content="hello")],
                    logprobs=True,
                    top_logprobs=3,
                    **overrides,
                )
                config = endpoint._extract_generation_config(
                    request, input_ids=[1], renderer=renderer
                )
                self.assertEqual(config.return_logprobs, compact)
                self.assertFalse(config.logprobs_include_reasoning)
                self.assertEqual(config.top_logprobs, 3 if compact else 0)
                self.assertEqual(config.return_all_probs, legacy)

    async def _run_without_aux_info(
        self, stream: bool, num_choices: int, termination: str = "eos"
    ):
        tokenizer, renderer, endpoint = self._create_base_thinking_endpoint("disabled")
        output_ids = tokenizer.encode("hello world", add_special_tokens=False)
        self.assertGreater(len(output_ids), 1)
        max_tokens = len(output_ids) if termination == "max_tokens" else 100
        expected_reason = FinisheReason.length
        if termination == "eos":
            output_ids.append(renderer.eos_token_id)
            expected_reason = FinisheReason.stop
        elif termination == "max_seq_len":
            renderer.max_seq_len = 7 + len(output_ids)

        request = ChatCompletionRequest(
            messages=[ChatMessage(role=RoleEnum.user, content="hello")],
            stream=stream,
            aux_info=False,
            max_tokens=max_tokens,
            n=num_choices,
            extra_configs=GenerateConfig(
                aux_info=False,
                is_streaming=stream,
                num_beams=num_choices,
                num_return_sequences=num_choices,
            ),
        )
        generate_config = endpoint._extract_generation_config(
            request, input_ids=[1] * 7, renderer=renderer
        )

        class BackendWithoutAuxInfo:
            def __init__(self):
                self.generate_config = None

            async def enqueue(self, generate_input: GenerateInput):
                self.generate_config = generate_input.generate_config
                return fake_output_generator_without_aux_info(
                    output_ids, num_choices, generate_input.token_ids.reshape(1, -1)
                )

        backend = BackendWithoutAuxInfo()
        choice_generator = renderer.generate_choice(
            request_id=1,
            input_ids=[1] * 7,
            mm_inputs=[],
            generate_config=generate_config,
            backend_rpc_server_visitor=backend,
            request=request,
        )
        response_generator = OpenaiEndpoint._complete_stream_response(
            choice_generator, None, tokenizer
        )
        chunks = [chunk async for chunk in response_generator]
        complete_response = await response_generator.gen_complete_response_once()

        self.assertIsNotNone(backend.generate_config)
        self.assertFalse(backend.generate_config.aux_info)
        self.assertEqual(len(complete_response.choices), num_choices)
        self.assertTrue(
            all(
                choice.finish_reason == expected_reason
                for choice in complete_response.choices
            )
        )
        self.assertTrue(
            all(choice.message.content for choice in complete_response.choices)
        )

        self.assertEqual(complete_response.usage.prompt_tokens, 7)
        self.assertEqual(
            complete_response.usage.completion_tokens, len(output_ids) * num_choices
        )
        self.assertEqual(
            complete_response.usage.total_tokens, 7 + len(output_ids) * num_choices
        )
        self.assertEqual(chunks[-1].usage, complete_response.usage)
        serialized_chunks = [
            chunk.model_dump(mode="json", exclude_none=True) for chunk in chunks
        ]
        serialized_response = complete_response.model_dump(
            mode="json", exclude_none=True
        )
        self.assertTrue(all("aux_info" not in chunk for chunk in serialized_chunks))
        self.assertNotIn("aux_info", serialized_response)

        return request, generate_config

    async def test_aux_info_false_preserves_eos_and_usage(self):
        for stream, num_choices in ((True, 1), (False, 1), (True, 3), (False, 50)):
            with self.subTest(stream=stream, num_choices=num_choices):
                request, generate_config = await self._run_without_aux_info(
                    stream, num_choices
                )
                self.assertEqual(generate_config.is_streaming, stream)
                self.assertFalse(generate_config.aux_info)
                self.assertFalse(request.aux_info)

    async def test_aux_info_false_preserves_length_limits_and_usage(self):
        for termination in ("max_tokens", "max_seq_len"):
            for stream, num_choices in ((True, 1), (False, 1), (True, 3), (False, 3)):
                with self.subTest(
                    termination=termination, stream=stream, num_choices=num_choices
                ):
                    await self._run_without_aux_info(stream, num_choices, termination)

    async def _render_fixed_thinking_override(
        self, default_mode, request_mode, output_text
    ):
        tokenizer, renderer, endpoint = self._create_base_thinking_endpoint(
            default_mode
        )
        request = ChatCompletionRequest(
            messages=[ChatMessage(role=RoleEnum.user, content="hello")],
            chat_template_kwargs={"thinking_mode": request_mode},
            stream=True,
        )
        config = endpoint._extract_generation_config(
            request, input_ids=[], renderer=renderer
        )
        output_ids = tokenizer.encode(output_text, add_special_tokens=False)
        stream = renderer.render_response_stream(
            fake_output_generator_mtp(
                output_ids,
                MAX_SEQ_LEN,
                tokenizer.eos_token_id or 0,
                10,
                tokens_per_chunk=3,
            ),
            request,
            config,
        )
        chunks = [
            chunk
            async for chunk in OpenaiEndpoint._complete_stream_response(stream, None)
        ]
        return config, merge_stream_responses(chunks).choices[0].delta

    async def test_adaptive_thinking_splits_reasoning_and_content(self):
        tokenizer, renderer = self._create_adaptive_qwen_renderer()
        start_ids = tokenizer.encode("<think>", add_special_tokens=False)
        end_ids = tokenizer.encode("</think>", add_special_tokens=False)
        output_ids = (
            start_ids
            + tokenizer.encode("reasoning", add_special_tokens=False)
            + end_ids
            + tokenizer.encode("answer", add_special_tokens=False)
        )
        request = ChatCompletionRequest(
            messages=[ChatMessage(role=RoleEnum.user, content="hello")],
            stream=True,
        )
        config = GenerateConfig(
            is_streaming=True,
            thinking_mode=ThinkingMode.ADAPTIVE,
            begin_think_token_ids=start_ids,
            end_think_token_ids=end_ids,
        )

        stream = renderer.render_response_stream(
            fake_output_generator_mtp(
                output_ids,
                MAX_SEQ_LEN,
                tokenizer.eos_token_id or 0,
                10,
                tokens_per_chunk=3,
            ),
            request,
            config,
        )
        chunks = [
            chunk
            async for chunk in OpenaiEndpoint._complete_stream_response(stream, None)
        ]
        delta = merge_stream_responses(chunks).choices[0].delta

        self.assertEqual(delta.reasoning_content, "reasoning")
        self.assertEqual(delta.content, "answer")

    async def test_adaptive_non_streaming_splits_reasoning_and_content(self):
        tokenizer, renderer = self._create_adaptive_qwen_renderer()
        start_ids = tokenizer.encode("<think>", add_special_tokens=False)
        end_ids = tokenizer.encode("</think>", add_special_tokens=False)
        output_ids = (
            start_ids
            + tokenizer.encode("reasoning", add_special_tokens=False)
            + end_ids
            + tokenizer.encode("answer", add_special_tokens=False)
        )
        request = ChatCompletionRequest(
            messages=[ChatMessage(role=RoleEnum.user, content="hello")],
            stream=False,
        )
        config = GenerateConfig(
            is_streaming=False,
            thinking_mode=ThinkingMode.ADAPTIVE,
            begin_think_token_ids=start_ids,
            end_think_token_ids=end_ids,
        )

        stream = renderer.render_response_stream(
            fake_output_generator_mtp(
                output_ids,
                MAX_SEQ_LEN,
                tokenizer.eos_token_id or 0,
                10,
                tokens_per_chunk=len(output_ids),
            ),
            request,
            config,
        )
        chunks = [
            chunk
            async for chunk in OpenaiEndpoint._complete_stream_response(stream, None)
        ]
        delta = merge_stream_responses(chunks).choices[0].delta

        self.assertEqual(delta.reasoning_content, "reasoning")
        self.assertEqual(delta.content, "answer")

    def test_adaptive_delta_message_splits_reasoning_and_preserves_tools(self):
        tokenizer, renderer = self._create_adaptive_qwen_renderer()
        start_ids = tokenizer.encode("<think>", add_special_tokens=False)
        output_text = "<think>reasoning</think>answer"
        output_ids = tokenizer.encode(output_text, add_special_tokens=False)
        tool_call = ToolCall(
            index=0,
            type="function",
            function=FunctionCall(name="lookup", arguments="{}"),
        )
        item = custom_renderer.OutputDelta(
            output_str=DeltaMessage(
                content=output_text,
                tool_calls=[tool_call],
            ),
            logprobs=None,
            input_length=10,
            output_length=len(output_ids),
            reuse_length=0,
            output_ids=output_ids,
        )
        think_status = custom_renderer.ThinkStatus(
            is_streaming=True,
            thinking_mode=ThinkingMode.ADAPTIVE,
            begin_think_token_ids=start_ids,
            decision_made=False,
        )

        delta = renderer._split_reasoning_text_and_content(item, think_status)

        self.assertEqual(delta.reasoning_content, "reasoning")
        self.assertEqual(delta.content, "answer")
        self.assertEqual(delta.tool_calls, [tool_call])
        self.assertTrue(think_status.decision_made)
        self.assertTrue(think_status.enable_think_mode)
        self.assertFalse(think_status.in_think_mode)

    def test_adaptive_delta_message_direct_tool_call_selects_non_thinking(self):
        _, renderer = self._create_adaptive_qwen_renderer()
        tool_call = ToolCall(
            index=0,
            type="function",
            function=FunctionCall(name="lookup", arguments="{}"),
        )
        item = custom_renderer.OutputDelta(
            output_str=DeltaMessage(tool_calls=[tool_call]),
            logprobs=None,
            input_length=10,
            output_length=1,
            reuse_length=0,
            output_ids=[],
        )
        think_status = custom_renderer.ThinkStatus(
            is_streaming=True,
            thinking_mode=ThinkingMode.ADAPTIVE,
            begin_think_token_ids=[1],
            decision_made=False,
        )

        delta = renderer._split_reasoning_text_and_content(item, think_status)

        self.assertIsNone(delta.reasoning_content)
        self.assertIsNone(delta.content)
        self.assertEqual(delta.tool_calls, [tool_call])
        self.assertTrue(think_status.decision_made)
        self.assertFalse(think_status.enable_think_mode)
        self.assertFalse(think_status.in_think_mode)

    def test_adaptive_uses_text_when_begin_token_segmentation_differs(self):
        _, renderer = self._create_adaptive_qwen_renderer()
        output_text = "<think>reasoning</think>answer"
        item = custom_renderer.OutputDelta(
            output_str=output_text,
            logprobs=None,
            input_length=10,
            output_length=4,
            reuse_length=0,
            output_ids=[999],
        )
        think_status = custom_renderer.ThinkStatus(
            is_streaming=True,
            thinking_mode=ThinkingMode.ADAPTIVE,
            begin_think_token_ids=[1, 2],
            decision_made=False,
        )

        delta = renderer._split_reasoning_text_and_content(item, think_status)

        self.assertEqual(delta.reasoning_content, "reasoning")
        self.assertEqual(delta.content, "answer")
        self.assertTrue(think_status.decision_made)
        self.assertTrue(think_status.enable_think_mode)
        self.assertFalse(think_status.in_think_mode)

    async def test_adaptive_non_thinking_output_stays_in_content(self):
        tokenizer, renderer = self._create_adaptive_qwen_renderer()
        start_ids = tokenizer.encode("<think>", add_special_tokens=False)
        end_ids = tokenizer.encode("</think>", add_special_tokens=False)
        output_ids = tokenizer.encode("answer", add_special_tokens=False)
        request = ChatCompletionRequest(
            messages=[ChatMessage(role=RoleEnum.user, content="hello")],
            stream=True,
        )
        config = GenerateConfig(
            is_streaming=True,
            thinking_mode=ThinkingMode.ADAPTIVE,
            begin_think_token_ids=start_ids,
            end_think_token_ids=end_ids,
        )

        stream = renderer.render_response_stream(
            fake_output_generator_mtp(
                output_ids,
                MAX_SEQ_LEN,
                tokenizer.eos_token_id or 0,
                10,
                tokens_per_chunk=3,
            ),
            request,
            config,
        )
        chunks = [
            chunk
            async for chunk in OpenaiEndpoint._complete_stream_response(stream, None)
        ]
        delta = merge_stream_responses(chunks).choices[0].delta

        self.assertFalse(delta.reasoning_content)
        self.assertEqual(delta.content, "answer")

    async def test_fixed_enabled_respects_renderer_think_processing_hook(self):
        tokenizer, renderer = self._create_adaptive_qwen_renderer(think_mode="enabled")
        output_ids = tokenizer.encode("answer", add_special_tokens=False)
        request = ChatCompletionRequest(
            messages=[ChatMessage(role=RoleEnum.user, content="hello")],
            enable_thinking=True,
            stream=True,
        )
        config = GenerateConfig(
            is_streaming=True,
            thinking_mode=ThinkingMode.ENABLED,
            end_think_token_ids=tokenizer.encode("</think>", add_special_tokens=False),
        )

        stream = renderer.render_response_stream(
            fake_output_generator_mtp(
                output_ids,
                MAX_SEQ_LEN,
                tokenizer.eos_token_id or 0,
                10,
                tokens_per_chunk=3,
            ),
            request,
            config,
        )
        chunks = [
            chunk
            async for chunk in OpenaiEndpoint._complete_stream_response(stream, None)
        ]
        delta = merge_stream_responses(chunks).choices[0].delta

        self.assertFalse(delta.reasoning_content)
        self.assertEqual(delta.content, "answer")

    async def test_request_enabled_overrides_disabled_env_for_response_split(self):
        config, delta = await self._render_fixed_thinking_override(
            "disabled", "enabled", "reasoning</think>answer"
        )

        self.assertEqual(config.thinking_mode, ThinkingMode.ENABLED)
        self.assertEqual(delta.reasoning_content, "reasoning")
        self.assertEqual(delta.content, "answer")

    async def test_request_disabled_overrides_enabled_env_for_response_split(self):
        config, delta = await self._render_fixed_thinking_override(
            "enabled", "disabled", "answer"
        )

        self.assertEqual(config.thinking_mode, ThinkingMode.DISABLED)
        self.assertFalse(delta.reasoning_content)
        self.assertEqual(delta.content, "answer")

    async def test_adaptive_truncated_think_prefix_is_flushed_as_content(self):
        tokenizer, renderer = self._create_adaptive_qwen_renderer()
        start_ids = tokenizer.encode("<think>", add_special_tokens=False)
        self.assertGreater(len(start_ids), 1)
        prefix_ids = start_ids[:-1]
        expected_content = tokenizer.decode(prefix_ids)
        request = ChatCompletionRequest(
            messages=[ChatMessage(role=RoleEnum.user, content="hello")],
            stream=True,
        )
        config = GenerateConfig(
            is_streaming=True,
            thinking_mode=ThinkingMode.ADAPTIVE,
            begin_think_token_ids=start_ids,
            end_think_token_ids=tokenizer.encode("</think>", add_special_tokens=False),
        )

        stream = renderer.render_response_stream(
            fake_output_generator_mtp(
                prefix_ids,
                MAX_SEQ_LEN,
                tokenizer.eos_token_id or 0,
                10,
                tokens_per_chunk=1,
            ),
            request,
            config,
        )
        chunks = [
            chunk
            async for chunk in OpenaiEndpoint._complete_stream_response(stream, None)
        ]
        delta = merge_stream_responses(chunks).choices[0].delta

        self.assertFalse(delta.reasoning_content)
        self.assertEqual(delta.content, expected_content)

    async def test_parse_qwen_function_call(self):
        tokenizer = QwenTestTokenizer(
            f"{self.test_data_path}/qwen_7b/tokenizer/qwen.tiktoken"
        )
        test_ids = [
            198,
            84169,
            25,
            49434,
            239,
            73670,
            37029,
            633,
            11080,
            69364,
            5333,
            8997,
            2512,
            25,
            633,
            11080,
            69364,
            198,
            2512,
            5571,
            25,
            5212,
            2527,
            788,
            330,
            113074,
            11,
            10236,
            122,
            236,
            28404,
            497,
            330,
            3843,
            788,
            330,
            69,
            47910,
            16707,
        ]
        render_params = RendererParams(
            model_type="qwen",
            max_seq_len=1024,
            eos_token_id=tokenizer.eos_token_id or 0,
            stop_word_ids_list=[],
        )
        generate_env_config = GenerateEnvConfig()
        render_config = RenderConfig()
        chat_renderer = ChatRendererFactory.get_renderer(
            tokenizer,
            render_params,
            generate_env_config=generate_env_config,
            render_config=render_config,
        )
        request = ChatCompletionRequest(
            messages=[ChatMessage(role=RoleEnum.user, content="hello")],
            functions=[
                GPTFunctionDefinition(
                    **{
                        "name": "get_current_weather",
                        "description": "Get the current weather in a given location.",
                        "parameters": {},
                    }
                )
            ],
        )
        id_generator = fake_output_generator(
            test_ids, 1024, tokenizer.eos_token_id or 0, 314
        )
        stream_generator = chat_renderer.render_response_stream(
            id_generator, request, GenerateConfig()
        )
        generate = OpenaiEndpoint._complete_stream_response(stream_generator, None)
        response = [x async for x in generate][-1]
        response = await generate.gen_complete_response_once()
        print(response.choices[0].model_dump_json())
        self.assertEqual(1, len(response.choices))
        self.assertEqual(
            json.loads(response.choices[0].model_dump_json(exclude_none=True)),
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "Thought: 我可以使用 get_current_weather API。",
                    "function_call": {
                        "name": "get_current_weather",
                        "arguments": '{"location": "洛杉矶, 美国", "unit": "fahrenheit"}',
                    },
                    "partial": False,
                },
                "finish_reason": "function_call",
            },
        )

    async def test_finish_reason(self):
        tokenizer = QwenTestTokenizer(
            f"{self.test_data_path}/qwen_7b/tokenizer/qwen.tiktoken"
        )
        py_env_configs = PyEnvConfigs()
        test_ids = [198, 84169, 25, 49434, 239, 73670, 37029]
        render_params = RendererParams(
            model_type="qwen",
            max_seq_len=MAX_SEQ_LEN,
            eos_token_id=tokenizer.eos_token_id or 0,
            stop_word_ids_list=[],
        )
        generate_env_config = GenerateEnvConfig()
        render_config = RenderConfig()
        chat_renderer = ChatRendererFactory.get_renderer(
            tokenizer,
            render_params,
            generate_env_config=generate_env_config,
            render_config=render_config,
        )
        request = ChatCompletionRequest(
            messages=[ChatMessage(role=RoleEnum.user, content="hello")]
        )
        input_length = 1018
        backend_stream_closed = False

        async def tracked_output_generator():
            nonlocal backend_stream_closed
            try:
                async for output in fake_output_generator(
                    test_ids, MAX_SEQ_LEN, tokenizer.eos_token_id or 0, input_length
                ):
                    yield output
            finally:
                backend_stream_closed = True

        id_generator = tracked_output_generator()
        stream_generator = chat_renderer.render_response_stream(
            id_generator, request, GenerateConfig()
        )
        generate = OpenaiEndpoint._complete_stream_response(stream_generator, None)
        response = [x async for x in generate][-1]
        response = await generate.gen_complete_response_once()
        self.assertTrue(backend_stream_closed)
        print(response)
        assert response.choices[
            0
        ].finish_reason, f"Expected finish_reason to be truthy, got: {response.choices[0].finish_reason}\nFull response: {response}"
        self.assertEqual(
            FinisheReason.length,
            response.choices[0].finish_reason,
            f"finish_reason mismatch\nFull response: {response}",
        )

    async def test_parse_qwen_agent_function_call(self):
        tokenizer = QwenTestTokenizer(
            f"{self.test_data_path}/qwen_7b/tokenizer/qwen.tiktoken"
        )
        py_env_configs = PyEnvConfigs()
        test_ids = [
            25,
            220,
            35946,
            85106,
            47872,
            11622,
            455,
            11080,
            69364,
            5333,
            36407,
            45912,
            104307,
            144575,
            18149,
            144575,
            25,
            633,
            11080,
            69364,
            198,
            144575,
            47483,
            144575,
            25,
            5212,
            2527,
            788,
            330,
            113074,
            11,
            10236,
            122,
            236,
            28404,
            497,
            330,
            3843,
            788,
            330,
            69,
            47910,
            16707,
            144575,
            14098,
            144575,
        ]
        # print(f"===test ids decode {tokenizer.decode(test_ids)}")
        # print(tokenizer.encode("你好啊✿FUNCTION✿: get_current_weather\n✿ARGS✿: {\"location\": \"洛杉矶, 美国\", \"unit\": \"fahrenheit\"}\n✿RESULT✿"))

        render_params = RendererParams(
            model_type="qwen_agent",
            max_seq_len=1024,
            eos_token_id=tokenizer.eos_token_id or 0,
            stop_word_ids_list=[],
        )
        generate_env_config = GenerateEnvConfig()
        render_config = RenderConfig()
        chat_renderer = ChatRendererFactory.get_renderer(
            tokenizer,
            render_params,
            generate_env_config=generate_env_config,
            render_config=render_config,
        )
        # function call 格式返回，输入有functions
        functions = [
            GPTFunctionDefinition(
                **{
                    "name": "get_current_weather",
                    "description": "Get the current weather in a given location.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "location": {
                                "type": "string",
                                "description": "The city and state, e.g. San Francisco, CA",
                            },
                            "unit": {
                                "type": "string",
                                "enum": ["celsius", "fahrenheit"],
                            },
                        },
                        "required": ["location"],
                    },
                }
            )
        ]
        request = ChatCompletionRequest(
            messages=[ChatMessage(role=RoleEnum.user, content="hello")],
            functions=functions,
        )
        id_generator = fake_output_generator(
            test_ids, 1024, tokenizer.eos_token_id or 0, 314
        )
        stream_generator = chat_renderer.render_response_stream(
            id_generator, request, GenerateConfig()
        )
        generate = OpenaiEndpoint._complete_stream_response(stream_generator, None)
        async for x in generate:
            response = x
            response = await generate.gen_complete_response_once()
            print(response.choices[0].model_dump_json())
        self.assertEqual(1, len(response.choices))
        self.assertEqual(
            json.loads(response.choices[0].model_dump_json(exclude_none=True)),
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "我需要调用get_current_weather API来获取天气",
                    "function_call": {
                        "name": "get_current_weather",
                        "arguments": '{"location": "洛杉矶, 美国", "unit": "fahrenheit"}',
                    },
                    "partial": False,
                },
                "finish_reason": "function_call",
            },
        )
        # 非functioncall 格式返回，输入没有functions
        request = ChatCompletionRequest(
            messages=[ChatMessage(role=RoleEnum.user, content="hello")]
        )
        id_generator = fake_output_generator(
            test_ids, 1024, tokenizer.eos_token_id or 0, 314
        )
        gen_config = GenerateConfig()
        stream_generator = chat_renderer.render_response_stream(
            id_generator, request, gen_config
        )
        generate = OpenaiEndpoint._complete_stream_response(stream_generator, None)
        async for x in generate:
            response = x
            response = await generate.gen_complete_response_once()
            print(response.choices[0].model_dump_json())
        self.assertEqual(1, len(response.choices))
        self.assertEqual(
            json.loads(response.choices[0].model_dump_json(exclude_none=True)),
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": ': 我需要调用get_current_weather API来获取天气✿FUNCTION✿: get_current_weather\n✿ARGS✿: {"location": "洛杉矶, 美国", "unit": "fahrenheit"}',
                    "partial": False,
                },
                "finish_reason": "stop",
            },
        )

    async def test_parse_qwen_agent_tool_call(self):
        tokenizer = QwenTestTokenizer(
            f"{self.test_data_path}/qwen_7b/tokenizer/qwen.tiktoken"
        )
        py_env_configs = PyEnvConfigs()
        test_ids = [
            25,
            220,
            35946,
            85106,
            47872,
            11622,
            455,
            11080,
            69364,
            5333,
            36407,
            45912,
            104307,
            144575,
            18149,
            144575,
            25,
            633,
            11080,
            69364,
            198,
            144575,
            47483,
            144575,
            25,
            5212,
            2527,
            788,
            330,
            113074,
            11,
            10236,
            122,
            236,
            28404,
            497,
            330,
            3843,
            788,
            330,
            69,
            47910,
            16707,
            144575,
            14098,
            144575,
        ]

        render_params = RendererParams(
            model_type="qwen_agent_tool",
            max_seq_len=1024,
            eos_token_id=tokenizer.eos_token_id or 0,
            stop_word_ids_list=[],
        )
        generate_env_config = GenerateEnvConfig()
        render_config = RenderConfig()
        chat_renderer = ChatRendererFactory.get_renderer(
            tokenizer,
            render_params,
            generate_env_config=generate_env_config,
            render_config=render_config,
        )
        # function call 格式返回，输入有functions
        functions = [
            GPTFunctionDefinition(
                **{
                    "name": "get_current_weather",
                    "description": "Get the current weather in a given location.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "location": {
                                "type": "string",
                                "description": "The city and state, e.g. San Francisco, CA",
                            },
                            "unit": {
                                "type": "string",
                                "enum": ["celsius", "fahrenheit"],
                            },
                        },
                        "required": ["location"],
                    },
                }
            )
        ]
        tools = [GPTToolDefinition(function=functions[0])]

        request = ChatCompletionRequest(
            messages=[ChatMessage(role=RoleEnum.user, content="hello")], tools=tools
        )
        id_generator = fake_output_generator(
            test_ids, 1024, tokenizer.eos_token_id or 0, 314
        )
        stream_generator = chat_renderer.render_response_stream(
            id_generator, request, GenerateConfig()
        )
        generate = OpenaiEndpoint._complete_stream_response(stream_generator, None)
        # response = [x async for x in generate][-1]
        # response = await generate.gen_complete_response_once()
        # print(response.choices[0].model_dump_json())
        async for x in generate:
            response = x
            response = await generate.gen_complete_response_once()
            print(response.choices[0].model_dump_json())
        self.assertEqual(1, len(response.choices))
        target_delta = json.loads(
            response.choices[0].model_dump_json(exclude_none=True)
        )
        target_delta["message"]["tool_calls"][0]["id"] = "id"
        self.assertEqual(
            target_delta,
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "我需要调用get_current_weather API来获取天气",
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "id",
                            "type": "function",
                            "function": {
                                "name": "get_current_weather",
                                "arguments": '{"location": "洛杉矶, 美国", "unit": "fahrenheit"}',
                            },
                        }
                    ],
                    "partial": False,
                },
                "finish_reason": "tool_calls",
            },
        )
        # 非functioncall 格式返回，输入没有functions
        request = ChatCompletionRequest(
            messages=[ChatMessage(role=RoleEnum.user, content="hello")]
        )
        id_generator = fake_output_generator(
            test_ids, 1024, tokenizer.eos_token_id or 0, 314
        )
        gen_config = GenerateConfig()
        stream_generator = chat_renderer.render_response_stream(
            id_generator, request, gen_config
        )
        generate = OpenaiEndpoint._complete_stream_response(stream_generator, None)
        async for x in generate:
            response = x
            response = await generate.gen_complete_response_once()
            print(response.choices[0].model_dump_json())
        self.assertEqual(1, len(response.choices))
        self.assertEqual(
            json.loads(response.choices[0].model_dump_json(exclude_none=True)),
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": ': 我需要调用get_current_weather API来获取天气✿FUNCTION✿: get_current_weather\n✿ARGS✿: {"location": "洛杉矶, 美国", "unit": "fahrenheit"}',
                    "partial": False,
                },
                "finish_reason": "stop",
            },
        )

    class QwenToolTestSuite(BaseToolCallTestSuite):
        """QwenTool相关测试的内嵌测试套件"""

        def _get_model_type(self):
            return "qwen_tool"

        def _get_tokenizer_path(self):
            return "qwen3_30b/tokenizer/"

        def _validate_renderer(self, chat_renderer):
            """验证renderer类型"""
            assert isinstance(
                chat_renderer, QwenReasoningToolRenderer
            ), f"Expected renderer type: QwenReasoningToolRenderer, got: {type(chat_renderer).__name__}\nFull renderer: {chat_renderer}"

        def _get_test_data(self, include_stop_word=False):
            """获取测试数据"""
            # <think>
            # 好的
            # </think>

            # <tool_call>
            # {"name": "get_current_weather", "arguments": {"location": "杭州"}}
            # </tool_call>
            # <tool_call>
            # {"name": "get_current_weather", "arguments": {"location": "北京"}}
            # </tool_call>

            # 文本内容
            token_ids = [
                151667,
                198,
                99692,
                198,
                151668,
                271,
                108704,
                43815,
                198,
                151657,
                198,
                4913,
                606,
                788,
                330,
                455,
                11080,
                69364,
                497,
                330,
                16370,
                788,
                5212,
                2527,
                788,
                330,
                104130,
                95642,
                151658,
                198,
                151657,
                198,
                4913,
                606,
                788,
                330,
                455,
                11080,
                69364,
                497,
                330,
                16370,
                788,
                5212,
                2527,
                788,
                330,
                68990,
                95642,
                151658,
            ]

            return token_ids

        def _assert_tool_call_response(
            self,
            response_delta,
            expected_content="<think>\n好的\n</think>\n\n文本内容\n",
        ):
            """断言工具调用响应的内容"""
            assert (
                response_delta.content.strip() == expected_content.strip()
            ), f"Content mismatch. Full response_delta: {response_delta}"
            assert (
                response_delta.tool_calls is not None
            ), f"tool_calls is None. Full response_delta: {response_delta}"
            assert (
                len(response_delta.tool_calls) == 2
            ), f"tool_calls length mismatch. Full response_delta: {response_delta}"
            assert (
                response_delta.tool_calls[0].function.name == "get_current_weather"
            ), f"tool_calls[0] function name mismatch. Full response_delta: {response_delta}"
            assert (
                response_delta.tool_calls[0].function.arguments
                == '{"location": "杭州"}'
            ), f"tool_calls[0] arguments mismatch. Full response_delta: {response_delta}"
            assert (
                response_delta.tool_calls[0].index == 0
            ), f"tool_calls[0] index mismatch. Full response_delta: {response_delta}"
            assert (
                response_delta.tool_calls[1].function.name == "get_current_weather"
            ), f"tool_calls[1] function name mismatch. Full response_delta: {response_delta}"
            assert (
                response_delta.tool_calls[1].function.arguments
                == '{"location": "北京"}'
            ), f"tool_calls[1] arguments mismatch. Full response_delta: {response_delta}"
            assert (
                response_delta.tool_calls[1].index == 1
            ), f"tool_calls[1] index mismatch. Full response_delta: {response_delta}"

    class QwenThinkTestSuite(QwenToolTestSuite):
        """Qwen相关测试的内嵌测试套件, 看看QwenThinkTool能否正常工作"""

        def _get_model_type(self):
            return "qwen_3_moe"

        def _validate_renderer(self, chat_renderer):
            """验证renderer类型"""
            assert isinstance(
                chat_renderer, QwenReasoningToolRenderer
            ), f"Expected renderer type: QwenReasoningToolRenderer, got: {type(chat_renderer).__name__}\nFull renderer: {chat_renderer}"

        def _assert_tool_call_response(
            self,
            response_delta,
            expected_content="文本内容",
        ):
            """断言工具调用响应的内容"""
            assert (
                response_delta.content.strip() == expected_content.strip()
            ), f"Content mismatch. Full response_delta: {response_delta}"
            assert (
                response_delta.reasoning_content.strip() == "好的"
            ), f"reasoning_content mismatch. Full response_delta: {response_delta}"
            assert (
                response_delta.tool_calls is not None
            ), f"tool_calls is None. Full response_delta: {response_delta}"
            assert (
                len(response_delta.tool_calls) == 2
            ), f"tool_calls length mismatch. Full response_delta: {response_delta}"
            assert (
                response_delta.tool_calls[0].function.name == "get_current_weather"
            ), f"tool_calls[0] function name mismatch. Full response_delta: {response_delta}"
            assert (
                response_delta.tool_calls[0].function.arguments
                == '{"location": "杭州"}'
            ), f"tool_calls[0] arguments mismatch. Full response_delta: {response_delta}"
            assert (
                response_delta.tool_calls[0].index == 0
            ), f"tool_calls[0] index mismatch. Full response_delta: {response_delta}"
            assert (
                response_delta.tool_calls[1].function.name == "get_current_weather"
            ), f"tool_calls[1] function name mismatch. Full response_delta: {response_delta}"
            assert (
                response_delta.tool_calls[1].function.arguments
                == '{"location": "北京"}'
            ), f"tool_calls[1] arguments mismatch. Full response_delta: {response_delta}"
            assert (
                response_delta.tool_calls[1].index == 1
            ), f"tool_calls[1] index mismatch. Full response_delta: {response_delta}"

    class QwenForceThinkTestSuite(QwenThinkTestSuite):
        """Qwen相关测试的内嵌测试套件, 看看QwenThinkTool能否正常工作"""

        def _get_test_data(self, include_stop_word=False):
            test_ids = super()._get_test_data(include_stop_word)
            # 把</tool_call>和<tool_call>之间的\n(198)替换为\n\n(271)
            test_ids[29] = 271
            # 移除开头的<think>和\n
            return test_ids[2:]

        @override
        def _get_tokenizer_path(self):
            return "qwen3_30b_thinking_0527/tokenizer/"

    class KimiK2TestSuite(BaseToolCallTestSuite):
        """KimiK2相关测试的内嵌测试套件"""

        def _get_model_type(self):
            return "kimi_k2"

        def _get_tokenizer_path(self):
            return "kimi_k2/tokenizer/"

        def _get_test_data(self, include_stop_word=False):
            """获取测试数据: 注意到, 这里是多轮对话的产物, idx不是从0开始的
            杭州天气很好，所以我再为您查询北京和南京的天气：<|tool_calls_section_begin|><|tool_call_begin|>functions.get_current_weather:1<|tool_call_argument_begin|>{"location": "北京"}<|tool_call_end|><|tool_call_begin|>functions.get_current_weather:2<|tool_call_argument_begin|>{"location": "南京"}<|tool_call_end|><|tool_calls_section_end|>
            """
            test_ids = [
                12365,
                8597,
                6523,
                378,
                24888,
                1295,
                19183,
                13021,
                3372,
                488,
                10525,
                65070,
                2648,
                163595,
                163597,
                41937,
                1150,
                20254,
                21055,
                2800,
                25,
                16,
                163598,
                8264,
                5791,
                1289,
                414,
                3372,
                16934,
                163599,
                163597,
                41937,
                1150,
                20254,
                21055,
                2800,
                25,
                17,
                163598,
                8264,
                5791,
                1289,
                414,
                10525,
                16934,
                163599,
                163596,
            ]

            if include_stop_word:
                test_ids.append(163586)  # 增加一个<|im_end|>

            return test_ids

        def _validate_renderer(self, chat_renderer):
            """验证renderer类型"""
            assert isinstance(
                chat_renderer, KimiK2Renderer
            ), f"Expected renderer type: KimiK2Renderer, got: {type(chat_renderer).__name__}\nFull renderer: {chat_renderer}"

        def _validate_stream_chunk(self, chunk, stream):
            """验证流式chunk"""
            if stream:
                assert is_valid_tool_call_chunk(
                    chunk
                ), f"Expected valid tool_call chunk, got: {chunk}\nFull chunk object: {chunk}"

        def _assert_tool_call_response(
            self,
            response_delta,
            expected_content="杭州天气很好，所以我再为您查询北京和南京的天气：",
        ):
            """断言工具调用响应的内容"""
            assert (
                response_delta.content.strip() == expected_content.strip()
            ), f"Content mismatch. Full response_delta: {response_delta}"
            assert (
                response_delta.tool_calls[0].function.name == "get_current_weather"
            ), f"tool_calls[0] function name mismatch. Full response_delta: {response_delta}"
            assert (
                response_delta.tool_calls[0].function.arguments
                == '{"location": "北京"}'
            ), f"tool_calls[0] arguments mismatch. Full response_delta: {response_delta}"
            assert (
                response_delta.tool_calls[1].function.name == "get_current_weather"
            ), f"tool_calls[1] function name mismatch. Full response_delta: {response_delta}"
            assert (
                response_delta.tool_calls[1].function.arguments
                == '{"location": "南京"}'
            ), f"tool_calls[1] arguments mismatch. Full response_delta: {response_delta}"
            assert (
                response_delta.tool_calls[0].index == 0
            ), f"tool_calls[0] index mismatch. Full response_delta: {response_delta}"
            assert (
                response_delta.tool_calls[1].index == 1
            ), f"tool_calls[1] index mismatch. Full response_delta: {response_delta}"
            # kimi需要校验tool_call id的值
            assert (
                response_delta.tool_calls[0].id == "get_current_weather:1"
            ), f"tool_calls[0] id mismatch. Full response_delta: {response_delta}"
            assert (
                response_delta.tool_calls[1].id == "get_current_weather:2"
            ), f"tool_calls[1] id mismatch. Full response_delta: {response_delta}"

        async def test_no_stream_stop_words(self):
            """测试KimiK2工具调用非流式场景（包含停止词）"""
            chunk_list = await self._run_tool_call_test(
                stream=False,
                include_stop_word=True,
            )

            # 验证合并结果
            merged_result: ChatCompletionStreamResponse = merge_stream_responses(
                chunk_list
            )
            self._validate_merged_result(merged_result)

    class KimiK2AdvancedTestSuite(KimiK2TestSuite):
        """KimiK2Advanced相关测试的内嵌测试套件, 测试能否支持带有-的functiononname"""

        @override
        def _get_test_data(self, include_stop_word=False):
            token_ids = [
                35659,
                80048,
                13021,
                12365,
                488,
                42930,
                8597,
                2267,
                292,
                163595,
                163597,
                41937,
                1150,
                67651,
                12,
                50171,
                25,
                15,
                163598,
                8264,
                5791,
                1289,
                414,
                12365,
                16934,
                163599,
                163597,
                41937,
                1150,
                67651,
                12,
                50171,
                25,
                16,
                163598,
                8264,
                5791,
                1289,
                414,
                3372,
                16934,
                163599,
                163596,
            ]
            if include_stop_word:
                token_ids.append(163586)  # 增加一个<|im_end|>
            return token_ids

        @override
        def _create_test_functions_and_tools(self):
            """创建测试用的函数和工具定义 - 子类可以重写"""
            functions = [
                GPTFunctionDefinition(
                    **{
                        "name": "get-current-weather",
                        "description": "Get the current weather in a given location.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "location": {
                                    "type": "string",
                                    "description": "The city and state, e.g. San Francisco, CA",
                                },
                                "unit": {
                                    "type": "string",
                                    "enum": ["celsius", "fahrenheit"],
                                },
                            },
                            "required": ["location"],
                        },
                    }
                )
            ]
            tools = [GPTToolDefinition(function=functions[0])]
            return functions, tools

        @override
        def _assert_tool_call_response(
            self,
            response_delta,
            expected_content="我来帮您查询杭州和北京的天气情况。",
        ):
            """断言工具调用响应的内容"""
            assert (
                response_delta.content.strip() == expected_content.strip()
            ), f"Expected content: {expected_content.strip()!r}, got: {response_delta.content.strip()!r}"
            assert (
                response_delta.tool_calls[0].function.name == "get-current-weather"
            ), f"Expected function name: 'get-current-weather', got: {response_delta.tool_calls[0].function.name!r}"
            assert (
                response_delta.tool_calls[0].function.arguments
                == '{"location": "杭州"}'
            ), f'Expected arguments: \'{{"location": "杭州"}}\', got: {response_delta.tool_calls[0].function.arguments!r}'
            assert (
                response_delta.tool_calls[1].function.name == "get-current-weather"
            ), f"Expected function name: 'get-current-weather', got: {response_delta.tool_calls[1].function.name!r}"
            assert (
                response_delta.tool_calls[1].function.arguments
                == '{"location": "北京"}'
            ), f'Expected arguments: \'{{"location": "北京"}}\', got: {response_delta.tool_calls[1].function.arguments!r}'
            assert (
                response_delta.tool_calls[0].index == 0
            ), f"Expected index: 0, got: {response_delta.tool_calls[0].index}"
            assert (
                response_delta.tool_calls[1].index == 1
            ), f"Expected index: 1, got: {response_delta.tool_calls[1].index}"
            assert (
                response_delta.tool_calls[0].id == "get-current-weather:0"
            ), f"Expected id: 'get-current-weather:0', got: {response_delta.tool_calls[0].id!r}"
            assert (
                response_delta.tool_calls[1].id == "get-current-weather:1"
            ), f"Expected id: 'get-current-weather:1', got: {response_delta.tool_calls[1].id!r}"

    class KimiK2ThinkingTestSuite(KimiK2TestSuite):
        """KimiK2Thinking test suite - tests reasoning parsing with <think> tags"""

        def _get_test_data(self, include_stop_word=False):
            """Generate test data with <think> tags
            Output: <think>Let me think about this</think>The answer is 42.
            """
            token_ids = [
                163606,  # <think>
                9413,  # Let
                1019,  # me
                2704,  # think
                1215,  # about
                566,  # this
                163607,  # </think>
                1042,  # 12
                715,  # +
                1341,  # 30
                327,  # =
                5512,  # 42
                13,  # .
            ]

            if not include_stop_word:
                token_ids = token_ids[:-1]

            return token_ids

        def _assert_tool_call_response(
            self,
            response_delta,
            expected_content="12+30=42",
        ):
            """Assert that reasoning content is separated from normal content"""
            assert (
                response_delta.content.strip() == expected_content.strip()
            ), f"Expected content: {expected_content.strip()!r}, got: {response_delta.content.strip()!r}"
            assert (
                response_delta.reasoning_content.strip() == "Let me think about this"
            ), f"Expected reasoning_content: 'Let me think about this', got: {response_delta.reasoning_content.strip()!r}"
            assert (
                response_delta.tool_calls is None
            ), f"Expected tool_calls to be None, got: {response_delta.tool_calls}"

    class KimiLinearTestSuite(KimiK2TestSuite):
        """Kimi-Linear 与 Kimi-K2 共用同一套 tool-call 协议（标签、id 格式、停止词
        全部相同），只是 model_type 不同。复用 K2 的 token 序列与断言，只覆写 model_type
        """

        @override
        def _get_model_type(self):
            return "kimi_linear"

    class ChatGLM45TestSuite(BaseToolCallTestSuite):
        """GLM45相关测试的内嵌测试套件"""

        def _get_model_type(self):
            return "glm4_moe"

        def _get_tokenizer_path(self):
            return "glm45/tokenizer/"

        def _get_test_data(self, include_stop_word=False):
            """获取测试数据"""
            # <think>用户询问杭州和北京的天气怎么样。</think>
            # 我来帮您查询杭州和北京的天气情况。
            # <tool_call>get_current_weather
            # <arg_key>location</arg_key>
            # <arg_value>杭州</arg_value>
            # <arg_key>unit</arg_key>
            # <arg_value>celsius</arg_value>
            # </tool_call>
            # <tool_call>get_current_weather
            # <arg_key>location</arg_key>
            # <arg_value>北京</arg_value>
            # <arg_key>unit</arg_key>
            # <arg_value>celsius</arg_value>
            # </tool_call>
            test_ids = [
                151350,
                99833,
                104678,
                102506,
                98327,
                121828,
                101791,
                103753,
                1773,
                151351,
                198,
                110943,
                99215,
                99526,
                102961,
                102506,
                98327,
                121828,
                101791,
                98962,
                8994,
                151352,
                455,
                11075,
                68852,
                198,
                151356,
                2527,
                151357,
                198,
                151358,
                102506,
                151359,
                198,
                151356,
                3843,
                151357,
                198,
                151358,
                66,
                40026,
                151359,
                198,
                151353,
                198,
                151352,
                455,
                11075,
                68852,
                198,
                151356,
                2527,
                151357,
                198,
                151358,
                99334,
                151359,
                198,
                151356,
                3843,
                151357,
                198,
                151358,
                66,
                40026,
                151359,
                198,
                151353,
            ]

            return test_ids

        def _validate_renderer(self, chat_renderer):
            """验证renderer类型"""
            assert isinstance(
                chat_renderer, ChatGlm45Renderer
            ), f"Expected renderer type: ChatGlm45Renderer, got: {type(chat_renderer).__name__}\nFull renderer: {chat_renderer}"

        def _assert_tool_call_response(
            self,
            response_delta,
            expected_content="我来帮您查询杭州和北京的天气情况。",
        ):
            """断言工具调用响应的内容"""
            assert (
                response_delta.content.strip() == expected_content.strip()
            ), f"内容不匹配: 实际内容: {response_delta.content.strip()}, 期望内容: {expected_content.strip()}"
            assert (
                response_delta.reasoning_content.strip()
                == "用户询问杭州和北京的天气怎么样。"
            ), f"思考内容不匹配: 实际内容: {response_delta.reasoning_content.strip()}"
            assert (
                response_delta.tool_calls is not None
            ), f"Expected tool_calls to be not None, got: {response_delta.tool_calls}"
            assert (
                len(response_delta.tool_calls) == 2
            ), f"Expected 2 tool_calls, got: {len(response_delta.tool_calls)}"
            assert (
                response_delta.tool_calls[0].function.name == "get_current_weather"
            ), f"Expected function name: 'get_current_weather', got: {response_delta.tool_calls[0].function.name!r}"
            assert (
                response_delta.tool_calls[0].function.arguments
                == '{"location": "杭州", "unit": "celsius"}'
            ), f'Expected arguments: \'{{"location": "杭州", "unit": "celsius"}}\', got: {response_delta.tool_calls[0].function.arguments!r}'
            assert (
                response_delta.tool_calls[0].index == 0
            ), f"Expected index: 0, got: {response_delta.tool_calls[0].index}"
            assert (
                response_delta.tool_calls[1].function.name == "get_current_weather"
            ), f"Expected function name: 'get_current_weather', got: {response_delta.tool_calls[1].function.name!r}"
            assert (
                response_delta.tool_calls[1].function.arguments
                == '{"location": "北京", "unit": "celsius"}'
            ), f'Expected arguments: \'{{"location": "北京", "unit": "celsius"}}\', got: {response_delta.tool_calls[1].function.arguments!r}'
            assert (
                response_delta.tool_calls[1].index == 1
            ), f"Expected index: 1, got: {response_delta.tool_calls[1].index}"

    class Qwen3CoderTestSuite(BaseToolCallTestSuite):
        """Qwen3Coder相关测试的内嵌测试套件"""

        def _get_model_type(self):
            return "qwen3_coder_moe"

        def _get_tokenizer_path(self):
            return "qwen3_coder/tokenizer/"

        def _get_test_data(self, include_stop_word=False):
            """获取测试数据"""
            return [
                151657,
                198,
                27,
                1688,
                28280,
                11080,
                69364,
                397,
                27,
                16181,
                28,
                2527,
                397,
                104130,
                198,
                522,
                16181,
                397,
                27,
                16181,
                28,
                3843,
                397,
                66,
                40247,
                198,
                522,
                16181,
                397,
                522,
                1688,
                397,
                151658,
                198,
                151657,
                198,
                27,
                1688,
                28280,
                11080,
                69364,
                397,
                27,
                16181,
                28,
                2527,
                397,
                68990,
                198,
                522,
                16181,
                397,
                27,
                16181,
                28,
                3843,
                397,
                66,
                40247,
                198,
                522,
                16181,
                397,
                522,
                1688,
                397,
                151658,
            ]

        def _validate_renderer(self, chat_renderer):
            """验证renderer类型"""
            assert isinstance(
                chat_renderer, Qwen3CoderRenderer
            ), f"Expected renderer type: Qwen3CoderRenderer, got: {type(chat_renderer).__name__}\nFull renderer: {chat_renderer}"

        def _assert_tool_call_response(self, response_delta, expected_content=""):
            """断言工具调用响应的内容"""
            if response_delta.content:
                assert (
                    response_delta.content.strip() == expected_content.strip()
                ), f"Expected content: {expected_content.strip()!r}, got: {response_delta.content.strip()!r}"
            assert (
                response_delta.tool_calls is not None
            ), f"Expected tool_calls to be not None, got: {response_delta.tool_calls}"
            assert (
                response_delta.tool_calls[0].index == 0
            ), f"Expected index: 0, got: {response_delta.tool_calls[0].index}"
            assert (
                response_delta.tool_calls[0].function.name == "get_current_weather"
            ), f"Expected function name: 'get_current_weather', got: {response_delta.tool_calls[0].function.name!r}"
            assert (
                response_delta.tool_calls[0].function.arguments
                == '{"location": "杭州", "unit": "celsius"}'
            ), f'Expected arguments: \'{{"location": "杭州", "unit": "celsius"}}\', got: {response_delta.tool_calls[0].function.arguments!r}'
            assert (
                response_delta.tool_calls[1].index == 1
            ), f"Expected index: 1, got: {response_delta.tool_calls[1].index}"
            assert (
                response_delta.tool_calls[1].function.name == "get_current_weather"
            ), f"Expected function name: 'get_current_weather', got: {response_delta.tool_calls[1].function.name!r}"
            assert (
                response_delta.tool_calls[1].function.arguments
                == '{"location": "北京", "unit": "celsius"}'
            ), f'Expected arguments: \'{{"location": "北京", "unit": "celsius"}}\', got: {response_delta.tool_calls[1].function.arguments!r}'

    class Qwen3CoderComplexTestSuite(Qwen3CoderTestSuite):
        @override
        def _get_test_data(self, include_stop_word=False):
            """获取测试数据"""
            return [
                151657,
                198,
                27,
                1688,
                28,
                4934,
                2458,
                397,
                27,
                16181,
                28,
                1796,
                397,
                515,
                220,
                330,
                4439,
                675,
                788,
                330,
                266,
                14493,
                58893,
                73016,
                756,
                220,
                330,
                11525,
                788,
                2278,
                262,
                341,
                414,
                330,
                73340,
                788,
                330,
                80233,
                756,
                414,
                330,
                13871,
                788,
                330,
                874,
                72160,
                69131,
                1327,
                30528,
                15734,
                514,
                20201,
                6847,
                14493,
                25762,
                10076,
                16130,
                3332,
                698,
                262,
                1153,
                262,
                341,
                414,
                330,
                73340,
                788,
                330,
                7423,
                3332,
                756,
                414,
                330,
                13871,
                788,
                330,
                874,
                72160,
                69131,
                1327,
                30528,
                15734,
                514,
                20201,
                6847,
                14493,
                25762,
                10076,
                29012,
                3332,
                698,
                262,
                456,
                220,
                3211,
                220,
                330,
                16900,
                788,
                2278,
                262,
                341,
                414,
                330,
                1499,
                788,
                330,
                80233,
                756,
                414,
                330,
                983,
                788,
                330,
                7423,
                3332,
                698,
                262,
                456,
                220,
                5133,
                532,
                522,
                16181,
                397,
                27,
                16181,
                59245,
                2638,
                397,
                97821,
                6324,
                44977,
                93381,
                12697,
                28783,
                14493,
                36464,
                13437,
                15351,
                38900,
                72177,
                59150,
                28989,
                4323,
                198,
                522,
                16181,
                397,
                522,
                1688,
                397,
                151658,
            ]

        @override
        def _create_test_functions_and_tools(self):
            """创建测试用的函数和工具定义 - 子类可以重写"""
            functions = [
                GPTFunctionDefinition(
                    **{
                        "name": "write_file",
                        "description": "Writes content to a specified file in the local filesystem. \n      \n      The user has the ability to modify `content`. If modified, this will be stated in the response.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "file_path": {
                                    "type": "string",
                                    "description": "The absolute path to the file to write to (e.g., '/home/user/project/file.txt'). Relative paths are not supported.",
                                },
                                "content": {
                                    "type": "string",
                                    "description": "The content to write to the file.",
                                },
                            },
                            "required": ["file_path", "content"],
                        },
                    }
                )
            ]
            tools = [GPTToolDefinition(function=functions[0])]
            return functions, tools

        @override
        def _assert_tool_call_response(self, response_delta, expected_content=""):
            """断言工具调用响应的内容"""
            assert (
                response_delta.tool_calls is not None
            ), f"Expected tool_calls to be not None, got: {response_delta.tool_calls}"
            assert (
                response_delta.tool_calls[0].index == 0
            ), f"Expected index: 0, got: {response_delta.tool_calls[0].index}"
            assert (
                response_delta.tool_calls[0].function.name == "write_file"
            ), f"Expected function name: 'write_file', got: {response_delta.tool_calls[0].function.name!r}"
            expected_args = '{"content": "{\\n  \\"graphName\\": \\"atlas-demo-graph\\",\\n  \\"modules\\": [\\n    {\\n      \\"moduleName\\": \\"InputModule\\",\\n      \\"className\\": \\"com.taobao.recommendplatform.solutions.atlasdemo.module.InputModule\\"\\n    },\\n    {\\n      \\"moduleName\\": \\"ProcessModule\\",\\n      \\"className\\": \\"com.taobao.recommendplatform.solutions.atlasdemo.module.ProcessModule\\"\\n    }\\n  ],\\n  \\"edges\\": [\\n    {\\n      \\"from\\": \\"InputModule\\",\\n      \\"to\\": \\"ProcessModule\\"\\n    }\\n  ]\\n}", "file_path": "/Users/wuchen/workspace/test-atlas-gen/src/main/resources/graph_configs/default.json"}'
            assert (
                response_delta.tool_calls[0].function.arguments == expected_args
            ), f"Expected arguments: {expected_args!r}, got: {response_delta.tool_calls[0].function.arguments!r}"

    class DeepseekV31TestSuite(BaseToolCallTestSuite):
        """DeepseekV31相关测试的内嵌测试套件"""

        def _get_model_type(self):
            return "deepseek_v31"

        def _get_tokenizer_path(self):
            return "deepseek_v31/tokenizer/"

        def _validate_renderer(self, chat_renderer):
            """验证renderer类型"""
            assert isinstance(
                chat_renderer, DeepseekV31Renderer
            ), f"Expected renderer type: DeepseekV31Renderer, got: {type(chat_renderer).__name__}\nFull renderer: {chat_renderer}"

        def _get_test_data(self, include_stop_word=False):
            """获取测试数据"""
            # 我来为您查询北京和杭州的天气情况。<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>get_current_weather<｜tool▁sep｜>{"location": "北京", "unit": "celsius"}<｜tool▁call▁end｜><｜tool▁call▁begin｜>get_current_weather<｜tool▁sep｜>{"location": "杭州", "unit": "celsius"}<｜tool▁call▁end｜><｜tool▁calls▁end｜>

            # 文本内容
            token_ids = [
                38463,
                48289,
                17916,
                6127,
                548,
                24463,
                301,
                16652,
                2782,
                320,
                128806,
                128808,
                1133,
                90605,
                65,
                50219,
                128814,
                24313,
                33182,
                3362,
                582,
                6127,
                1760,
                582,
                15165,
                3362,
                582,
                69,
                33030,
                62773,
                128809,
                128808,
                1133,
                90605,
                65,
                50219,
                128814,
                24313,
                33182,
                3362,
                582,
                24463,
                1760,
                582,
                15165,
                3362,
                582,
                69,
                33030,
                62773,
                128809,
                128807,
                201,
            ]

            return token_ids

        def _assert_tool_call_response(
            self,
            response_delta,
            expected_content="我来为您查询北京和杭州的天气情况。",
        ):
            """断言工具调用响应的内容"""
            assert (
                response_delta.content.strip() == expected_content.strip()
            ), f"Expected content: {expected_content.strip()!r}, got: {response_delta.content.strip()!r}"
            assert (
                response_delta.tool_calls is not None
            ), f"Expected tool_calls to be not None, got: {response_delta.tool_calls}"
            assert (
                len(response_delta.tool_calls) == 2
            ), f"Expected 2 tool_calls, got: {len(response_delta.tool_calls)}"
            assert (
                response_delta.tool_calls[0].function.name == "get_current_weather"
            ), f"Expected function name: 'get_current_weather', got: {response_delta.tool_calls[0].function.name!r}"
            assert (
                response_delta.tool_calls[0].function.arguments
                == '{"location": "北京", "unit": "celsius"}'
            ), f'Expected arguments: \'{{"location": "北京", "unit": "celsius"}}\', got: {response_delta.tool_calls[0].function.arguments!r}'
            assert (
                response_delta.tool_calls[0].index == 0
            ), f"Expected index: 0, got: {response_delta.tool_calls[0].index}"
            assert (
                response_delta.tool_calls[1].function.name == "get_current_weather"
            ), f"Expected function name: 'get_current_weather', got: {response_delta.tool_calls[1].function.name!r}"
            assert (
                response_delta.tool_calls[1].function.arguments
                == '{"location": "杭州", "unit": "celsius"}'
            ), f'Expected arguments: \'{{"location": "杭州", "unit": "celsius"}}\', got: {response_delta.tool_calls[1].function.arguments!r}'
            assert (
                response_delta.tool_calls[1].index == 1
            ), f"Expected index: 1, got: {response_delta.tool_calls[1].index}"

    class DeepseekV31ThinkTestSuite(BaseToolCallTestSuite):
        """DeepseekV31相关测试的内嵌测试套件"""

        def _get_model_type(self):
            return "deepseek_v31"

        def _get_tokenizer_path(self):
            return "deepseek_v31/tokenizer/"

        def _validate_renderer(self, chat_renderer):
            """验证renderer类型"""
            assert isinstance(
                chat_renderer, DeepseekV31Renderer
            ), f"Expected renderer type: DeepseekV31Renderer, got: {type(chat_renderer).__name__}\nFull renderer: {chat_renderer}"

        async def _run_tool_call_test(
            self,
            stream=True,
            include_stop_word=False,
            stop_words_str=None,
            think_mode=0,
        ):
            """运行工具调用测试的通用方法"""
            tokenizer = self._setup_environment()
            test_ids = self._get_test_data(include_stop_word)
            render_params = self._create_render_params(tokenizer)

            generate_env_config = GenerateEnvConfig()
            generate_env_config.think_mode = think_mode
            render_config = RenderConfig()
            chat_renderer = ChatRendererFactory.get_renderer(
                tokenizer,
                render_params,
                generate_env_config=generate_env_config,
                render_config=render_config,
            )

            # 子类特定的renderer验证
            self._validate_renderer(chat_renderer)

            request = ChatCompletionRequest(
                messages=[ChatMessage(role=RoleEnum.user, content="hello")],
                stream=stream,
                chat_template_kwargs={"thinking": True},
            )

            seq_len_no_use = 314

            if not stream:
                id_generator = fake_output_generator_once(
                    test_ids, MAX_SEQ_LEN, tokenizer.eos_token_id or 0, seq_len_no_use
                )
            else:
                id_generator = fake_output_generator(
                    test_ids, MAX_SEQ_LEN, tokenizer.eos_token_id or 0, seq_len_no_use
                )

            generate_config = GenerateConfig(is_streaming=stream)
            if stop_words_str:
                generate_config.stop_words_str = stop_words_str

            stream_generator = chat_renderer.render_response_stream(
                id_generator, request, generate_config=generate_config
            )
            generate = OpenaiEndpoint._complete_stream_response(stream_generator, None)

            chunk_list = []
            async for chunk in generate:
                chunk_list.append(chunk)

            return chunk_list

        def _get_test_data(self, include_stop_word=False):
            """获取测试数据"""
            # 唔，用户发来一个简单的问候"你好"。</think>有什么我可以帮你的吗？

            # 文本内容
            token_ids = [
                53217,
                303,
                6640,
                740,
                637,
                1057,
                18341,
                56020,
                4,
                30594,
                75693,
                128799,
                10457,
                34071,
                3950,
                4597,
                3467,
                1148,
            ]

            return token_ids

        def _validate_merged_result(self, merged_result):
            """验证合并后的结果 - 通用验证逻辑"""
            assert (
                merged_result.choices[0].finish_reason == FinisheReason.stop
            ), f"Expected finish_reason: {FinisheReason.stop}, got: {merged_result.choices[0].finish_reason}\nFull merged_result: {merged_result}"
            delta = merged_result.choices[0].delta
            assert (
                delta.role == RoleEnum.assistant
            ), f"Expected role: {RoleEnum.assistant}, got: {delta.role}\nFull delta: {delta}"
            self._assert_tool_call_response(delta)

        def _assert_tool_call_response(
            self,
            response_delta,
            expected_content="有什么我可以帮你的吗？",
        ):
            """断言工具调用响应的内容"""
            assert (
                response_delta.content.strip() == expected_content.strip()
            ), f"Expected content: {expected_content.strip()!r}, got: {response_delta.content.strip()!r}"
            assert (
                response_delta.reasoning_content.strip()
                == '唔，用户发来一个简单的问候"你好"。'
            ), f"Expected reasoning_content: '唔，用户发来一个简单的问候\"你好\"。', got: {response_delta.reasoning_content.strip()!r}"

    # 使用基类的测试方法
    async def test_parse_qwen_tool_call_streaming_case(self):
        """测试QwenTool工具调用流式场景"""
        qwen_suite = self.QwenToolTestSuite(self)
        await qwen_suite.test_streaming_case()

    async def test_parse_qwen_tool_call_no_stream(self):
        """测试QwenTool工具调用非流式场景"""
        qwen_suite = self.QwenToolTestSuite(self)
        await qwen_suite.test_no_stream()

    async def test_parse_qwen_think_call_streaming_case(self):
        """测试QwenTool工具思考调用流式场景"""
        qwen_suite = self.QwenThinkTestSuite(self)
        await qwen_suite.test_streaming_case(stop_words_str=["<im_end>"], think_mode=1)

    async def test_parse_qwen_think_call_no_stream(self):
        """测试QwenTool工具思考调用非流式场景"""
        qwen_suite = self.QwenThinkTestSuite(self)
        await qwen_suite.test_no_stream(stop_words_str=["<im_end>"], think_mode=1)

    async def test_parse_qwen_force_think_call_streaming_case(self):
        """测试QwenTool工具思考调用流式场景"""
        qwen_suite = self.QwenForceThinkTestSuite(self)
        await qwen_suite.test_streaming_case(stop_words_str=["<im_end>"], think_mode=1)

    async def test_parse_qwen_force_think_call_no_stream(self):
        """测试QwenTool工具思考调用非流式场景"""
        qwen_suite = self.QwenForceThinkTestSuite(self)
        await qwen_suite.test_no_stream(stop_words_str=["<im_end>"], think_mode=1)

    async def test_parse_kimik2_tool_call_streaming_case(self):
        """测试KimiK2工具调用流式场景"""
        kimi_suite = self.KimiK2TestSuite(self)
        await kimi_suite.test_streaming_case()

    async def test_parse_kimik2_tool_call_no_stream(self):
        """测试KimiK2工具调用非流式场景"""
        kimi_suite = self.KimiK2TestSuite(self)
        await kimi_suite.test_no_stream()

    async def test_parse_kimik2_tool_call_no_stream_stop_words(self):
        """测试KimiK2工具调用非流式场景（包含停止词）"""
        kimi_suite = self.KimiK2TestSuite(self)
        await kimi_suite.test_no_stream_stop_words()

    async def test_parse_kimik2_advanced_tool_call_streaming_case(self):
        """测试KimiK2工具调用流式场景"""
        kimi_suite = self.KimiK2AdvancedTestSuite(self)
        await kimi_suite.test_streaming_case()

    async def test_parse_kimik2_advanced_tool_call_no_stream(self):
        """测试KimiK2工具调用非流式场景"""
        kimi_suite = self.KimiK2AdvancedTestSuite(self)
        await kimi_suite.test_no_stream()

    async def test_parse_kimik2_advanced_tool_call_no_stream_stop_words(self):
        """测试KimiK2工具调用非流式场景（包含停止词）"""
        kimi_suite = self.KimiK2AdvancedTestSuite(self)
        await kimi_suite.test_no_stream_stop_words()

    async def test_parse_kimi_linear_tool_call_streaming_case(self):
        """测试 Kimi-Linear 工具调用流式场景：复用 K2 协议 + KimiK2Renderer"""
        kimi_suite = self.KimiLinearTestSuite(self)
        await kimi_suite.test_streaming_case()

    async def test_parse_kimi_linear_tool_call_no_stream(self):
        """测试 Kimi-Linear 工具调用非流式场景"""
        kimi_suite = self.KimiLinearTestSuite(self)
        await kimi_suite.test_no_stream()

    async def test_parse_kimi_linear_tool_call_no_stream_stop_words(self):
        """测试 Kimi-Linear 工具调用非流式场景（包含 <|im_end|> 停止词）"""
        kimi_suite = self.KimiLinearTestSuite(self)
        await kimi_suite.test_no_stream_stop_words()

    async def test_parse_chatglm45_tool_call_streaming_case(self):
        suite = self.ChatGLM45TestSuite(self)
        await suite.test_streaming_case(think_mode=1)

    async def test_parse_chatglm45_tool_call_no_stream(self):
        suite = self.ChatGLM45TestSuite(self)
        await suite.test_no_stream(think_mode=1)

    async def test_parse_chatglm45_tool_call_streaming_mtp(self):
        """测试ChatGLM45工具调用流式场景（投机采样，多token预测）"""
        suite = self.ChatGLM45TestSuite(self)
        await suite.test_streaming_mtp(think_mode=1, tokens_per_chunk=3)

    async def test_parse_chatglm45_tool_call_streaming_mtp_edge_case(self):
        """测试ChatGLM45工具调用流式场景（MTP边界情况：chunk包含</think>结束标签和后续内容）

        Edge case: 测试当一个chunk包含 ["。", "</think>", "我", "来"] 时的行为
        - "。" 是reasoning的最后一个token
        - "</think>" 是thinking结束标签
        - "我来" 是正常内容
        这个测试确保reasoning parser能正确处理结束标签和后续内容在同一chunk的情况
        """
        suite = self.ChatGLM45TestSuite(self)
        # 使用4个token per chunk来触发edge case:
        # chunk会包含: [1773(。), 151351(</think>), 198(\n), 110943(我来)]
        await suite.test_streaming_mtp(think_mode=1, tokens_per_chunk=4)

    async def test_parse_qwen3_coder_tool_call_streaming_case(self):
        """测试Qwen3Coder工具调用流式场景"""
        suite = self.Qwen3CoderTestSuite(self)
        await suite.test_streaming_case()

    async def test_parse_qwen3_coder_tool_call_no_stream(self):
        """测试Qwen3Coder工具调用非流式场景"""
        suite = self.Qwen3CoderTestSuite(self)
        await suite.test_no_stream()

    async def test_parse_qwen3_coder_complex_tool_call_streaming_case(self):
        """测试Qwen3Coder工具调用流式场景"""
        suite = self.Qwen3CoderComplexTestSuite(self)
        await suite.test_streaming_case()

    async def test_parse_qwen3_coder_complex_tool_call_no_stream(self):
        """测试Qwen3Coder工具调用非流式场景"""
        suite = self.Qwen3CoderComplexTestSuite(self)
        await suite.test_no_stream()

    async def test_parse_deepseek_v31_tool_call_streaming_case(self):
        """测试deepseek_v31工具调用流式场景, 并且全程打开think_mode"""
        test_suite = self.DeepseekV31TestSuite(self)
        await test_suite.test_streaming_case(think_mode=1)

    async def test_parse_deepseek_v31_tool_call_no_stream(self):
        """测试deepseek_v31工具调用非流式场景, 并且全程打开think_mode"""
        test_suite = self.DeepseekV31TestSuite(self)
        await test_suite.test_no_stream(think_mode=1)

    async def test_parse_deepseek_v31_think_streaming_case(self):
        """测试deepseek_v31打开思考的流式场景"""
        test_suite = self.DeepseekV31ThinkTestSuite(self)
        await test_suite.test_streaming_case(think_mode=1)

    async def test_parse_deepseek_v31_think_no_stream(self):
        """测试deepseek_v31打开思考的非流式场景"""
        test_suite = self.DeepseekV31ThinkTestSuite(self)
        await test_suite.test_no_stream(think_mode=1)

    class QwenMergeLogicTestSuite(QwenToolTestSuite):
        """基于QwenTestSuite，专门测试generate_choice合并逻辑"""

        def _create_two_step_mock_model_rpc_client(self, tokenizer, test_ids, seq_len):
            """创建模拟的ModelRpcClient - 分两步返回"""

            class MockModelRpcClient:
                def __init__(self, test_ids, max_seq_len, eos_token_id, seq_len):
                    self.test_ids = test_ids
                    self.max_seq_len = max_seq_len
                    self.eos_token_id = eos_token_id
                    self.seq_len = seq_len
                    self.generated_outputs_count = 0

                async def enqueue(
                    self, input: GenerateInput
                ) -> AsyncGenerator[GenerateOutputs, None]:
                    """模拟ModelRpcClient.enqueue - 分两步返回"""

                    # 第一步：返回第一个token
                    self.generated_outputs_count += 1
                    first_token = [self.test_ids[0]]

                    output_tensor1 = torch.full(
                        (1, 1), self.eos_token_id, dtype=torch.int
                    )
                    output_tensor1[0, 0] = torch.tensor(first_token, dtype=torch.int)

                    outputs1 = GenerateOutputs()
                    aux1 = AuxInfo()
                    aux1.input_len = self.seq_len
                    aux1.output_len = len(first_token)
                    aux1.reuse_len = 0

                    outputs1.generate_outputs.append(
                        GenerateOutput(
                            hidden_states=None,
                            output_ids=output_tensor1,
                            finished=torch.full((1,), False, dtype=torch.bool),
                            aux_info=aux1,
                            loss=None,
                            logits=None,
                        )
                    )

                    yield outputs1

                    # 第二步：返回剩余的所有token
                    self.generated_outputs_count += 1
                    remaining_tokens = self.test_ids[1:]

                    output_tensor2 = torch.full(
                        (1, len(remaining_tokens)), self.eos_token_id, dtype=torch.int
                    )
                    output_tensor2[0, : len(remaining_tokens)] = torch.tensor(
                        remaining_tokens, dtype=torch.int
                    )

                    outputs2 = GenerateOutputs()
                    aux2 = AuxInfo()
                    aux2.input_len = self.seq_len
                    aux2.output_len = len(remaining_tokens)
                    aux2.reuse_len = 0

                    outputs2.generate_outputs.append(
                        GenerateOutput(
                            hidden_states=None,
                            output_ids=output_tensor2,
                            finished=torch.full((1,), True, dtype=torch.bool),
                            aux_info=aux2,
                            loss=None,
                            logits=None,
                        )
                    )

                    yield outputs2

            return MockModelRpcClient(
                test_ids, 1024, tokenizer.eos_token_id or 0, seq_len
            )

        def _create_mock_backend_visitor_with_mock_rpc_client(
            self, tokenizer, test_ids, seq_len
        ):
            """创建使用mock ModelRpcClient的BackendRPCServerVisitor"""
            mock_rpc_client = self._create_two_step_mock_model_rpc_client(
                tokenizer, test_ids, seq_len
            )

            class MockBackendRPCServerVisitor:
                def __init__(self, mock_rpc_client):
                    self.model_rpc_client = mock_rpc_client
                    self.enqueue_call_count = 0

                async def enqueue(
                    self, input: GenerateInput
                ) -> AsyncGenerator[GenerateOutputs, None]:
                    """模拟BackendRPCServerVisitor.enqueue的行为 - 直接返回generator"""
                    self.enqueue_call_count += 1
                    return self.model_rpc_client.enqueue(input)

            return MockBackendRPCServerVisitor(mock_rpc_client), mock_rpc_client

        async def test_non_streaming_merge_logic(self):
            """测试非流式场景的合并逻辑"""
            tokenizer = self._setup_environment()
            test_ids = self._get_test_data()
            render_params = self._create_render_params(tokenizer)
            generate_env_config = GenerateEnvConfig()
            render_config = RenderConfig()
            chat_renderer = ChatRendererFactory.get_renderer(
                tokenizer,
                render_params,
                generate_env_config=generate_env_config,
                render_config=render_config,
            )
            self._validate_renderer(chat_renderer)

            functions, tools = self._create_test_functions_and_tools()

            mock_visitor, mock_rpc_client = (
                self._create_mock_backend_visitor_with_mock_rpc_client(
                    tokenizer, test_ids, 314
                )
            )

            request = ChatCompletionRequest(
                messages=[ChatMessage(role=RoleEnum.user, content="hello")],
                tools=tools,
                stream=False,
            )
            generate_config = GenerateConfig(is_streaming=False)

            choice_generator = chat_renderer.generate_choice(
                request_id=123,
                input_ids=[1, 2, 3],
                mm_inputs=[],
                generate_config=generate_config,
                backend_rpc_server_visitor=mock_visitor,
                request=request,
            )

            stream_response_objects = []
            async for stream_response_obj in choice_generator:
                stream_response_objects.append(stream_response_obj)

            # 验证合并逻辑
            self.parent.assertEqual(
                mock_rpc_client.generated_outputs_count,
                2,
                f"ModelRpcClient应该返回2个输出\nActual count: {mock_rpc_client.generated_outputs_count}",
            )
            # stream_response_objects应该额外包含generate_first, flush_buffer, generate_final 3个chunk, 共4个
            self.parent.assertEqual(
                len(stream_response_objects),
                4,
                f"generate_choice应该合并输出\nActual length: {len(stream_response_objects)}\nFull stream_response_objects: {stream_response_objects}",
            )

            # 验证工具调用结果
            async def stream_response_objects_to_generator():
                for stream_obj in stream_response_objects:
                    yield stream_obj

            generate = OpenaiEndpoint._complete_stream_response(
                stream_response_objects_to_generator(), None
            )
            chunk_list = [chunk async for chunk in generate]

            from rtp_llm.test.utils.stream_util import merge_stream_responses

            merged_result = merge_stream_responses(chunk_list)

            self._validate_merged_result(merged_result)

    async def test_qwen_non_streaming_merge_logic(self):
        """测试Qwen模型非流式场景的合并逻辑"""
        qwen_suite = self.QwenMergeLogicTestSuite(self)
        await qwen_suite.test_non_streaming_merge_logic()

    def test_chatglm_stop_word(self):
        tokenizer = TokenizerFactory.create(
            "", "rtp_llm/test/tokenizer_test/testdata/chatglm3_tokenizer", "chatglm3"
        )
        generate_env_config = GenerateEnvConfig()
        render_config = RenderConfig()
        misc_config = PyMiscellaneousConfig()
        vit_config = VitConfig()
        special_tokens = self.model_config.special_tokens
        pd_sep_config = PDSepConfig()
        backend_rpc_server_visitor = BackendRPCServerVisitor(
            max_seq_len=self.model_config.max_seq_len,
            seq_size_per_block=64,
            pd_sep_config=pd_sep_config,
            addresses=["localhost:8080"],
        )
        # Update model_config with test values
        test_model_config = self.model_config
        test_model_config.special_tokens = special_tokens
        test_model_config.generate_env_config = generate_env_config
        test_model_config.render_config = render_config
        test_model_config.model_name = ""
        test_model_config.template_type = None
        test_model_config.ckpt_path = ""
        test_model_config.model_type = "chatglm3"
        self.endpoint = OpenaiEndpoint(
            model_config=test_model_config,
            misc_config=misc_config,
            vit_config=vit_config,
            tokenizer=tokenizer,
            backend_rpc_server_visitor=backend_rpc_server_visitor,
        )
        self.assertEqual(
            sorted(self.endpoint.stop_words_id_list), sorted([[2], [64795], [64797]])
        )
        self.assertEqual(
            sorted(self.endpoint.stop_words_str_list),
            sorted(["<|user|>", "<|observation|>"]),
        )

    def test_backend_role_list_matches_entry_role_and_domains(self):
        for role, host_args, expected in (
            (RoleType.FRONTEND, HostServiceArgs(), []),
            (
                RoleType.FRONTEND,
                HostServiceArgs(pdfusion_domain="pdfusion-test"),
                [RoleType.PDFUSION],
            ),
            (RoleType.PREFILL, HostServiceArgs(), [RoleType.DECODE]),
        ):
            with self.subTest(role=role, expected=expected):
                config = PDSepConfig()
                config.role_type = role
                self.assertEqual(
                    BackendRPCServerVisitor.get_backend_role_list(config, host_args),
                    expected,
                )

    def test_frontend_rejects_prefill_only_domain_without_master(self):
        config = PDSepConfig()
        config.role_type = RoleType.FRONTEND
        with self.assertRaisesRegex(ValueError, "FRONTEND with a Prefill domain"):
            BackendRPCServerVisitor.get_backend_role_list(
                config, HostServiceArgs(prefill_domain="prefill-test")
            )
        self.assertEqual(
            BackendRPCServerVisitor.get_backend_role_list(
                config,
                HostServiceArgs(
                    prefill_domain="prefill-test", master_domain="master-test"
                ),
            ),
            [RoleType.PREFILL],
        )

    async def test_domain_routing_skips_when_no_missing_roles(self):
        pd_sep_config = PDSepConfig()
        pd_sep_config.role_type = RoleType.FRONTEND
        visitor = BackendRPCServerVisitor(
            max_seq_len=self.model_config.max_seq_len,
            seq_size_per_block=64,
            pd_sep_config=pd_sep_config,
            addresses=["localhost:8080"],
        )
        visitor.backend_role_list = []

        called = False

        def _unexpected_call(_roles, refresh=False):
            nonlocal called
            called = True
            return []

        visitor.host_service.get_backend_role_addrs = _unexpected_call
        input_obj = GenerateInput(
            request_id=1,
            token_ids=torch.tensor([1, 2, 3], dtype=torch.int32),
            mm_inputs=[],
            generate_config=GenerateConfig(),
        )

        await visitor.get_domain_route_addrs(input_obj)

        self.assertFalse(called)

    async def test_route_ips_keeps_partial_frontend_route(
        self,
    ):
        pd_sep_config = PDSepConfig()
        pd_sep_config.role_type = RoleType.FRONTEND
        visitor = BackendRPCServerVisitor(
            max_seq_len=self.model_config.max_seq_len,
            seq_size_per_block=64,
            pd_sep_config=pd_sep_config,
            addresses=["localhost:8080"],
        )

        visitor.backend_role_list = [RoleType.DECODE, RoleType.PREFILL]

        visitor.host_service.get_master_addr = lambda: ""
        visitor.host_service.service_available = True
        visitor.host_service.get_queue_length = lambda: 0
        visitor.host_service.get_backend_role_addrs = lambda roles, refresh=False: (
            [
                RoleAddr(
                    role=RoleType.DECODE,
                    ip="127.0.0.1",
                    http_port=10000,
                    grpc_port=10001,
                )
            ]
            if RoleType.DECODE in roles
            else []
        )

        input_obj = GenerateInput(
            request_id=1,
            token_ids=torch.tensor([1, 2, 3], dtype=torch.int32),
            mm_inputs=[],
            generate_config=GenerateConfig(),
        )

        await visitor.route_ips(input_obj)
        self.assertEqual([addr.role for addr in input_obj.generate_config.role_addrs], [RoleType.DECODE])

    async def test_prefill_http_entry_supplies_local_handoff_without_overriding_route(self):
        config = PDSepConfig()
        config.role_type = RoleType.PREFILL
        visitor = BackendRPCServerVisitor(
            max_seq_len=self.model_config.max_seq_len,
            seq_size_per_block=64,
            pd_sep_config=config,
            addresses=["127.0.0.2:9001", "127.0.0.3:9003"],
        )
        visitor.backend_role_list = [RoleType.DECODE, RoleType.PREFILL]
        visitor.host_service.get_master_addr = lambda: ""
        visitor.host_service.get_queue_length = lambda: 0
        visitor.host_service.get_backend_role_addrs = lambda roles, refresh=False: []
        decode = RoleAddr(
            role=RoleType.DECODE, ip="decode", http_port=8000, grpc_port=8001
        )
        explicit = RoleAddr(
            role=RoleType.PREFILL, ip="selected", http_port=7000, grpc_port=7001
        )
        for selected in (None, explicit):
            with self.subTest(explicit=selected is not None):
                input_obj = GenerateInput(
                    request_id=1,
                    token_ids=torch.tensor([1, 2, 3], dtype=torch.int32),
                    mm_inputs=[],
                    generate_config=GenerateConfig(
                        role_addrs=[decode] + ([selected] if selected else [])
                    ),
                )
                await visitor.route_ips(input_obj)
                prefill = [
                    a for a in input_obj.generate_config.role_addrs
                    if a.role == RoleType.PREFILL
                ]
                self.assertEqual(len(prefill), 1)
                self.assertEqual(prefill[0].ip, "selected" if selected else "127.0.0.3")
                self.assertEqual(prefill[0].grpc_port, 7001 if selected else 9003)

        reserved = GenerateInput(
            request_id=3,
            token_ids=torch.tensor([1, 2, 3], dtype=torch.int32),
            mm_inputs=[],
            generate_config=GenerateConfig(role_addrs=[decode]),
            enqueued_by_master=True,
        )
        await visitor.route_ips(reserved)
        self.assertEqual(reserved.generate_config.role_addrs, [decode])

        missing_decode = GenerateInput(
            request_id=2,
            token_ids=torch.tensor([1, 2, 3], dtype=torch.int32),
            mm_inputs=[],
            generate_config=GenerateConfig(),
        )
        await visitor.route_ips(missing_decode)
        self.assertEqual([addr.role for addr in missing_decode.generate_config.role_addrs], [RoleType.PREFILL])

    async def test_master_only_frontend_rejects_empty_route_and_preserves_error(self):
        from unittest.mock import AsyncMock

        from rtp_llm.server.master_client import FlexlbResponse

        config = PDSepConfig()
        config.role_type = RoleType.FRONTEND
        visitor = BackendRPCServerVisitor(
            max_seq_len=self.model_config.max_seq_len,
            seq_size_per_block=64,
            pd_sep_config=config,
            addresses=["localhost:8080"],
        )
        visitor.backend_role_list = []
        visitor.host_service.get_master_addr = lambda: "master:8080"
        visitor.host_service.get_queue_length = lambda: 0
        visitor.get_domain_route_addrs = AsyncMock()
        for result in (
            FlexlbResponse.connection_failed_response(),
            FlexlbResponse.error_response(512, "admission rejected"),
        ):
            with self.subTest(connection_failed=result.connection_failed):
                visitor.get_master_route_addrs = AsyncMock(return_value=result)
                input_obj = GenerateInput(
                    request_id=1,
                    token_ids=torch.tensor([1, 2, 3], dtype=torch.int32),
                    mm_inputs=[],
                    generate_config=GenerateConfig(),
                )
                with self.assertRaisesRegex(
                    FtRuntimeException, "no backend role addresses found"
                ) as raised:
                    await visitor.route_ips(input_obj)
                if result.error_code is not None:
                    self.assertEqual(raised.exception.rtp_error_code, result.error_code)
                visitor.get_master_route_addrs.assert_awaited_once_with(input_obj)

    def _frontend_batch_visitor_and_inputs(self):
        config = PDSepConfig()
        config.role_type = RoleType.FRONTEND
        visitor = BackendRPCServerVisitor(
            max_seq_len=self.model_config.max_seq_len,
            seq_size_per_block=64,
            pd_sep_config=config,
            addresses=["localhost:8080"],
        )
        visitor.host_service.service_available = False
        inputs = [
            GenerateInput(
                request_id=i,
                token_ids=torch.tensor([1, 2, 3], dtype=torch.int32),
                mm_inputs=[],
                generate_config=GenerateConfig(),
            )
            for i in (11, 12)
        ]
        return visitor, inputs

    async def test_batch_enqueue_pd_uses_one_pair(self):
        visitor, inputs = self._frontend_batch_visitor_and_inputs()
        visitor.host_service.service_available = True
        visitor.host_service.get_master_addr = lambda: ""
        visitor.backend_role_list = [RoleType.PREFILL, RoleType.DECODE]
        pair = [
            RoleAddr(role=RoleType.PREFILL, ip="prefill", http_port=10000, grpc_port=10001),
            RoleAddr(role=RoleType.DECODE, ip="decode", http_port=20000, grpc_port=20001),
        ]
        visitor.host_service.get_backend_role_addrs = lambda roles, refresh=False: [
            addr for addr in pair if addr.role in roles
        ]
        async def batch_enqueue(items):
            for item in items:
                self.assertEqual(item.generate_config.role_addrs, pair)
                self.assertFalse(item.enqueued_by_master)
            return []
        visitor.model_rpc_client.batch_enqueue = batch_enqueue
        self.assertEqual(await visitor.batch_enqueue(inputs), [])

    async def test_batch_enqueue_pd_empty(self):
        visitor, _ = self._frontend_batch_visitor_and_inputs()
        self.assertEqual(await visitor.batch_enqueue([]), [])

    async def test_batch_enqueue_routes_each_request_for_batch_infer(self):
        pd_sep_config = PDSepConfig()
        pd_sep_config.role_type = RoleType.DECODE
        visitor = BackendRPCServerVisitor(
            max_seq_len=self.model_config.max_seq_len,
            seq_size_per_block=64,
            pd_sep_config=pd_sep_config,
            addresses=["10.0.0.10:10101", "10.0.0.11:10111"],
        )
        visitor.host_service.service_available = True

        route_calls = []

        async def _fake_route(input_obj: GenerateInput):
            route_calls.append(input_obj.request_id)
            input_obj.generate_config.role_addrs = [
                RoleAddr(
                    role=RoleType.PDFUSION,
                    ip="10.0.0.10",
                    http_port=10100,
                    grpc_port=10101,
                )
            ]

        async def _fake_batch_enqueue(inputs: list[GenerateInput]):
            self.assertEqual(route_calls, [41, 42])
            self.assertEqual(len(inputs[0].generate_config.role_addrs), 1)
            self.assertEqual(inputs[0].generate_config.role_addrs[0].ip, "10.0.0.10")
            self.assertEqual(len(inputs[1].generate_config.role_addrs), 1)
            self.assertEqual(inputs[1].generate_config.role_addrs[0].ip, "10.0.0.10")
            return []

        visitor.route_ips = _fake_route
        visitor.model_rpc_client.batch_enqueue = _fake_batch_enqueue

        results = await visitor.batch_enqueue(
            [
                GenerateInput(
                    request_id=41,
                    token_ids=torch.tensor([1, 2, 3], dtype=torch.int32),
                    mm_inputs=[],
                    generate_config=GenerateConfig(),
                ),
                GenerateInput(
                    request_id=42,
                    token_ids=torch.tensor([4, 5, 6], dtype=torch.int32),
                    mm_inputs=[],
                    generate_config=GenerateConfig(),
                ),
            ]
        )

        self.assertEqual(results, [])

    async def test_think_label_real_situation_union(self):
        tokenizer = TokenizerFactory.create(
            "", f"{self.test_data_path}/deepseek_r1_qwen_14b_tokenizer", "qwen_2"
        )

        test_ids = [151648, 198, 73670, 73670, 73670, 151649, 271, 37029, 37029, 37029]
        render_params = RendererParams(
            model_type="qwen",
            max_seq_len=MAX_SEQ_LEN,
            eos_token_id=tokenizer.eos_token_id or 0,
            stop_word_ids_list=[],
        )

        generate_env_config = GenerateEnvConfig()
        generate_env_config.think_mode = 1
        generate_env_config.think_start_tag = "<think>\n"
        generate_env_config.think_end_tag = "</think>\n"
        render_config = RenderConfig()

        chat_renderer = ChatRendererFactory.get_renderer(
            tokenizer,
            render_params,
            generate_env_config=generate_env_config,
            render_config=render_config,
        )
        request = ChatCompletionRequest(
            messages=[ChatMessage(role=RoleEnum.user, content="hello")],
            stream=True,
            enable_thinking=True,
        )
        input_length = 109
        id_generator = fake_output_generator(
            test_ids, MAX_SEQ_LEN, tokenizer.eos_token_id or 0, input_length
        )
        stream_generator = chat_renderer.render_response_stream(
            id_generator, request, GenerateConfig(is_streaming=True)
        )
        generate = OpenaiEndpoint._complete_stream_response(stream_generator, None)
        # response = [x async for x in generate][-1]
        async for x in generate:
            pass
        response = await generate.gen_complete_response_once()
        print(response.choices[0].model_dump_json())
        self.assertEqual(
            1, len(response.choices), f"Expected 1 choice\nFull response: {response}"
        )
        actual_choice = json.loads(
            response.choices[0].model_dump_json(exclude_none=True)
        )
        expected_choice = {
            "index": 0,
            "message": {
                "role": "assistant",
                "content": "\n\n使用使用使用",
                "reasoning_content": "\n可以可以可以",
                "partial": False,
            },
            "finish_reason": "stop",
        }
        self.assertEqual(
            actual_choice,
            expected_choice,
            f"Choice mismatch\nFull response: {response}",
        )
        actual_completion_tokens_details = json.loads(
            response.usage.completion_tokens_details.model_dump_json(exclude_none=True)
        )
        expected_completion_tokens_details = {"reasoning_tokens": 5}
        self.assertEqual(
            actual_completion_tokens_details,
            expected_completion_tokens_details,
            f"completion_tokens_details mismatch\nFull response.usage: {response.usage}",
        )

    async def test_normalize_think_tag(self):
        think_start_tag = "<think>\n"
        self.assertEqual(think_start_tag, normalize_think_tag(think_start_tag))
        think_end_tag = "</think>\n\n"
        self.assertEqual(think_end_tag, normalize_think_tag(think_end_tag))
        think_start_tag_from_env = "<think>\\n"
        self.assertEqual(
            think_start_tag,
            normalize_think_tag(think_start_tag_from_env),
        )
        self.assertNotEqual(think_start_tag, think_start_tag_from_env)
        think_end_tag_from_env = "</think>\\n\\n"
        self.assertEqual(
            think_end_tag,
            normalize_think_tag(think_end_tag_from_env),
        )
        self.assertNotEqual(think_end_tag, think_end_tag_from_env)
        self.assertEqual(r"<think>\t", normalize_think_tag(r"<think>\t"))

    class ExtraOutputsTestSuite(QwenToolTestSuite):
        def __init__(
            self,
            parent_test: "OpenaiResponseTest",
            generate_config: GenerateConfig,
            output_gen: Callable[..., GenerateOutput],
            extra_outputs: ChatCompletionExtraOutputs,
        ):
            super().__init__(parent_test)
            self.generate_config = generate_config
            self.output_gen = output_gen
            self.extra_outputs = extra_outputs

        def _create_generate_config(self, stream: bool):
            generate_config = copy.deepcopy(self.generate_config)
            generate_config.is_streaming = stream
            return generate_config

        def _create_generate_output(self, *args: Any, **kwargs: Any):
            return self.output_gen(*args, **kwargs)

        def _validate_merged_result(self, merged_result):
            self.parent.assertEqual(merged_result.extra_outputs, self.extra_outputs)

    async def test_openai_extra_outputs_no_stream(self):
        """测试 Openai Endpoint 非流式场景的 extra_outputs 字段"""

        no_extra_output_test_suite = self.ExtraOutputsTestSuite(
            self, GenerateConfig(), GenerateOutput, None
        )
        await no_extra_output_test_suite.test_no_stream()

        output_ids = [[1, 2, 3]]
        return_output_ids_test_suite = self.ExtraOutputsTestSuite(
            self,
            GenerateConfig(return_output_ids=True),
            lambda *args, **kwargs: GenerateOutput(
                *args, **{**kwargs, "output_ids": torch.tensor(output_ids)}
            ),
            ChatCompletionExtraOutputs(output_ids=output_ids),
        )

        await return_output_ids_test_suite.test_no_stream()

    async def test_custom_output_preserves_prefill_extra_outputs(self):
        _, renderer = self._create_adaptive_qwen_renderer()
        hidden = [[1.0, 2.0]]
        score = [[-0.25]]
        for with_score in (False, True):
            with self.subTest(with_score=with_score):
                config = GenerateConfig(return_all_hidden_states=True)

                async def responses():
                    for is_prefill in (True, False):
                        output = GenerateOutput(
                            all_hidden_states=(
                                torch.tensor(hidden) if is_prefill else None
                            ),
                            custom_output=(torch.tensor(score) if with_score else None),
                        )
                        yield custom_renderer.StreamResponseObject(
                            choices=[],
                            extra_outputs=await renderer._generate_extra_outputs(
                                output, config
                            ),
                        )

                result = await OpenaiEndpoint._collect_complete_response(
                    responses(), None
                )
                self.assertEqual(result.extra_outputs.all_hidden_states, hidden)
                self.assertEqual(
                    result.extra_outputs.custom_output, score if with_score else None
                )

    def test_native_chat_final_preserves_custom_output(self):
        _, renderer = self._create_adaptive_qwen_renderer()
        values = [[-0.25, 1.75]]
        status = [custom_renderer.StreamStatusSync(ChatCompletionRequest(messages=[]))]
        args = (status, [3], [2], [0], torch.tensor(values))
        final = renderer.render_stream_response_final_blocking(*args)
        for response in (
            renderer.render_stream_response_final(*args),
            renderer.collect_complete_response([final]),
        ):
            self.assertEqual(
                json.loads(response)["extra_outputs"]["custom_output"], values
            )

    async def test_debug_info_with_output_ids_and_raw_output(self):
        """Test that debug_info includes output_ids and raw_output when debug_info=True (non-streaming)"""
        tokenizer = QwenTestTokenizer(
            f"{self.test_data_path}/qwen_7b/tokenizer/qwen.tiktoken"
        )
        test_ids = [198, 84169, 25, 73670, 37029]

        generate_env_config = GenerateEnvConfig()
        render_config = RenderConfig()
        render_params = RendererParams(
            model_type="qwen",
            max_seq_len=MAX_SEQ_LEN,
            eos_token_id=tokenizer.eos_token_id or 0,
            stop_word_ids_list=[],
        )
        chat_renderer = ChatRendererFactory.get_renderer(
            tokenizer,
            render_params,
            generate_env_config=generate_env_config,
            render_config=render_config,
        )
        request = ChatCompletionRequest(
            messages=[ChatMessage(role=RoleEnum.user, content="hello")],
            stream=False,
        )
        input_length = 314
        id_generator = fake_output_generator_once(
            test_ids, MAX_SEQ_LEN, tokenizer.eos_token_id or 0, input_length
        )

        generate_config = GenerateConfig(is_streaming=False, return_output_ids=True)
        stream_generator = chat_renderer.render_response_stream(
            id_generator, request, generate_config
        )

        debug_info = DebugInfo(
            input_prompt="test prompt",
            input_ids=[1, 2, 3],
            input_urls=[],
            tokenizer_info="test tokenizer",
            max_seq_len=MAX_SEQ_LEN,
            eos_token_id=tokenizer.eos_token_id or 0,
            stop_word_ids_list=[],
            stop_words_list=[],
            renderer_info=chat_renderer.get_renderer_info(),
            generate_config=generate_config,
        )
        generate = OpenaiEndpoint._complete_stream_response(
            stream_generator, debug_info, tokenizer
        )
        async for x in generate:
            pass
        response = await generate.gen_complete_response_once()

        self.assertIsNotNone(
            response.extra_outputs, f"extra_outputs is None\nFull response: {response}"
        )
        self.assertIsNotNone(
            response.extra_outputs.output_ids,
            f"extra_outputs.output_ids is None\nFull response.extra_outputs: {response.extra_outputs}",
        )
        self.assertEqual(
            len(response.extra_outputs.output_ids),
            1,
            f"Expected 1 output_ids entry\nFull response.extra_outputs.output_ids: {response.extra_outputs.output_ids}",
        )
        self.assertEqual(
            response.extra_outputs.output_ids[0],
            test_ids,
            f"output_ids mismatch\nFull response.extra_outputs: {response.extra_outputs}",
        )

        # Verify debug_info has output_ids and raw_output
        self.assertIsNotNone(
            response.debug_info, f"debug_info is None\nFull response: {response}"
        )
        self.assertIsNotNone(
            response.debug_info.output_ids,
            f"debug_info.output_ids is None\nFull response.debug_info: {response.debug_info}",
        )
        self.assertIsNotNone(
            response.debug_info.raw_output,
            f"debug_info.raw_output is None\nFull response.debug_info: {response.debug_info}",
        )
        self.assertEqual(
            response.debug_info.output_ids,
            [test_ids],
            f"debug_info.output_ids mismatch\nFull response.debug_info: {response.debug_info}",
        )
        expected_raw_output = tokenizer.decode(test_ids)
        self.assertEqual(
            response.debug_info.raw_output,
            [expected_raw_output],
            f"debug_info.raw_output mismatch\nFull response.debug_info: {response.debug_info}",
        )

    async def test_debug_info_with_output_ids_and_raw_output_streaming(self):
        """Test that debug_info includes output_ids and raw_output when debug_info=True (streaming mode)"""
        tokenizer = QwenTestTokenizer(
            f"{self.test_data_path}/qwen_7b/tokenizer/qwen.tiktoken"
        )
        test_ids = [198, 84169, 25, 73670, 37029]
        generate_env_config = GenerateEnvConfig()
        render_config = RenderConfig()
        render_params = RendererParams(
            model_type="qwen",
            max_seq_len=MAX_SEQ_LEN,
            eos_token_id=tokenizer.eos_token_id or 0,
            stop_word_ids_list=[],
        )
        chat_renderer = ChatRendererFactory.get_renderer(
            tokenizer,
            render_params,
            generate_env_config=generate_env_config,
            render_config=render_config,
        )
        request = ChatCompletionRequest(
            messages=[ChatMessage(role=RoleEnum.user, content="hello")],
            stream=True,
        )
        input_length = 314
        id_generator = fake_output_generator(
            test_ids, MAX_SEQ_LEN, tokenizer.eos_token_id or 0, input_length
        )

        generate_config = GenerateConfig(is_streaming=True, return_output_ids=True)
        stream_generator = chat_renderer.render_response_stream(
            id_generator, request, generate_config
        )

        debug_info = DebugInfo(
            input_prompt="test prompt",
            input_ids=[1, 2, 3],
            input_urls=[],
            tokenizer_info="test tokenizer",
            max_seq_len=MAX_SEQ_LEN,
            eos_token_id=tokenizer.eos_token_id or 0,
            stop_word_ids_list=[],
            stop_words_list=[],
            renderer_info=chat_renderer.get_renderer_info(),
            generate_config=generate_config,
        )
        generate = OpenaiEndpoint._complete_stream_response(
            stream_generator, debug_info, tokenizer
        )
        # Collect all streaming chunks
        chunks = []
        async for chunk in generate:
            chunks.append(chunk)

        # Verify that at least one chunk has debug_info with output_ids
        debug_info_chunks = [c for c in chunks if c.debug_info is not None]
        self.assertGreater(
            len(debug_info_chunks),
            0,
            f"At least one chunk should have debug_info\nTotal chunks: {len(chunks)}\nAll chunks: {chunks}",
        )

        # Verify that at least 5 chunks exist
        debug_info_chunks = [c for c in chunks if c.debug_info is not None]
        self.assertGreater(
            len(debug_info_chunks),
            5,
            f"recevied chunks' length: {len(debug_info_chunks)}\nAll debug_info_chunks: {debug_info_chunks}",
        )

        # collect output_ids and raw_output from all debug_info chunks
        # the output may many choices, make sure the return is apended to correct index
        output_ids_collected = []
        raw_output_collected = []
        for chunk in debug_info_chunks:
            if chunk.debug_info.output_ids:
                for i, ids in enumerate(chunk.debug_info.output_ids):
                    if len(output_ids_collected) <= i:
                        output_ids_collected.append(ids)
                    else:
                        output_ids_collected[i].extend(ids)
            if chunk.debug_info.raw_output:
                for i, raw in enumerate(chunk.debug_info.raw_output):
                    if len(raw_output_collected) <= i:
                        raw_output_collected.append(raw)
                    else:
                        raw_output_collected[i] += raw

        self.assertEqual(
            output_ids_collected,
            [test_ids],
            f"output_ids_collected mismatch\nFull output_ids_collected: {output_ids_collected}\nAll debug_info_chunks: {debug_info_chunks}",
        )
        expected_raw_output = tokenizer.decode(test_ids)
        self.assertEqual(
            raw_output_collected,
            [expected_raw_output],
            f"raw_output_collected mismatch\nFull raw_output_collected: {raw_output_collected}\nAll debug_info_chunks: {debug_info_chunks}",
        )


class GlmLoopEndpointInputTest(IsolatedAsyncioTestCase):
    def setUp(self):
        from unittest.mock import Mock

        self.endpoint = OpenaiEndpoint.__new__(OpenaiEndpoint)
        self.endpoint.model_type = "glm_5"
        self.endpoint._glm_loop_checkpoint = True
        self.endpoint.chat_renderer = Mock(render_chat_in_thread=False)
        self.endpoint.template_renderer = Mock(render_chat_in_thread=True)

    async def test_media_rejected_before_normal_and_threaded_template_rendering(self):
        for part in (
            {"type": "image_url", "image_url": {"url": "https://example.com/image"}},
            {"type": "video_url", "video_url": {"url": "https://example.com/video"}},
            {"type": "audio_url", "audio_url": {"url": "https://example.com/audio"}},
            {"type": "igraph", "igraph": {"table_name": "t", "item_id": "i"}},
        ):
            with self.subTest(part=part["type"]):
                request = ChatCompletionRequest.model_validate(
                    {
                        "messages": [
                            {"role": "user", "content": "Describe the media"},
                            {"role": "assistant", "content": [part], "partial": True},
                        ]
                    }
                )
                with self.assertRaises(FtRuntimeException) as error:
                    self.endpoint.render_chat(request)
                self.assertEqual(
                    error.exception.exception_type,
                    ExceptionType.ERROR_INPUT_FORMAT_ERROR,
                )
                self.assertIn("only text", error.exception.message)
                self.assertEqual(len(request.messages), 2)

                request.user_template = "custom"
                with self.assertRaises(FtRuntimeException):
                    await self.endpoint.render_chat_async(request)
                self.assertEqual(len(request.messages), 2)
        self.endpoint.chat_renderer.render_chat.assert_not_called()
        self.endpoint.template_renderer.render_chat.assert_not_called()

    async def test_text_remains_supported_and_mock_media_is_not_blocked(self):
        request = ChatCompletionRequest.model_validate(
            {
                "messages": [
                    {"role": "system", "content": "Be concise."},
                    {"role": "user", "content": [{"type": "text", "text": "Hello"}]},
                ],
                "user_template": "custom",
            }
        )
        self.assertIs(
            await self.endpoint.render_chat_async(request),
            self.endpoint.template_renderer.render_chat.return_value,
        )

        self.endpoint._glm_loop_checkpoint = False
        media = ChatCompletionRequest.model_validate(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {"url": "https://example.com/image"},
                            }
                        ],
                    }
                ]
            }
        )
        self.assertIs(
            self.endpoint.render_chat(media),
            self.endpoint.chat_renderer.render_chat.return_value,
        )


class GlmLoopToolRendererTest(IsolatedAsyncioTestCase):
    def _make_endpoint(
        self, checkpoint, multimodal=False, token_text=None, native_text=False
    ):
        from unittest.mock import MagicMock, Mock

        token_text = token_text or {}
        tokenizer = MagicMock(
            eos_token_id=0,
            chat_template=(
                "{{ messages[-1].content }}{% if add_generation_prompt %}"
                + ("<|assistant|><think>" if multimodal or native_text else "<think>")
                + "{% endif %}"
            ),
            special_tokens_map={},
        )
        tokenizer.encode.side_effect = lambda text, **_: [ord(char) for char in text]
        tokenizer.decode.side_effect = lambda ids, **_: "".join(
            token_text.get(token, chr(token)) for token in ids
        )
        tokenizer.convert_tokens_to_ids.return_value = None
        tokenizer.__len__.return_value = 160000

        model_config = ModelConfig()
        model_config.model_type = "glm_5"
        model_config._glm_loop_checkpoint = checkpoint
        model_config.mm_model_config.is_multimodal = multimodal
        if checkpoint and multimodal:
            import json
            from pathlib import Path
            from tempfile import TemporaryDirectory

            fixture = TemporaryDirectory()
            self.addCleanup(fixture.cleanup)
            model_config.ckpt_path = fixture.name
            (Path(fixture.name) / "config.json").write_text(json.dumps({
                "image_start_token_id": 154830,
                "image_token_id": 154854,
                "image_end_token_id": 154831,
                "video_start_token_id": 154832,
                "video_token_id": 154855,
                "video_end_token_id": 154833,
            }))
        model_config.max_seq_len = 128
        model_config.render_config = RenderConfig()
        model_config.generate_env_config = GenerateEnvConfig()
        return OpenaiEndpoint(
            model_config,
            PyMiscellaneousConfig(),
            VitConfig(),
            tokenizer,
            Mock(),
        )

    def _tool_request(self):
        return ChatCompletionRequest(
            messages=[ChatMessage(role=RoleEnum.user, content="Check the weather")],
            tools=[
                GPTToolDefinition(
                    function=GPTFunctionDefinition(
                        name="weather",
                        description="Get the weather",
                        parameters={
                            "type": "object",
                            "properties": {"city": {"type": "string"}},
                        },
                    )
                )
            ],
            stream=True,
        )

    def test_formal_checkpoint_uses_glm47_tools_and_glm45_reasoning(self):
        for checkpoint, multimodal, renderer_type in (
            (True, False, "glm5_4_loop_text"),
            (True, True, "glm5_4_loop_vit"),
            (False, False, "glm_5"),
            (False, True, "glm5_4_mock_vit"),
        ):
            with self.subTest(checkpoint=checkpoint, multimodal=multimodal):
                renderer = self._make_endpoint(checkpoint, multimodal).chat_renderer
                self.assertEqual(
                    renderer.get_renderer_info().renderer_model_type, renderer_type
                )

        from rtp_llm.openai.renderers.sglang_helpers.function_call.glm47_moe_detector import (
            Glm47MoeDetector,
        )

        renderer = self._make_endpoint(True).chat_renderer
        request = self._tool_request()
        request.chat_template_kwargs = {"enable_thinking": True}
        self.assertIsInstance(renderer._create_detector(request), Glm47MoeDetector)
        parser = renderer._create_reasoning_parser(request)
        self.assertEqual(
            parser.parse_stream_chunk("check the tool</think>ready"),
            ("check the tool", "ready"),
        )

    def test_native_thinking_follows_the_generation_prompt(self):
        endpoint = self._make_endpoint(True, multimodal=True)
        renderer = endpoint.chat_renderer
        for kwargs in (
            {},
            {"enable_thinking": False},
            {"chat_template_kwargs": {"enable_thinking": False}},
        ):
            with self.subTest(kwargs=kwargs):
                request = ChatCompletionRequest(
                    messages=[ChatMessage(role=RoleEnum.user, content="question")],
                    **kwargs,
                )
                inputs = endpoint.render_chat(request)
                config = endpoint._extract_generation_config(request, inputs.input_ids)
                self.assertTrue(inputs.rendered_prompt.endswith("<think>"))
                self.assertEqual(config.thinking_mode, ThinkingMode.ENABLED)
                self.assertTrue(config.in_think_mode)
                self.assertEqual(
                    renderer._create_reasoning_parser(request).parse_non_stream(
                        "notes</think>answer"
                    ),
                    ("notes", "answer"),
                )
        request.chat_template_kwargs = {"add_generation_prompt": False}
        inputs = endpoint.render_chat(request)
        self.assertEqual(inputs.rendered_prompt, "question")
        self.assertEqual(
            endpoint._extract_generation_config(request, inputs.input_ids).thinking_mode,
            ThinkingMode.DISABLED,
        )
        self.assertIsNone(renderer._create_reasoning_parser(request))

        request.chat_template_kwargs = {"add_generation_prompt": True}
        request.extra_configs = GenerateConfig(
            chat_template_kwargs={"add_generation_prompt": False}
        )
        inputs = endpoint.render_chat(request)
        self.assertEqual(inputs.rendered_prompt, "question")
        self.assertEqual(renderer.resolve_thinking_mode(request), ThinkingMode.DISABLED)

        request.extra_configs = None
        request.chat_template_kwargs = {"thinking_mode": "bogus"}
        with self.assertRaisesRegex(ValueError, "thinking_mode must be one of"):
            renderer.resolve_thinking_mode(request)

    async def test_native_reasoning_and_model_split_for_both_chat_modes(self):
        from unittest.mock import Mock, patch

        chunks = ("notes", "</think>", "answer")
        for streaming in (False, True):
            with self.subTest(streaming=streaming):
                token_text = dict(enumerate(chunks, start=1024))
                endpoint = self._make_endpoint(True, multimodal=True, token_text=token_text)
                renderer = endpoint.chat_renderer
                request = ChatCompletionRequest(
                    model="request-model-alias",
                    messages=[ChatMessage(role=RoleEnum.user, content="question")],
                    chat_template_kwargs={"enable_thinking": False},
                    stream=streaming,
                )
                rendered = endpoint.render_chat(request)
                config = endpoint._extract_generation_config(request, rendered.input_ids)
                outputs = (fake_output_generator if streaming else fake_output_generator_once)(
                    list(token_text), 128, 0, len(rendered.input_ids)
                )
                choices = renderer.render_response_stream(outputs, request, config)
                with patch.object(renderer, "generate_choice", return_value=choices):
                    response = endpoint.chat_completion(1, request, Mock(headers={}))
                events = [event async for event in response]
                self.assertTrue(events)
                self.assertTrue(all(event.model == request.model for event in events))
                if streaming:
                    message = merge_stream_responses(events).choices[0].delta
                else:
                    result = await response.gen_complete_response_once()
                    self.assertEqual(result.model, request.model)
                    message = result.choices[0].message
                self.assertEqual(message.reasoning_content, "notes")
                self.assertEqual(message.content, "answer")

    async def test_native_initial_reasoning_for_partial_continuations(self):
        endpoint = self._make_endpoint(True, multimodal=True)
        renderer = endpoint.chat_renderer
        for prefix, thinking in (
            ("start of reasoning", True),
            ("done</think>start of answer", False),
            ("done<tool_call>weather", False),
            ([{"type": "text", "text": "first"}, {"type": "text", "text": "second"}], True),
        ):
            with self.subTest(prefix=prefix):
                request = ChatCompletionRequest.model_validate(
                    {
                        "messages": [
                            {"role": "user", "content": "q"},
                            {"role": "assistant", "content": prefix, "partial": True},
                        ],
                        "enable_thinking": False,
                    }
                )
                expected = prefix if isinstance(prefix, str) else "firstsecond"
                before = request.model_dump()
                rendered = endpoint.render_chat(request)
                self.assertEqual(
                    rendered.rendered_prompt, "q<|assistant|><think>" + expected
                )
                self.assertEqual(request.model_dump(), before)
                config = endpoint._extract_generation_config(request, rendered.input_ids)
                self.assertEqual(config.in_think_mode, thinking)
                state, = await renderer._create_status_list(1, request)
                if thinking:
                    self.assertEqual(
                        state.reasoning_parser.parse_non_stream("more</think>answer"),
                        ("more", "answer"),
                    )
                else:
                    self.assertIsNone(renderer._create_reasoning_parser(request))

    def test_native_user_template_keeps_generic_partial_handling(self):
        endpoint = self._make_endpoint(True, multimodal=True)
        request = ChatCompletionRequest.model_validate(
            {
                "user_template": "{{ messages|length }}",
                "messages": [
                    {"role": "user", "content": "question"},
                    {"role": "assistant", "content": "PREFIX", "partial": True},
                ],
            }
        )
        self.assertEqual(endpoint.render_chat(request).rendered_prompt, "1PREFIX")

    async def test_native_reasoning_before_tool_call_and_raw_logprobs(self):
        pieces = ("checking", "</think>", "<tool_call>weather</tool_call>")
        token_text = dict(enumerate(pieces, start=1024))
        endpoint = self._make_endpoint(True, multimodal=True, token_text=token_text)
        renderer = endpoint.chat_renderer
        request = self._tool_request()
        request.enable_thinking = False
        inputs = endpoint.render_chat(request)
        config = endpoint._extract_generation_config(request, inputs.input_ids)
        outputs = fake_output_generator(list(token_text), 128, 0, len(inputs.input_ids))
        stream = renderer.render_response_stream(outputs, request, config)
        response = await endpoint._collect_complete_response(stream, None)
        message = response.choices[0].message
        self.assertEqual(message.reasoning_content, "checking")
        self.assertEqual(message.tool_calls[0].function.name, "weather")
        self.assertEqual(response.choices[0].finish_reason, FinisheReason.tool_calls)

        request.tools = None
        request.logprobs = True
        config = endpoint._extract_generation_config(request, inputs.input_ids)
        self.assertTrue(config.return_logprobs)
        self.assertTrue(config.logprobs_include_reasoning)
        self.assertTrue(config.in_think_mode)
        state, = await renderer._create_status_list(1, request)
        self.assertIs(type(state), custom_renderer.StreamStatus)

        request.logprobs_mode = "default"
        config = endpoint._extract_generation_config(request, inputs.input_ids)
        self.assertFalse(config.return_logprobs)
        self.assertFalse(config.logprobs_include_reasoning)

    def test_text_only_formal_template_uses_native_reasoning_policy(self):
        endpoint = self._make_endpoint(True, native_text=True)
        renderer = endpoint.chat_renderer
        request = ChatCompletionRequest(
            messages=[ChatMessage(role=RoleEnum.user, content="question")],
            enable_thinking=False,
        )
        inputs = endpoint.render_chat(request)
        self.assertTrue(inputs.rendered_prompt.endswith("<|assistant|><think>"))
        config = endpoint._extract_generation_config(request, inputs.input_ids)
        self.assertEqual(config.thinking_mode, ThinkingMode.ENABLED)
        request.logprobs = True
        config = endpoint._extract_generation_config(request, inputs.input_ids)
        self.assertTrue(config.logprobs_include_reasoning)
        request.logprobs = None
        request.messages.append(
            ChatMessage(
                role=RoleEnum.assistant, content="notes</think>prefix", partial=True
            )
        )
        inputs = endpoint.render_chat(request)
        self.assertTrue(inputs.rendered_prompt.endswith("<think>notes</think>prefix"))
        config = endpoint._extract_generation_config(request, inputs.input_ids)
        self.assertEqual(config.thinking_mode, ThinkingMode.DISABLED)

    async def test_glm54_tool_start_ends_thinking_without_an_end_tag(self):
        for multimodal in (False, True):
            for streaming, pieces in (
                (False, ("notes<tool_call>weather</tool_call>",)),
                (True, ("notes<tool_", "call>weather", "</tool_call>")),
            ):
                with self.subTest(multimodal=multimodal, streaming=streaming):
                    token_text = dict(enumerate(pieces, start=1024))
                    endpoint = self._make_endpoint(
                        True, multimodal, token_text=token_text, native_text=True
                    )
                    renderer = endpoint.chat_renderer
                    request = self._tool_request()
                    request.stream = streaming
                    request.enable_thinking = False
                    inputs = endpoint.render_chat(request)
                    config = endpoint._extract_generation_config(
                        request, inputs.input_ids
                    )
                    generator = (
                        fake_output_generator if streaming else fake_output_generator_once
                    )
                    outputs = generator(list(token_text), 128, 0, len(inputs.input_ids))
                    responses = renderer.render_response_stream(outputs, request, config)
                    response = await endpoint._collect_complete_response(responses, None)
                    message = response.choices[0].message
                    self.assertEqual(message.reasoning_content, "notes")
                    self.assertFalse(message.content)
                    self.assertEqual(message.tool_calls[0].function.name, "weather")

    async def test_glm54_incomplete_reasoning_marker_is_flushed_at_eof(self):
        for suffix in ("<tool_", "</thi"):
            with self.subTest(suffix=suffix):
                token_text = {1024: "notes" + suffix}
                endpoint = self._make_endpoint(True, multimodal=True, token_text=token_text)
                renderer = endpoint.chat_renderer
                request = ChatCompletionRequest(
                    messages=[ChatMessage(role=RoleEnum.user, content="question")],
                    stream=True,
                )
                config = endpoint._extract_generation_config(request)
                outputs = fake_output_generator([1024], 128, 0, 4)
                responses = renderer.render_response_stream(outputs, request, config)
                result = await endpoint._collect_complete_response(responses, None)
                self.assertEqual(result.choices[0].message.reasoning_content, "notes" + suffix)
                self.assertFalse(result.choices[0].message.content)

    def test_native_reasoning_grammar_for_tools_and_structured_answers(self):
        from rtp_llm.config.response_format import ResponseFormat

        endpoint = self._make_endpoint(True, multimodal=True)
        request = self._tool_request()
        request.thinking_budget = 1
        for tools, choice, response_format, expected in (
            (request.tools, "auto", None, ["</think>", "<tool_call>"]),
            (request.tools, "none", None, "</think>"),
            (request.tools, "auto", ResponseFormat(type="json_object"), "</think>"),
            (None, "none", None, "</think>"),
        ):
            with self.subTest(choice=choice, response_format=response_format):
                candidate = request.model_copy(
                    update={
                        "tools": tools,
                        "tool_choice": choice,
                        "response_format": response_format,
                    }
                )
                inputs = endpoint.render_chat(candidate)
                config = endpoint._extract_generation_config(candidate, inputs.input_ids)
                reasoning_format = endpoint._reasoning_format_for_prompt(
                    config, endpoint.chat_renderer, inputs.input_ids, request=candidate
                )
                self.assertEqual(config.max_thinking_tokens, 1)
                self.assertEqual(reasoning_format.tag_end, expected)

        hidden_grammar = request.model_copy(
            update={"extra_configs": GenerateConfig(regex="[a-z]+")}
        )
        with self.assertRaisesRegex(
            FtRuntimeException, "structured output must use top-level response_format"
        ):
            endpoint._extract_generation_config(hidden_grammar)

    def test_native_tool_choice_none_keeps_tool_parser_disabled(self):
        renderer = self._make_endpoint(True, multimodal=True).chat_renderer
        request = self._tool_request()
        request.tool_choice = "none"
        self.assertIsNone(renderer._create_detector(request))
        parser = renderer._create_reasoning_parser(request)
        self.assertEqual(
            parser.parse_non_stream("notes<tool_call>literal</tool_call>"),
            ("notes", "<tool_call>literal</tool_call>"),
        )

    async def _stream_choices(self, chunks, stop_word, *, request=None, eos=False):
        token_text = dict(enumerate(chunks, start=1024))
        output_ids = list(token_text)
        if eos:
            output_ids.append(0)
        renderer = self._make_endpoint(True, token_text=token_text).chat_renderer
        outputs = fake_output_generator(output_ids, 128, 0, 4)
        return [
            response.choices[0]
            async for response in renderer.render_response_stream(
                outputs,
                request or self._tool_request(),
                GenerateConfig(is_streaming=True, stop_words_str=[stop_word]),
            )
        ]

    async def test_formal_glm47_drains_only_visible_stream_tail(self):
        call = "<tool_call>weather<arg_key>city</arg_key><arg_value>Hangzhou"
        for chunks, expected_content, expects_tool in (
            (("literal ", "<tool_"), "literal <tool_", False),
            (
                (call + "</arg_value></tool_call> trailing text",),
                " trailing text",
                True,
            ),
            (("checking ", call, "<"), "checking ", True),
        ):
            with self.subTest(chunks=chunks):
                choices = await self._stream_choices(chunks, "<|user|>")
                self.assertEqual(
                    "".join(choice.delta.content or "" for choice in choices),
                    expected_content,
                )
                tool_calls = [
                    tool
                    for choice in choices
                    for tool in (choice.delta.tool_calls or [])
                ]
                if expects_tool:
                    self.assertEqual(tool_calls[0].function.name, "weather")
                    self.assertEqual(choices[-1].finish_reason, FinisheReason.tool_calls)
                else:
                    self.assertEqual(tool_calls, [])


    async def test_formal_eos_keeps_pending_thinking_out_of_public_content(self):
        for with_tools in (False, True):
            with self.subTest(with_tools=with_tools):
                request = self._tool_request()
                request.chat_template_kwargs = {"enable_thinking": True}
                if not with_tools:
                    request.tools = None
                choices = await self._stream_choices(
                    ("notes before ", "Observa"), "Observation", request=request, eos=True
                )
                self.assertEqual(
                    "".join(choice.delta.reasoning_content or "" for choice in choices),
                    "notes before Observa",
                )
                self.assertEqual(
                    "".join(choice.delta.content or "" for choice in choices), ""
                )

    async def test_formal_eos_parses_complete_call_held_by_stop_prefix(self):
        tool_call = ("<tool_call>", "weather", "</tool_call>")
        for chunks, content, call_count in (
            (tool_call, "", 1),
            (tool_call + (" then ",) + tool_call, " then ", 2),
        ):
            with self.subTest(call_count=call_count):
                choices = await self._stream_choices(
                    chunks, "".join(chunks) + "more", eos=True
                )
                self.assertEqual(
                    "".join(choice.delta.content or "" for choice in choices),
                    content,
                )
                calls = [
                    call
                    for choice in choices
                    for call in (choice.delta.tool_calls or [])
                ]
                self.assertEqual([call.index for call in calls], list(range(call_count)))
                for call in calls:
                    self.assertEqual(call.function.name, "weather")
                    self.assertEqual(json.loads(call.function.arguments), {})
                self.assertEqual(choices[-1].finish_reason, FinisheReason.tool_calls)


    def test_glm54_default_thinking_budget_tracks_completion_cap(self):
        for multimodal in (False, True):
            for extra in (None, {"top_k": 1}):
                for caps, expected in (
                    ({"max_tokens": 262144}, 262144),
                    ({"max_completion_tokens": 131072}, 131072),
                    ({"max_tokens": 262144, "max_completion_tokens": 65536}, 65536),
                ):
                    with self.subTest(multimodal=multimodal, extra=extra, caps=caps):
                        endpoint = self._make_endpoint(True, multimodal, native_text=True)
                        request = ChatCompletionRequest.model_validate({
                            "messages": [{"role": "user", "content": "question"}],
                            "enable_thinking": True, "reasoning_effort": "max",
                            "extra_configs": extra, **caps,
                        })
                        before = request.model_dump()
                        inputs = endpoint.render_chat(request)
                        config = endpoint._extract_generation_config(request, inputs.input_ids)
                        self.assertEqual(config.max_new_tokens, expected)
                        self.assertEqual(config.max_thinking_tokens, expected)
                        self.assertEqual(request.model_dump(), before)

    def test_glm54_thinking_budget_preserves_explicit_precedence(self):
        cases = (
            (None, {}, None, 262144),
            (19, {}, None, 19),
            (-1, {}, None, 2147483647),
            (19, {"top_k": 1}, None, 19),
            (19, {"max_thinking_tokens": 11}, None, 11),
            (19, {"max_thinking_tokens": 11}, 7, 7),
            (19, {}, -1, 2147483647),
            (None, {}, 0, 0),
        )
        for env_budget, extra, request_budget, expected in cases:
            with self.subTest(env=env_budget, extra=extra, budget=request_budget):
                endpoint = self._make_endpoint(True, native_text=True)
                endpoint.generate_env_config.max_thinking_tokens = env_budget
                request = ChatCompletionRequest.model_validate({
                    "messages": [{"role": "user", "content": "question"}],
                    "enable_thinking": True, "max_tokens": 262144,
                    "extra_configs": extra, "thinking_budget": request_budget,
                })
                inputs = endpoint.render_chat(request)
                config = endpoint._extract_generation_config(request, inputs.input_ids)
                self.assertEqual(config.max_thinking_tokens, expected)

    def test_other_checkpoint_keeps_default_thinking_budget(self):
        endpoint = self._make_endpoint(False)
        request = ChatCompletionRequest.model_validate({
            "messages": [{"role": "user", "content": "question"}],
            "enable_thinking": True, "max_tokens": 262144,
        })
        inputs = endpoint.render_chat(request)
        config = endpoint._extract_generation_config(request, inputs.input_ids)
        self.assertEqual(config.max_thinking_tokens, 32000)


class FrontendMetricRendererTest(IsolatedAsyncioTestCase):
    async def test_private_observer_preserves_config_and_closes_raw_stream(self):
        from types import SimpleNamespace

        closed = asyncio.Event()
        observed = []
        captured = []
        output = GenerateOutputs(
            generate_outputs=[
                GenerateOutput(output_ids=torch.tensor([9]), finished=False)
            ],
            frontend_sp_tpot_samples=[(1, 2500.0)],
        )

        class Visitor:
            async def enqueue(self, request):
                captured.append(request)

                async def stream():
                    try:
                        request.frontend_metric_observer(output, 2)
                        yield output
                        await asyncio.Event().wait()
                    finally:
                        closed.set()

                return stream()

        renderer = custom_renderer.CustomChatRenderer.__new__(
            custom_renderer.CustomChatRenderer
        )
        renderer.tokenizer = SimpleNamespace()

        async def render(stream, request, generate_config):
            async for result in stream:
                yield result.generate_outputs[0]

        renderer.render_response_stream = render
        config = GenerateConfig(
            is_streaming=True, aux_info=False, num_return_sequences=2
        )
        stream = renderer.generate_choice(
            1,
            [7, 8],
            [],
            config,
            Visitor(),
            ChatCompletionRequest(messages=[]),
            frontend_metric_tags={"priority": "80"},
            frontend_metric_observer=observed.append,
        )
        self.assertIs(await stream.__anext__(), output.generate_outputs[0])
        await stream.aclose()
        self.assertTrue(closed.is_set())
        self.assertFalse(config.frontend_metric_streaming)
        self.assertFalse(config.aux_info)
        self.assertTrue(captured[0].generate_config.frontend_metric_streaming)
        self.assertTrue(captured[0].generate_config.aux_info)
        self.assertTrue(captured[0].generate_config.is_streaming)
        self.assertEqual(captured[0].frontend_metric_tags, {"priority": "80"})
        self.assertEqual(observed[0].frontend_sp_tpot_samples, [(1, 2500.0)])
        self.assertEqual(observed[0]._frontend_metric_attempt, 2)
        self.assertEqual(observed[0]._frontend_context_batch_size, 2)

    async def test_async_endpoint_forwards_observer_after_render(self):
        from unittest.mock import AsyncMock, Mock

        endpoint = OpenaiEndpoint.__new__(OpenaiEndpoint)
        rendered = object()
        endpoint.render_chat_async = AsyncMock(return_value=rendered)
        endpoint._chat_completion_from_inputs = Mock(return_value="response")
        request, raw_request, observer = object(), object(), Mock()
        tags = {"priority": "80"}
        self.assertEqual(
            await endpoint.chat_completion_async(
                1, request, raw_request, tags, observer
            ),
            "response",
        )
        endpoint._chat_completion_from_inputs.assert_called_once_with(
            1, request, raw_request, rendered, tags, observer
        )


if __name__ == "__main__":
    main()
