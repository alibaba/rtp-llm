"""K3 request, grammar, renderer, and HTTP regressions."""

import asyncio
import copy
import json
import math
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import torch
import xgrammar as xgr
from fastapi.testclient import TestClient

from rtp_llm.config.exceptions import FtRuntimeException
from rtp_llm.config.generate_config import GenerateConfig
from rtp_llm.config.py_config_modules import (
    GenerateEnvConfig,
    PyEnvConfigs,
    PyMiscellaneousConfig,
    RenderConfig,
    VitConfig,
)
from rtp_llm.frontend.frontend_app import FrontendApp
from rtp_llm.frontend.frontend_server import FrontendServer
from rtp_llm.frontend.shutdown_manager import FrontendShutdownManager
from rtp_llm.models.kimi_k3.kimi_k3_request_contract import (
    apply_kimi_k3_request_contract,
    validate_kimi_k3_tool_history,
)
from rtp_llm.openai.api_datatype import (
    ChatCompletionRequest,
    ChatMessage,
    DeltaMessage,
    FinisheReason,
)
from rtp_llm.openai.openai_endpoint import OpenaiEndpoint
from rtp_llm.openai.renderers.custom_renderer import ThinkStatus
from rtp_llm.openai.renderers.kimi_k3_renderer import (
    K3RequestOptions,
    KimiK3Renderer,
    _KimiK3StreamStatus,
)
from rtp_llm.ops import SpecialTokens
from rtp_llm.utils.base_model_datatypes import AuxInfo, GenerateOutput, GenerateOutputs
from rtp_llm.utils.concurrency_controller import ConcurrencyController

RESPONSE_CLOSE = "<|close|>response<|sep|>"


MESSAGE_CLOSE = "<|close|>message<|sep|>"


THINK_OPEN = "<|open|>think<|sep|>"


THINK_TO_RESPONSE = "<|close|>think<|sep|><|open|>response<|sep|>"


TOOLS_OPEN = "<|open|>tools<|sep|>"


TOOLS_CLOSE = "<|close|>tools<|sep|>"


TOOL = {
    "type": "function",
    "function": {
        "name": "lookup",
        "description": "Look up a query.",
        "parameters": {
            "type": "object",
            "properties": {"q": {"type": "string"}},
            "required": ["q"],
            "additionalProperties": False,
        },
    },
}


FORCED_TOOL_REPLY = (
    RESPONSE_CLOSE
    + TOOLS_OPEN
    + '<|open|>call tool="lookup" index="1"<|sep|>'
    + '<|open|>json type="object"<|sep|>{"q":"x"}<|close|>json<|sep|>'
    + "<|close|>call<|sep|>"
    + TOOLS_CLOSE
    + MESSAGE_CLOSE
)


RESPONSE_END = RESPONSE_CLOSE + MESSAGE_CLOSE


class ProtocolTokenizer:
    eos_token_id = 0

    def __init__(self):
        self.vocab = [chr(i) for i in range(128)] + [
            "<|open|>",
            "<|close|>",
            "<|sep|>",
            "<|end_of_msg|>",
            "think",
            "response",
            "message",
            "tools",
        ]
        self.ids = {text: index for index, text in enumerate(self.vocab)}
        self.pieces = sorted(self.ids, key=len, reverse=True)
        self.template_calls = []

    def __len__(self):
        return len(self.vocab)

    def encode(self, text, **kwargs):
        ids = []
        while text:
            piece = next(piece for piece in self.pieces if text.startswith(piece))
            ids.append(self.ids[piece])
            text = text[len(piece) :]
        return ids

    def decode(self, ids, **kwargs):
        return "".join(self.vocab[int(token)] for token in ids)

    def convert_tokens_to_ids(self, token):
        return self.ids[token] if token in self.ids else None

    def tokenize(self, text):
        return [self.vocab[index] for index in self.encode(text)]

    def apply_chat_template(self, messages, *, tools=None, thinking=False, **kwargs):
        self.template_calls.append(
            copy.deepcopy({"messages": messages, "tools": tools, "thinking": thinking})
        )
        channel = "think" if thinking else "response"
        return self.encode(f"question<|open|>{channel}<|sep|>")


class TokenSource:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.calls = []
        self.reply = "ok" + RESPONSE_CLOSE + MESSAGE_CLOSE
        self.chunk_size = 3

    async def enqueue(self, generate_input):
        self.calls.append(generate_input)
        config = generate_input.generate_config
        ids = self.tokenizer.encode(self.reply)[: config.max_new_tokens]
        content_start = 0
        if config.return_logprobs and config.in_think_mode:
            boundary_size = len(config.end_think_token_ids)
            assert boundary_size > 0
            content_start = next(
                (
                    i + boundary_size
                    for i in range(len(ids) - boundary_size + 1)
                    if ids[i : i + boundary_size] == config.end_think_token_ids
                ),
                len(ids),
            )

        async def generate():
            for start in range(0, len(ids), self.chunk_size):
                end = min(start + self.chunk_size, len(ids))
                scores = {}
                if config.return_logprobs:
                    score_start = max(start, min(end, content_start))
                    scored_ids = ids[score_start:end]
                    scores.update(
                        logprobs_offset=score_start - start,
                        logprobs_count=len(scored_ids),
                    )
                    if scored_ids:
                        scores.update(
                            token_logprobs=torch.full(
                                (len(scored_ids),), math.log(0.75)
                            ),
                            top_logprob_token_ids=torch.tensor(
                                [
                                    [token, 1 if token != 1 else 2]
                                    for token in scored_ids
                                ],
                                dtype=torch.int32,
                            )[:, : config.top_logprobs],
                            top_logprobs=torch.tensor(
                                [[math.log(0.75), math.log(0.25)]]
                            ).expand(len(scored_ids), -1)[:, : config.top_logprobs],
                        )
                yield GenerateOutputs(
                    [
                        GenerateOutput(
                            output_ids=torch.tensor([ids[start:end]], dtype=torch.int),
                            finished=torch.tensor([end == len(ids)]),
                            aux_info=AuxInfo(
                                input_len=generate_input.input_length,
                                output_len=end,
                                step_output_len=end - start,
                            ),
                            **scores,
                        )
                    ]
                )

        return generate()

    async def batch_enqueue(self, inputs):
        results = []
        for item in inputs:
            stream = await self.enqueue(item)
            chunks = [chunk async for chunk in stream]
            if len(chunks) != 1:
                raise AssertionError("batch source must return one chunk")
            results.append(chunks[0])
        return results


class KimiK3OpenaiEndpointTest(unittest.TestCase):

    def setUp(self):
        self.tokenizer = ProtocolTokenizer()
        self.backend = TokenSource(self.tokenizer)
        self.compiler = xgr.GrammarCompiler(
            xgr.TokenizerInfo(self.tokenizer.vocab, stop_token_ids=[0]), max_threads=1
        )
        self.compiled = {}
        self.clients = []

    def tearDown(self):
        for client in self.clients:
            client.close()

    def client(self, model):
        generate_env_config = GenerateEnvConfig()
        generate_env_config.think_start_tag = THINK_OPEN
        generate_env_config.think_end_tag = THINK_TO_RESPONSE
        config = SimpleNamespace(
            generate_env_config=generate_env_config,
            max_seq_len=8192,
            model_name=model,
            model_type=model,
            special_tokens=SpecialTokens(),
            template_type=None,
            ckpt_path="",
            render_config=RenderConfig(),
        )
        endpoint = OpenaiEndpoint(
            config,
            PyMiscellaneousConfig(),
            VitConfig(),
            self.tokenizer,
            self.backend,
        )
        self.assertIsInstance(endpoint.chat_renderer, KimiK3Renderer)
        env = PyEnvConfigs()
        env.server_config.ip = "127.0.0.1"
        env.server_config.start_port = 0
        env.model_args.model_type = model
        with (
            patch("rtp_llm.frontend.frontend_server.AccessLogger"),
            patch("rtp_llm.frontend.frontend_server.kmonitor.init"),
            patch(
                "rtp_llm.frontend.frontend_server.get_global_controller",
                return_value=ConcurrencyController(max_concurrency=4),
            ),
        ):
            frontend = FrontendServer(0, 0, env)
        frontend._openai_endpoint = endpoint
        frontend._frontend_worker = SimpleNamespace(
            is_streaming=lambda request: bool("stream" in request and request["stream"])
        )
        owner = FrontendApp.__new__(FrontendApp)
        owner.frontend_server = frontend
        owner.shutdown_manager = FrontendShutdownManager()
        owner.separated_frontend = True
        owner.server_config = SimpleNamespace(http_port=0)
        owner.grpc_client = None
        client = TestClient(owner.create_app())
        self.clients.append(client)
        return client, frontend

    @staticmethod
    def payload(**fields):
        return {"messages": [{"role": "user", "content": "question"}], **fields}

    def accepts(self, config, text):
        self.assertIsNone(config.response_format)
        self.assertIsNotNone(config.structural_tag)
        key = json.dumps(config.structural_tag, sort_keys=True)
        if key not in self.compiled:
            self.compiled[key] = self.compiler.compile_structural_tag(key)
        matcher = xgr.GrammarMatcher(
            self.compiled[key], terminate_without_stop_token=True
        )
        return matcher.accept_string(text) and matcher.is_terminated()

    def response(self, client, payload, path="/v1/chat/completions"):
        reply = client.post(path, json=payload)
        self.assertEqual(reply.status_code, 200, reply.text)
        if "stream" not in payload or not payload["stream"]:
            body = reply.json()
            self.assertNotIn("error_code", body, body)
            return body
        frames = [
            json.loads(line[6:])
            for line in reply.text.splitlines()
            if line.startswith("data: ") and line[6:] != "[DONE]"
        ]
        self.assertTrue(frames, reply.text)
        choices = [
            choice
            for frame in frames
            if "choices" in frame
            for choice in frame["choices"]
        ]
        self.assertEqual(
            sum(
                "finish_reason" in choice and choice["finish_reason"] is not None
                for choice in choices
            ),
            1,
        )
        message = {"content": "", "reasoning_content": "", "tool_calls": []}
        probabilities = []
        for choice in choices:
            delta = choice["delta"]
            for name in ("content", "reasoning_content"):
                if name in delta:
                    message[name] += delta[name] or ""
            if "tool_calls" in delta:
                message["tool_calls"].extend(delta["tool_calls"] or [])
            logprobs = choice["logprobs"] if "logprobs" in choice else None
            if logprobs and "content" in logprobs:
                probabilities.extend(logprobs["content"] or [])
        return {
            "choices": [
                {
                    "message": message,
                    "finish_reason": choices[-1]["finish_reason"],
                    "logprobs": {"content": probabilities},
                }
            ],
            "frames": frames,
        }

    def test_user_template_validates_partial_with_selected_renderer(self):
        _, frontend = self.client("kimi_k3")
        request = ChatCompletionRequest(
            user_template="{{ messages[0].content }}:",
            messages=[
                ChatMessage(role="user", content="question"),
                ChatMessage(role="assistant", content="prefix", partial=True),
            ],
        )
        rendered = frontend._openai_endpoint.render_chat(request)
        self.assertEqual(rendered.rendered_prompt, "question:prefix")
        self.assertEqual(rendered.input_ids, self.tokenizer.encode("question:prefix"))

    def test_reserved_template_argument_returns_bad_request(self):
        client, _ = self.client("kimi_k3")
        for fields in (
            {"chat_template_kwargs": {"tools": []}},
            {"extra_configs": {"chat_template_kwargs": {"messages": []}}},
        ):
            with self.subTest(fields=fields):
                response = client.post(
                    "/v1/chat/completions", json=self.payload(**fields)
                )
                self.assertEqual(response.status_code, 400, response.text)
                self.assertEqual(
                    response.json()["error_code_str"], "605_INVALID_PARAMS"
                )
        self.assertFalse(self.backend.calls)

    def test_json_grammar_reaches_backend(self):
        client, _ = self.client("kimi_k3")
        self.backend.reply = "r" + THINK_TO_RESPONSE + '{"value":1}'
        body = self.response(
            client,
            self.payload(
                enable_thinking=True,
                thinking_budget=8,
                response_format={"type": "json_object"},
            ),
        )
        choice = body["choices"][0]
        self.assertEqual(json.loads(choice["message"]["content"]), {"value": 1})
        self.assertEqual(choice["message"]["reasoning_content"], "r")
        config = self.backend.calls[-1].generate_config
        self.assertEqual(config.max_thinking_tokens, 8)
        self.assertEqual(
            config.end_think_token_ids, self.tokenizer.encode(THINK_TO_RESPONSE)
        )
        self.assertTrue(self.accepts(config, self.backend.reply))
        self.assertFalse(self.accepts(config, "r" + THINK_TO_RESPONSE + "plain"))

    def test_forced_tool_overrides_response_format(self):
        client, _ = self.client("kimi_k31")
        self.backend.reply = FORCED_TOOL_REPLY
        choice = self.response(
            client,
            self.payload(
                tools=[TOOL],
                tool_choice="required",
                enable_thinking=False,
                response_format={"type": "json_object"},
                stream=True,
            ),
        )["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        calls = [
            item["function"]
            for item in choice["message"]["tool_calls"]
            if "function" in item
        ]
        self.assertEqual(
            [item["name"] for item in calls if "name" in item and item["name"]],
            ["lookup"],
        )
        self.assertEqual(
            json.loads(
                "".join(
                    item["arguments"] or "" for item in calls if "arguments" in item
                )
            ),
            {"q": "x"},
        )
        config = self.backend.calls[-1].generate_config
        self.assertTrue(
            self.accepts(config, self.backend.reply.removesuffix(MESSAGE_CLOSE))
        )
        self.assertFalse(self.accepts(config, "plain"))

    def test_render_batch_and_single_share_request_config(self):
        client, _ = self.client("kimi_k3")
        self.backend.chunk_size = 4096
        payload = self.payload(enable_thinking=False, seed=42, temperature=0.7)
        single = self.response(client, payload)
        render = client.post("/v1/chat/render", json=payload)
        batch = client.post(
            "/v1/batch/chat/completions", json={"requests": [payload] * 2}
        )
        self.assertEqual(render.status_code, 200, render.text)
        self.assertEqual(batch.status_code, 200, batch.text)
        self.assertEqual(
            [result["usage"] for result in batch.json()["responses"]],
            [single["usage"]] * 2,
        )
        self.assertEqual(len(self.backend.calls), 3)
        field_getters = {
            "temperature": lambda cfg: cfg.temperature,
            "random_seed": lambda cfg: cfg.random_seed,
            "in_think_mode": lambda cfg: cfg.in_think_mode,
            "structural_tag": lambda cfg: cfg.structural_tag,
        }
        for item in self.backend.calls:
            self.assertEqual(item.token_ids.tolist()[0], render.json()["input_ids"])
            for field, get_value in field_getters.items():
                self.assertEqual(
                    get_value(item.generate_config),
                    render.json()["generate_config"][field],
                )
        self.assertIsNot(
            self.backend.calls[1].generate_config, self.backend.calls[2].generate_config
        )

    def test_streamed_logprobs_exclude_reasoning_and_report_usage(self):
        client, _ = self.client("kimi_k31")
        reply_start = "r" + THINK_TO_RESPONSE + "ok"
        self.backend.reply = reply_start + RESPONSE_END
        self.backend.chunk_size = len(self.tokenizer.encode(reply_start))
        body = self.response(
            client,
            self.payload(
                enable_thinking=True,
                stream=True,
                logprobs=True,
                top_logprobs=2,
            ),
        )
        choice = body["choices"][0]
        self.assertEqual(choice["message"]["reasoning_content"], "r")
        self.assertEqual(choice["message"]["content"], "ok")
        rows = choice["logprobs"]["content"]
        self.assertEqual("".join(row["token"] for row in rows), "ok")
        for row in rows:
            self.assertAlmostEqual(row["logprob"], math.log(0.75), places=6)
            self.assertEqual(len(row["top_logprobs"]), 2)
        reasoning_frame = next(
            frame
            for frame in body["frames"]
            if frame["choices"]
            and "reasoning_content" in (delta := frame["choices"][0]["delta"])
            and delta["reasoning_content"]
        )
        reasoning_choice = reasoning_frame["choices"][0]
        self.assertEqual(reasoning_choice["delta"]["reasoning_content"], "r")
        self.assertEqual(reasoning_choice["delta"]["content"], "ok")
        self.assertEqual(reasoning_choice["logprobs"]["content"], rows)
        final_frame = body["frames"][-1]
        self.assertEqual(final_frame["choices"][0]["finish_reason"], "stop")
        self.assertEqual(
            reasoning_frame["usage"]["prompt_tokens"],
            final_frame["usage"]["prompt_tokens"],
        )
        for frame in (reasoning_frame, final_frame):
            self.assertEqual(
                frame["usage"]["completion_tokens_details"]["reasoning_tokens"], 1
            )
        config = self.backend.calls[-1].generate_config
        self.assertTrue(config.return_logprobs)
        self.assertEqual(config.return_all_probs, 0)

    def test_streamed_usage_counts_reasoning_across_split_transition(self):
        client, _ = self.client("kimi_k31")
        self.backend.reply = "rr" + THINK_TO_RESPONSE + "ok" + RESPONSE_END
        self.backend.chunk_size = 3
        body = self.response(
            client,
            self.payload(
                enable_thinking=True,
                stream=True,
            ),
        )
        self.assertEqual(body["choices"][0]["message"]["reasoning_content"], "rr")
        counts = [
            frame["usage"]["completion_tokens_details"]["reasoning_tokens"]
            for frame in body["frames"]
            if "usage" in frame and frame["usage"] is not None
        ]
        self.assertEqual(counts[-1], 2)
        self.assertEqual(counts, sorted(counts))

    def test_invalid_requests_do_not_enqueue_or_consume_a_slot(self):
        client, frontend = self.client("kimi_k3")
        for fields in (
            {"temperature": 1.1},
            {"n": 2},
            {"response_format": {"type": "json_schema"}},
            {"tool_choice": "required"},
        ):
            with self.subTest(fields=fields):
                reply = client.post("/v1/chat/completions", json=self.payload(**fields))
                if reply.status_code < 400:
                    error = reply.json()
                    self.assertTrue(
                        "error_code" in error and error["error_code"], reply.text
                    )
                self.assertEqual(self.backend.calls, [])
                controller = frontend._global_controller
                self.assertEqual(
                    controller.get_available_concurrency(), controller.max_concurrency
                )

        # Named tool_choice missing from non-empty tools must return HTTP 4xx (not 500),
        # and KimiK3Renderer._active_tools must raise FtRuntimeException(INVALID_PARAMS)
        # rather than bare ValueError if reached directly.
        from rtp_llm.config.exceptions import ExceptionType, FtRuntimeException

        reply = client.post(
            "/v1/chat/completions",
            json=self.payload(
                tools=[
                    {
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "description": "Get weather",
                            "parameters": {"type": "object", "properties": {}},
                        },
                    }
                ],
                tool_choice={
                    "type": "function",
                    "function": {"name": "nonexistent_tool"},
                },
            ),
        )
        self.assertIn(reply.status_code, (400, 422), reply.text)
        self.assertEqual(self.backend.calls, [])

        renderer = frontend._openai_endpoint.chat_renderer
        bad_req = SimpleNamespace(
            tools=[
                SimpleNamespace(
                    model_dump=lambda **kw: {
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "parameters": {"type": "object", "properties": {}},
                        },
                    }
                )
            ],
            tool_choice={
                "type": "function",
                "function": {"name": "nonexistent_tool"},
            },
        )
        with self.assertRaises(FtRuntimeException) as exc_ctx:
            renderer._active_tools(bad_req)
        self.assertEqual(exc_ctx.exception.exception_type, ExceptionType.INVALID_PARAMS)

    def test_flush_buffer_records_matched_stop_sequence(self):
        import asyncio

        from rtp_llm.openai.renderers.custom_renderer import ThinkStatus

        _, frontend = self.client("kimi_k3")
        renderer = frontend._openai_endpoint.chat_renderer
        request = ChatCompletionRequest(
            messages=[ChatMessage(role="user", content="question")],
            stop=["STOP"],
        )
        status = _KimiK3StreamStatus(request, thinking=False)
        status.xtml_decoder.in_reasoning = False
        status.delta_output_string = "hello STOP tail"
        status.output = SimpleNamespace(
            aux_info=SimpleNamespace(
                input_len=4,
                output_len=3,
                reuse_len=0,
                multimodal_lengths=[],
            )
        )
        think_status = ThinkStatus(decision_made=True, in_think_mode=False)
        asyncio.run(renderer._flush_buffer([status], ["STOP"], True, [think_status]))
        self.assertEqual(status.matched_stop_sequence, "STOP")

    def test_streaming_reasoning_angle_bracket_avoids_full_prefix_decode(self):
        _, frontend = self.client("kimi_k3")
        renderer = frontend._openai_endpoint.chat_renderer
        request = ChatCompletionRequest(
            messages=[ChatMessage(role="user", content="question")],
            enable_thinking=True,
        )
        status = _KimiK3StreamStatus(request, thinking=True)
        # Simulate a long reasoning trace ending in "<" (partial marker prefix)
        tok_x = renderer.tokenizer.encode("x")[0]
        tok_lt = renderer.tokenizer.encode("<")[0]
        status.output_ids = [tok_x] * 2047 + [tok_lt]
        status.xtml_decoder.in_reasoning = True
        status.xtml_decoder.reasoning_text = "x" * 2047
        status.xtml_decoder.xtml_pending = "<"
        decode_lengths = []
        orig_decode = renderer.tokenizer.decode

        def spy_decode(ids, *args, **kwargs):
            decode_lengths.append(len(ids))
            return orig_decode(ids, *args, **kwargs)

        with patch.object(renderer.tokenizer, "decode", side_effect=spy_decode):
            count = renderer._count_reasoning_tokens(status)
        self.assertEqual(count, 2047)
        self.assertTrue(
            all(length <= 128 for length in decode_lengths),
            f"Expected bounded tail decode, got decode lengths {decode_lengths}",
        )


class KimiK3RendererTest(unittest.TestCase):

    def request(self, enable_thinking: bool) -> ChatCompletionRequest:
        return ChatCompletionRequest(
            messages=[ChatMessage(role="user", content="question")],
            enable_thinking=enable_thinking,
        )

    def status(self, thinking: bool) -> _KimiK3StreamStatus:
        return _KimiK3StreamStatus(self.request(thinking), thinking=thinking)

    @staticmethod
    def _decode_delta(status, text: str, *, flush: bool = False) -> DeltaMessage:
        return status.xtml_decoder.decode(text, None, flush=flush).delta

    def test_thinking_effort_precedes_legacy_reasoning_effort(self) -> None:
        request = ChatCompletionRequest(
            messages=[ChatMessage(role="user", content="question")],
            thinking={"type": "enabled", "effort": "low"},
            reasoning_effort="max",
        )
        options = K3RequestOptions.from_request(request)

        kwargs = KimiK3Renderer._template_kwargs(options, request)
        self.assertEqual(kwargs["thinking_effort"], "low")

    def _run_chunks(self, status, chunks):
        return [
            self._decode_delta(status, chunk, flush=index == len(chunks) - 1)
            for index, chunk in enumerate(chunks)
        ]

    def _all_tool_calls(self, deltas):
        calls = []
        for delta in deltas:
            if delta.tool_calls:
                calls.extend(delta.tool_calls)
        return calls

    @staticmethod
    def _renderer_with_tokenizer():
        renderer = KimiK3Renderer.__new__(KimiK3Renderer)
        renderer.tokenizer = Mock()
        renderer.tokenizer.apply_chat_template.return_value = [101, 102]
        renderer.max_seq_len = 0
        renderer.vit_config = VitConfig()
        renderer.stop_words_id_list = []
        renderer.extra_stop_words = []
        renderer.extra_stop_word_ids_list = []
        return renderer

    def test_reasoning_usage_counts_generated_ids_for_alternate_transition(self):
        renderer = self._renderer_with_tokenizer()
        close = "<|close|>"
        pieces = {
            1: b"r",
            2: b"a",
            3: b"\xef",
            4: b"\xbf",
            5: b"\xbd",
            6: close.encode(),
            7: THINK_TO_RESPONSE[len(close) :].encode(),
            8: b"ok",
        }
        renderer._think_transition_start_id = 6
        renderer.tokenizer.decode.side_effect = lambda ids: b"".join(
            pieces[token] for token in ids
        ).decode(errors="replace")
        renderer.tokenizer.encode.return_value = [9]
        for reasoning_ids in ([1, 2], [1, 3, 4, 5]):
            for transition_start_id in (6, 9):
                with self.subTest(
                    reasoning_ids=reasoning_ids, transition_start_id=transition_start_id
                ):
                    renderer._think_transition_start_id = transition_start_id
                    status = self.status(True)
                    status.output_ids = reasoning_ids + [6, 7, 8]
                    status.responded_string = renderer.tokenizer.decode(
                        status.output_ids
                    )
                    self._decode_delta(status, status.responded_string)

                    self.assertEqual(
                        renderer._count_reasoning_tokens(status), len(reasoning_ids)
                    )

    def test_xtml_content_reasoning_and_tools_are_invariant_at_every_split(self):
        call = (
            '<|open|>call tool="search" index="1"<|sep|>'
            '<|open|>json type="object"<|sep|>{"query":"北京","nested":[1,true]}'
            "<|close|>json<|sep|><|close|>call<|sep|>"
        )
        for thinking in (False, True):
            prefix = "分析🙂" + KimiK3Renderer._THINK_TO_RESPONSE if thinking else ""
            text = (
                prefix
                + "回答"
                + KimiK3Renderer._RESPONSE_CLOSE
                + KimiK3Renderer._TOOLS_OPEN
                + call
                + KimiK3Renderer._TOOLS_CLOSE
            )
            chunkings = [[text[:cut], text[cut:]] for cut in range(len(text) + 1)]
            chunkings.append(list(text))
            for chunks in chunkings:
                with self.subTest(thinking=thinking, lengths=list(map(len, chunks))):
                    status = self.status(thinking)
                    deltas = self._run_chunks(status, chunks)
                    self.assertEqual(
                        "".join(d.reasoning_content or "" for d in deltas),
                        "分析🙂" if thinking else "",
                    )
                    self.assertEqual("".join(d.content or "" for d in deltas), "回答")
                    calls = self._all_tool_calls(deltas)
                    self.assertEqual(len(calls), 1)
                    self.assertEqual(calls[0].index, 0)
                    self.assertEqual(calls[0].function.name, "search")
                    self.assertEqual(
                        json.loads(calls[0].function.arguments),
                        {"query": "北京", "nested": [1, True]},
                    )
                    self.assertEqual(status.xtml_decoder.tool_calls_seen, 1)

    @staticmethod
    def _backend_output(ids, output_len, *, finished=False):
        return GenerateOutput(
            output_ids=torch.tensor([ids], dtype=torch.int32),
            finished=finished,
            aux_info=AuxInfo(input_len=10, output_len=output_len),
        )

    def test_pending_utf8_backend_tokens_do_not_enter_the_xtml_decoder_early(self):
        renderer = self._renderer_with_tokenizer()
        renderer.max_seq_len = 10000
        renderer.eos_token_id = 0
        renderer.tokenizer.decode.side_effect = lambda ids: {
            (): "",
            (200,): "\ufffd",
            (200, 201): "汉",
        }[tuple(ids)]
        status = self.status(False)
        status.stop_words_list = [[0]]

        pending = asyncio.run(
            renderer._update_single_status(
                status, self._backend_output([200], 1), 1000, [], [], True
            )
        )
        self.assertEqual(pending.output_str, "")
        self.assertEqual(status.xtml_decoder.xtml_pending, "")
        self.assertFalse(status.xtml_decoder.response_closed)
        pending_response = asyncio.run(
            renderer._generate_stream_response(
                [pending], [ThinkStatus(is_streaming=True)]
            )
        )
        self.assertEqual(pending_response.choices[0].delta.content, "")
        self.assertIsNone(pending_response.choices[0].logprobs)

        complete = asyncio.run(
            renderer._update_single_status(
                status,
                self._backend_output([201, 0], 3, finished=True),
                1000,
                [],
                [],
                True,
            )
        )
        self.assertEqual(complete.output_str.content, "汉")
        self.assertEqual(status.responded_string, "汉")
        self.assertEqual(status.finish_reason, FinisheReason.stop)

    def test_finished_backend_tool_call_promotes_stop_and_is_not_emitted_twice(self):
        renderer = self._renderer_with_tokenizer()
        renderer.max_seq_len = 10000
        renderer.eos_token_id = 0
        renderer.tokenizer.decode.side_effect = lambda ids: "".join(map(chr, ids))
        status = self.status(False)
        status.stop_words_list = [[0]]
        text = (
            KimiK3Renderer._RESPONSE_CLOSE
            + KimiK3Renderer._TOOLS_OPEN
            + '<|open|>call tool="lookup" index="1"<|sep|>'
            + '<|open|>json type="object"<|sep|>{"q":"x"}'
            + "<|close|>json<|sep|><|close|>call<|sep|>"
            + KimiK3Renderer._TOOLS_CLOSE
        )
        output = self._backend_output(
            [*map(ord, text), 0], len(text) + 1, finished=True
        )

        delta = asyncio.run(
            renderer._update_single_status(status, output, 1000, [], [], True)
        )

        self.assertEqual(status.finish_reason, FinisheReason.tool_calls)
        self.assertEqual(status.xtml_decoder.tool_calls_seen, 1)
        self.assertIsNone(delta.output_str.content)
        self.assertEqual(delta.output_str.tool_calls[0].function.name, "lookup")
        self.assertEqual(
            json.loads(delta.output_str.tool_calls[0].function.arguments), {"q": "x"}
        )
        duplicate = asyncio.run(
            renderer._update_single_status(status, output, 1000, [], [], True)
        )
        self.assertEqual(duplicate.output_str, "")
        self.assertEqual(status.xtml_decoder.tool_calls_seen, 1)


class KimiK3ToolHistoryTest(unittest.TestCase):

    @staticmethod
    def call(call_id="call_a", **function_overrides):
        return {
            "id": call_id,
            "type": "function",
            "function": {
                "name": "lookup",
                "arguments": '{"q":"x"}',
                **function_overrides,
            },
        }

    def test_strict_history_pairs_parallel_results_and_rejects_repeated_results(self):
        messages = [
            {
                "role": "assistant",
                "tool_calls": [self.call(), self.call("call_b")],
            },
            {"role": "tool", "tool_call_id": "call_b"},
            {"role": "tool", "tool_call_id": "call_a"},
        ]
        validate_kimi_k3_tool_history(messages)
        with self.assertRaisesRegex(FtRuntimeException, "missing tool results"):
            validate_kimi_k3_tool_history(messages[:-1])
        with self.assertRaisesRegex(FtRuntimeException, "does not match"):
            validate_kimi_k3_tool_history(messages + [messages[-1]])
        with self.assertRaisesRegex(FtRuntimeException, "advances the conversation"):
            validate_kimi_k3_tool_history(
                messages[:-1] + [{"role": "user", "content": "continue"}]
            )


class KimiK3RequestContractTest(unittest.TestCase):

    @staticmethod
    def config(**overrides):
        values = {
            "max_new_tokens": 32000,
            "temperature": 1.0,
            "top_p": 1.0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "num_return_sequences": 0,
            "in_think_mode": False,
            "max_thinking_tokens": 32000,
        }
        values.update(overrides)
        return SimpleNamespace(**values)

    def test_applies_mode_specific_defaults(self) -> None:
        for thinking, expected_temperature in ((False, 0.6), (True, 1.0)):
            with self.subTest(thinking=thinking):
                config = self.config()

                apply_kimi_k3_request_contract(
                    config, specified_fields=set(), thinking=thinking
                )

                self.assertEqual(config.temperature, expected_temperature)
                self.assertEqual(config.max_new_tokens, 131072)
                self.assertEqual(config.top_p, 0.95)
                self.assertEqual(config.num_return_sequences, 0)
                self.assertEqual(config.presence_penalty, 0.0)
                self.assertEqual(config.frequency_penalty, 0.0)
                self.assertEqual(config.in_think_mode, thinking)
                if not thinking:
                    self.assertEqual(config.max_thinking_tokens, 0)

    def test_temperature_inclusive_boundaries_and_non_finite_values(self):
        for value in (0, 0.0, 1, 1.0):
            with self.subTest(value=value):
                config = self.config(temperature=value)
                apply_kimi_k3_request_contract(
                    config, specified_fields={"temperature"}, thinking=True
                )
                self.assertEqual(config.temperature, float(value))
        for value in (
            -1e-9,
            1.000000001,
            float("nan"),
            float("inf"),
            -float("inf"),
            "0.6",
            [],
        ):
            with self.subTest(value=value), self.assertRaisesRegex(
                FtRuntimeException, "temperature"
            ):
                apply_kimi_k3_request_contract(
                    self.config(temperature=value),
                    specified_fields={"temperature"},
                    thinking=False,
                )

    def test_greedy_temperature_zero_exempts_top_p(self) -> None:
        for top_p in (0.0, 0.5, 0.95, 1.0):
            with self.subTest(top_p=top_p):
                config = self.config(temperature=0.0, top_p=top_p)
                apply_kimi_k3_request_contract(
                    config,
                    specified_fields={"temperature", "top_p"},
                    thinking=False,
                )
                self.assertEqual(config.temperature, 0.0)
                self.assertEqual(config.top_p, top_p)
        with self.assertRaisesRegex(FtRuntimeException, "top_p"):
            apply_kimi_k3_request_contract(
                self.config(temperature=0.6, top_p=0.5),
                specified_fields={"temperature", "top_p"},
                thinking=False,
            )


class KimiK3ReviewFixRegressionTest(unittest.TestCase):

    def test_default_env_config_still_uses_k3_end_think_tokens_and_reasoning_format(
        self,
    ) -> None:
        from rtp_llm.openai.api_datatype import ChatCompletionTokenLogprob
        from rtp_llm.openai.renderers.kimi_k3_renderer import (
            K3XtmlDecoder,
            effective_thinking_enabled,
        )

        tokenizer = ProtocolTokenizer()
        backend = TokenSource(tokenizer)
        # Default GenerateEnvConfig() uses think_end_tag="</think>\n\n", NOT K3's XTML transition.
        config = SimpleNamespace(
            generate_env_config=GenerateEnvConfig(),
            max_seq_len=8192,
            model_name="kimi_k31",
            model_type="kimi_k31",
            special_tokens=SpecialTokens(),
            template_type=None,
            ckpt_path="",
            render_config=RenderConfig(),
        )
        endpoint = OpenaiEndpoint(
            config,
            PyMiscellaneousConfig(),
            VitConfig(),
            tokenizer,
            backend,
        )
        renderer = endpoint.chat_renderer
        self.assertIsInstance(renderer, KimiK3Renderer)
        self.assertEqual(renderer.get_reasoning_format().tag_end, THINK_TO_RESPONSE)

        req_json = ChatCompletionRequest(
            messages=[{"role": "user", "content": "hi"}],
            enable_thinking=True,
            response_format={"type": "json_object"},
        )
        gen_cfg = endpoint._extract_generation_config(req_json, renderer=renderer)
        self.assertEqual(
            gen_cfg.end_think_token_ids, tokenizer.encode(THINK_TO_RESPONSE)
        )

        req_budget_zero = ChatCompletionRequest(
            messages=[{"role": "user", "content": "hi"}],
            enable_thinking=True,
            thinking_budget=0,
        )
        self.assertFalse(effective_thinking_enabled(req_budget_zero))

        req_forced_tool = ChatCompletionRequest(
            messages=[{"role": "user", "content": "hi"}],
            tools=[TOOL],
            tool_choice="required",
            response_format={"type": "json_object"},
        )
        self.assertTrue(effective_thinking_enabled(req_forced_tool))

        # Unified K3XtmlDecoder keeps logprobs atomic across "<" holdback and
        # literal XTML-looking sequences inside response content.
        decoder = K3XtmlDecoder(False, req_budget_zero)
        tok = lambda s: ChatCompletionTokenLogprob(
            token=s, logprob=-0.1, top_logprobs=[]
        )
        p1 = decoder.decode("hi<", [tok("hi"), tok("<")], flush=False)
        self.assertEqual(p1.delta.content, "hi")
        self.assertEqual([t.token for t in p1.content_logprobs], ["hi"])
        p2 = decoder.decode(
            "!<|open|>tools<|sep|>x",
            [tok("!"), tok("<|open|>"), tok("tools"), tok("<|sep|>"), tok("x")],
            flush=True,
        )
        self.assertEqual(p2.delta.content, "<!<|open|>tools<|sep|>x")
        self.assertEqual(
            "".join(t.token for t in p2.content_logprobs),
            "<!<|open|>tools<|sep|>x",
        )

        # Streaming UTF-8 holdback drains valid prefix at is_final even without logprobs.
        status = _KimiK3StreamStatus(req_budget_zero, thinking=False)
        held, _ = renderer._prepare_decoded_string_for_emit(
            status, "abc\ufffd", is_streaming=True, is_final=False
        )
        self.assertIsNone(held)
        drained, _ = renderer._prepare_decoded_string_for_emit(
            status, "abc\ufffd", is_streaming=True, is_final=True
        )
        self.assertEqual(drained, "abc")

    def test_media_pad_mismatch_and_partial_injection_rejected(self) -> None:
        tokenizer = ProtocolTokenizer()
        tokenizer.vocab.append("<|media_pad|>")
        tokenizer.ids["<|media_pad|>"] = len(tokenizer.vocab) - 1
        tokenizer.pieces = sorted(tokenizer.ids, key=len, reverse=True)
        backend = TokenSource(tokenizer)
        config = SimpleNamespace(
            generate_env_config=GenerateEnvConfig(),
            max_seq_len=8192,
            model_name="kimi_k31",
            model_type="kimi_k31",
            special_tokens=SpecialTokens(),
            template_type=None,
            ckpt_path="",
            render_config=RenderConfig(),
        )
        endpoint = OpenaiEndpoint(
            config,
            PyMiscellaneousConfig(),
            VitConfig(),
            tokenizer,
            backend,
        )
        # Partial assistant message injecting <|media_pad|> must be rejected.
        req_partial = ChatCompletionRequest(
            messages=[
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "bad <|media_pad|>", "partial": True},
            ],
            enable_thinking=False,
        )
        with self.assertRaisesRegex(FtRuntimeException, "media placeholder"):
            endpoint.render_chat(req_partial)

    def test_logprobs_utf8_multitoken_and_bpe_straddling_alignment(self) -> None:
        from rtp_llm.openai.api_datatype import ChatCompletionTokenLogprob
        from rtp_llm.openai.renderers.kimi_k3_renderer import K3XtmlDecoder

        req = ChatCompletionRequest(
            messages=[{"role": "user", "content": "hi"}],
            enable_thinking=True,
        )
        tok = lambda s: ChatCompletionTokenLogprob(
            token=s, logprob=-0.1, top_logprobs=[]
        )
        # Multi-token UTF-8: one decoded char "中" maps to 3 "\ufffd" token pieces
        # in both reasoning and content; all 3 content logprobs must survive while
        # reasoning and closing XTML markers are excluded.
        decoder = K3XtmlDecoder(True, req)
        parsed = decoder.decode(
            f"中{THINK_TO_RESPONSE}中{RESPONSE_CLOSE}",
            [
                tok("\ufffd"),
                tok("\ufffd"),
                tok("\ufffd"),
                tok("<|close|>"),
                tok("think"),
                tok("<|sep|>"),
                tok("<|open|>"),
                tok("response"),
                tok("<|sep|>"),
                tok("\ufffd"),
                tok("\ufffd"),
                tok("\ufffd"),
                tok("<|close|>"),
                tok("response"),
                tok("<|sep|>"),
            ],
            flush=False,
        )
        self.assertEqual(parsed.delta.reasoning_content, "中")
        self.assertEqual(parsed.delta.content, "中")
        self.assertEqual(
            [t.token for t in parsed.content_logprobs],
            ["\ufffd", "\ufffd", "\ufffd"],
        )

        # Single BPE token straddling "<" before closing XTML marker must not leak
        # closing marker tokens when response closes on the next chunk.
        decoder_bpe = K3XtmlDecoder(False, req)
        p1 = decoder_bpe.decode("hi<", [tok("hi<")], flush=False)
        self.assertEqual(p1.delta.content, "hi")
        self.assertEqual(p1.content_logprobs, [])
        p2 = decoder_bpe.decode(
            "|close|>response<|sep|>",
            [tok("|close|>"), tok("response"), tok("<|sep|>")],
            flush=False,
        )
        self.assertIsNone(p2.delta.content)
        self.assertEqual([t.token for t in p2.content_logprobs], ["hi<"])

    def test_resolve_media_pad_id_rejects_unk_token_alias(self) -> None:
        fake_unk_tok = SimpleNamespace(
            unk_token_id=0,
            convert_tokens_to_ids=lambda _token: 0,
            decode=lambda _ids: "<unk>",
        )
        self.assertIsNone(KimiK3Renderer._resolve_media_pad_id(fake_unk_tok))

        fake_valid_tok = SimpleNamespace(
            unk_token_id=0,
            convert_tokens_to_ids=lambda _token: 42,
            decode=lambda _ids: "<|media_pad|>",
        )
        self.assertEqual(KimiK3Renderer._resolve_media_pad_id(fake_valid_tok), 42)


if __name__ == "__main__":
    unittest.main()
