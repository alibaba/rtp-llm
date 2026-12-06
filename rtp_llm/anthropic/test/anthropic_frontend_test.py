import asyncio
import json
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import PropertyMock, patch

import anyio
from fastapi.testclient import TestClient

from rtp_llm.config.exceptions import ExceptionType, FtRuntimeException
from rtp_llm.config.generate_config import ThinkingMode
from rtp_llm.config.py_config_modules import PyEnvConfigs
from rtp_llm.frontend.frontend_app import FrontendApp
from rtp_llm.metrics import AccMetrics, kmonitor
from rtp_llm.openai.api_datatype import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatCompletionResponseChoice,
    ChatCompletionResponseStreamChoice,
    ChatCompletionStreamResponse,
    ChatMessage,
    DeltaMessage,
    FinisheReason,
    FunctionCall,
    RoleEnum,
    ToolCall,
    UsageInfo,
)
from rtp_llm.utils.complete_response_async_generator import (
    CompleteResponseAsyncGenerator,
)
from rtp_llm.utils.concurrency_controller import (
    ConcurrencyController,
    init_controller,
    set_global_controller,
)


class _FakeFrontendWorker:
    def __init__(self):
        self.backend_rpc_server_visitor = SimpleNamespace(
            is_backend_service_ready=lambda refresh=True: True
        )

    def is_streaming(self, req):
        return bool(req.get("stream", False))

    def stop(self):
        pass


def _sc(delta, *, finish=None, stop=None, usage=None):
    return ChatCompletionStreamResponse(
        choices=[
            ChatCompletionResponseStreamChoice(
                index=0, delta=delta, finish_reason=finish, matched_stop_sequence=stop
            )
        ],
        usage=usage,
    )


class _FakeOpenaiEndpoint:
    model_name = "test-dual-model"

    def __init__(self):
        self.mode, self.last_requests, self.closed_streams = "ok", [], 0

    async def render_chat_async(self, chat_request: ChatCompletionRequest):
        self.last_requests.append(("render", chat_request))
        if self.mode == "render_bad_request":
            raise FtRuntimeException(ExceptionType.INVALID_PARAMS, "bad render")
        if self.mode == "render_internal_error":
            raise RuntimeError("secret render failure /internal/path")
        return SimpleNamespace(
            input_ids=list(range(100, 100 + 7 * len(chat_request.messages)))
        )

    async def chat_completion_async(
        self,
        request_id,
        chat_request,
        raw_request,
        frontend_metric_tags=None,
        frontend_metric_observer=None,
    ):
        self.last_requests.append(("chat", chat_request))
        mode = self.mode
        pre_errors = {
            "pre_bad_request": FtRuntimeException(
                ExceptionType.INVALID_PARAMS, "bad render param"
            ),
            "pre_timeout": FtRuntimeException(
                ExceptionType.GENERATE_TIMEOUT, "secret 10.0.0.9 timeout"
            ),
            "pre_capacity": FtRuntimeException(
                ExceptionType.RESOURCE_EXHAUSTED, "secret pool full"
            ),
            "pre_internal_error": RuntimeError("secret crash /mnt/nas/internal"),
        }
        if mode in pre_errors:
            raise pre_errors[mode]

        endpoint = self

        async def stream_gen():
            try:
                if mode == "slow":
                    await asyncio.sleep(5)
                    return
                if mode == "pre_first_chunk_error":
                    raise ValueError("secret error before first chunk")
                yield _sc(DeltaMessage(role=RoleEnum.assistant, content=""))
                if mode == "mid_stream_error":
                    yield _sc(
                        DeltaMessage(content="partial"),
                        usage=UsageInfo(prompt_tokens=12, completion_tokens=2),
                    )
                    raise RuntimeError("backend failed mid-stream")
                if mode == "stop_sequence":
                    yield _sc(
                        DeltaMessage(content="Answer"),
                        finish=FinisheReason.stop,
                        stop="<STOP>",
                        usage=UsageInfo(prompt_tokens=10, completion_tokens=2),
                    )
                elif mode == "tool":
                    yield _sc(
                        DeltaMessage(reasoning_content="Plan step."),
                        usage=UsageInfo(prompt_tokens=15, completion_tokens=3),
                    )
                    yield _sc(
                        DeltaMessage(
                            tool_calls=[
                                ToolCall(
                                    index=0,
                                    id="toolu_call_1",
                                    type="function",
                                    function=FunctionCall(
                                        name="get_weather",
                                        arguments='{"city": "Paris"}',
                                    ),
                                )
                            ]
                        ),
                        finish=FinisheReason.tool_calls,
                        usage=UsageInfo(prompt_tokens=15, completion_tokens=9),
                    )
                else:
                    yield _sc(
                        DeltaMessage(content="Hello "),
                        usage=UsageInfo(prompt_tokens=12, completion_tokens=2),
                    )
                    yield _sc(
                        DeltaMessage(content="world!"),
                        finish=FinisheReason.stop,
                        usage=UsageInfo(prompt_tokens=12, completion_tokens=5),
                    )
            finally:
                endpoint.closed_streams += 1

        async def collect(gen):
            if mode == "collect_error":
                raise ValueError("secret collect decode failure")
            content, reasoning, tool_calls, finish_reason, matched_stop = (
                "",
                None,
                None,
                None,
                None,
            )
            usage = UsageInfo(prompt_tokens=0, completion_tokens=0)
            async for chunk in gen:
                if chunk.usage is not None:
                    usage = chunk.usage
                if chunk.choices:
                    ch = chunk.choices[0]
                    d = ch.delta
                    if d.content:
                        content += d.content
                    if d.reasoning_content:
                        reasoning = (reasoning or "") + d.reasoning_content
                    if d.tool_calls:
                        tool_calls = d.tool_calls
                    if ch.finish_reason is not None:
                        finish_reason = ch.finish_reason
                    if ch.matched_stop_sequence is not None:
                        matched_stop = ch.matched_stop_sequence
            return ChatCompletionResponse(
                model=self.model_name,
                choices=[
                    ChatCompletionResponseChoice(
                        index=0,
                        finish_reason=finish_reason,
                        matched_stop_sequence=matched_stop,
                        message=ChatMessage(
                            role=RoleEnum.assistant,
                            content=content or None,
                            reasoning_content=reasoning,
                            tool_calls=tool_calls,
                        ),
                    )
                ],
                usage=usage,
            )

        return CompleteResponseAsyncGenerator(stream_gen(), collect)


def _parse_anthropic_sse(raw_text: str):
    events = []
    for block in raw_text.strip().split("\n\n"):
        if block.strip():
            lines = [line for line in block.split("\n") if line]
            events.append(
                (lines[0][len("event: ") :], json.loads(lines[1][len("data: ") :]))
            )
    return events


def _parse_openai_sse(raw_text: str):
    return [
        json.loads(b[len("data: ") :])
        for b in raw_text.strip().split("\r\n\r\n")
        if b.startswith("data: ")
    ]


class AnthropicFrontendAppTest(TestCase):
    def _build_app(
        self, *, frontend_metrics_enable: bool = False, is_embedding: bool = False
    ):
        kmonitor.init()
        cfg = PyEnvConfigs()
        cfg.server_config.start_port = 0
        cfg.server_config.rank_id = 0
        cfg.server_config.frontend_metrics_enable = frontend_metrics_enable
        set_global_controller(init_controller(cfg.concurrency_config))
        frontend_app = FrontendApp(py_env_configs=cfg, separated_frontend=True)
        server = frontend_app.frontend_server
        server._frontend_worker = _FakeFrontendWorker()
        fake_endpoint = None if is_embedding else _FakeOpenaiEndpoint()
        server._openai_endpoint = fake_endpoint
        if is_embedding:
            server.is_embedding = True
        return frontend_app, server, fake_endpoint, frontend_app.create_app()

    def setUp(self):
        super().setUp()
        self.frontend_app, self.server, self.fake_endpoint, app = self._build_app(
            frontend_metrics_enable=False
        )
        self.client = TestClient(app)

    def test_dual_protocol_openai_and_anthropic_end_to_end(self):
        hi = [{"role": "user", "content": "hi"}]
        # 1. OpenAI non-stream and streaming
        oai = self.client.post(
            "/v1/chat/completions", json={"model": "test-dual-model", "messages": hi}
        )
        self.assertEqual(
            (oai.status_code, oai.json()["choices"][0]["message"]["content"]),
            (200, "Hello world!"),
        )
        oai_s = self.client.post(
            "/v1/chat/completions",
            json={"model": "test-dual-model", "stream": True, "messages": hi},
        )
        self.assertEqual(oai_s.status_code, 200)
        self.assertGreaterEqual(len(_parse_openai_sse(oai_s.text)), 2)

        # 2. Anthropic non-stream preserves stop_sequence: null
        ant = self.client.post(
            "/v1/messages",
            headers={
                "anthropic-version": "2023-06-01",
                "x-api-key": "test-key",
                "anthropic-beta": "interleaved-thinking-2025-05-14",
            },
            json={
                "model": "claude-sonnet",
                "max_tokens": 128,
                "system": "Be helpful.",
                "messages": hi,
            },
        )
        self.assertEqual(ant.status_code, 200)
        body = ant.json()
        self.assertTrue("stop_sequence" in body and body["stop_sequence"] is None)
        self.assertEqual(
            (
                body["stop_reason"],
                body["content"],
                body["usage"]["input_tokens"],
                body["usage"]["output_tokens"],
            ),
            ("end_turn", [{"type": "text", "text": "Hello world!"}], 12, 5),
        )
        kind, rec = self.fake_endpoint.last_requests[-1]
        self.assertEqual(
            (kind, rec.max_tokens, rec.messages[0].role), ("chat", 128, RoleEnum.system)
        )

        # 3. Stop sequences end-to-end (sync & stream) without DebugInfo
        self.fake_endpoint.mode = "stop_sequence"
        stop_sync = self.client.post(
            "/v1/messages",
            json={
                "model": "claude-sonnet",
                "max_tokens": 32,
                "stop_sequences": ["<STOP>"],
                "messages": hi,
            },
        )
        self.assertEqual(
            (
                stop_sync.status_code,
                stop_sync.json()["stop_reason"],
                stop_sync.json()["stop_sequence"],
            ),
            (200, "stop_sequence", "<STOP>"),
        )
        stop_stream = self.client.post(
            "/v1/messages",
            json={
                "model": "claude-sonnet",
                "max_tokens": 32,
                "stream": True,
                "stop_sequences": ["<STOP>"],
                "messages": hi,
            },
        )
        self.assertEqual(stop_stream.status_code, 200)
        self.assertEqual(
            _parse_anthropic_sse(stop_stream.text)[-2][1]["delta"],
            {"stop_reason": "stop_sequence", "stop_sequence": "<STOP>"},
        )

        # 4. Streaming SSE with thinking + tools
        self.fake_endpoint.mode = "tool"
        sr = self.client.post(
            "/v1/messages",
            json={
                "model": "claude-sonnet",
                "max_tokens": 256,
                "stream": True,
                "thinking": {"type": "enabled", "budget_tokens": 64},
                "tools": [
                    {
                        "name": "get_weather",
                        "description": "Get weather",
                        "input_schema": {"type": "object"},
                    }
                ],
                "messages": [{"role": "user", "content": "Paris weather?"}],
            },
        )
        self.assertEqual(sr.status_code, 200)
        ev = _parse_anthropic_sse(sr.text)
        self.assertEqual(
            (ev[-2][1]["delta"]["stop_reason"], ev[-2][1]["usage"]["output_tokens"]),
            ("tool_use", 9),
        )
        _, treq = self.fake_endpoint.last_requests[-1]
        self.assertEqual(
            (treq.enable_thinking, treq.thinking_budget, treq.chat_template_kwargs),
            (True, 64, {"enable_thinking": True}),
        )

        # 5. /v1/messages/count_tokens with adaptive thinking
        self.fake_endpoint.mode = "ok"
        cnt = self.client.post(
            "/v1/messages/count_tokens",
            json={
                "model": "claude-sonnet",
                "system": "System instructions",
                "thinking": {"type": "adaptive"},
                "messages": [{"role": "user", "content": "How many tokens?"}],
            },
        )
        self.assertEqual((cnt.status_code, cnt.json()), (200, {"input_tokens": 14}))
        ck, creq = self.fake_endpoint.last_requests[-1]
        self.assertEqual(
            (ck, creq.extra_configs.thinking_mode), ("render", ThinkingMode.ADAPTIVE)
        )
        self.assertEqual(
            self.server._global_controller.get_available_concurrency(),
            self.server._global_controller.max_concurrency,
        )

    def test_anthropic_error_matrix_and_sanitization_and_openai_unchanged(self):
        before = self.server._global_controller.get_available_concurrency()
        hi = [{"role": "user", "content": "hi"}]

        bad_ant = self.client.post("/v1/messages", json={"model": "m", "messages": hi})
        self.assertEqual(
            (bad_ant.status_code, bad_ant.json()["error"]["type"]),
            (400, "invalid_request_error"),
        )
        malformed = self.client.post(
            "/v1/messages",
            content=b"{not-valid-json",
            headers={"content-type": "application/json"},
        )
        self.assertEqual(
            (malformed.status_code, malformed.json()["error"]["type"]),
            (400, "invalid_request_error"),
        )
        self.assertEqual(
            self.client.post("/v1/chat/completions", json={"model": "m"}).status_code,
            422,
        )

        for ep, payload, cases in (
            (
                "/v1/messages",
                {"model": "m", "max_tokens": 32, "messages": hi},
                (
                    ("pre_bad_request", 400, "invalid_request_error"),
                    ("pre_timeout", 504, "api_error"),
                    ("pre_capacity", 529, "overloaded_error"),
                    ("pre_internal_error", 500, "api_error"),
                    ("collect_error", 500, "api_error"),
                ),
            ),
            (
                "/v1/messages/count_tokens",
                {"model": "m", "messages": hi},
                (
                    ("render_bad_request", 400, "invalid_request_error"),
                    ("render_internal_error", 500, "api_error"),
                ),
            ),
        ):
            for mode, exp_code, exp_type in cases:
                with self.subTest(ep=ep, mode=mode):
                    self.fake_endpoint.mode = mode
                    resp = self.client.post(ep, json=payload)
                    self.assertEqual(
                        (resp.status_code, resp.json()["error"]["type"]),
                        (exp_code, exp_type),
                    )
                    self.assertNotIn("secret", resp.json()["error"]["message"])
                    self.assertEqual(
                        self.server._global_controller.get_available_concurrency(),
                        before,
                    )

        for stream_mode in (
            "pre_first_chunk_error",
            "mid_stream_error",
            "collect_error",
        ):
            with self.subTest(stream_mode=stream_mode):
                self.fake_endpoint.mode = stream_mode
                err_s = self.client.post(
                    "/v1/messages",
                    json={
                        "model": "m",
                        "max_tokens": 32,
                        "stream": True,
                        "messages": hi,
                    },
                )
                self.assertEqual(err_s.status_code, 200)
                events = _parse_anthropic_sse(err_s.text)
                self.assertEqual(
                    (events[-1][0], events[-1][1]["error"]["type"]),
                    ("error", "api_error"),
                )
                self.assertNotIn("secret", events[-1][1]["error"]["message"])
                self.assertNotIn("message_stop", [ev for ev, _ in events])
                self.assertEqual(
                    self.server._global_controller.get_available_concurrency(), before
                )

    def test_streaming_and_non_streaming_early_disconnect_release_metrics_and_slots(
        self,
    ):
        frontend_app, server, fake_endpoint, app = self._build_app(
            frontend_metrics_enable=True
        )
        metrics, shutdown = server._request_metrics, frontend_app.shutdown_manager

        async def run_asgi(body_bytes: bytes, mode: str):
            body_sent, start_seen, hold_send = False, asyncio.Event(), asyncio.Event()

            async def receive():
                nonlocal body_sent
                if not body_sent:
                    body_sent = True
                    return {
                        "type": "http.request",
                        "body": body_bytes,
                        "more_body": False,
                    }
                if mode in ("disconnect_headers", "disconnect_nonstream"):
                    await start_seen.wait()
                    return {"type": "http.disconnect"}
                await asyncio.Event().wait()

            async def send(message):
                if message["type"] == "http.response.start":
                    start_seen.set()
                    if mode == "cancel_headers":
                        cancel_scope.cancel()
                    if mode in ("disconnect_headers", "cancel_headers"):
                        await hold_send.wait()
                elif message["type"] == "http.response.body" and mode == "send_failure":
                    raise OSError("client socket broken")

            fake_endpoint.mode = "slow" if mode == "disconnect_nonstream" else "ok"
            if mode == "disconnect_nonstream":
                asyncio.get_running_loop().call_later(0.05, start_seen.set)

            nonstream_cancelled = False
            scope = {
                "type": "http",
                "asgi": {"spec_version": "2.3"},
                "method": "POST",
                "path": "/v1/messages",
                "raw_path": b"/v1/messages",
                "query_string": b"",
                "headers": [(b"content-type", b"application/json")],
            }
            with anyio.CancelScope() as cancel_scope:
                try:
                    await app(scope, receive, send)
                except asyncio.CancelledError:
                    if mode != "disconnect_nonstream":
                        raise
                    nonstream_cancelled = True
                except Exception:
                    if mode != "send_failure":
                        raise
            if mode == "disconnect_nonstream":
                self.assertTrue(nonstream_cancelled)
            self.assertEqual(
                (
                    metrics._active_requests,
                    server._global_controller.current_concurrency.value,
                    shutdown.active_request_count(),
                ),
                (0, 0, 0),
                msg=mode,
            )

        mk_body = lambda stream: json.dumps(
            {
                "model": "m",
                "max_tokens": 16,
                "stream": stream,
                "messages": [{"role": "user", "content": "hi"}],
            }
        ).encode("utf-8")
        for mode in ("success", "send_failure", "disconnect_headers", "cancel_headers"):
            with self.subTest(mode=mode), patch(
                "rtp_llm.metrics.kmonitor_metric_reporter.MetricReporter.is_reporting_enabled",
                new_callable=PropertyMock,
                return_value=True,
            ):
                asyncio.run(run_asgi(mk_body(True), mode))
        with self.subTest(mode="disconnect_nonstream"):
            before_closed = fake_endpoint.closed_streams
            asyncio.run(run_asgi(mk_body(False), "disconnect_nonstream"))
            self.assertGreaterEqual(fake_endpoint.closed_streams, before_closed + 1)

    def test_draining_and_concurrency_limit_and_qos_priority_tags(self):
        hi = [{"role": "user", "content": "hi"}]
        msg_payload = {"model": "m", "max_tokens": 32, "messages": hi}
        cnt_payload = {"model": "m", "messages": hi}
        self.server._global_controller = ConcurrencyController(max_concurrency=0)
        with patch("rtp_llm.frontend.frontend_server.kmonitor.report") as mock_report:
            lim = self.client.post(
                "/v1/messages",
                headers={"x-dashscope-inner-qos-level": "100"},
                json=msg_payload,
            )
            self.assertEqual(
                (
                    lim.status_code,
                    lim.json()["error"]["type"],
                    lim.json()["error"]["message"],
                ),
                (429, "overloaded_error", "Concurrency limit exceeded"),
            )
            conflicts = [
                c
                for c in mock_report.call_args_list
                if c.args[0] == AccMetrics.CONFLICT_QPS_METRIC
            ]
            self.assertEqual(len(conflicts), 1)
            self.assertIn("priority", conflicts[0].args[2])
            lim_cnt = self.client.post(
                "/v1/messages/count_tokens",
                headers={"x-dashscope-inner-qos-level": "100"},
                json=cnt_payload,
            )
            self.assertEqual(
                (lim_cnt.status_code, lim_cnt.json()["error"]["type"]),
                (429, "overloaded_error"),
            )
        self.assertEqual(
            self.client.post("/v1/chat/completions", json=cnt_payload).status_code, 429
        )

        self.frontend_app.shutdown_manager.start_draining("shutdown_test")
        for ep, payload in (
            ("/v1/messages", msg_payload),
            ("/v1/messages/count_tokens", cnt_payload),
        ):
            r = self.client.post(ep, json=payload)
            self.assertEqual(
                (
                    r.status_code,
                    r.headers.get("retry-after"),
                    r.json()["error"]["type"],
                ),
                (503, "1", "overloaded_error"),
            )
        drained_oai = self.client.post("/v1/chat/completions", json=cnt_payload)
        self.assertEqual(drained_oai.status_code, 503)
        self.assertIn("active_requests", drained_oai.json())

    def test_embedding_mode_rejects_anthropic_endpoints(self):
        from rtp_llm.anthropic.api_datatype import (
            AnthropicCountTokensRequest,
            AnthropicMessagesRequest,
        )

        _, server, _, app = self._build_app(is_embedding=True)
        client = TestClient(app)
        hi = [{"role": "user", "content": "hi"}]
        self.assertEqual(
            client.post(
                "/v1/messages", json={"model": "m", "max_tokens": 16, "messages": hi}
            ).status_code,
            404,
        )
        self.assertEqual(
            client.post(
                "/v1/messages/count_tokens", json={"model": "m", "messages": hi}
            ).status_code,
            404,
        )

        async def _always_connected():
            return False

        raw_req = SimpleNamespace(headers={}, is_disconnected=_always_connected)
        for resp in (
            asyncio.run(
                server.anthropic_messages(
                    AnthropicMessagesRequest(model="m", max_tokens=16, messages=hi),
                    raw_req,
                )
            ),
            asyncio.run(
                server.anthropic_count_tokens(
                    AnthropicCountTokensRequest(model="m", messages=hi), raw_req
                )
            ),
        ):
            self.assertEqual(
                (resp.status_code, json.loads(resp.body)["error"]["type"]),
                (400, "invalid_request_error"),
            )


if __name__ == "__main__":
    main()
