import asyncio
import json
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from aiohttp import web

BENCHMARK_DIR = os.path.dirname(os.path.abspath(__file__))
if BENCHMARK_DIR not in sys.path:
    sys.path.insert(0, BENCHMARK_DIR)

import benchmark_serving  # noqa: E402


class _FakeTokenizer:
    """Minimal tokenizer stub matching transformers(texts).input_ids."""

    def __call__(self, texts):
        return SimpleNamespace(input_ids=[[1] * len(text.split()) for text in texts])


class BenchmarkServingSyncTest(unittest.TestCase):
    """Synchronous unit tests for dataset sampling, request builders, and metrics."""

    def test_sample_requests_includes_last_item_and_single_item(self):
        single_record = [
            {
                "conversations": [
                    {"from": "human", "value": "one two three four five"},
                    {"from": "gpt", "value": "alpha beta gamma delta epsilon"},
                ]
            }
        ]
        two_records = single_record + [
            {
                "conversations": [
                    {"from": "human", "value": "six seven eight nine ten"},
                    {"from": "gpt", "value": "zeta eta theta iota kappa"},
                ]
            }
        ]
        tokenizer = _FakeTokenizer()

        with tempfile.TemporaryDirectory() as tmpdir:
            single_path = os.path.join(tmpdir, "single.json")
            with open(single_path, "w", encoding="utf-8") as f:
                json.dump(single_record, f)
            sampled_single = benchmark_serving.sample_requests(single_path, 1, tokenizer)
            self.assertEqual(len(sampled_single), 1)
            self.assertEqual(sampled_single[0][1:], (5, 5))

            two_path = os.path.join(tmpdir, "two.json")
            with open(two_path, "w", encoding="utf-8") as f:
                json.dump(two_records, f)
            sampled_two = benchmark_serving.sample_requests(two_path, 2, tokenizer)
            self.assertEqual(len(sampled_two), 2)

    def test_build_api_url_and_headers(self):
        self.assertEqual(
            benchmark_serving.build_api_url("rtp-llm", "127.0.0.1", 8000),
            "http://127.0.0.1:8000",
        )
        self.assertEqual(
            benchmark_serving.build_api_url("vllm", "localhost", 8000),
            "http://localhost:8000/generate",
        )
        self.assertEqual(
            benchmark_serving.build_api_url("tgi", "localhost", 8000),
            "http://localhost:8000/generate",
        )
        self.assertEqual(
            benchmark_serving.build_api_url("trt", "localhost", 8000),
            "http://localhost:8000/v2/models/ensemble/generate",
        )
        self.assertEqual(
            benchmark_serving.build_api_url("openai-chat", "localhost", 8000),
            "http://localhost:8000/v1/chat/completions",
        )
        self.assertEqual(
            benchmark_serving.build_api_url("anthropic-messages", "localhost", 8000),
            "http://localhost:8000/v1/messages",
        )
        self.assertEqual(
            benchmark_serving.build_api_url(
                "openai-chat", "localhost", 8000, endpoint="custom/v2/chat"
            ),
            "http://localhost:8000/custom/v2/chat",
        )

        openai_headers = benchmark_serving.build_request_headers("openai-chat", api_key="sk-test")
        self.assertEqual(openai_headers["Authorization"], "Bearer sk-test")

        anthropic_headers = benchmark_serving.build_request_headers(
            "anthropic-messages", api_key="ak-test"
        )
        self.assertEqual(anthropic_headers["anthropic-version"], "2023-06-01")
        self.assertEqual(anthropic_headers["x-api-key"], "ak-test")

    def test_build_request_payload_backends(self):
        openai_payload = benchmark_serving.build_request_payload(
            backend="openai-chat",
            prompt="hello",
            output_len=32,
            model="qwen-test",
            stream=True,
        )
        self.assertEqual(openai_payload["model"], "qwen-test")
        self.assertEqual(openai_payload["messages"], [{"role": "user", "content": "hello"}])
        self.assertEqual(openai_payload["stream_options"], {"include_usage": True})

        anthropic_payload = benchmark_serving.build_request_payload(
            backend="anthropic-messages",
            prompt="think deeply",
            output_len=64,
            model="claude-compatible",
            stream=True,
            thinking_budget=128,
        )
        self.assertEqual(
            anthropic_payload["thinking"],
            {"type": "enabled", "budget_tokens": 128},
        )
        self.assertEqual(anthropic_payload["max_tokens"], 129)
        self.assertTrue(anthropic_payload["stream"])

        with self.assertRaises(ValueError):
            benchmark_serving.build_request_payload(
                backend="rtp-llm",
                prompt="hi",
                output_len=16,
                use_beam_search=True,
            )

        legacy_payload = benchmark_serving.build_request_payload(
            backend="rtp-llm",
            prompt="hi",
            output_len=16,
        )
        self.assertEqual(
            legacy_payload,
            {
                "prompt": "hi",
                "top_k": 1,
                "print_stop_words": True,
                "min_new_tokens": 16,
                "max_new_tokens": 16,
            },
        )

    def test_format_safe_args_masks_api_key(self):
        args = benchmark_serving.build_arg_parser().parse_args(
            [
                "--dataset",
                "d.json",
                "--tokenizer",
                "t",
                "--api-key",
                "sk-super-secret",
            ]
        )
        safe = benchmark_serving._format_safe_args(args)
        self.assertEqual(safe.api_key, "***")
        self.assertEqual(args.api_key, "sk-super-secret")

    def test_compute_metrics_and_save_result(self):
        results = [
            benchmark_serving.RequestMetrics(
                prompt_len=10,
                output_len=5,
                latency=1.0,
                ttft=0.2,
                itl=[0.2, 0.2, 0.2, 0.2],
                success=True,
            ),
            benchmark_serving.RequestMetrics(
                prompt_len=20,
                output_len=9,
                latency=2.0,
                ttft=0.4,
                itl=[0.2, 0.2, 0.2, 0.2],
                success=True,
            ),
            benchmark_serving.RequestMetrics(
                prompt_len=10,
                output_len=0,
                latency=0.0,
                success=False,
                error="HTTP 500",
            ),
        ]
        summary = benchmark_serving.compute_metrics(results, benchmark_time=2.0)
        self.assertEqual(summary["completed_requests"], 2)
        self.assertEqual(summary["failed_requests"], 1)
        self.assertAlmostEqual(summary["requests_per_s"], 1.0)
        self.assertAlmostEqual(summary["input_tokens_per_s"], 15.0)
        self.assertAlmostEqual(summary["output_tokens_per_s"], 7.0)
        self.assertAlmostEqual(summary["latency_ms"]["p50"], 1500.0)
        self.assertAlmostEqual(summary["ttft_ms"]["mean"], 300.0)
        self.assertAlmostEqual(summary["tpot_ms"]["mean"], 200.0)
        self.assertAlmostEqual(summary["itl_ms"]["p90"], 200.0)

        empty_summary = benchmark_serving.compute_metrics([], benchmark_time=0.0)
        self.assertEqual(empty_summary["completed_requests"], 0)
        self.assertEqual(empty_summary["failed_requests"], 0)
        self.assertIsNone(empty_summary["ttft_ms"])

        all_failed_summary = benchmark_serving.compute_metrics(
            [benchmark_serving.RequestMetrics(10, 0, 0.0, success=False, error="err")],
            benchmark_time=1.0,
        )
        self.assertEqual(all_failed_summary["completed_requests"], 0)
        self.assertEqual(all_failed_summary["failed_requests"], 1)


class BenchmarkServingAsyncTest(unittest.IsolatedAsyncioTestCase):
    """Async integration tests against local mock HTTP/SSE servers."""

    async def _start_server(self, app: web.Application):
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        return runner, port

    async def test_openai_chat_streaming_metrics(self):
        received_requests = []

        async def handle_chat(request: web.Request) -> web.StreamResponse:
            received_requests.append(
                {
                    "auth": request.headers["Authorization"],
                    "body": await request.json(),
                }
            )
            resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
            await resp.prepare(request)

            # Role-only delta should not trigger TTFT
            await resp.write(
                b'data: {"choices":[{"index":0,"delta":{"role":"assistant"}}]}\n\n'
            )
            await asyncio.sleep(0.02)

            # Split a multi-byte JSON payload across small chunks to test line buffering
            first_token_sse = (
                b'data: {"choices":[{"index":0,"delta":{"reasoning_content":"step1"}}]}\n\n'
            )
            mid = len(first_token_sse) // 2
            await resp.write(first_token_sse[:mid])
            await asyncio.sleep(0.005)
            await resp.write(first_token_sse[mid:])
            await asyncio.sleep(0.02)

            await resp.write(
                b'data: {"choices":[{"index":0,"delta":{"content":"hello"}}]}\n\n'
            )
            await asyncio.sleep(0.02)
            await resp.write(
                b'data: {"choices":[],"usage":{"prompt_tokens":8,"completion_tokens":4}}\n\n'
            )
            await resp.write(b"data: [DONE]\n\n")
            await resp.write_eof()
            return resp

        app = web.Application()
        app.router.add_post("/v1/chat/completions", handle_chat)
        runner, port = await self._start_server(app)
        try:
            api_url = benchmark_serving.build_api_url("openai-chat", "127.0.0.1", port)
            results = await benchmark_serving.benchmark(
                backend="openai-chat",
                api_url=api_url,
                input_requests=[("hi there", 8, 12)],
                best_of=1,
                use_beam_search=False,
                request_rate=float("inf"),
                max_batch_size=4,
                model="test-model",
                api_key="sk-secret",
                stream=True,
                retry_backoff=0.01,
            )
            self.assertEqual(len(results), 1)
            metric = results[0]
            self.assertTrue(metric.success)
            self.assertEqual(metric.output_len, 4)
            self.assertIsNotNone(metric.ttft)
            self.assertGreater(metric.ttft, 0.015)
            self.assertEqual(len(metric.itl), 1)
            self.assertGreater(metric.itl[0], 0.01)
            self.assertEqual(received_requests[0]["auth"], "Bearer sk-secret")
            self.assertEqual(received_requests[0]["body"]["model"], "test-model")
        finally:
            await runner.cleanup()

    async def test_anthropic_messages_streaming_metrics(self):
        received_headers = {}

        async def handle_messages(request: web.Request) -> web.StreamResponse:
            received_headers.update(request.headers)
            resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
            await resp.prepare(request)

            events = [
                ("message_start", {"type": "message_start", "message": {"id": "msg_1"}}),
                (
                    "content_block_start",
                    {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}},
                ),
                (
                    "content_block_delta",
                    {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": ""}},
                ),
                (
                    "content_block_delta",
                    {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "hmm"}},
                ),
                (
                    "content_block_delta",
                    {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "ans"}},
                ),
                (
                    "message_delta",
                    {
                        "type": "message_delta",
                        "delta": {"stop_reason": "end_turn"},
                        "usage": {"output_tokens": 7},
                    },
                ),
                ("message_stop", {"type": "message_stop"}),
            ]
            for idx, (event_name, payload) in enumerate(events):
                frame = f"event: {event_name}\ndata: {json.dumps(payload)}\n\n".encode("utf-8")
                await resp.write(frame)
                if idx < len(events) - 1:
                    await asyncio.sleep(0.025)

            await resp.write_eof()
            return resp

        app = web.Application()
        app.router.add_post("/v1/messages", handle_messages)
        runner, port = await self._start_server(app)
        try:
            api_url = benchmark_serving.build_api_url("anthropic-messages", "127.0.0.1", port)
            results = await benchmark_serving.benchmark(
                backend="anthropic-messages",
                api_url=api_url,
                input_requests=[("solve puzzle", 10, 64)],
                best_of=1,
                use_beam_search=False,
                request_rate=float("inf"),
                max_batch_size=2,
                model="claude-test",
                api_key="ak-secret",
                stream=True,
                thinking_budget=32,
                retry_backoff=0.01,
            )
            self.assertEqual(len(results), 1)
            metric = results[0]
            self.assertTrue(metric.success)
            self.assertEqual(metric.output_len, 7)
            self.assertIsNotNone(metric.ttft)
            # Empty text_delta must be ignored; thinking_delta + non-empty text_delta => 1 ITL interval
            self.assertEqual(len(metric.itl), 1)
            self.assertGreater(metric.ttft, 0.03)
            self.assertLess(metric.ttft, metric.latency)
            self.assertEqual(received_headers["anthropic-version"], "2023-06-01")
            self.assertEqual(received_headers["x-api-key"], "ak-secret")
        finally:
            await runner.cleanup()

    async def test_non_streaming_legacy_rtp_llm_and_retry_recovery(self):
        attempts = {"count": 0}

        async def handle_legacy(request: web.Request) -> web.Response:
            attempts["count"] += 1
            if attempts["count"] == 1:
                return web.Response(status=503, text="Service Unavailable")
            return web.json_response({"response": ["ok"], "finished": True})

        async def handle_always_fail(request: web.Request) -> web.Response:
            return web.Response(status=500, text="Internal Server Error")

        app = web.Application()
        app.router.add_post("/", handle_legacy)
        app.router.add_post("/fail", handle_always_fail)
        runner, port = await self._start_server(app)
        try:
            benchmark_serving.REQUEST_LATENCY.clear()
            api_url = benchmark_serving.build_api_url("rtp-llm", "127.0.0.1", port)
            recovered = await benchmark_serving.benchmark(
                backend="rtp-llm",
                api_url=api_url,
                input_requests=[("hello world", 6, 10)],
                best_of=1,
                use_beam_search=False,
                request_rate=float("inf"),
                max_batch_size=1,
                max_retries=2,
                retry_backoff=0.01,
            )
            self.assertEqual(attempts["count"], 2)
            self.assertTrue(recovered[0].success)
            self.assertEqual(recovered[0].output_len, 10)
            self.assertEqual(len(benchmark_serving.REQUEST_LATENCY), 1)

            fail_url = benchmark_serving.build_api_url(
                "rtp-llm", "127.0.0.1", port, endpoint="/fail"
            )
            failed = await benchmark_serving.benchmark(
                backend="rtp-llm",
                api_url=fail_url,
                input_requests=[("hello world", 6, 10)],
                best_of=1,
                use_beam_search=False,
                request_rate=float("inf"),
                max_batch_size=1,
                max_retries=1,
                retry_backoff=0.01,
            )
            self.assertFalse(failed[0].success)
            self.assertIn("HTTP 500", failed[0].error)
        finally:
            await runner.cleanup()

    def test_main_writes_save_result_json(self):
        async def handle_openai(request: web.Request) -> web.Response:
            return web.json_response(
                {
                    "id": "chatcmpl-1",
                    "choices": [{"message": {"role": "assistant", "content": "ok"}}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 3},
                }
            )

        async def run_test():
            app = web.Application()
            app.router.add_post("/v1/chat/completions", handle_openai)
            runner, port = await self._start_server(app)
            try:
                with tempfile.TemporaryDirectory() as tmpdir:
                    dataset_path = os.path.join(tmpdir, "dataset.json")
                    result_path = os.path.join(tmpdir, "result.json")
                    with open(dataset_path, "w", encoding="utf-8") as f:
                        json.dump(
                            [
                                {
                                    "conversations": [
                                        {"from": "human", "value": "one two three four"},
                                        {"from": "gpt", "value": "five six seven eight"},
                                    ]
                                }
                            ],
                            f,
                        )
                    fake_transformers = SimpleNamespace(
                        AutoTokenizer=SimpleNamespace(
                            from_pretrained=lambda *a, **kw: _FakeTokenizer()
                        )
                    )
                    args = benchmark_serving.build_arg_parser().parse_args(
                        [
                            "--backend",
                            "openai-chat",
                            "--host",
                            "127.0.0.1",
                            "--port",
                            str(port),
                            "--dataset",
                            dataset_path,
                            "--tokenizer",
                            "fake-tok",
                            "--num-prompts",
                            "1",
                            "--save-result",
                            result_path,
                        ]
                    )
                    with patch.dict(sys.modules, {"transformers": fake_transformers}):
                        await asyncio.to_thread(benchmark_serving.main, args)
                    with open(result_path, encoding="utf-8") as f:
                        saved = json.load(f)
                    self.assertEqual(saved["completed_requests"], 1)
                    self.assertEqual(saved["failed_requests"], 0)
            finally:
                await runner.cleanup()

        asyncio.run(run_test())

    async def test_trailing_sse_line_without_newline_and_invalid_request_rate(self):
        async def handle_no_trailing_newline(request: web.Request) -> web.StreamResponse:
            resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
            await resp.prepare(request)
            await resp.write(
                b'data: {"choices":[{"index":0,"delta":{"content":"hi"}}]}\n\n'
            )
            # Final usage line intentionally omits trailing newline
            await resp.write(
                b'data: {"choices":[],"usage":{"prompt_tokens":3,"completion_tokens":9}}'
            )
            await resp.write_eof()
            return resp

        app = web.Application()
        app.router.add_post("/v1/chat/completions", handle_no_trailing_newline)
        runner, port = await self._start_server(app)
        try:
            api_url = benchmark_serving.build_api_url("openai-chat", "127.0.0.1", port)
            results = await benchmark_serving.benchmark(
                backend="openai-chat",
                api_url=api_url,
                input_requests=[("hi", 3, 5)],
                best_of=1,
                use_beam_search=False,
                request_rate=float("inf"),
                max_batch_size=1,
                stream=True,
                retry_backoff=0.01,
            )
            self.assertTrue(results[0].success)
            self.assertIsNotNone(results[0].ttft)
            self.assertEqual(results[0].output_len, 9)

            with self.assertRaises(ValueError):
                async for _ in benchmark_serving.get_request([("hi", 3, 5)], 0.0):
                    pass
        finally:
            await runner.cleanup()

    async def test_semaphore_wait_excluded_from_latency_and_ttft(self):
        async def handle_chat(request: web.Request) -> web.StreamResponse:
            body = await request.json()
            prompt = body["messages"][0]["content"]
            if prompt == "req1":
                await asyncio.sleep(0.15)
            resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
            await resp.prepare(request)
            await resp.write(
                b'data: {"choices":[{"index":0,"delta":{"content":"ok"}}]}\n\n'
            )
            await resp.write(b"data: [DONE]\n\n")
            await resp.write_eof()
            return resp

        app = web.Application()
        app.router.add_post("/v1/chat/completions", handle_chat)
        runner, port = await self._start_server(app)
        try:
            api_url = benchmark_serving.build_api_url("openai-chat", "127.0.0.1", port)
            results = await benchmark_serving.benchmark(
                backend="openai-chat",
                api_url=api_url,
                input_requests=[("req1", 4, 4), ("req2", 4, 4)],
                best_of=1,
                use_beam_search=False,
                request_rate=float("inf"),
                max_batch_size=1,
                stream=True,
                retry_backoff=0.01,
            )
            self.assertEqual(len(results), 2)
            self.assertTrue(results[0].success)
            self.assertTrue(results[1].success)
            self.assertGreater(results[0].ttft, 0.10)
            self.assertLess(results[1].ttft, 0.08)
            self.assertLess(results[1].latency, 0.08)
        finally:
            await runner.cleanup()


if __name__ == "__main__":
    unittest.main()
