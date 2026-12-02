import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import torch
from fastapi.testclient import TestClient

from rtp_llm.config.generate_config import ThinkingMode
from rtp_llm.frontend.frontend_app import FrontendApp
from rtp_llm.frontend.frontend_server import FrontendServer
from rtp_llm.frontend.frontend_worker import FrontendWorker
from rtp_llm.frontend.shutdown_manager import FrontendShutdownManager
from rtp_llm.utils.base_model_datatypes import (
    AuxInfo,
    GenerateOutput,
    GenerateOutputs,
    GenerateResponse,
)


def output_chunk(ids, text, *, input_len, offset=0, finish=False):
    count = len(ids) - offset
    output = GenerateOutput(
        output_ids=torch.tensor([ids], dtype=torch.int32),
        finished=finish,
        aux_info=AuxInfo(input_len=input_len, output_len=count),
        token_logprobs=torch.full((count,), -0.25) if count else None,
        top_logprob_token_ids=(
            torch.tensor([[7, 1, 2, 3, 4]] * count, dtype=torch.int32)
            if count
            else None
        ),
        top_logprobs=(
            torch.tensor([[-0.25, -1.25, -2.25, -3.25, -4.25]] * count)
            if count
            else None
        ),
        logprobs_offset=offset,
        logprobs_count=count,
    )
    return GenerateResponse(
        generate_outputs=GenerateOutputs(generate_outputs=[output]),
        generate_texts=[text],
    )


class FakePipeline:
    def __init__(self):
        self.tokenizer = SimpleNamespace(decode=lambda ids: "".join(map(str, ids)))
        self.backend_rpc_server_visitor = SimpleNamespace(max_seq_len=8192)
        self.input_len = 12
        self.finish_reason = None
        self.stream_closed = False
        self.incomplete = False
        self.calls = []

    async def pipeline_async(self, **kwargs):
        self.calls.append(kwargs)
        try:
            config = kwargs["generate_config"]
            if config.is_streaming:
                yield output_chunk([8, 7], "87", input_len=self.input_len, offset=1)
                if self.incomplete:
                    return
                output = output_chunk([], "", input_len=self.input_len, finish=True)
                terminal = output.generate_outputs.generate_outputs[0]
                terminal.aux_info.output_len = 2
            else:
                output = output_chunk([7], "7", input_len=self.input_len, finish=True)
                terminal = output.generate_outputs.generate_outputs[0]
            terminal.finish_reason = self.finish_reason
            yield output
        finally:
            self.stream_closed = True


class TextCompletionTest(unittest.TestCase):
    def setUp(self):
        self.pipeline = FakePipeline()
        worker = FrontendWorker.__new__(FrontendWorker)
        worker.pipeline = self.pipeline
        worker.generate_env_config = object()

        self.server = FrontendServer.__new__(FrontendServer)
        self.server.is_embedding = False
        self.server._frontend_worker = worker
        self.server._openai_endpoint = SimpleNamespace(model_name="served-model")
        self.server._global_controller = Mock(
            max_concurrency=4, increment=Mock(return_value=21)
        )
        self.server._request_id_for_slot = lambda sequence: sequence
        self.server._access_logger = Mock()
        self.server._request_metrics = Mock(enabled=False)
        self.server.rank_id = self.server.server_id = "0"
        self.server._metric_sources = set()

        app_owner = FrontendApp.__new__(FrontendApp)
        app_owner.frontend_server = self.server
        app_owner.shutdown_manager = FrontendShutdownManager()
        app_owner.separated_frontend = True
        app_owner.server_config = SimpleNamespace(http_port=0)
        app_owner.grpc_client = None
        self.client = TestClient(app_owner.create_app())
        self.request = {
            "model": "alias",
            "prompt": "  literal <raw> input\n",
            "max_tokens": 2,
            "temperature": 0,
            "logprobs": 5,
        }

    def test_streams_engine_logprobs_and_empty_terminal_chunk(self):
        response = self.client.post(
            "/v1/completions", json={**self.request, "stream": True}
        )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertTrue(response.headers["content-type"].startswith("text/event-stream"))
        events = [line[6:] for line in response.text.splitlines() if line]
        first, last = map(json.loads, events[:-1])
        self.assertEqual(events[-1], "[DONE]")
        self.assertEqual(first["id"], last["id"])
        self.assertEqual(first["created"], last["created"])
        self.assertEqual(first["model"], "served-model")

        choice = first["choices"][0]
        self.assertEqual(choice["text"], "87")
        self.assertEqual(choice["logprobs"]["tokens"], ["7"])
        self.assertEqual(choice["logprobs"]["token_logprobs"], [-0.25])
        self.assertEqual(choice["logprobs"]["text_offset"], [1])
        self.assertEqual(
            choice["logprobs"]["top_logprobs"],
            [{"7": -0.25, "1": -1.25, "2": -2.25, "3": -3.25, "4": -4.25}],
        )
        terminal = last["choices"][0]
        self.assertEqual(terminal["finish_reason"], "length")
        self.assertEqual(terminal["text"], "")
        self.assertIsNone(terminal.get("logprobs"))

        (call,) = self.pipeline.calls
        self.assertEqual(call["prompt"], self.request["prompt"])
        config = call["generate_config"]
        self.assertFalse(config.do_sample)
        self.assertEqual(config.temperature, 1.0)
        self.assertEqual(config.thinking_mode, ThinkingMode.DISABLED)
        self.assertTrue(config.return_logprobs)
        self.assertEqual(config.top_logprobs, 5)
        self.assertTrue(self.pipeline.stream_closed)
        self.server._global_controller.decrement.assert_called_once()

    def test_nonstream_returns_usage_and_legacy_logprob_shape(self):
        response = self.client.post("/v1/completions", json=self.request)
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertEqual(body["object"], "text_completion")
        self.assertEqual(
            body["usage"],
            {"prompt_tokens": 12, "completion_tokens": 1, "total_tokens": 13},
        )
        choice = body["choices"][0]
        self.assertEqual(choice["text"], "7")
        self.assertEqual(choice["finish_reason"], "stop")
        self.assertEqual(choice["logprobs"]["token_logprobs"], [-0.25])
        self.assertEqual(choice["logprobs"]["text_offset"], [0])
        self.assertTrue(self.pipeline.stream_closed)
        self.server._global_controller.decrement.assert_called_once()

    def test_model_context_limit_finishes_with_length(self):
        for stream, input_len, completion_len in ((True, 8190, 2), (False, 8191, 1)):
            with self.subTest(stream=stream):
                self.pipeline.input_len = input_len
                response = self.client.post(
                    "/v1/completions",
                    json={**self.request, "stream": stream, "max_tokens": 8},
                )
                self.assertEqual(response.status_code, 200, response.text)
                if stream:
                    events = [line[6:] for line in response.text.splitlines() if line]
                    self.assertEqual(events[-1], "[DONE]")
                    body = json.loads(events[-2])
                else:
                    body = response.json()
                    self.assertEqual(body["usage"]["total_tokens"], 8192)
                    self.assertEqual(body["usage"]["completion_tokens"], completion_len)
                self.assertEqual(body["choices"][0]["finish_reason"], "length")

    def test_backend_reason_takes_priority_over_token_count(self):
        for reason, input_len in (("length", 8187), ("stop", 8191)):
            with self.subTest(reason=reason):
                self.pipeline.finish_reason = reason
                self.pipeline.input_len = input_len
                response = self.client.post(
                    "/v1/completions", json={**self.request, "max_tokens": 8}
                )
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(
                    response.json()["choices"][0]["finish_reason"], reason
                )

    def test_incomplete_stream_reports_error_and_releases_slot(self):
        self.pipeline.incomplete = True
        response = self.client.post(
            "/v1/completions", json={**self.request, "stream": True}
        )
        self.assertEqual(response.status_code, 200, response.text)
        events = [line[6:] for line in response.text.splitlines() if line]
        self.assertEqual(len(events), 2)
        self.assertIn("choices", json.loads(events[0]))
        self.assertIn("error_code", json.loads(events[1]))
        self.assertNotIn("[DONE]", events)
        self.assertTrue(self.pipeline.stream_closed)
        self.server._global_controller.decrement.assert_called_once()

    def test_zero_logprobs_returns_selected_token_score_only(self):
        response = self.client.post(
            "/v1/completions", json={**self.request, "logprobs": 0}
        )
        self.assertEqual(response.status_code, 200, response.text)
        payload = response.json()["choices"][0]["logprobs"]
        self.assertEqual(payload["tokens"], ["7"])
        self.assertEqual(payload["token_logprobs"], [-0.25])
        self.assertEqual(payload["top_logprobs"], [{}])

    def test_validates_unsupported_or_invalid_request_fields_first(self):
        for changes in (
            {"prompt": []},
            {"prompt": ""},
            {"logprobs": True},
            {"logprobs": 6},
            {"max_tokens": 0},
            {"n": 2},
        ):
            with self.subTest(changes=changes):
                response = self.client.post(
                    "/v1/completions", json={**self.request, **changes}
                )
                self.assertEqual(response.status_code, 422, response.text)
        self.assertFalse(self.pipeline.calls)
        self.server._global_controller.increment.assert_not_called()


if __name__ == "__main__":
    unittest.main()
