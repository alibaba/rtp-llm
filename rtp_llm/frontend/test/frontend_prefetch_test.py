import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi.testclient import TestClient

from rtp_llm.cpp.model_rpc.model_rpc_client import ModelRpcClient
from rtp_llm.cpp.model_rpc.proto.model_rpc_service_pb2 import (
    PrefetchCacheRequestPB,
    PrefetchCacheResponsePB,
    PrefetchCacheStatusPB,
)
from rtp_llm.frontend.frontend_app import FrontendApp
from rtp_llm.frontend.frontend_server import FrontendServer
from rtp_llm.frontend.frontend_worker import FrontendWorker
from rtp_llm.frontend.shutdown_manager import FrontendShutdownManager
from rtp_llm.server.backend_rpc_server_visitor import BackendRPCServerVisitor


class _FakePipeline:
    def encode(self, prompt: str):
        return [100 + i for i, _ch in enumerate(prompt.split())]


class _FakeOpenAIEndpoint:
    def __init__(self):
        self.render_calls = []

    async def render_chat_async(self, chat_request):
        self.render_calls.append(chat_request)
        return SimpleNamespace(input_ids=[7, 8, 9, 10])


class _FakeController:
    max_concurrency = 4


class FrontendPrefetchEndpointTest(unittest.TestCase):
    def _make_app_and_mocks(self):
        server = FrontendServer.__new__(FrontendServer)
        server._global_controller = _FakeController()
        server.is_embedding = False
        server._openai_endpoint = _FakeOpenAIEndpoint()

        visitor = MagicMock()
        visitor.prefetch_cache = AsyncMock(
            return_value={
                "status": "ok",
                "matched_blocks": 2,
                "loading_blocks": 1,
                "total_blocks": 4,
                "applied_ttl_ms": 3000,
                "results": [
                    {
                        "address": "127.0.0.1:9001",
                        "status": "ok",
                        "matched_blocks": 2,
                        "loading_blocks": 1,
                        "total_blocks": 4,
                        "applied_ttl_ms": 3000,
                    }
                ],
            }
        )

        worker = FrontendWorker.__new__(FrontendWorker)
        worker.pipeline = _FakePipeline()
        worker.backend_rpc_server_visitor = visitor
        server._frontend_worker = worker

        shutdown_mgr = FrontendShutdownManager()
        app_owner = FrontendApp.__new__(FrontendApp)
        app_owner.frontend_server = server
        app_owner.shutdown_manager = shutdown_mgr
        app_owner.grpc_client = None
        app_owner.py_env_configs = SimpleNamespace(
            server_config=SimpleNamespace(
                allocator_dump_http_port=0,
                allocator_dump_http_token=None,
                allocator_dump_cooldown_seconds=0,
            ),
            profiling_debug_logging_config=SimpleNamespace(
                debug_load_server=False,
            ),
        )
        app_owner.server_config = SimpleNamespace(frontend_server_id=0)
        app_owner.separated_frontend = False
        app_owner._pre_stop_lock = __import__("threading").RLock()
        app_owner._pre_stop_timer = None
        app_owner._shutdown_requested = False

        app = app_owner.create_app()
        return TestClient(app), worker, server._openai_endpoint, visitor, shutdown_mgr

    def test_prefetch_with_token_ids_and_large_payload(self):
        client, _worker, _endpoint, visitor, _shutdown = self._make_app_and_mocks()
        token_ids = list(range(2048))
        resp = client.post(
            "/v1/cache/prefetch",
            json={
                "token_ids": token_ids,
                "ttl_ms": 3000,
                "request_id": 42,
                "lora_id": "lora-x",
                "timeout_ms": 1500,
            },
        )
        self.assertEqual(resp.status_code, 202, resp.text)
        body = resp.json()
        self.assertEqual(body["status"], "ok")
        self.assertEqual(body["matched_blocks"], 2)
        self.assertEqual(body["loading_blocks"], 1)
        self.assertEqual(body["total_blocks"], 4)
        self.assertEqual(body["token_count"], 2048)
        self.assertEqual(body["applied_ttl_ms"], 3000)

        visitor.prefetch_cache.assert_awaited_once_with(
            token_ids=token_ids,
            ttl_ms=3000,
            request_id=42,
            lora_id="lora-x",
            timeout_s=1.5,
        )

    def test_prefetch_with_prompt_and_messages_preserves_render_chat_async(self):
        client, _worker, endpoint, visitor, _shutdown = self._make_app_and_mocks()

        resp_prompt = client.post(
            "/v1/cache/prefetch",
            json={"prompt": "alpha beta gamma"},
        )
        self.assertEqual(resp_prompt.status_code, 202, resp_prompt.text)
        self.assertEqual(resp_prompt.json()["token_count"], 3)
        self.assertEqual(
            visitor.prefetch_cache.await_args_list[0].kwargs["token_ids"],
            [100, 101, 102],
        )

        resp_messages = client.post(
            "/v1/cache/prefetch",
            json={
                "messages": [{"role": "user", "content": "hi"}],
                "model": "qwen-test",
                "ttl_ms": 2500,
            },
        )
        self.assertEqual(resp_messages.status_code, 202, resp_messages.text)
        self.assertEqual(resp_messages.json()["token_count"], 4)
        self.assertEqual(len(endpoint.render_calls), 1)
        self.assertEqual(endpoint.render_calls[0].model, "qwen-test")
        self.assertEqual(
            visitor.prefetch_cache.await_args_list[1].kwargs["token_ids"],
            [7, 8, 9, 10],
        )

    def test_prefetch_validation_timeout_and_draining(self):
        client, _worker, _endpoint, visitor, shutdown_mgr = self._make_app_and_mocks()

        for bad_payload in (
            {},
            {"prompt": "hi", "token_ids": [1, 2]},
            {"token_ids": [1, 2], "ttl_ms": -1},
            {"token_ids": [1, 2], "ttl_ms": True},
            {"token_ids": [1, "bad"]},
            {"token_ids": [1, 2], "timeout_ms": 0},
        ):
            r = client.post("/v1/cache/prefetch", json=bad_payload)
            self.assertEqual(r.status_code, 400, f"payload={bad_payload} body={r.text}")

        visitor.prefetch_cache = AsyncMock(
            return_value={
                "status": "timeout",
                "error": "deadline exceeded",
                "matched_blocks": 0,
                "loading_blocks": 0,
                "total_blocks": 0,
                "applied_ttl_ms": 0,
            }
        )
        r_timeout = client.post("/v1/cache/prefetch", json={"token_ids": [1, 2]})
        self.assertEqual(r_timeout.status_code, 504)

        shutdown_mgr.start_draining("test")
        r_drain = client.post("/v1/cache/prefetch", json={"token_ids": [1, 2]})
        self.assertEqual(r_drain.status_code, 503)

    def test_prefetch_end_to_end_through_visitor_and_model_rpc_client(self):
        client, worker, _endpoint, _mock_visitor, _shutdown = self._make_app_and_mocks()

        visitor = BackendRPCServerVisitor.__new__(BackendRPCServerVisitor)
        visitor.host_service = SimpleNamespace(service_available=False)
        rpc_client = ModelRpcClient.__new__(ModelRpcClient)
        rpc_client._addresses = ["127.0.0.1:9009"]
        fake_pool = MagicMock()
        fake_pool.get = AsyncMock(return_value=MagicMock())
        rpc_client._channel_pool = fake_pool
        visitor.model_rpc_client = rpc_client
        worker.backend_rpc_server_visitor = visitor

        captured = []

        class _Stub:
            def __init__(self, _ch):
                pass

            async def PrefetchCache(self, req: PrefetchCacheRequestPB, timeout: float):
                captured.append((req, timeout))
                return PrefetchCacheResponsePB(
                    status=PrefetchCacheStatusPB.PREFETCH_STATUS_OK,
                    matched_blocks=8,
                    loading_blocks=0,
                    total_blocks=16,
                    applied_ttl_ms=req.ttl_ms,
                )

        with patch(
            "rtp_llm.cpp.model_rpc.model_rpc_client.RpcServiceStub",
            side_effect=_Stub,
        ):
            resp = client.post(
                "/v1/cache/prefetch",
                json={"token_ids": list(range(2048)), "ttl_ms": 4000},
            )
        self.assertEqual(resp.status_code, 202, resp.text)
        body = resp.json()
        self.assertEqual(body["matched_blocks"], 8)
        self.assertEqual(body["total_blocks"], 16)
        self.assertEqual(len(captured), 1)
        req_pb, _timeout = captured[0]
        self.assertEqual(len(req_pb.token_ids), 0)
        self.assertEqual(len(req_pb.token_ids_bytes), 2048 * 4)


if __name__ == "__main__":
    unittest.main()
