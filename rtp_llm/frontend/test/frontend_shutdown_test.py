import asyncio
import signal
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, create_autospec, patch

from fastapi.responses import ORJSONResponse, StreamingResponse
from fastapi.testclient import TestClient
from uvicorn import Config, Server

from rtp_llm.embedding.embedding_endpoint import EmbeddingEndpoint
from rtp_llm.frontend.frontend_app import (
    FrontendApp,
    GracefulShutdownServer,
    _AllocatorDumpRequestGuard,
    _pre_stop_drain_seconds,
)
from rtp_llm.frontend.frontend_server import FrontendServer
from rtp_llm.frontend.shutdown_manager import FrontendShutdownManager
from rtp_llm.utils.grpc_client_wrapper import GrpcClientWrapper


class FakeController:
    max_concurrency = 4


class FakeFrontendServer:
    def __init__(self, is_embedding=False):
        self._global_controller = FakeController()
        self.is_embedding = is_embedding
        self.close_called = False

    def check_health(self):
        return True

    async def inference(self, req, raw_request):
        async def gen():
            yield b"data:first\r\n\r\n"
            await asyncio.sleep(0)
            yield b"data:second\r\n\r\n"

        return StreamingResponse(gen(), media_type="text/event-stream")

    async def chat_completion(self, request, raw_request):
        return ORJSONResponse({"ok": True})

    async def chat_render(self, request, raw_request):
        return ORJSONResponse({"ok": True})

    async def embedding(self, request, raw_request):
        return ORJSONResponse({"ok": True})

    async def close(self):
        self.close_called = True


class HangingFrontendServer(FakeFrontendServer):
    async def close(self):
        await asyncio.Event().wait()


class FakeGrpcClient:
    def __init__(self, response=None):
        self.calls = []
        self.response = response or {"status": "ok"}

    async def post_request(self, endpoint, payload):
        self.calls.append((endpoint, payload))
        return self.response


class FrontendShutdownManagerTest(unittest.TestCase):
    _DUMP_TOKEN = "unit-test-dump-secret"
    _DUMP_HEADER = "X-Test-Allocator-Dump-Token"

    def setUp(self):
        self._log_path = tempfile.TemporaryDirectory()
        self._log_path_patch = patch.dict(
            "os.environ", {"LOG_PATH": self._log_path.name}
        )
        self._log_path_patch.start()

    def tearDown(self):
        self._log_path_patch.stop()
        self._log_path.cleanup()

    def wait_until(self, predicate, timeout=1.0):
        deadline = time.time() + timeout
        while time.time() < deadline:
            if predicate():
                return True
            time.sleep(0.01)
        return predicate()

    def allocator_dump_config(self, cooldown: float = 0) -> SimpleNamespace:
        return SimpleNamespace(
            http_port=0,
            enable_torch_allocator_dump=True,
            torch_allocator_dump_auth_token=self._DUMP_TOKEN,
            torch_allocator_dump_auth_header=self._DUMP_HEADER,
            torch_allocator_dump_cooldown_seconds=cooldown,
        )

    def dump_headers(self):
        return {self._DUMP_HEADER: self._DUMP_TOKEN}

    def test_start_profile_uses_embedding_rpc(self):
        endpoint = EmbeddingEndpoint.__new__(EmbeddingEndpoint)
        endpoint.address = "localhost:8087"
        endpoint._channel_pool = SimpleNamespace(get=AsyncMock())
        start = AsyncMock()
        with patch(
            "rtp_llm.embedding.embedding_endpoint.pb2_grpc.EmbeddingRpcServiceStub",
            return_value=SimpleNamespace(StartProfile=start),
        ):
            result = asyncio.run(
                endpoint.start_profile(
                    {
                        "trace_name": "embedding",
                        "start_step": 2,
                        "num_steps": 4,
                        "all_tp": True,
                    }
                )
            )
            self.assertEqual(result, {"status": "ok"})
            request = start.await_args.args[0]
            self.assertEqual(
                (request.trace_name, request.start_step, request.num_steps),
                ("embedding", 2, 4),
            )
            self.assertTrue(request.enable_all_rank)
            endpoint._channel_pool.get.assert_awaited_with(endpoint.address)
            for field in ("enable_all_rank", "all_tp"):
                for value, expected in (
                    (False, False),
                    ("false", False),
                    ("0", False),
                    ("true", True),
                    ("1", True),
                ):
                    with self.subTest(field=field, value=value):
                        result = asyncio.run(endpoint.start_profile({field: value}))
                        self.assertEqual(result, {"status": "ok"})
                        self.assertEqual(
                            start.await_args.args[0].enable_all_rank, expected
                        )
            asyncio.run(
                endpoint.start_profile({"enable_all_rank": "false", "all_tp": True})
            )
            self.assertFalse(start.await_args.args[0].enable_all_rank)
            start.side_effect = RuntimeError("backend unavailable")
            self.assertIn(
                "backend unavailable", asyncio.run(endpoint.start_profile({}))["error"]
            )

    def test_start_profile_routes_to_embedding_backend(self):
        owner = FrontendApp.__new__(FrontendApp)
        owner.frontend_server = FakeFrontendServer(is_embedding=True)
        endpoint = SimpleNamespace(
            start_profile=AsyncMock(return_value={"status": "ok"})
        )
        owner.frontend_server._embedding_endpoint = endpoint
        owner.shutdown_manager = FrontendShutdownManager()
        owner.separated_frontend = True
        owner.server_config = SimpleNamespace(http_port=0)
        owner.grpc_client = FakeGrpcClient()
        client = TestClient(owner.create_app())
        payload = {"trace_name": "embedding", "start_step": 2, "num_steps": 4}
        for route in ("/start_profile", "/rtp_llm/start_profile"):
            response = client.post(route, json=payload)
            self.assertEqual(response.json(), {"status": "ok"})
            endpoint.start_profile.assert_awaited_with(payload)
        self.assertEqual(owner.grpc_client.calls, [])

    def test_health_check_routes_to_embedding_backend(self):
        owner = FrontendApp.__new__(FrontendApp)
        owner.frontend_server = FakeFrontendServer(is_embedding=True)
        endpoint = SimpleNamespace(health_check=AsyncMock(return_value=True))
        owner.frontend_server._embedding_endpoint = endpoint
        owner.shutdown_manager = FrontendShutdownManager()
        owner.separated_frontend = False
        owner.server_config = SimpleNamespace(http_port=0)
        owner.grpc_client = FakeGrpcClient()
        client = TestClient(owner.create_app())

        response = client.post("/health_check")
        self.assertEqual(response.status_code, 200)
        endpoint.health_check.assert_awaited()
        # embedding 分支命中时不再走 grpc_client 的 health_check
        self.assertEqual(owner.grpc_client.calls, [])

        endpoint.health_check = AsyncMock(return_value=False)
        response = client.post("/health_check")
        self.assertEqual(response.status_code, 400)

    def test_draining_rejects_new_business_and_marks_health_unavailable(self):
        app_owner = FrontendApp.__new__(FrontendApp)
        app_owner.frontend_server = FakeFrontendServer()
        app_owner.shutdown_manager = FrontendShutdownManager()
        app_owner.separated_frontend = True
        app_owner.server_config = SimpleNamespace(http_port=0)
        app_owner.grpc_client = None

        app = app_owner.create_app()
        client = TestClient(app)
        self.assertEqual(client.get("/health").status_code, 200)

        app_owner.shutdown_manager.start_draining("unit test")

        self.assertEqual(client.get("/liveness").status_code, 200)
        self.assertEqual(client.get("/health").status_code, 503)
        response = client.post("/", json={"prompt": "hello"})
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.headers.get("retry-after"), "1")
        chat_response = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "hello"}]},
        )
        self.assertEqual(chat_response.status_code, 503)
        self.assertEqual(chat_response.headers.get("retry-after"), "1")

        embedding_app_owner = FrontendApp.__new__(FrontendApp)
        embedding_app_owner.frontend_server = FakeFrontendServer(is_embedding=True)
        embedding_app_owner.shutdown_manager = FrontendShutdownManager()
        embedding_app_owner.separated_frontend = True
        embedding_app_owner.server_config = SimpleNamespace(http_port=0)
        embedding_app_owner.grpc_client = None
        embedding_app = embedding_app_owner.create_app()
        embedding_client = TestClient(embedding_app)
        embedding_app_owner.shutdown_manager.start_draining("unit test")
        embedding_response = embedding_client.post("/v1/embeddings", json={})
        self.assertEqual(embedding_response.status_code, 503)
        self.assertEqual(embedding_response.headers.get("retry-after"), "1")

    def test_ready_callback_runs_from_asgi_startup(self):
        """Readiness callbacks must not be placed after blocking server.run."""
        ready = []
        app_owner = FrontendApp.__new__(FrontendApp)
        app_owner.frontend_server = FakeFrontendServer()
        app_owner.shutdown_manager = FrontendShutdownManager()
        app_owner.separated_frontend = True
        app_owner.server_config = SimpleNamespace(http_port=0)
        app_owner.grpc_client = None
        app_owner._on_ready = lambda: ready.append("ready")

        with TestClient(app_owner.create_app()):
            self.assertEqual(ready, ["ready"])

    def test_prebind_callback_gates_tracing_and_http_bind(self):
        events = []
        app_owner = FrontendApp.__new__(FrontendApp)
        app_owner.frontend_server = FakeFrontendServer()
        app_owner.frontend_server.start = Mock(
            side_effect=lambda: events.append("frontend_start")
        )
        app_owner.shutdown_manager = FrontendShutdownManager()
        app_owner.separated_frontend = True
        app_owner.server_config = SimpleNamespace(
            ip="127.0.0.1",
            server_port=18080,
            frontend_server_id=0,
            rank_id=0,
            timeout_keep_alive=5,
            shutdown_timeout=10,
            frontend_pre_stop_drain_seconds=0,
            pre_stop_drain_headroom_seconds=0,
        )
        app_owner.grpc_client = None
        app_owner.create_app = Mock(
            side_effect=lambda: events.append("create_app") or object()
        )

        sock = Mock()
        sock.fileno.return_value = 42
        sock.bind.side_effect = lambda *_args: events.append("bind")
        socket_factory = Mock(
            side_effect=lambda *_args, **_kwargs: events.append("socket") or sock
        )
        server = Mock()
        prebind = lambda: events.append("prebind")

        def init_grpc_client(owner):
            events.append("init_grpc")
            owner._grpc_client = FakeGrpcClient()

        with (
            patch(
                "rtp_llm.frontend.frontend_app.init_telemetry",
                side_effect=lambda *_args: events.append("tracing"),
            ) as init_tracing,
            patch("rtp_llm.frontend.frontend_app.socket.socket", socket_factory),
            patch("rtp_llm.frontend.frontend_app.Config"),
            patch(
                "rtp_llm.frontend.frontend_app.GracefulShutdownServer",
                return_value=server,
            ),
            patch(
                "rtp_llm.frontend.frontend_app.get_uvicorn_logging_config",
                return_value={},
            ),
            patch("rtp_llm.frontend.frontend_app.gc.collect"),
            patch("rtp_llm.frontend.frontend_app.gc.freeze"),
            patch.object(
                FrontendApp,
                "_init_grpc_client",
                autospec=True,
                side_effect=init_grpc_client,
            ) as init_grpc,
        ):
            with self.assertRaisesRegex(RuntimeError, "SCR restore failed"):
                app_owner.start(
                    on_prebind=Mock(side_effect=RuntimeError("SCR restore failed"))
                )
            socket_factory.assert_not_called()
            init_grpc.assert_not_called()
            app_owner.frontend_server.start.assert_not_called()
            app_owner.create_app.assert_not_called()
            init_tracing.assert_not_called()
            server.run.assert_not_called()
            events.clear()

            app_owner.start(on_prebind=prebind)

        # Backend addresses are resolved only after the SCR prebind barrier.
        self.assertEqual(
            events,
            [
                "prebind",
                "init_grpc",
                "frontend_start",
                "create_app",
                "tracing",
                "socket",
                "bind",
            ],
        )
        init_tracing.assert_called_once_with("frontend", 0)
        socket_factory.assert_called_once()
        server.run.assert_called_once_with()

    def test_pre_stop_unavailable_rejects_new_business(self):
        app_owner = FrontendApp.__new__(FrontendApp)
        app_owner.frontend_server = FakeFrontendServer()
        app_owner.shutdown_manager = FrontendShutdownManager()
        app_owner.separated_frontend = True
        app_owner.server_config = SimpleNamespace(http_port=0)
        app_owner.grpc_client = None

        app = app_owner.create_app()
        client = TestClient(app)
        app_owner.shutdown_manager.start_unavailable("unit test")

        self.assertEqual(client.get("/liveness").status_code, 200)
        self.assertEqual(client.get("/health").status_code, 503)
        chat_response = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "hello"}]},
        )
        self.assertEqual(chat_response.status_code, 503)
        self.assertEqual(chat_response.headers.get("retry-after"), "1")

    def test_draining_rejects_admin_backend_requests(self):
        app_owner = FrontendApp.__new__(FrontendApp)
        app_owner.frontend_server = FakeFrontendServer()
        app_owner.shutdown_manager = FrontendShutdownManager()
        app_owner.separated_frontend = True
        app_owner.server_config = SimpleNamespace(http_port=0)
        app_owner.grpc_client = FakeGrpcClient()

        app = app_owner.create_app()
        client = TestClient(app)
        app_owner.shutdown_manager.start_draining("unit test")

        requests = [
            ("get", "/v1/models", None),
            ("get", "/cache_status", None),
            ("get", "/worker_status", None),
            ("post", "/set_log_level", {"log_level": "DEBUG"}),
            ("post", "/start_profile", {}),
            ("post", "/dump_torch_allocator", {}),
            ("post", "/update_scheduler_info", {}),
            ("post", "/insert_kv_cache", {"token_ids": [1, 2, 3]}),
            ("post", "/tokenizer/encode", {"prompt": "hello"}),
            ("post", "/tokenize", {"prompt": "hello"}),
        ]
        for method, path, payload in requests:
            if method == "get":
                response = client.get(path)
            else:
                response = client.post(path, json=payload)
            self.assertEqual(response.status_code, 503, path)
            self.assertEqual(response.headers.get("retry-after"), "1", path)

        self.assertEqual(app_owner.grpc_client.calls, [])

    def test_pre_stop_unavailable_rejects_admin_backend_requests(self):
        app_owner = FrontendApp.__new__(FrontendApp)
        app_owner.frontend_server = FakeFrontendServer()
        app_owner.shutdown_manager = FrontendShutdownManager()
        app_owner.separated_frontend = True
        app_owner.server_config = SimpleNamespace(http_port=0)
        app_owner.grpc_client = FakeGrpcClient()

        app = app_owner.create_app()
        client = TestClient(app)
        app_owner.shutdown_manager.start_unavailable("unit test")

        requests = [
            ("get", "/v1/models", None),
            ("get", "/cache_status", None),
            ("get", "/worker_status", None),
            ("post", "/set_log_level", {"log_level": "DEBUG"}),
            ("post", "/start_profile", {}),
            ("post", "/dump_torch_allocator", {}),
            ("post", "/update_scheduler_info", {}),
            ("post", "/insert_kv_cache", {"token_ids": [1, 2, 3]}),
            ("post", "/tokenizer/encode", {"prompt": "hello"}),
            ("post", "/tokenize", {"prompt": "hello"}),
        ]
        for method, path, payload in requests:
            if method == "get":
                response = client.get(path)
            else:
                response = client.post(path, json=payload)
            self.assertEqual(response.status_code, 503, path)
            self.assertEqual(response.headers.get("retry-after"), "1", path)

        self.assertEqual(app_owner.grpc_client.calls, [])

    def test_dump_torch_allocator_is_disabled_by_default(self):
        app_owner = FrontendApp.__new__(FrontendApp)
        app_owner.frontend_server = FakeFrontendServer()
        app_owner.shutdown_manager = FrontendShutdownManager()
        app_owner.separated_frontend = True
        app_owner.server_config = SimpleNamespace(http_port=0)
        app_owner.grpc_client = FakeGrpcClient()

        response = TestClient(app_owner.create_app()).post(
            "/dump_torch_allocator", json={}
        )

        self.assertEqual(response.status_code, 404)
        self.assertEqual(app_owner.grpc_client.calls, [])

    def test_insert_kv_cache_is_disabled_by_default(self):
        app_owner = FrontendApp.__new__(FrontendApp)
        app_owner.frontend_server = FakeFrontendServer()
        app_owner.shutdown_manager = FrontendShutdownManager()
        app_owner.separated_frontend = True
        app_owner.server_config = SimpleNamespace(http_port=0)
        app_owner.py_env_configs = SimpleNamespace(
            kv_cache_config=SimpleNamespace(
                enable_synthetic_kv_cache=False,
                synthetic_kv_cache_auth_token="",
            )
        )
        app_owner.grpc_client = FakeGrpcClient()

        response = TestClient(app_owner.create_app()).post(
            "/insert_kv_cache", json={"token_ids": [1, 2, 3, 4]}
        )

        self.assertEqual(response.status_code, 404)
        self.assertEqual(app_owner.grpc_client.calls, [])

    def test_insert_kv_cache_rejects_enabled_config_without_secret(self):
        app_owner = FrontendApp.__new__(FrontendApp)
        app_owner.frontend_server = FakeFrontendServer()
        app_owner.shutdown_manager = FrontendShutdownManager()
        app_owner.separated_frontend = True
        app_owner.server_config = SimpleNamespace(http_port=0)
        app_owner.py_env_configs = SimpleNamespace(
            kv_cache_config=SimpleNamespace(
                enable_synthetic_kv_cache=True,
                synthetic_kv_cache_auth_token="",
            )
        )
        app_owner.grpc_client = FakeGrpcClient()

        with self.assertRaisesRegex(ValueError, "synthetic_kv_cache_auth_token"):
            app_owner.create_app()

    def test_insert_kv_cache_rejects_missing_or_wrong_auth_without_rpc(self):
        secret = "synthetic-test-secret"
        app_owner = FrontendApp.__new__(FrontendApp)
        app_owner.frontend_server = FakeFrontendServer()
        app_owner.shutdown_manager = FrontendShutdownManager()
        app_owner.separated_frontend = True
        app_owner.server_config = SimpleNamespace(http_port=0)
        app_owner.py_env_configs = SimpleNamespace(
            kv_cache_config=SimpleNamespace(
                enable_synthetic_kv_cache=True,
                synthetic_kv_cache_auth_token=secret,
            )
        )
        app_owner.grpc_client = FakeGrpcClient()
        client = TestClient(app_owner.create_app())

        missing = client.post("/insert_kv_cache", json={"token_ids": [1, 2, 3, 4]})
        wrong = client.post(
            "/insert_kv_cache",
            json={"token_ids": [1, 2, 3, 4]},
            headers={"X-RTP-LLM-Synthetic-KV-Cache-Token": "wrong-secret"},
        )

        self.assertEqual(missing.status_code, 401)
        self.assertEqual(wrong.status_code, 401)
        self.assertEqual(app_owner.grpc_client.calls, [])
        self.assertNotIn(secret, missing.text + wrong.text)

    def test_insert_kv_cache_forwards_and_maps_backend_errors_to_non_200(self):
        secret = "synthetic-test-secret"
        headers = {"X-RTP-LLM-Synthetic-KV-Cache-Token": secret}
        app_owner = FrontendApp.__new__(FrontendApp)
        app_owner.frontend_server = FakeFrontendServer()
        app_owner.shutdown_manager = FrontendShutdownManager()
        app_owner.separated_frontend = True
        app_owner.server_config = SimpleNamespace(http_port=0)
        app_owner.py_env_configs = SimpleNamespace(
            kv_cache_config=SimpleNamespace(
                enable_synthetic_kv_cache=True,
                synthetic_kv_cache_auth_token=secret,
            )
        )
        app_owner.grpc_client = FakeGrpcClient(
            {
                "status": "ok",
                "inserted_tokens": 4,
                "inserted_blocks": 1,
                "already_cached_tokens": 0,
            }
        )
        client = TestClient(app_owner.create_app())

        ok = client.post(
            "/insert_kv_cache", json={"token_ids": [1, 2, 3, 4]}, headers=headers
        )
        self.assertEqual(ok.status_code, 200)
        self.assertEqual(ok.json()["inserted_tokens"], 4)
        self.assertEqual(
            app_owner.grpc_client.calls,
            [
                (
                    "insert_kv_cache",
                    {"token_ids": [1, 2, 3, 4], "auth_token": secret},
                )
            ],
        )

        empty = client.post("/insert_kv_cache", json={"token_ids": []}, headers=headers)
        self.assertEqual(empty.status_code, 400)

        app_owner.grpc_client = FakeGrpcClient(
            {
                "error": "insertKVCache is not supported when remote cache is enabled",
                "http_status": 412,
            }
        )
        rejected = TestClient(app_owner.create_app()).post(
            "/insert_kv_cache", json={"token_ids": [1, 2, 3, 4]}, headers=headers
        )
        self.assertEqual(rejected.status_code, 412)
        self.assertEqual(rejected.json()["status"], "error")
        self.assertIn("remote cache", rejected.json()["error"])

    def test_dump_torch_allocator_rejects_missing_or_wrong_auth_without_rpc(self):
        app_owner = FrontendApp.__new__(FrontendApp)
        app_owner.frontend_server = FakeFrontendServer()
        app_owner.shutdown_manager = FrontendShutdownManager()
        app_owner.separated_frontend = True
        app_owner.server_config = self.allocator_dump_config()
        app_owner.grpc_client = FakeGrpcClient()
        client = TestClient(app_owner.create_app())

        missing = client.post("/dump_torch_allocator")
        wrong = client.post(
            "/dump_torch_allocator",
            headers={self._DUMP_HEADER: "wrong-secret"},
        )

        self.assertEqual(missing.status_code, 401)
        self.assertEqual(wrong.status_code, 401)
        self.assertEqual(app_owner.grpc_client.calls, [])
        self.assertNotIn(self._DUMP_TOKEN, missing.text + wrong.text)

    def test_dump_torch_allocator_rejects_enabled_config_without_secret(self):
        app_owner = FrontendApp.__new__(FrontendApp)
        app_owner.frontend_server = FakeFrontendServer()
        app_owner.shutdown_manager = FrontendShutdownManager()
        app_owner.separated_frontend = True
        app_owner.server_config = SimpleNamespace(
            http_port=0,
            enable_torch_allocator_dump=True,
            torch_allocator_dump_auth_token="",
            torch_allocator_dump_cooldown_seconds=0,
        )
        app_owner.grpc_client = FakeGrpcClient()

        with self.assertRaisesRegex(ValueError, "authentication token"):
            app_owner.create_app()

    def test_dump_torch_allocator_forwards_when_enabled_without_leaking_details(self):
        app_owner = FrontendApp.__new__(FrontendApp)
        app_owner.frontend_server = FakeFrontendServer()
        app_owner.shutdown_manager = FrontendShutdownManager()
        app_owner.separated_frontend = True
        app_owner.server_config = self.allocator_dump_config()
        app_owner.grpc_client = FakeGrpcClient(
            {
                "status": "ok",
                "backends": [
                    {
                        "pid": 123,
                        "dp_address": "10.0.0.1:8089",
                        "file_path": "/private/allocator.log",
                    }
                ],
            }
        )

        response = TestClient(app_owner.create_app()).post(
            "/dump_torch_allocator", json={}, headers=self.dump_headers()
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(set(response.json()), {"status", "dump_id"})
        self.assertEqual(response.json()["status"], "ok")
        dump_id = response.json()["dump_id"]
        self.assertEqual(len(dump_id), 24)
        self.assertEqual(
            app_owner.grpc_client.calls,
            [
                (
                    "dump_torch_allocator",
                    {"auth_token": self._DUMP_TOKEN, "dump_id": dump_id},
                )
            ],
        )

    def test_dump_torch_allocator_returns_sanitized_backend_failure(self):
        app_owner = FrontendApp.__new__(FrontendApp)
        app_owner.frontend_server = FakeFrontendServer()
        app_owner.shutdown_manager = FrontendShutdownManager()
        app_owner.separated_frontend = True
        app_owner.server_config = self.allocator_dump_config()
        app_owner.grpc_client = FakeGrpcClient(
            {
                "status": "error",
                "backends": [{"pid": 123, "file_path": "/private/allocator.log"}],
                "errors": ["10.0.0.1:8089: raw backend failure"],
            }
        )

        response = TestClient(app_owner.create_app()).post(
            "/dump_torch_allocator", json={}, headers=self.dump_headers()
        )

        self.assertEqual(response.status_code, 500)
        self.assertEqual(set(response.json()), {"status", "dump_id", "error"})
        self.assertEqual(
            response.json()["error"], "allocator dump failed; see server logs"
        )
        self.assertNotIn("10.0.0.1", response.text)
        self.assertNotIn("/private", response.text)
        self.assertNotIn("raw backend failure", response.text)

    def test_dump_torch_allocator_endpoint_enforces_cooldown(self):
        app_owner = FrontendApp.__new__(FrontendApp)
        app_owner.frontend_server = FakeFrontendServer()
        app_owner.shutdown_manager = FrontendShutdownManager()
        app_owner.separated_frontend = True
        app_owner.server_config = self.allocator_dump_config(cooldown=60)
        app_owner.grpc_client = FakeGrpcClient()
        client = TestClient(app_owner.create_app())

        self.assertEqual(
            client.post(
                "/dump_torch_allocator", headers=self.dump_headers()
            ).status_code,
            200,
        )
        response = client.post(
            "/rtp_llm/dump_torch_allocator", headers=self.dump_headers()
        )

        self.assertEqual(response.status_code, 429)
        self.assertGreaterEqual(int(response.headers["retry-after"]), 1)
        self.assertEqual(len(app_owner.grpc_client.calls), 1)

    def test_allocator_dump_guard_shares_single_flight_and_cooldown(self):
        now = [100.0]
        runtime_dir = Path(self._log_path.name)
        first_worker = _AllocatorDumpRequestGuard(
            10.0, runtime_dir=runtime_dir, clock=lambda: now[0]
        )
        second_worker = _AllocatorDumpRequestGuard(
            10.0, runtime_dir=runtime_dir, clock=lambda: now[0]
        )

        self.assertEqual(first_worker.try_begin(), ("ok", 0.0))
        self.assertEqual(second_worker.try_begin(), ("in_flight", 0.0))
        first_worker.finish()
        now[0] = 105.0
        self.assertEqual(second_worker.try_begin(), ("cooldown", 5.0))
        now[0] = 110.0
        self.assertEqual(second_worker.try_begin(), ("ok", 0.0))
        second_worker.finish()

    def test_allocator_dump_guard_rejects_invalid_cooldowns(self):
        runtime_dir = Path(self._log_path.name)
        for cooldown in (-1.0, float("nan"), float("inf"), float("-inf")):
            with self.subTest(cooldown=cooldown), self.assertRaises(ValueError):
                _AllocatorDumpRequestGuard(cooldown, runtime_dir=runtime_dir)

    def test_streaming_request_is_counted_until_body_iterator_finishes(self):
        manager = FrontendShutdownManager()
        self.assertTrue(manager.try_begin_request())
        self.assertEqual(manager.active_request_count(), 1)

        app_owner = FrontendApp.__new__(FrontendApp)
        app_owner.shutdown_manager = manager

        async def gen():
            yield b"one"
            self.assertEqual(manager.active_request_count(), 1)
            yield b"two"

        async def consume():
            chunks = []
            async for chunk in app_owner._track_streaming_response(gen()):
                chunks.append(chunk)
            return chunks

        self.assertEqual(asyncio.run(consume()), [b"one", b"two"])
        self.assertEqual(manager.active_request_count(), 0)

    def test_uvicorn_signal_marks_frontend_draining(self):
        manager = FrontendShutdownManager()
        server = GracefulShutdownServer(Config(lambda scope: None))
        server.set_server(FakeFrontendServer(), manager, pre_stop_drain_seconds=0)

        server.handle_exit(signal.SIGTERM, None)
        self.assertTrue(server.wait_for_signal_dispatch())

        self.assertTrue(manager.is_draining())
        self.assertTrue(server.should_exit)

    def test_uvicorn_shutdown_closes_production_frontend_and_grpc_contracts(self):
        manager = FrontendShutdownManager()
        server = GracefulShutdownServer(Config(lambda scope: None))
        frontend_server = create_autospec(FrontendServer, instance=True, spec_set=True)
        grpc_client = create_autospec(GrpcClientWrapper, instance=True, spec_set=True)
        server.set_server(frontend_server, manager, grpc_client)

        with patch.object(Server, "shutdown", new_callable=AsyncMock):
            asyncio.run(server.shutdown())

        frontend_server.close.assert_awaited_once_with()
        grpc_client.close.assert_awaited_once_with()

    def test_frontend_close_failure_does_not_block_grpc_cleanup(self):
        manager = FrontendShutdownManager()
        server = GracefulShutdownServer(Config(lambda scope: None))
        frontend_server = create_autospec(FrontendServer, instance=True, spec_set=True)
        frontend_server.close.side_effect = RuntimeError("frontend close failed")
        grpc_client = create_autospec(GrpcClientWrapper, instance=True, spec_set=True)
        server.set_server(frontend_server, manager, grpc_client)

        with patch.object(Server, "shutdown", new_callable=AsyncMock):
            with self.assertLogs(level="WARNING") as logs:
                asyncio.run(server.shutdown())

        frontend_server.close.assert_awaited_once_with()
        grpc_client.close.assert_awaited_once_with()
        self.assertIn("Failed to close frontend server", "\n".join(logs.output))

    def test_pre_stop_signal_marks_unavailable_without_uvicorn_shutdown(self):
        manager = FrontendShutdownManager()
        server = GracefulShutdownServer(Config(lambda scope: None))
        server.set_server(FakeFrontendServer(), manager)

        server.handle_pre_stop_drain_signal(signal.SIGUSR1, None)
        self.assertTrue(server.wait_for_signal_dispatch())

        self.assertTrue(manager.is_unavailable())
        self.assertFalse(manager.is_draining())
        self.assertFalse(server.should_exit)
        self.assertIsNotNone(server._pre_stop_timer)
        server._pre_stop_timer.cancel()
        server._pre_stop_timer = None

    def test_pre_stop_signal_watchdog_starts_uvicorn_shutdown(self):
        manager = FrontendShutdownManager()
        server = GracefulShutdownServer(Config(lambda scope: None))
        server.set_server(FakeFrontendServer(), manager, pre_stop_drain_seconds=0.01)

        server.handle_pre_stop_drain_signal(signal.SIGUSR1, None)
        self.assertTrue(server.wait_for_signal_dispatch())
        self.assertTrue(manager.is_unavailable())
        self.assertFalse(manager.is_draining())
        self.assertFalse(server.should_exit)
        self.assertTrue(self.wait_until(lambda: server.should_exit))

        self.assertTrue(manager.is_unavailable())
        self.assertTrue(manager.is_draining())
        self.assertTrue(server.should_exit)
        self.assertIsNone(server._pre_stop_timer)

    def test_pre_stop_timer_uses_remaining_drain_seconds(self):
        manager = FrontendShutdownManager()
        server = GracefulShutdownServer(Config(lambda scope: None))
        server.set_server(FakeFrontendServer(), manager, pre_stop_drain_seconds=10)

        with patch.object(manager, "drain_elapsed_seconds", return_value=7.0):
            server.handle_pre_stop_drain_signal(signal.SIGUSR1, None)
            server.handle_exit(signal.SIGTERM, None)
            self.assertTrue(server.wait_for_signal_dispatch())

        self.assertTrue(manager.is_unavailable())
        self.assertFalse(manager.is_draining())
        self.assertFalse(server.should_exit)
        self.assertIsNotNone(server._pre_stop_timer)
        self.assertAlmostEqual(server._pre_stop_timer.interval, 3.0)
        self.assertFalse(manager.try_begin_request())
        server._pre_stop_timer.cancel()
        server._pre_stop_timer = None

    def test_cancelled_watchdog_callback_does_not_force_exit(self):
        manager = FrontendShutdownManager()
        server = GracefulShutdownServer(Config(lambda scope: None))
        server.set_server(FakeFrontendServer(), manager, pre_stop_drain_seconds=100)

        server.handle_pre_stop_drain_signal(signal.SIGUSR1, None)
        server.handle_exit(signal.SIGINT, None)
        self.assertTrue(server.wait_for_signal_dispatch())
        server._begin_shutdown(signal.SIGUSR1, None, "SIGUSR1", False)

        self.assertTrue(server.should_exit)
        self.assertFalse(server.force_exit)
        self.assertIsNone(server._pre_stop_timer)

    def test_sigterm_after_pre_stop_signal_keeps_existing_drain_timer(self):
        manager = FrontendShutdownManager()
        server = GracefulShutdownServer(Config(lambda scope: None))
        server.set_server(FakeFrontendServer(), manager, pre_stop_drain_seconds=10)
        server.handle_pre_stop_drain_signal(signal.SIGUSR1, None)
        self.assertTrue(server.wait_for_signal_dispatch())
        pre_stop_timer = server._pre_stop_timer
        self.assertIsNotNone(pre_stop_timer)

        with patch.object(manager, "drain_elapsed_seconds", return_value=7.0):
            server.handle_exit(signal.SIGTERM, None)
            self.assertTrue(server.wait_for_signal_dispatch())

        self.assertTrue(manager.is_unavailable())
        self.assertFalse(manager.is_draining())
        self.assertFalse(server.should_exit)
        self.assertIs(server._pre_stop_timer, pre_stop_timer)
        self.assertFalse(manager.try_begin_request())
        server._pre_stop_timer.cancel()
        server._pre_stop_timer = None

    def test_sigterm_after_elapsed_pre_stop_signal_starts_shutdown(self):
        manager = FrontendShutdownManager()
        server = GracefulShutdownServer(Config(lambda scope: None))
        server.set_server(FakeFrontendServer(), manager, pre_stop_drain_seconds=10)
        server.handle_pre_stop_drain_signal(signal.SIGUSR1, None)
        self.assertTrue(server.wait_for_signal_dispatch())

        with patch.object(manager, "drain_elapsed_seconds", return_value=10.0):
            server.handle_exit(signal.SIGTERM, None)
            self.assertTrue(server.wait_for_signal_dispatch())

        self.assertTrue(manager.is_unavailable())
        self.assertTrue(manager.is_draining())
        self.assertTrue(server.should_exit)
        self.assertIsNone(server._pre_stop_timer)

    def test_sigterm_waits_for_pre_stop_drain_before_uvicorn_shutdown(self):
        manager = FrontendShutdownManager()
        server = GracefulShutdownServer(Config(lambda scope: None))
        server.set_server(FakeFrontendServer(), manager, pre_stop_drain_seconds=0.01)

        server.handle_exit(signal.SIGTERM, None)
        self.assertTrue(server.wait_for_signal_dispatch())
        self.assertTrue(manager.is_unavailable())
        self.assertFalse(manager.is_draining())
        self.assertFalse(manager.try_begin_request())
        self.assertFalse(server.should_exit)
        self.assertTrue(self.wait_until(lambda: server.should_exit))

        self.assertTrue(manager.is_draining())
        self.assertTrue(server.should_exit)

    def test_duplicate_sigterm_keeps_pre_stop_drain(self):
        manager = FrontendShutdownManager()
        server = GracefulShutdownServer(Config(lambda scope: None))
        server.set_server(FakeFrontendServer(), manager, pre_stop_drain_seconds=100)

        server.handle_exit(signal.SIGTERM, None)
        self.assertTrue(server.wait_for_signal_dispatch())
        self.assertTrue(manager.is_unavailable())
        self.assertFalse(manager.is_draining())
        self.assertFalse(server.should_exit)
        server.handle_exit(signal.SIGTERM, None)
        self.assertTrue(server.wait_for_signal_dispatch())

        self.assertFalse(manager.is_draining())
        self.assertFalse(server.should_exit)
        self.assertIsNotNone(server._pre_stop_timer)
        self.assertFalse(manager.try_begin_request())
        server._pre_stop_timer.cancel()
        server._pre_stop_timer = None

    def test_sigterm_after_timer_fires_does_not_rearm_pre_stop_drain(self):
        manager = FrontendShutdownManager()
        server = GracefulShutdownServer(Config(lambda scope: None))
        server.set_server(FakeFrontendServer(), manager, pre_stop_drain_seconds=0.01)

        server.handle_exit(signal.SIGTERM, None)
        self.assertTrue(server.wait_for_signal_dispatch())
        self.assertTrue(
            self.wait_until(lambda: manager.is_draining() and server.should_exit)
        )
        server.handle_exit(signal.SIGTERM, None)
        self.assertTrue(server.wait_for_signal_dispatch())

        self.assertTrue(manager.is_draining())
        self.assertTrue(server.should_exit)
        self.assertIsNone(server._pre_stop_timer)

    def test_frontend_pre_stop_uses_configured_value(self):
        self.assertEqual(_pre_stop_drain_seconds(2.5), 2.5)

    def test_frontend_pre_stop_clamps_negative_config_to_zero(self):
        self.assertEqual(_pre_stop_drain_seconds(-1), 0.0)

    def test_frontend_pre_stop_clamps_to_shutdown_timeout(self):
        manager = FrontendShutdownManager()
        server = GracefulShutdownServer(
            Config(lambda scope: None, timeout_graceful_shutdown=10)
        )
        server.set_server(FakeFrontendServer(), manager, pre_stop_drain_seconds=30)

        self.assertEqual(server._effective_pre_stop_drain_seconds(), 9.0)

    def test_frontend_pre_stop_reserves_shutdown_headroom(self):
        manager = FrontendShutdownManager()
        server = GracefulShutdownServer(
            Config(lambda scope: None, timeout_graceful_shutdown=600)
        )
        server.set_server(FakeFrontendServer(), manager, pre_stop_drain_seconds=600)

        self.assertEqual(server._effective_pre_stop_drain_seconds(), 540.0)

    def test_frontend_graceful_timeout_uses_remaining_pre_stop_budget(self):
        manager = FrontendShutdownManager()
        server = GracefulShutdownServer(
            Config(lambda scope: None, timeout_graceful_shutdown=10)
        )
        server.set_server(FakeFrontendServer(), manager)
        manager.start_draining("unit test")

        with patch.object(manager, "drain_elapsed_seconds", return_value=7.0):
            server._limit_graceful_shutdown_to_remaining_budget()
            self.assertEqual(server._remaining_shutdown_timeout_after_pre_stop(), 3.0)

        self.assertEqual(server.config.timeout_graceful_shutdown, 3.0)

    def test_frontend_close_is_bounded_by_remaining_shutdown_budget(self):
        manager = FrontendShutdownManager()
        server = GracefulShutdownServer(
            Config(lambda scope: None, timeout_graceful_shutdown=0.01)
        )
        frontend_server = HangingFrontendServer()
        server.set_server(frontend_server, manager)
        manager.start_draining("unit test")

        start = time.monotonic()
        asyncio.run(
            server._close_with_remaining_shutdown_budget(
                "frontend server", frontend_server.close
            )
        )

        self.assertLess(time.monotonic() - start, 0.5)

    def test_track_streaming_response_closes_inner_iterator_on_early_close_and_cancel(
        self,
    ):
        async def run():
            manager = FrontendShutdownManager()
            app_owner = FrontendApp.__new__(FrontendApp)
            app_owner.shutdown_manager = manager

            # 1. Explicit early aclose() after first chunk must close inner generator immediately.
            inner_closed = asyncio.Event()

            async def inner_gen_early():
                try:
                    yield b"first"
                    await asyncio.sleep(10)
                    yield b"second"
                finally:
                    inner_closed.set()

            self.assertTrue(manager.try_begin_request())
            tracked = app_owner._track_streaming_response(inner_gen_early())
            first = await tracked.__anext__()
            self.assertEqual(first, b"first")
            self.assertFalse(inner_closed.is_set())
            await tracked.aclose()
            self.assertTrue(inner_closed.is_set())
            self.assertEqual(manager.active_request_count(), 0)

            # 2. Task cancellation mid-stream must close inner generator and decrement active count.
            inner_cancel_closed = asyncio.Event()
            waiting_second = asyncio.Event()

            async def inner_gen_cancel():
                try:
                    yield b"first"
                    waiting_second.set()
                    await asyncio.sleep(10)
                finally:
                    inner_cancel_closed.set()

            self.assertTrue(manager.try_begin_request())
            tracked_cancel = app_owner._track_streaming_response(inner_gen_cancel())

            async def consumer():
                async for _ in tracked_cancel:
                    pass

            task = asyncio.create_task(consumer())
            await waiting_second.wait()
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            self.assertTrue(inner_cancel_closed.is_set())
            self.assertEqual(manager.active_request_count(), 0)

            # 3. Failing inner aclose() must not leak shutdown_manager slot.
            class _FailingCloseIter:
                def __aiter__(self):
                    return self

                async def __anext__(self):
                    raise StopAsyncIteration

                async def aclose(self):
                    raise RuntimeError("close failure")

            self.assertTrue(manager.try_begin_request())
            items = []
            async for chunk in app_owner._track_streaming_response(_FailingCloseIter()):
                items.append(chunk)
            self.assertEqual(items, [])
            self.assertEqual(manager.active_request_count(), 0)

        asyncio.run(run())

    def test_concurrency_exception_reports_conflict_metric_and_returns_429(self):
        from unittest.mock import AsyncMock, patch

        from fastapi.testclient import TestClient

        from rtp_llm.config.py_config_modules import PyEnvConfigs
        from rtp_llm.metrics import AccMetrics, kmonitor
        from rtp_llm.utils.concurrency_controller import (
            ConcurrencyException,
            init_controller,
            set_global_controller,
        )

        kmonitor.init()
        py_env_configs = PyEnvConfigs()
        py_env_configs.server_config.start_port = 0
        py_env_configs.server_config.rank_id = 0
        set_global_controller(init_controller(py_env_configs.concurrency_config))

        frontend_app = FrontendApp(
            py_env_configs=py_env_configs,
            separated_frontend=True,
        )
        client = TestClient(frontend_app.create_app())

        with (
            patch.object(
                frontend_app.frontend_server,
                "chat_completion",
                new=AsyncMock(side_effect=ConcurrencyException("limit exceeded")),
            ),
            patch.object(
                frontend_app.frontend_server,
                "anthropic_messages",
                new=AsyncMock(side_effect=ConcurrencyException("limit exceeded")),
            ),
            patch.object(kmonitor, "report") as report_mock,
        ):
            oai_resp = client.post(
                "/v1/chat/completions",
                json={
                    "model": "test-model",
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
            self.assertEqual(oai_resp.status_code, 429)

            ant_resp = client.post(
                "/v1/messages",
                headers={
                    "anthropic-version": "2023-06-01",
                    "x-api-key": "test-key",
                },
                json={
                    "model": "claude-sonnet",
                    "max_tokens": 64,
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
            self.assertEqual(ant_resp.status_code, 429)
            self.assertEqual(ant_resp.json()["error"]["type"], "overloaded_error")

        conflict_calls = [
            call
            for call in report_mock.call_args_list
            if call.args and call.args[0] == AccMetrics.CONFLICT_QPS_METRIC
        ]
        self.assertEqual(len(conflict_calls), 2)
        self.assertEqual(frontend_app.shutdown_manager.active_request_count(), 0)


if __name__ == "__main__":
    unittest.main()
