import asyncio
import socket
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import grpc
import torch

from rtp_llm.async_decoder_engine.embedding.interface import EngineInputs
from rtp_llm.cpp.model_rpc.proto import model_rpc_service_pb2 as pb2
from rtp_llm.cpp.model_rpc.proto import model_rpc_service_pb2_grpc as pb2_grpc
from rtp_llm.embedding.embedding_endpoint import EmbeddingEndpoint


class TestEmbeddingEndpointLifecycle(unittest.IsolatedAsyncioTestCase):
    async def test_close_closes_channel_pool(self):
        endpoint = object.__new__(EmbeddingEndpoint)
        channel_pool = MagicMock()
        channel_pool.close = AsyncMock()
        endpoint._channel_pool = channel_pool

        await endpoint.close()

        channel_pool.close.assert_awaited_once()


class TestEmbeddingBackendStartup(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        # Reserve a port without listening so the first health probe gets ECONNREFUSED.
        self.socket = socket.socket()
        self.socket.bind(("127.0.0.1", 0))
        self.addCleanup(self.socket.close)
        port = self.socket.getsockname()[1]
        grpc_config = MagicMock()
        grpc_config.get_client_config.return_value = {}
        with (
            patch("rtp_llm.embedding.embedding_endpoint.create_custom_module"),
            patch("rtp_llm.embedding.embedding_endpoint.HostServiceArgs"),
            patch("rtp_llm.embedding.embedding_endpoint.HostService"),
        ):
            self.endpoint = EmbeddingEndpoint(
                None, grpc_config, MagicMock(embedding_rpc_server_port=port), None
            )
        self.addAsyncCleanup(self.endpoint.close)
        self.inputs = EngineInputs(
            torch.tensor([42]), torch.tensor([0]), torch.tensor([1])
        )
        self.assertFalse(await self.endpoint.health_check())
        channel = await self.endpoint._channel_pool.get(self.endpoint.address)
        self.assertEqual(
            channel.get_state(), grpc.ChannelConnectivity.TRANSIENT_FAILURE
        )

    async def test_embedding_recovers_when_backend_starts_after_probe(self):
        backend = pb2_grpc.EmbeddingRpcServiceServicer()
        backend.embedding = AsyncMock(return_value=pb2.EmbeddingOutputPB())
        server = grpc.aio.server()
        pb2_grpc.add_EmbeddingRpcServiceServicer_to_server(backend, server)
        self.addAsyncCleanup(server.stop, 0)

        pending = asyncio.create_task(self.endpoint.generate_embeddings(self.inputs))
        await asyncio.sleep(0)
        self.socket.close()
        server.add_insecure_port(self.endpoint.address)
        await server.start()
        output = await pending

        backend.embedding.assert_awaited_once()
        self.assertEqual(list(backend.embedding.await_args.args[0].token_ids), [42])
        self.assertEqual(output.input_length, 1)
        self.assertEqual(output.outputs, [])

    async def test_unavailable_backend_has_bounded_connect_wait(self):
        with patch.object(self.endpoint, "_CONNECT_TIMEOUT_SECONDS", 0.1):
            with self.assertRaisesRegex(
                TimeoutError, "connecting to embedding backend"
            ):
                await asyncio.wait_for(
                    self.endpoint.generate_embeddings(self.inputs), 2
                )


class TestExtractProfileConfig(unittest.TestCase):
    def test_no_profile_config(self):
        request = {"input": "hello"}
        config = EmbeddingEndpoint._extract_profile_config(request)
        self.assertEqual(config["gen_timeline"], False)
        self.assertEqual(config["profile_step"], 1)
        self.assertEqual(config["profile_trace_name"], "")

    def test_generate_config(self):
        request = {
            "input": "hello",
            "generate_config": {
                "gen_timeline": True,
                "profile_step": 3,
                "profile_trace_name": "my_trace",
            },
        }
        config = EmbeddingEndpoint._extract_profile_config(request)
        self.assertEqual(config["gen_timeline"], True)
        self.assertEqual(config["profile_step"], 3)
        self.assertEqual(config["profile_trace_name"], "my_trace")

    def test_extra_configs(self):
        request = {
            "input": "hello",
            "extra_configs": {"gen_timeline": True, "profile_step": 2},
        }
        config = EmbeddingEndpoint._extract_profile_config(request)
        self.assertEqual(config["gen_timeline"], True)
        self.assertEqual(config["profile_step"], 2)

    def test_generate_config_overrides_extra_configs(self):
        request = {
            "extra_configs": {"gen_timeline": False, "profile_step": 5},
            "generate_config": {"gen_timeline": True, "profile_step": 1},
        }
        config = EmbeddingEndpoint._extract_profile_config(request)
        self.assertEqual(config["gen_timeline"], True)
        self.assertEqual(config["profile_step"], 1)

    def test_type_coercion(self):
        request = {
            "generate_config": {
                "gen_timeline": 1,
                "profile_step": "3",
                "profile_trace_name": 123,
            },
        }
        config = EmbeddingEndpoint._extract_profile_config(request)
        self.assertEqual(config["gen_timeline"], True)
        self.assertEqual(config["profile_step"], 3)
        self.assertEqual(config["profile_trace_name"], "123")

    def test_invalid_extra_configs_type(self):
        request = {"extra_configs": "not_a_dict", "generate_config": None}
        config = EmbeddingEndpoint._extract_profile_config(request)
        self.assertEqual(config["gen_timeline"], False)
        self.assertEqual(config["profile_step"], 1)

    def test_string_false_is_false(self):
        request = {"generate_config": {"gen_timeline": "false"}}
        config = EmbeddingEndpoint._extract_profile_config(request)
        self.assertEqual(config["gen_timeline"], False)

    def test_string_true_is_true(self):
        request = {"generate_config": {"gen_timeline": "True"}}
        config = EmbeddingEndpoint._extract_profile_config(request)
        self.assertEqual(config["gen_timeline"], True)

    def test_invalid_profile_step_falls_back(self):
        request = {"generate_config": {"gen_timeline": True, "profile_step": "abc"}}
        config = EmbeddingEndpoint._extract_profile_config(request)
        self.assertEqual(config["gen_timeline"], True)
        self.assertEqual(config["profile_step"], 1)


if __name__ == "__main__":
    unittest.main()
