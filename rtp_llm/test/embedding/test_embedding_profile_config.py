import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from rtp_llm.embedding.embedding_endpoint import EmbeddingEndpoint


class TestEmbeddingEndpointLifecycle(unittest.IsolatedAsyncioTestCase):
    async def test_close_closes_channel_pool(self):
        endpoint = object.__new__(EmbeddingEndpoint)
        channel_pool = MagicMock()
        channel_pool.close = AsyncMock()
        endpoint._channel_pool = channel_pool

        await endpoint.close()

        channel_pool.close.assert_awaited_once()

    async def test_health_channel_close_and_backoff_options(self):
        ep = object.__new__(EmbeddingEndpoint)
        ep.address, ep.options = "localhost:17056", []
        ep._channel_pool = MagicMock(get=AsyncMock(), close=AsyncMock())
        c1, c2 = MagicMock(close=AsyncMock()), MagicMock(close=AsyncMock())
        s1 = MagicMock(health=AsyncMock(side_effect=RuntimeError("down")))
        s2 = MagicMock(health=AsyncMock(return_value=MagicMock()))
        with (
            patch("rtp_llm.embedding.embedding_endpoint.grpc.aio.insecure_channel", side_effect=[c1, c2]),
            patch("rtp_llm.embedding.embedding_endpoint.pb2_grpc.EmbeddingRpcServiceStub", side_effect=[s1, s2]),
        ):
            self.assertFalse(await ep.health_check())
            self.assertIsNone(ep._health_channel)
            c1.close.assert_awaited_once()
            self.assertTrue(await ep.health_check())
            self.assertIs(ep._health_channel, c2)
        await ep.close()
        self.assertIsNone(ep._health_channel)
        c2.close.assert_awaited_once()
        ep._channel_pool.close.assert_awaited_once()

        for cfg_opts, expected in (
            ({}, ("grpc.max_reconnect_backoff_ms", 1000)),
            ({"grpc.max_reconnect_backoff_ms": 5000}, ("grpc.max_reconnect_backoff_ms", 5000)),
        ):
            grpc_cfg = MagicMock()
            grpc_cfg.get_client_config.return_value = cfg_opts
            with (
                patch("rtp_llm.embedding.embedding_endpoint.create_custom_module"),
                patch("rtp_llm.embedding.embedding_endpoint.HostServiceArgs.create_from_env"),
                patch("rtp_llm.embedding.embedding_endpoint.HostService"),
                patch("rtp_llm.embedding.embedding_endpoint.GrpcHostChannelPool"),
            ):
                ep2 = EmbeddingEndpoint(MagicMock(), grpc_cfg, MagicMock(embedding_rpc_server_port=13109), MagicMock())
            self.assertIn(expected, ep2.options)
            self.assertIn(("grpc.initial_reconnect_backoff_ms", 200), ep2.options)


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
