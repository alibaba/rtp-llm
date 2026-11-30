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

    def test_init_sets_bounded_reconnect_backoff_defaults(self):
        model_config = MagicMock()
        tokenizer = MagicMock()
        grpc_config = MagicMock()
        grpc_config.get_client_config.return_value = {}
        server_config = MagicMock(embedding_rpc_server_port=13109)

        with (
            patch("rtp_llm.embedding.embedding_endpoint.create_custom_module"),
            patch(
                "rtp_llm.embedding.embedding_endpoint.HostServiceArgs.create_from_env"
            ),
            patch("rtp_llm.embedding.embedding_endpoint.HostService"),
            patch(
                "rtp_llm.embedding.embedding_endpoint.GrpcHostChannelPool"
            ) as mock_pool_cls,
        ):
            endpoint = EmbeddingEndpoint(
                model_config, grpc_config, server_config, tokenizer
            )

        expected = [
            ("grpc.initial_reconnect_backoff_ms", 200),
            ("grpc.min_reconnect_backoff_ms", 200),
            ("grpc.max_reconnect_backoff_ms", 1000),
        ]
        for opt in expected:
            self.assertIn(opt, endpoint.options)
        mock_pool_cls.assert_called_once_with(
            options=endpoint.options, cleanup_interval=60
        )

    def test_init_respects_explicit_reconnect_backoff_options(self):
        model_config = MagicMock()
        tokenizer = MagicMock()
        grpc_config = MagicMock()
        grpc_config.get_client_config.return_value = {
            "grpc.max_reconnect_backoff_ms": 5000,
        }
        server_config = MagicMock(embedding_rpc_server_port=13109)

        with (
            patch("rtp_llm.embedding.embedding_endpoint.create_custom_module"),
            patch(
                "rtp_llm.embedding.embedding_endpoint.HostServiceArgs.create_from_env"
            ),
            patch("rtp_llm.embedding.embedding_endpoint.HostService"),
            patch(
                "rtp_llm.embedding.embedding_endpoint.GrpcHostChannelPool"
            ) as mock_pool_cls,
        ):
            endpoint = EmbeddingEndpoint(
                model_config, grpc_config, server_config, tokenizer
            )

        self.assertIn(("grpc.max_reconnect_backoff_ms", 5000), endpoint.options)
        self.assertNotIn(("grpc.max_reconnect_backoff_ms", 1000), endpoint.options)
        self.assertIn(("grpc.initial_reconnect_backoff_ms", 200), endpoint.options)
        self.assertIn(("grpc.min_reconnect_backoff_ms", 200), endpoint.options)
        mock_pool_cls.assert_called_once_with(
            options=endpoint.options, cleanup_interval=60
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
