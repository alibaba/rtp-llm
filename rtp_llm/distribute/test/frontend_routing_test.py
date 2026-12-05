"""Frontend routing tests: PP stage-0 selection plus sCR-aware TP leader discovery."""

import os
import tempfile
import unittest
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

from rtp_llm.config.py_config_modules import PyEnvConfigs
from rtp_llm.config.server_config_setup import set_parallelism_config
from rtp_llm.distribute import distributed_server as ds
from rtp_llm.distribute.distributed_server import get_dp_rpc_addresses
from rtp_llm.utils.scr import network
from rtp_llm.utils.gang_info import GangInfoReader


class FrontendRoutingTest(unittest.TestCase):
    def config(self, *, pp=2, dp=1, tp=2, local_size=2, world_rank=2):
        config = PyEnvConfigs()
        pc = config.parallelism_config
        pc.pp_size, pc.dp_size, pc.tp_size = pp, dp, tp
        pc.ep_size = 0
        pc.world_size = pp * dp * tp
        pc.local_world_size = local_size
        set_parallelism_config(pc, world_rank)
        config.server_config.start_port = 8000
        config.server_config.worker_info_port_num = 10
        return config

    def test_pp_selects_only_local_stage_zero_dp_roots(self):
        cases = [
            # Both stage-0 DP lanes are local.
            (
                self.config(dp=2, local_size=8, world_rank=4),
                ["127.0.0.1:8001", "127.0.0.1:8021"],
            ),
            # Stage 0 spans two nodes; each frontend keeps only its local lanes.
            (
                self.config(dp=4, local_size=4, world_rank=0),
                ["127.0.0.1:8001", "127.0.0.1:8021"],
            ),
            (
                self.config(dp=4, local_size=4, world_rank=4),
                ["127.0.0.1:8001", "127.0.0.1:8021"],
            ),
            # This node straddles stages: rank 4 serves, rank 6 does not.
            (
                self.config(dp=3, local_size=4, world_rank=4),
                ["127.0.0.1:8001"],
            ),
        ]
        for config, expected in cases:
            pc = config.parallelism_config
            with (
                self.subTest(dp=pc.dp_size, world_rank=pc.world_rank),
                patch(
                    "rtp_llm.distribute.distributed_server.socket.gethostbyname",
                    return_value="127.0.0.1",
                ),
                patch("rtp_llm.distribute.distributed_server.TCPStore") as store,
            ):
                self.assertEqual(get_dp_rpc_addresses(config), expected)
                store.assert_not_called()

    def test_no_local_serving_rank_does_not_discover_remote_backends(self):
        for config in (
            self.config(),
            self.config(dp=2, local_size=4, world_rank=4),
            self.config(dp=4, local_size=4, world_rank=8),
            self.config(pp=1, dp=1, tp=4, local_size=2, world_rank=2),
        ):
            pc = config.parallelism_config
            with (
                self.subTest(pp=pc.pp_size, dp=pc.dp_size, world_rank=pc.world_rank),
                patch(
                    "rtp_llm.distribute.distributed_server.socket.gethostbyname",
                    return_value="127.0.0.1",
                ),
                patch("rtp_llm.distribute.distributed_server.TCPStore") as store,
            ):
                self.assertEqual(get_dp_rpc_addresses(config), [])
                store.assert_not_called()

    def test_non_pp_keeps_local_dp_addresses(self):
        for config in (
            self.config(pp=1, dp=4, local_size=4, world_rank=0),
            self.config(pp=1, dp=4, local_size=4, world_rank=4),
        ):
            with (
                self.subTest(pp=config.parallelism_config.pp_size),
                patch(
                    "rtp_llm.distribute.distributed_server.socket.gethostbyname",
                    return_value="127.0.0.1",
                ),
                patch("rtp_llm.distribute.distributed_server.TCPStore") as store,
            ):
                self.assertEqual(
                    get_dp_rpc_addresses(config),
                    ["127.0.0.1:8001", "127.0.0.1:8021"],
                )
                store.assert_not_called()

    def test_node_without_serving_rank_keeps_heartbeat_frontend(self):
        from rtp_llm.start_server import _iter_serving_world_ranks

        config = self.config()
        with patch(
            "rtp_llm.distribute.distributed_server.socket.gethostbyname",
            return_value="127.0.0.1",
        ), patch("rtp_llm.distribute.distributed_server.TCPStore") as store:
            self.assertEqual(get_dp_rpc_addresses(config), [])
            self.assertEqual(list(_iter_serving_world_ranks(config)), [2])
        store.assert_not_called()

    def test_routes_only_local_tp_groups_and_preserves_local_members(self):
        for scr in (False, True):
            for tp, node, expected_ranks in (
                (4, 0, [0]),
                (4, 1, [0]),
                (2, 0, [0]),
                (2, 1, [2]),
                (1, 0, [0, 1]),
                (1, 1, [2, 3]),
            ):
                with self.subTest(scr=scr, tp=tp, node=node):
                    configs = PyEnvConfigs()
                    pc = configs.parallelism_config
                    pc.world_size, pc.local_world_size = 4, 2
                    pc.world_rank, pc.local_rank = node * 2, 0
                    pc.tp_size, pc.dp_size = tp, 4 // tp
                    configs.server_config.ip = f"10.0.0.{node + 2}"
                    configs.server_config.start_port = 22290
                    configs.server_config.worker_info_port_num = 10
                    prefix = "22.0.1" if scr else "10.0.0"
                    with patch.dict(
                        os.environ,
                        {
                            "RTPLLM_ENABLE_SCR": "1" if scr else "0",
                            "SCR_PHASE": "checkpoint",
                            "RANK_ID": str(node),
                        },
                        clear=True,
                    ), patch.object(
                        network, "topology", return_value={0: "22.0.1.2", 1: "22.0.1.3"}
                    ), patch.object(
                        ds, "get_master", return_value=(f"{prefix}.2", "22290")
                    ), patch.object(
                        ds, "TCPStore"
                    ) as store:
                        store.return_value.get.return_value = (
                            f"{prefix}.2:23000".encode()
                        )
                        local = ds.get_local_world_info(
                            configs.server_config, configs.distribute_config, pc
                        )
                        before = [vars(member).copy() for member in local.members]
                        with patch.object(ds, "get_world_info", return_value=local):
                            routed = ds.get_frontend_world_info(
                                configs.server_config, configs.distribute_config, pc
                            )
                        self.assertEqual(
                            [vars(member) for member in local.members], before
                        )
                        self.assertEqual(
                            [member.world_rank for member in local.members],
                            [node * 2, node * 2 + 1],
                        )
                        leaders = [
                            member
                            for member in routed.members
                            if member.world_rank % tp == 0
                        ]
                        self.assertEqual(
                            [member.world_rank for member in leaders], expected_ranks
                        )
                        addresses = ds.get_dp_addrs_from_world_info(routed, pc)
                        if tp == 4 and node == 1:
                            self.assertEqual(addresses, [f"{prefix}.2:23001"])
                            store.return_value.get.assert_called_once_with(
                                "registry_rank_address_0"
                            )
                            store.return_value.set.assert_not_called()
                        else:
                            self.assertEqual(
                                addresses,
                                [
                                    f"{prefix}.{node + 2}:{22291 + (rank % 2) * 10}"
                                    for rank in expected_ranks
                                ],
                            )
                            store.assert_not_called()

    def test_missing_master_annotation_is_reported_before_registry_retry(self):
        configs = self.config(pp=1, tp=4)
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict(os.environ, {"RTPLLM_ENABLE_SCR": "0"}, clear=True),
            patch.object(ds, "TCPStore") as store,
            patch.object(
                ds.time, "sleep", side_effect=AssertionError("should not retry")
            ),
        ):
            configs.distribute_config.gang_annocation_path = f"{directory}/annotations"
            with self.assertRaises(FileNotFoundError) as error:
                ds.get_frontend_world_info(
                    configs.server_config,
                    configs.distribute_config,
                    configs.parallelism_config,
                )
        self.assertEqual(error.exception.filename, f"{directory}/annotations")
        store.assert_not_called()

    def test_remote_leader_uses_actual_tcpstore_registration(self):
        configs = PyEnvConfigs()
        pc = configs.parallelism_config
        pc.world_size, pc.local_world_size = 4, 2
        pc.world_rank, pc.local_rank = 2, 0
        pc.tp_size, pc.dp_size = 4, 1
        configs.server_config.ip = "10.0.0.3"
        store = ds.TCPStore(
            "127.0.0.1", 0, None, True, timedelta(seconds=3), wait_for_workers=False
        )
        store.set("registry_rank_address_0", "10.0.0.2:24000")
        with patch.dict(
            os.environ, {"RTPLLM_ENABLE_SCR": "0"}, clear=True
        ), patch.object(
            ds, "get_master", return_value=("127.0.0.1", str(store.port + 1))
        ):
            world = ds.get_frontend_world_info(
                configs.server_config, configs.distribute_config, pc
            )
        self.assertEqual(ds.get_dp_addrs_from_world_info(world, pc), ["10.0.0.2:24001"])

    def test_remote_leader_retries_transient_registry_failure(self):
        configs = PyEnvConfigs()
        pc = configs.parallelism_config
        pc.world_size, pc.local_world_size, pc.world_rank = 2, 1, 1
        pc.tp_size = 2
        configs.server_config.ip = "10.0.0.3"
        with patch.dict(os.environ, {"RTPLLM_ENABLE_SCR": "0"}, clear=True), patch.object(
            ds, "get_master", return_value=("10.0.0.2", "24000")
        ), patch.object(ds, "TCPStore") as store, patch.object(ds.time, "sleep") as sleep:
            store.return_value.get.side_effect = [
                RuntimeError("rank is still starting"),
                b"10.0.0.2:24000",
            ]
            world = ds.get_frontend_world_info(
                configs.server_config, configs.distribute_config, pc
            )
        self.assertEqual(ds.get_dp_addrs_from_world_info(world, pc), ["10.0.0.2:24001"])
        self.assertEqual(store.call_count, 2)
        sleep.assert_called_once()

    def test_restore_reuses_checkpointed_route_without_registry_lookup(self):
        configs = PyEnvConfigs()
        pc = configs.parallelism_config
        pc.world_size, pc.local_world_size = 4, 2
        pc.world_rank, pc.local_rank = 2, 0
        pc.tp_size, pc.dp_size = 4, 1
        configs.server_config.ip = "10.0.0.3"
        with (
            patch.dict(
                os.environ,
                {"RTPLLM_ENABLE_SCR": "1", "SCR_PHASE": "checkpoint", "RANK_ID": "1"},
                clear=True,
            ),
            patch.object(
                network, "topology", return_value={0: "22.0.1.2", 1: "22.0.1.3"}
            ),
            patch.object(ds, "get_master", return_value=("22.0.1.2", "22290")),
            patch.object(ds, "TCPStore") as store,
        ):
            store.return_value.get.return_value = b"22.0.1.2:23000"
            world = ds.get_frontend_world_info(
                configs.server_config, configs.distribute_config, pc
            )
            gang = GangInfoReader.from_config(configs.distribute_config)
            store.reset_mock()
            with patch.dict(os.environ, {"SCR_PHASE": "restore"}):
                for ip in ("10.1.0.3", "10.2.0.3"):
                    restored = network.resolve_world_info(world, pc, gang)
                    self.assertEqual(
                        ds.get_dp_addrs_from_world_info(restored, pc),
                        ["22.0.1.2:23001"],
                    )
            store.assert_not_called()
            with patch.object(
                network, "topology", return_value={0: "22.0.1.9", 1: "22.0.1.3"}
            ):
                with self.assertRaisesRegex(RuntimeError, "cannot change"):
                    network.resolve_world_info(world, pc, gang)

    def test_serving_clients_keep_local_stage_zero_addresses(self):
        from rtp_llm.frontend.frontend_app import FrontendApp
        from rtp_llm.frontend.frontend_worker import FrontendWorker
        from rtp_llm.server.backend_rpc_server_visitor import (
            create_backend_rpc_server_visitor,
        )

        config = self.config(dp=4, local_size=4, world_rank=4)
        model_config = SimpleNamespace(
            ckpt_path="unused",
            tokenizer_path="unused",
            model_type="unused",
            max_seq_len=1024,
            attn_config=SimpleNamespace(tokens_per_block=16),
        )
        expected = ["127.0.0.1:8001", "127.0.0.1:8021"]
        with (
            patch(
                "rtp_llm.distribute.distributed_server.socket.gethostbyname",
                return_value="127.0.0.1",
            ),
            patch("rtp_llm.distribute.distributed_server.TCPStore") as store,
            patch("rtp_llm.frontend.frontend_worker.TokenizerFactory.create"),
            patch("rtp_llm.frontend.frontend_worker.Pipeline") as pipeline,
            patch("rtp_llm.frontend.frontend_app.FrontendServer"),
            patch(
                "rtp_llm.server.backend_rpc_server_visitor.BackendRPCServerVisitor"
            ) as visitor,
        ):
            FrontendWorker(config, model_config, special_tokens=None)
            self.assertEqual(pipeline.call_args.kwargs["addresses"], expected)
            for pp_size in (1, 2):
                with self.subTest(pp=pp_size):
                    app_config = self.config(
                        pp=pp_size, dp=4, local_size=4, world_rank=4
                    )
                    app = FrontendApp(app_config)
                    app._init_grpc_client()
                    client = app.grpc_client
                    self.assertEqual(client.dp_addresses, expected)
            create_backend_rpc_server_visitor(config, model_config)
            self.assertEqual(visitor.call_args.kwargs["addresses"], expected)
            store.assert_not_called()

    def test_serving_clients_use_configured_prefill_cp(self):
        from rtp_llm.config.exceptions import ExceptionType, FtRuntimeException
        from rtp_llm.config.generate_config import GenerateConfig
        from rtp_llm.config.model_config import ModelConfig
        from rtp_llm.frontend.frontend_worker import FrontendWorker
        from rtp_llm.models.kimi_k3.kimi_k31 import KimiK31ModelConfig
        from rtp_llm.ops import CPRotateMethod, RoleType
        from rtp_llm.server.backend_rpc_server_visitor import (
            create_backend_rpc_server_visitor,
        )

        def create_frontend_visitor(config, model_config):
            return FrontendWorker(
                config, model_config, special_tokens=None
            ).backend_rpc_server_visitor

        for create_visitor in (
            create_frontend_visitor,
            create_backend_rpc_server_visitor,
        ):
            for model_cls, method in (
                (KimiK31ModelConfig, CPRotateMethod.DISABLED),
                (KimiK31ModelConfig, CPRotateMethod.ALL_GATHER),
                (ModelConfig, CPRotateMethod.PREFILL_CP),
            ):
                with self.subTest(client=create_visitor.__name__, method=method):
                    config = self.config(pp=1, world_rank=0)
                    config.role_config.role_type = RoleType.PREFILL
                    config.prefill_cp_config.method = method
                    config.prefill_cp_config.kv_cache_sharded = True
                    set_parallelism_config(
                        config.parallelism_config,
                        0,
                        py_prefill_cp_config=config.prefill_cp_config,
                    )
                    model_config = model_cls()
                    model_config.max_seq_len = 1024
                    model_config.attn_config.tokens_per_block = 16

                    with (
                        patch(
                            "rtp_llm.frontend.frontend_worker.TokenizerFactory.create"
                        ),
                        patch(
                            "rtp_llm.distribute.distributed_server.socket.gethostbyname",
                            return_value="127.0.0.1",
                        ),
                        patch(
                            "rtp_llm.server.backend_rpc_server_visitor.ModelRpcClient"
                        ),
                    ):
                        visitor = create_visitor(config, model_config)
                    self.assertEqual(visitor._cache_key_block_size(), 32)

                    for option, value in (
                        ("calculate_loss", 1),
                        ("return_all_hidden_states", True),
                    ):
                        request = SimpleNamespace(
                            generate_config=GenerateConfig(**{option: value})
                        )
                        if method == CPRotateMethod.DISABLED:
                            visitor.check_prefill_cp_supported(request)
                        else:
                            with self.assertRaisesRegex(
                                FtRuntimeException, option
                            ) as error:
                                visitor.check_prefill_cp_supported(request)
                            self.assertEqual(
                                error.exception.exception_type,
                                ExceptionType.INVALID_PARAMS,
                            )


if __name__ == "__main__":
    unittest.main()
