import itertools
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import MagicMock, patch

from rtp_llm.config.py_config_modules import PyEnvConfigs
from rtp_llm.distribute.distributed_server import (
    DistributedServer,
    get_local_world_info,
    get_master,
)
from rtp_llm.distribute.worker_info import HostInfo
from rtp_llm.distribute.worker_topology import WorkerTopology
from rtp_llm.utils.gang_info import GangInfoReader
from rtp_llm.utils.scr import network


class ScrVipIntegrationTest(unittest.TestCase):
    def test_custom_annotation_path_used_by_scr_and_original_c2_discovery(self):
        configs = PyEnvConfigs()
        pc = configs.parallelism_config
        pc.world_size, pc.local_world_size = 4, 2
        pc.world_rank, pc.local_rank = 2, 0
        rows = {
            "model-rank-0": {"ip": "22.0.1.2", "real_ip": "10.0.0.2", "port": 1234},
            "model-rank-1": {"ip": "22.0.1.3", "real_ip": "10.0.0.3"},
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "custom-annotations"
            configs.distribute_config.gang_annocation_path = str(path)
            path.write_text(
                'unrelated="value"\napp.c2.io/biz-detail-ganginfo='
                + json.dumps(json.dumps(rows))
                + "\n"
            )
            with patch.dict(
                os.environ,
                {
                    "RTPLLM_ENABLE_SCR": "1",
                    "SCR_PHASE": "checkpoint",
                    "RANK_ID": "1",
                    "RANK_SIZE": "2",
                },
                clear=True,
            ), patch.object(network, "validate_device"):
                self.assertEqual(
                    get_master(configs.distribute_config, pc), ("22.0.1.2", "1234")
                )
                world = get_local_world_info(
                    configs.server_config, configs.distribute_config, pc
                )
                self.assertEqual(world.self.ip, "22.0.1.3")
            # The original C2 path still preserves the annotation's port and
            # does not impose SCR rank/real_ip/network requirements.
            path.write_text(
                "app.c2.io/biz-detail-ganginfo="
                + json.dumps(
                    json.dumps(
                        {
                            "model_part0": {"ip": "10.0.0.2", "port": 1234},
                        }
                    )
                )
                + "\n"
            )
            with patch.dict(
                os.environ, {"RTPLLM_ENABLE_SCR": "0"}, clear=True
            ), patch.object(network, "validate_device") as device:
                self.assertEqual(
                    get_master(configs.distribute_config, pc), ("10.0.0.2", "1234")
                )
                device.assert_not_called()
                # Explicit leader configuration must retain priority over C2.
                configs.distribute_config.leader_address = "10.0.0.9"
                path.unlink()
                self.assertEqual(
                    get_master(configs.distribute_config, pc), ("10.0.0.9", "")
                )

    def test_serving_children_keep_their_node_world_rank(self):
        from rtp_llm import start_dash_sc_server, start_frontend_server

        for launcher, entry, module_name in (
            (
                start_frontend_server,
                start_frontend_server.start_frontend_server,
                "rtp_llm.frontend.frontend_app",
            ),
            (
                start_dash_sc_server,
                start_dash_sc_server.start_dash_sc_server,
                "rtp_llm.dash_sc",
            ),
        ):
            for node_rank in (0, 2):
                for local_rank, tp_size in itertools.product((0, 1), (1, 2, 4)):
                    with self.subTest(
                        launcher=launcher.__name__,
                        node_rank=node_rank,
                        local_rank=local_rank,
                        tp_size=tp_size,
                    ):
                        configs = PyEnvConfigs()
                        pc = configs.parallelism_config
                        pc.world_size, pc.local_world_size = 4, 2
                        pc.tp_size, pc.dp_size, pc.ep_size = tp_size, 4 // tp_size, 4
                        pc.world_rank = node_rank
                        app_type = MagicMock()
                        module = ModuleType(module_name)
                        if launcher is start_frontend_server:
                            module.FrontendApp = app_type
                        else:
                            module.DashScApp = app_type
                        with patch.dict(
                            sys.modules, {module_name: module}
                        ), patch.object(
                            launcher, "_install_hot_hook_runtime"
                        ), patch.object(
                            launcher, "set_global_controller"
                        ), patch.object(
                            launcher, "setproctitle"
                        ):
                            entry(node_rank + local_rank, 0, None, configs)
                        self.assertEqual(pc.world_rank, node_rank + local_rank)
                        self.assertEqual(pc.local_rank, local_rank)
                        self.assertEqual(
                            pc.dp_rank, (node_rank + local_rank) // tp_size
                        )
                        app_type.return_value.start.assert_called_once()

    def test_vip_is_used_for_store_registration_frontend_and_restore(self):
        for rank in range(4):
            with self.subTest(rank=rank):
                configs = PyEnvConfigs()
                pc = configs.parallelism_config
                pc.world_size, pc.local_world_size = 4, 2
                pc.tp_size = 4
                pc.world_rank, pc.local_rank = rank, rank % 2
                configs.server_config.ip = "10.0.0.3"
                configs.server_config.start_port = 22290
                configs.server_config.worker_info_port_num = 10
                with patch.dict(
                    os.environ,
                    {
                        "RTPLLM_ENABLE_SCR": "1",
                        "SCR_PHASE": "checkpoint",
                        "RANK_ID": str(rank // 2),
                        "RANK_SIZE": "2",
                    },
                    clear=True,
                ), patch.object(
                    network, "topology", return_value={0: "22.0.1.2", 1: "22.0.1.3"}
                ), patch(
                    "rtp_llm.distribute.distributed_server.get_master",
                    return_value=("22.0.1.2", "22290"),
                ), patch(
                    "rtp_llm.distribute.distributed_server.TCPStore"
                ) as store:
                    pc.world_rank, pc.local_rank = rank // 2 * 2, 0
                    with patch.object(DistributedServer, "bootstrap"):
                        server = DistributedServer(configs)
                        server.start()
                    self.assertEqual(store.call_args.args[:2], ("22.0.1.2", 22289))
                    hosts = (HostInfo("22.0.1.2:22290", 10), HostInfo("22.0.1.3:22290", 10))
                    self.assertEqual(server.local_host, hosts[rank // 2])
                    server.hosts = hosts
                    configs.distribute_config.world_info = server.world_info
                    pc.world_rank, pc.local_rank = rank, rank % 2
                    with patch("rtp_llm.distribute.worker_topology.TCPStore") as registry:
                        worker = WorkerTopology(configs)
                        if rank == 0:
                            registry.return_value.set.assert_called_once_with(
                                "registry_rank_address_0", "22.0.1.2:22290"
                            )
                        else:
                            registry.assert_not_called()
                    self.assertEqual(worker.get_nccl_init_port(), 22279)
                    world = get_local_world_info(
                        configs.server_config, configs.distribute_config, pc
                    )
                    self.assertEqual(
                        [m.ip for m in world.members],
                        [f"22.0.1.{2 + rank // 2}"] * 2,
                    )
                    restored = network.resolve_world_info(
                        world, pc, GangInfoReader.from_config(configs.distribute_config)
                    )
                    self.assertEqual(restored.self.ip, world.self.ip)
                    self.assertEqual(restored.self.server_port, world.self.server_port)
                    world.members[0].ip = "21.0.0.1"
                    with self.assertRaisesRegex(RuntimeError, "cannot change"):
                        network.resolve_world_info(
                            world,
                            pc,
                            GangInfoReader.from_config(configs.distribute_config),
                        )

    def test_cpp_broadcast_converts_group_root_for_nonzero_tp_and_dp_groups(self):
        from rtp_llm.models_py.distributed import collective_torch as ct

        pc = PyEnvConfigs().parallelism_config
        pc.world_size, pc.tp_size, pc.dp_size = 4, 2, 2
        for key, mode, rank, members in (("TP1", 0, 2, [2, 3]), ("DP1", 1, 3, [1, 3])):
            for root in (0, 1):
                with self.subTest(group=key, root=root):
                    group = MagicMock()
                    group.size.return_value = 2
                    native = ModuleType("librtp_compute_ops")
                    native.register_comm_ops = MagicMock()
                    tensor = MagicMock(is_cuda=True)
                    with patch.dict(
                        sys.modules, {"librtp_compute_ops": native}
                    ), patch.object(ct, "_group_map", {key: group}), patch.object(
                        ct, "_parallelism_config", pc
                    ), patch.object(
                        ct.torch.distributed, "get_rank", return_value=rank
                    ), patch.object(
                        ct.torch.distributed,
                        "get_global_rank",
                        side_effect=lambda pg, r: members[r],
                    ) as to_global, patch.object(
                        ct.torch.distributed, "broadcast"
                    ) as broadcast, patch.object(
                        ct.torch.cuda, "current_device", return_value=0
                    ):
                        ct._register_process_groups_to_cpp()
                        callback = native.register_comm_ops.call_args.args[0]
                        callback([tensor], root, mode)
                        to_global.assert_called_once_with(group, root)
                        broadcast.assert_called_once_with(
                            tensor, members[root], group=group
                        )


if __name__ == "__main__":
    unittest.main()
