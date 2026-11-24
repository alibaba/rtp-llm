import unittest

from rtp_llm.config.engine_config import update_worker_addrs
from rtp_llm.distribute.distributed_server import WorldInfo
from rtp_llm.distribute.worker_info import WorkerInfo
from rtp_llm.ops import ParallelismConfig, RuntimeConfig


class ShutdownWorkerAddrsTest(unittest.TestCase):
    def test_shutdown_members_include_all_dp_ranks_in_world_order(self):
        parallelism = ParallelismConfig()
        parallelism.world_size = 16
        parallelism.local_world_size = 4
        parallelism.world_rank = parallelism.local_rank = 3
        parallelism.dp_size = 16
        parallelism.tp_size = 1
        parallelism.dp_rank = 3
        runtime = RuntimeConfig()
        members = [
            WorkerInfo(
                world_rank=rank,
                ip=f"host{rank // 4}",
                local_rank=rank % 4,
                name=f"worker{rank}",
                server_port=8000,
                worker_info_port_num=10,
            )
            for rank in range(16)
        ]
        world = WorldInfo(
            members=members[::-1],
            master=members[0],
            self=members[3],
            num_nodes=4,
            initialized=True,
        )
        update_worker_addrs(runtime, parallelism, world)
        self.assertEqual(runtime.worker_grpc_addrs, ["host0:8031"])
        self.assertEqual(
            runtime.shutdown_worker_grpc_addrs,
            [f"{member.ip}:{member.rpc_server_port}" for member in members],
        )


if __name__ == "__main__":
    unittest.main()
