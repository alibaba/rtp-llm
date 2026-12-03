"""Cross-rank (EP=2) native NVFP4 dispatch/combine and CUDA Graph regression."""

import tempfile
import unittest
from datetime import timedelta

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from rtp_llm.models_py.modules.glm5_mega_moe.test import (
    test_mega_moe_nvfp4 as nvfp4_test,
)


def _worker(rank: int, init_path: str) -> None:
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl",
        init_method="file://" + init_path,
        rank=rank,
        world_size=2,
        timeout=timedelta(minutes=5),
    )
    try:
        for method_name in (
            "test_routed_nvfp4_matches_reference_and_replays_graph",
            "test_fused_shared_expert_matches_reference_and_replays_graph",
        ):
            case = nvfp4_test.MegaMoeNvfp4KernelTest(method_name)
            getattr(case, method_name)()
            dist.barrier()
    finally:
        dist.destroy_process_group()


class MegaMoeNvfp4ExpertParallelTest(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.device_count() >= 2, "Two CUDA GPUs required")
    def test_ep2_reference_and_changed_input_graph_replay(self) -> None:
        if torch.cuda.get_device_capability()[0] != 10:
            self.skipTest("SM100/SM103 required")
        with tempfile.TemporaryDirectory() as directory:
            mp.spawn(_worker, args=(directory + "/init",), nprocs=2, join=True)


if __name__ == "__main__":
    unittest.main()
