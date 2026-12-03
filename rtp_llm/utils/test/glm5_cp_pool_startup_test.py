"""Real NCCL allocator pools must be audited separately from native runtime."""

import gc
import os
import sys
import tempfile
import types
import unittest
from unittest import mock

import torch
import torch.distributed as dist

from rtp_llm.models_py.distributed import pynccl_cp
from rtp_llm.utils.model_startup import ModelStartupLifecycle, prepare_engine_models
from rtp_llm.utils.phase_allocator import PhaseAllocator
from rtp_llm.utils.test.glm5_startup_test import Executor, Model
from rtp_llm.utils.test.phase_allocator_test import MIB, RUNTIME_SETTINGS, owner


@unittest.skipUnless(
    torch.cuda.is_available() and dist.is_nccl_available(), "CUDA/NCCL required"
)
class Glm5CpPoolStartupTest(unittest.TestCase):
    def test_registered_nccl_pool_is_external_and_loading_pool_is_rejected(self):
        torch.cuda.set_device(0)
        original = torch.cuda.memory._snapshot()["allocator_settings"][
            "PYTORCH_CUDA_ALLOC_CONF"
        ]
        allocator = model = pool = group = None
        created_group = False
        rendezvous_fd, rendezvous = tempfile.mkstemp(prefix="glm5_cp_pool_", dir="/tmp")
        os.close(rendezvous_fd)
        bases, pools = {}, {}
        try:
            torch._C._accelerator_setAllocatorSettings(RUNTIME_SETTINGS)
            allocator = PhaseAllocator("cuda:0")
            if not dist.is_initialized():
                dist.init_process_group(
                    "nccl",
                    init_method="file://" + rendezvous,
                    rank=0,
                    world_size=1,
                    device_id=torch.device("cuda:0"),
                )
                created_group = True
            group = dist.group.WORLD
            pool = torch.cuda.MemPool(
                group._get_backend(torch.device("cuda:0")).mem_allocator
            )
            pools[(group, 0)] = pool
            lifecycle = ModelStartupLifecycle(allocator)
            with lifecycle.loading_weights():
                model = Model([], allocator, device="cuda:0")
                lifecycle.attach_model(model)
                model.reference = torch.ones(
                    3 * MIB, dtype=torch.uint8, device="cuda:0"
                )
                model.weight.global_weights["embedding"] = model.reference

            def cp_init(*args, **kwargs):
                with torch.cuda.use_mem_pool(pool):
                    bases[(group, 0, "indexer_k", torch.uint8)] = torch.empty(
                        1 << 20, dtype=torch.uint8, device="cuda:0"
                    )

            dependencies = {
                "rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors.mega_moe": types.SimpleNamespace(
                    MegaMoeExecutor=Executor
                ),
                "rtp_llm.models_py.distributed.collective_torch": types.SimpleNamespace(
                    _init_glm5_cp_comm=cp_init
                ),
            }
            with mock.patch.dict(sys.modules, dependencies), mock.patch.object(
                pynccl_cp, "_SYMM_BASES", bases
            ), mock.patch.object(pynccl_cp, "_SYMM_POOLS", pools):
                prepare_engine_models(
                    [model], dict(is_speculative=False, is_decode_role=False)
                )
                name, tensor = next(pynccl_cp.startup_tensors(torch.device("cuda:0")))
                self.assertEqual(owner(tensor), pool.id)
                self.assertNotEqual(pool.id, (0, 0))
                inventory = lifecycle._runtime_inventory(model, [(name, tensor)])
                self.assertEqual(inventory[name]["pool_id"], pool.id)
                self.assertTrue(inventory[name]["external_allocator"])
                # Unknown custom pool tensors do not acquire a blanket exemption.
                with self.assertRaisesRegex(RuntimeError, "allocation domain"):
                    lifecycle._runtime_inventory(
                        model, [(name, tensor), ("unknown", tensor)]
                    )
                for invalid_pool in ((0, 0), allocator.pool_id):
                    with mock.patch.object(
                        model,
                        "startup_runtime_pools",
                        return_value=[(name, invalid_pool)],
                    ):
                        with self.assertRaisesRegex(
                            RuntimeError, "Invalid external runtime allocation domain"
                        ):
                            lifecycle._runtime_inventory(model, [(name, tensor)])
                # A genuine loading-pool storage cannot masquerade as a CP window.
                bases[(group, 0, "indexer_k", torch.uint8)] = model.reference
                with self.assertRaisesRegex(RuntimeError, "allocation domain"):
                    lifecycle._checkpoint(model, "invalid_cp_weight_alias")
        finally:
            bases.clear()
            pools.clear()
            model = lifecycle = tensor = None
            from rtp_llm.models_py.modules.base.cuda.indexer_workspace import (
                _persistent_topk_workspace,
            )

            _persistent_topk_workspace.clear()
            gc.collect()
            if allocator is not None:
                allocator.close()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            pool = None
            gc.collect()
            if created_group:
                dist.destroy_process_group()
            if os.path.exists(rendezvous):
                os.unlink(rendezvous)
            torch._C._accelerator_setAllocatorSettings(original)


if __name__ == "__main__":
    unittest.main()
