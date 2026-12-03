"""Real native allocator verification of GLM hooks; no checkpoint/kernel claim."""

import gc
import sys
import types
import unittest
from unittest import mock

import torch

from rtp_llm.models_py.modules.base.cuda import indexer_workspace
from rtp_llm.utils.model_startup import (
    ModelStartupLifecycle,
    prepare_engine_models,
    register_engine_models,
)
from rtp_llm.utils.phase_allocator import PhaseAllocator
from rtp_llm.utils.test.glm5_startup_test import Executor, Model
from rtp_llm.utils.test.phase_allocator_test import MIB, RUNTIME_SETTINGS, owner


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class Glm5StartupCudaTest(unittest.TestCase):
    def test_loading_weights_runtime_state_and_first_forwards_use_correct_domains(self):
        torch.cuda.set_device(0)
        original = torch.cuda.memory._snapshot()["allocator_settings"][
            "PYTORCH_CUDA_ALLOC_CONF"
        ]
        allocator, models = None, []
        try:
            torch._C._accelerator_setAllocatorSettings(RUNTIME_SETTINGS)
            allocator = PhaseAllocator("cuda:0")
            for draft in (False, True):
                lifecycle = ModelStartupLifecycle(allocator)
                with lifecycle.loading_weights():
                    model = Model([], allocator, draft=draft, device="cuda:0")
                    lifecycle.attach_model(model)
                    model.reference = torch.full(
                        (3 * MIB,), 7, dtype=torch.uint8, device="cuda:0"
                    )
                    model.weight.global_weights["embedding"] = model.reference
                    if draft:
                        model._mtp_topk_buffer_spec = (
                            (1024, 2048),
                            model.reference.device,
                        )
                    models.append(model)
            modules = {
                "rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors.mega_moe": types.SimpleNamespace(
                    MegaMoeExecutor=Executor
                ),
                # No CP communicator in this synthetic single-rank fixture.
                "rtp_llm.models_py.distributed.collective_torch": types.SimpleNamespace(
                    _init_glm5_cp_comm=lambda *a, **kw: None
                ),
            }
            resources = types.SimpleNamespace(
                kv_cache=None, is_speculative=True, is_decode_role=False
            )
            register_engine_models(models)
            with self.assertRaisesRegex(RuntimeError, "not ready"):
                models[0]._startup_lifecycle.forward(
                    models[0], lambda _: None, "prefill"
                )
            with mock.patch.dict(sys.modules, modules):
                prepare_engine_models(models, resources)
            self.assertEqual({owner(m.reference) for m in models}, {allocator.pool_id})
            self.assertEqual(owner(models[1]._mtp_shared_topk_indices), (0, 0))
            workspace = indexer_workspace._get_topk_workspace(torch.device("cuda:0"))
            self.assertEqual(owner(workspace), (0, 0))
            self.assertIs(
                workspace, indexer_workspace._get_topk_workspace(torch.device("cuda:0"))
            )
            for model in models:
                self.assertEqual(
                    owner(model.layers[0].mlp.fused_moe.fused_experts._mega_buf.buffer),
                    (0, 0),
                )
                pointer = model.reference.data_ptr()
                for kind in ("prefill", "decode"):
                    result = model._startup_lifecycle.forward(
                        model,
                        lambda _: model.reference[:8].float()
                        + torch.arange(8, device="cuda:0"),
                        kind,
                    )
                    torch.testing.assert_close(
                        result.cpu(),
                        torch.tensor([7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0]),
                    )
                model.initialize(resources)
                self.assertEqual(model.reference.data_ptr(), pointer)
                self.assertEqual(model._startup_lifecycle._audited_forward_kinds, set())
            allocator.check_runtime()
            large_default = [
                s
                for s in torch.cuda.memory_snapshot()
                if tuple(s["segment_pool_id"]) == (0, 0)
                and s["segment_type"] == "large"
            ]
            self.assertTrue(large_default)
            self.assertTrue(
                all(
                    s["is_expandable"] and s["total_size"] % (1024 * MIB) == 0
                    for s in large_default
                )
            )
            loading_large = [
                s
                for s in torch.cuda.memory_snapshot()
                if tuple(s["segment_pool_id"]) == allocator.pool_id
                and s["segment_type"] == "large"
            ]
            self.assertTrue(loading_large)
            self.assertTrue(
                all(s["total_size"] % (20 * MIB) == 0 for s in loading_large)
            )
            # A readonly weight replaced from the runtime domain must be caught
            # at the next ownership checkpoint, rather than silently accepted.
            models[0].reference = models[0].reference.clone()
            with self.assertRaisesRegex(RuntimeError, "allocation domain"):
                models[0]._startup_lifecycle._checkpoint(models[0], "injected_repack")
        finally:
            models.clear()
            model = lifecycle = workspace = result = None
            indexer_workspace._persistent_topk_workspace.clear()
            if allocator is not None:
                allocator.close()
            gc.collect()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch._C._accelerator_setAllocatorSettings(original)


if __name__ == "__main__":
    unittest.main()
