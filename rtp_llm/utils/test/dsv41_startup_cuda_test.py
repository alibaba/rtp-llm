"""V4.1 production startup hooks against real native CUDA allocation domains."""

import gc
import types
import unittest
from unittest import mock

import torch

from rtp_llm.utils.model_startup import prepare_engine_models, register_engine_models
from rtp_llm.utils.phase_allocator import PhaseAllocator
from rtp_llm.utils.test import dsv41_startup_test as fixture
from rtp_llm.utils.test.phase_allocator_test import MIB, RUNTIME_SETTINGS, owner


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class Dsv41StartupCudaTest(unittest.TestCase):
    setUp = fixture.Dsv41StartupTest.setUp
    model = fixture.Dsv41StartupTest.model

    def test_target_commit_vision_and_engram_weights_keep_loading_ownership(self):
        torch.cuda.set_device(0)
        original = torch.cuda.memory._snapshot()["allocator_settings"][
            "PYTORCH_CUDA_ALLOC_CONF"
        ]
        allocator, models, vision = None, [], None
        try:
            torch._C._accelerator_setAllocatorSettings(RUNTIME_SETTINGS)
            self.allocator = allocator = PhaseAllocator("cuda:0")
            for commit in (False, True):
                model = self.model(commit=commit)
                with model._startup_lifecycle.loading_weights():
                    model.weight.global_weights["embedding"] = torch.full(
                        (3 * MIB,), 7, dtype=torch.uint8, device="cuda:0"
                    )
                models.append(model)

            def load_vision():
                part = torch.nn.Module()
                part.weight = torch.full(
                    (3 * MIB,), 9, dtype=torch.uint8, device="cuda:0"
                )
                part.cache = {}
                return part

            vision = models[0]._startup_lifecycle.load_weight_component(
                "vision", load_vision
            )

            def extra(weights):
                models[0]._engram_hash_state = types.SimpleNamespace(
                    _device_buffers={
                        torch.device("cuda:0"): (torch.ones(16, device="cuda:0"),)
                    }
                )

            models[0]._load_extra_weights = extra
            fixture.V41.Dsv4SharedRuntimeBufferStore.enable_mtp_hidden()
            register_engine_models(models)
            context = dict(
                is_speculative=True,
                is_decode_role=False,
                max_context_batch_size=2,
                max_batch_tokens_size=24,
            )
            with mock.patch.object(
                fixture.V41,
                "V4Transformer",
                side_effect=lambda args, mw: fixture.Transformer(
                    next(m for m in models if m._v4_args is args), mw
                ),
                create=True,
            ):
                prepare_engine_models(models, context)
            for model in models:
                self.assertEqual(owner(model.v4.embed.weight), allocator.pool_id)
                torch.testing.assert_close(
                    model.v4.embed.weight[:8].cpu(),
                    torch.full((8,), 7, dtype=torch.uint8),
                )
            self.assertEqual(owner(vision.weight), allocator.pool_id)
            constants = next(
                iter(models[0]._engram_hash_state._device_buffers.values())
            )[0]
            self.assertEqual(owner(constants), allocator.pool_id)
            self.assertEqual(
                owner(models[0]._shared_runtime_buffers._mtp_hidden_storage), (0, 0)
            )
            self.assertEqual(
                owner(
                    models[0].v4.layers[0].ffn.fused_moe.fused_experts._mega_buf.buffer
                ),
                (0, 0),
            )
            group = types.SimpleNamespace(
                tag="swa",
                kv_cache_base=torch.ones(
                    (3 * MIB, 1), dtype=torch.uint8, device="cuda:0"
                ),
                kv_scale_base=None,
            )
            cache = types.SimpleNamespace(
                layer_count=1, get_layer_cache_groups=lambda _: [group]
            )
            resources = types.SimpleNamespace(kv_cache=cache, **context)
            models[0].initialize(resources)
            vision.cache["image"] = torch.ones(
                3 * MIB, dtype=torch.uint8, device="cuda:0"
            )
            with mock.patch.object(
                fixture.BASE,
                "get_attention_inputs_value",
                side_effect=lambda inputs: inputs.attention_inputs,
                create=True,
            ):
                for prefill in (True, False):
                    inputs = types.SimpleNamespace(
                        attention_inputs=types.SimpleNamespace(is_prefill=prefill)
                    )
                    models[0].startup_forward(
                        lambda _: models[0].v4.embed.weight[:8].float(), inputs
                    )
            self.assertEqual(
                models[0]._startup_lifecycle._audited_forward_kinds,
                {"prefill", "decode"},
            )
            segments = [
                s
                for s in torch.cuda.memory_snapshot()
                if tuple(s["segment_pool_id"]) == (0, 0)
                and s["segment_type"] == "large"
            ]
            self.assertTrue(segments)
            self.assertTrue(
                all(
                    s["is_expandable"] and s["total_size"] % (1024 * MIB) == 0
                    for s in segments
                )
            )
            allocator.check_runtime()
            vision.weight = vision.weight.clone()
            with self.assertRaisesRegex(RuntimeError, "allocation domain"):
                models[0]._startup_lifecycle._checkpoint(
                    models[0], "injected_vision_repack"
                )
        finally:
            fixture.V41.Dsv4SharedRuntimeBufferStore._reset_for_test()
            models.clear()
            model = vision = constants = group = cache = resources = None
            if allocator is not None:
                allocator.close()
            gc.collect()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch._C._accelerator_setAllocatorSettings(original)


if __name__ == "__main__":
    unittest.main()
