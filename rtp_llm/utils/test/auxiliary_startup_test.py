"""Auxiliary vision weight components share the target's loading lifecycle."""

import types
import unittest

import torch

from rtp_llm.utils.model_startup import ModelStartupLifecycle, iter_module_tensors
from rtp_llm.utils.test.dsv41_startup_test import COMMON, load_source
from rtp_llm.utils.test.glm5_startup_test import TensorAllocator


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.ones(8)
        self.kv_cache = None

    def _bind_init_resources(self, resource):
        self.kv_cache = resource.kv_cache

    def _prepare_startup(self, resource):
        pass

    def _materialize_startup_weights(self):
        pass

    def _initialize_startup_runtime(self):
        self.scratch = torch.ones(8)

    def startup_tensors(self):
        return iter_module_tensors(self)

    def startup_kv_tensors(self):
        return iter(())


class AuxiliaryStartupTest(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.model = Model()
        self.lifecycle = ModelStartupLifecycle(TensorAllocator(self.events))
        with self.lifecycle.loading_weights():
            pass
        self.resources = types.SimpleNamespace(kv_cache=None)

    def component(self):
        self.assertEqual(self.events[-1], "load_vision.enter")
        part = torch.nn.Module()
        part.weight = torch.ones(8)
        part.cache = {}
        return types.SimpleNamespace(mm_part=part)

    def test_vision_weights_join_loading_and_later_cache_is_runtime(self):
        owner = self.lifecycle.load_weight_component(
            "vision", self.component, lambda obj: obj.mm_part
        )
        self.lifecycle.initialize(self.model, self.resources)
        self.assertIn("aux.vision..weight", self.lifecycle._weights)
        self.assertLess(
            self.events.index("load_vision.exit"), self.events.index("retire")
        )
        owner.mm_part.cache["image"] = torch.ones(4)
        self.lifecycle._checkpoint(self.model, "image.cached")
        self.assertNotIn("aux.vision..cache.image", self.lifecycle._weights)
        owner.mm_part.weight = owner.mm_part.weight.clone()
        with self.assertRaisesRegex(RuntimeError, "Resident weight"):
            self.lifecycle._checkpoint(self.model, "vision.repacked")

    def test_registration_rejects_duplicate_and_post_retirement_loading(self):
        self.lifecycle.load_weight_component(
            "vision", self.component, lambda obj: obj.mm_part
        )
        with self.assertRaisesRegex(ValueError, "component"):
            self.lifecycle.load_weight_component(
                "vision", self.component, lambda obj: obj.mm_part
            )
        self.setUp()
        self.lifecycle.initialize(self.model, self.resources)
        with self.assertRaisesRegex(RuntimeError, "startup"):
            self.lifecycle.load_weight_component(
                "vision", self.component, lambda obj: obj.mm_part
            )

    def test_auxiliary_load_failure_fails_startup_and_releases_pool(self):
        def fail():
            raise ValueError("vision checkpoint failed")

        with self.assertRaisesRegex(ValueError, "checkpoint"):
            self.lifecycle.load_weight_component("vision", fail)
        self.assertEqual(self.lifecycle.state, "failed")
        self.assertIn("close", self.events)

    def test_multimodal_factory_scopes_only_weight_construction(self):
        def mixin(*args):
            self.events.append("vision.weights")
            part = torch.nn.Module()
            part.weight = torch.ones(8)
            wrapper = types.SimpleNamespace(visual=part)
            return types.SimpleNamespace(
                mm_part=wrapper, startup_weight_module=lambda: wrapper.visual
            )

        def engine(*args, **kwargs):
            self.assertEqual(self.events[-1], "load_vision.exit")
            return types.SimpleNamespace(mm_part=args[0])

        factory = load_source(
            "dsv41_mm_factory_startup_under_test",
            "multimodal/multimodal_mixin_factory.py",
            {
                **COMMON,
                "get_multimodal_mixin_cls": lambda _: mixin,
                "MMProcessEngine": engine,
            },
        )
        config = types.SimpleNamespace(
            mm_model_config=types.SimpleNamespace(is_multimodal=True),
            model_type="deepseek_v41",
            compute_dtype=torch.bfloat16,
            mm_related_params=object(),
            ckpt_path="fixture",
        )
        engine_config = types.SimpleNamespace(
            load_config=types.SimpleNamespace(load_method="fixture"),
            profiling_debug_logging_config=None,
            kv_cache_config=None,
        )
        result = factory.MultimodalMixinFactory.create_multimodal_process_engine(
            config, engine_config, object(), startup_lifecycle=self.lifecycle
        )
        self.lifecycle.initialize(self.model, self.resources)
        self.assertIs(
            self.lifecycle._weight_components["vision"], result.mm_part.visual
        )
        self.assertLess(
            self.events.index("load_vision.enter"), self.events.index("vision.weights")
        )
        self.assertLess(
            self.events.index("vision.weights"), self.events.index("load_vision.exit")
        )


if __name__ == "__main__":
    unittest.main()
