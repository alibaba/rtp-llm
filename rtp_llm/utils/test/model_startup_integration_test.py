"""Exercise the real shared loader/model entries with lightweight model hooks."""

import os
import types
import unittest
from unittest import mock

import torch

from rtp_llm.models.base_model import BaseModel
from rtp_llm.models_py.model_desc.deepseek_v4_model import DeepSeekV4Model
from rtp_llm.models_py.model_desc.module_base import GptModelBase
from rtp_llm.ops import TaskType
from rtp_llm.utils.model_startup import (
    ModelStartupLifecycle,
    assert_engine_models_ready,
    prepare_engine_models,
    register_engine_models,
)
from rtp_llm.utils.test.model_startup_test import Allocator, Model


class SharedModel(GptModelBase, Model):
    def __init__(self, events):
        torch.nn.Module.__init__(self)
        Model.__init__(self, events)

    _bind_init_resources = Model._bind_init_resources
    startup_tensors = Model.startup_tensors
    startup_kv_tensors = Model.startup_kv_tensors


class ModelStartupIntegrationTest(unittest.TestCase):
    def test_standard_model_can_audit_weights_without_a_conversion_phase(self):
        events = []
        allocator = Allocator(events)
        model = GptModelBase.__new__(GptModelBase)
        torch.nn.Module.__init__(model)
        model.parallelism_config = types.SimpleNamespace(tp_size=1)
        model.audit_phase_allocator_tensors = True
        model.startup_tensors = mock.Mock(return_value=())
        lifecycle = ModelStartupLifecycle(allocator)
        with lifecycle.loading_weights():
            lifecycle.attach_model(model)
        register_engine_models([model])
        prepare_engine_models([model], {})
        self.assertGreaterEqual(model.startup_tensors.call_count, 2)
        self.assertNotIn("convert_weights.enter", events)
        self.assertEqual(events.count("retire"), 1)

    def ordinary_model(self, allocator):
        model = GptModelBase.__new__(GptModelBase)
        torch.nn.Module.__init__(model)
        model.parallelism_config = types.SimpleNamespace(tp_size=1)
        model.startup_tensors = mock.Mock(side_effect=AssertionError("tensor walk"))
        model.component = torch.nn.Module()
        model.shared_component = model.component
        model.component.initialize_phase_runtime = mock.Mock(
            side_effect=lambda: allocator.events.append("component.runtime")
        )
        model.unrelated = torch.nn.Module()
        model.unrelated.initialize_runtime = mock.Mock(
            side_effect=AssertionError("unrelated API")
        )
        lifecycle = ModelStartupLifecycle(allocator)
        with lifecycle.loading_weights():
            lifecycle.attach_model(model)
        return model

    def test_ordinary_target_and_staged_draft_share_retirement(self):
        events = []
        allocator = Allocator(events)
        target = self.ordinary_model(allocator)
        bind = target._bind_init_resources

        def bind_target(resources):
            events.append("target.bind")
            return bind(resources)

        target._bind_init_resources = bind_target
        draft = SharedModel(events)
        lifecycle = ModelStartupLifecycle(allocator)
        with lifecycle.loading_weights():
            lifecycle.attach_model(draft)
        models = [target, draft]
        register_engine_models(models)
        with mock.patch(
            "rtp_llm.models_py.distributed.collective_torch._init_glm5_cp_comm"
        ) as init_cp:
            self.assertTrue(prepare_engine_models(models, {}))
            init_cp.assert_called_once_with(target.parallelism_config, for_runtime=True)
        self.assertTrue(assert_engine_models_ready(models))
        group = types.SimpleNamespace(kv_cache_base=torch.empty(8), kv_scale_base=None)
        temporary, production = (
            types.SimpleNamespace(
                layer_count=n, get_layer_cache_groups=lambda _: [group]
            )
            for n in (1, 2)
        )
        for cache in (temporary, None, production):
            target.initialize(types.SimpleNamespace(kv_cache=cache))
            self.assertIs(target.kv_cache, cache)
        self.assertEqual(events.count("convert_weights.enter"), 1)
        self.assertEqual(events.count("retire"), 1)
        self.assertLess(events.index("convert_weights.exit"), events.index("retire"))
        self.assertLess(events.index("retire"), events.index("target.bind"))
        self.assertLess(events.index("retire"), events.index("component.runtime"))
        self.assertEqual(events.count("component.runtime"), 1)
        self.assertEqual(events.count("runtime"), 1)
        target.startup_tensors.assert_not_called()

    def test_custom_initialize_needs_staged_hooks(self):
        class CustomBinding(GptModelBase):
            def initialize(self, resources):
                return True

        model = CustomBinding.__new__(CustomBinding)
        torch.nn.Module.__init__(model)
        allocator = Allocator([])
        lifecycle = ModelStartupLifecycle(allocator)
        with self.assertRaisesRegex(TypeError, "GptModelBase.initialize"):
            with lifecycle.loading_weights():
                lifecycle.attach_model(model)
        self.assertEqual(lifecycle.state, "failed")
        self.assertIn("close", allocator.events)

    def test_ordinary_auxiliary_loader_accepts_plain_wrapper(self):
        allocator = Allocator([])
        model = self.ordinary_model(allocator)
        wrapper = object()
        getter = mock.Mock(side_effect=AssertionError("auxiliary inventory"))
        result = model._startup_lifecycle.load_weight_component(
            "vision", lambda: wrapper, getter
        )
        self.assertIs(result, wrapper)
        getter.assert_not_called()
        self.assertEqual(
            allocator.events[-2:], ["load_vision.enter", "load_vision.exit"]
        )
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            model._startup_lifecycle.load_weight_component("vision", lambda: wrapper)

    def test_ordinary_component_failure_aborts_engine_group(self):
        allocator = Allocator([])
        target = self.ordinary_model(allocator)
        draft = self.ordinary_model(allocator)
        draft.component.initialize_phase_runtime.side_effect = ValueError("workspace")
        register_engine_models([target, draft])
        with self.assertRaisesRegex(ValueError, "workspace"):
            prepare_engine_models([target, draft], {})
        self.assertEqual(target._startup_lifecycle.state, "failed")
        self.assertEqual(draft._startup_lifecycle.state, "failed")
        self.assertIn("close", allocator.events)

    def test_default_loader_guards(self):
        model = BaseModel.__new__(BaseModel)
        model.parallelism_config = types.SimpleNamespace(pp_size=1)
        model.hw_kernel_config = types.SimpleNamespace(enable_cuda_graph=False)
        model.model_config = types.SimpleNamespace(task_type=TaskType.LANGUAGE_MODEL)
        with mock.patch("rtp_llm.device.device_type.is_cuda", return_value=True):
            model._validate_phase_allocator_engine(False)
            with self.assertRaisesRegex(ValueError, "Python"):
                model._validate_phase_allocator_engine(True)
            model.model_config.task_type = TaskType.DENSE_EMBEDDING
            with self.assertRaisesRegex(ValueError, "language"):
                model._validate_phase_allocator_engine(False)
            model.model_config.task_type = TaskType.LANGUAGE_MODEL
            model.hw_kernel_config.enable_cuda_graph = True
            with self.assertRaisesRegex(ValueError, "graph"):
                model._validate_phase_allocator_engine(False)
            model.hw_kernel_config.enable_cuda_graph = False
            model.parallelism_config.pp_size = 2
            with self.assertRaisesRegex(ValueError, "PP1"):
                model._validate_phase_allocator_engine(False)
        model.parallelism_config.pp_size = 1
        with mock.patch("rtp_llm.device.device_type.is_cuda", return_value=False):
            with self.assertRaisesRegex(ValueError, "CUDA"):
                model._validate_phase_allocator_engine(False)

    def test_target_verify_is_a_decode_audit_even_with_prefill_shaped_inputs(self):
        model = GptModelBase.__new__(GptModelBase)
        torch.nn.Module.__init__(model)
        model.kv_cache = object()
        attn = types.SimpleNamespace(is_prefill=True, is_target_verify=True)
        inputs = types.SimpleNamespace(attention_inputs=attn)
        with mock.patch(
            "rtp_llm.models_py.model_desc.module_base.get_attention_inputs_value",
            return_value=attn,
        ):
            self.assertEqual(model.startup_forward_kind(inputs), "decode")

    def test_empty_kv_group_is_rejected_at_binding_checkpoint(self):
        model = GptModelBase.__new__(GptModelBase)
        torch.nn.Module.__init__(model)
        group = types.SimpleNamespace(
            tag="swa", kv_cache_base=torch.empty(0), kv_scale_base=None
        )
        model.kv_cache = types.SimpleNamespace(
            layer_count=1, get_layer_cache_groups=lambda _: [group]
        )
        with self.assertRaisesRegex(RuntimeError, "KV.*empty"):
            list(model.startup_kv_tensors())

    def test_missing_kv_groups_are_rejected(self):
        model = GptModelBase.__new__(GptModelBase)
        torch.nn.Module.__init__(model)
        model.kv_cache = types.SimpleNamespace(
            layer_count=1, get_layer_cache_groups=lambda _: []
        )
        with self.assertRaisesRegex(RuntimeError, "KV.*groups"):
            list(model.startup_kv_tensors())

    def test_common_model_initialize_drives_all_hooks(self):
        events = []
        model = SharedModel(events)
        model._startup_lifecycle = lifecycle = ModelStartupLifecycle(Allocator(events))
        with lifecycle.loading_weights():
            pass
        model.initialize(types.SimpleNamespace(kv_cache=None))
        self.assertEqual(lifecycle.state, "ready")
        self.assertEqual(events.count("convert"), 1)
        model.initialize(types.SimpleNamespace(kv_cache=object()))
        self.assertEqual(events.count("convert"), 1)

    def test_dsv4_initialize_delegates_to_shared_coordinator(self):
        model = DeepSeekV4Model.__new__(DeepSeekV4Model)
        torch.nn.Module.__init__(model)
        model._startup_lifecycle = types.SimpleNamespace(
            initialize=mock.Mock(return_value=True)
        )
        with mock.patch.object(
            model, "_initialize_impl", side_effect=AssertionError("legacy path")
        ):
            self.assertTrue(model.initialize(types.SimpleNamespace(kv_cache=None)))
        model._startup_lifecycle.initialize.assert_called_once()

    def test_dsv4_direct_forward_cannot_skip_shared_guard(self):
        model = DeepSeekV4Model.__new__(DeepSeekV4Model)
        torch.nn.Module.__init__(model)
        model._startup_lifecycle = types.SimpleNamespace(
            forward=mock.Mock(return_value="guarded")
        )
        self.assertEqual(model.forward(object()), "guarded")
        model._startup_lifecycle.forward.assert_called_once()

    def test_common_loader_covers_python_model_construction(self):
        model = BaseModel.__new__(BaseModel)
        model.parallelism_config = types.SimpleNamespace(pp_size=1)
        model.hw_kernel_config = types.SimpleNamespace(enable_cuda_graph=False)
        model.model_config = types.SimpleNamespace(
            ckpt_path="test", task_type=TaskType.LANGUAGE_MODEL
        )
        model.resident_weights_config = types.SimpleNamespace(enable=False)
        model._resident_weights = None
        model._init_custom_module = lambda: events.append("custom")

        def create_loader():
            events.append("loader")
            return types.SimpleNamespace(_py_eplb=None)

        model.create_model_loader = create_loader
        model._get_device_str = lambda: "cuda:0"
        model._weight_alias_names = set()
        model.device = "cuda:0"
        model.weight = object()
        events = []
        allocator = Allocator(events)
        model._load = lambda _: events.append("load")

        def create():
            self.assertEqual(events[-1], "load")
            self.assertNotIn("load_weights.exit", events)
            model.py_model = SharedModel(events)

        model._create_python_model = create
        with mock.patch.dict(os.environ, {"DSV4_PHASE_ALLOCATOR": "1"}), mock.patch(
            "rtp_llm.utils.phase_allocator.get_phase_allocator", return_value=allocator
        ), mock.patch(
            "rtp_llm.device.device_type.is_cuda", return_value=True
        ), mock.patch(
            "rtp_llm.model_loader.weight_manager.WeightManager"
        ):
            model.load()
        self.assertEqual(events[:4], ["load_weights.enter", "custom", "loader", "load"])
        self.assertIsInstance(model.py_model._startup_lifecycle, ModelStartupLifecycle)
        self.assertEqual(model.py_model._startup_lifecycle.state, "loaded")

    def test_disabled_loading_keeps_original_order(self):
        model = BaseModel.__new__(BaseModel)
        model.parallelism_config = types.SimpleNamespace(pp_size=1)
        model.hw_kernel_config = types.SimpleNamespace(enable_cuda_graph=False)
        events = []
        model._init_custom_module = lambda: events.append("custom")

        def loader():
            events.append("loader")
            return types.SimpleNamespace(_py_eplb=None)

        def device():
            events.append("device")
            return "cpu"

        model.create_model_loader = loader
        model._get_device_str = device
        model._load_and_create_python_model = lambda *args: events.append(args)
        with mock.patch.dict(os.environ, {"DSV4_PHASE_ALLOCATOR": "0"}):
            model.load(skip_python_model=True)
        self.assertEqual(events, ["custom", "loader", "device", ("cpu", True)])


if __name__ == "__main__":
    unittest.main()
