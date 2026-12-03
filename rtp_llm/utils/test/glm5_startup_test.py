"""GLM lifecycle order and buffer lifetime, without engine/kernel bindings."""

import importlib
import sys
import types
import unittest
from contextlib import ExitStack
from unittest import mock

import torch

from rtp_llm.models_py.model_desc.cp_mtp_hidden_handoff import CpMtpHiddenHandoff
from rtp_llm.models_py.model_desc.glm5_startup import Glm5StartupMixin
from rtp_llm.models_py.model_desc.module_base import GptModelBase
from rtp_llm.utils.model_startup import (
    ModelStartupLifecycle,
    iter_module_tensors,
    prepare_engine_models,
    register_engine_models,
)
from rtp_llm.utils.test.model_startup_test import Allocator


class TensorAllocator(Allocator):
    def inspect_tensors(self, tensors, pool):
        return {
            name: dict(
                address=t.untyped_storage().data_ptr(),
                bytes=t.untyped_storage().nbytes(),
                pool_id=pool,
            )
            for name, t in tensors
            if t.numel()
        }


class Executor(torch.nn.Module):
    def __init__(self, events, allocator):
        super().__init__()
        self.events, self.allocator = events, allocator
        self.weight = torch.arange(4)
        self._mega_buf = None

    def initialize_runtime(self):
        if self.allocator.state != "runtime":
            raise AssertionError("runtime created before group retirement")
        self.events.append("mega.runtime")
        self._mega_buf = types.SimpleNamespace(
            buffer=torch.ones(8, device=self.weight.device)
        )

    initialize_phase_runtime = initialize_runtime

    def extra_startup_tensors(self):
        if self._mega_buf is not None:
            yield "_mega_buf.buffer", self._mega_buf.buffer


class Base(GptModelBase):
    def _bind_init_resources(self, resources):
        self.kv_cache = resources.kv_cache
        return True

    def startup_tensors(self):
        yield from iter_module_tensors(self)

    def startup_kv_tensors(self):
        return iter(())


class Model(Glm5StartupMixin, CpMtpHiddenHandoff, Base):
    def __init__(self, events, allocator, draft=False, device="cpu"):
        torch.nn.Module.__init__(self)
        self.config = types.SimpleNamespace(
            moe_layer_index=[0],
            hidden_size=8,
            attn_config=types.SimpleNamespace(is_sparse=True),
        )
        self.parallelism_config = types.SimpleNamespace(
            prefill_cp_config=types.SimpleNamespace(is_enabled=lambda: False)
        )
        self.reference = torch.ones(8, device=device)
        self.weight = types.SimpleNamespace(
            global_weights={"embedding": self.reference}
        )
        executor = Executor(events, allocator).to(device)
        executor.weight = executor.weight.to(device)
        self.layers = torch.nn.ModuleList([torch.nn.Module()])
        self.layers[0].mlp = torch.nn.Module()
        self.layers[0].mlp.fused_moe = torch.nn.Module()
        self.layers[0].mlp.fused_moe.fused_experts = executor
        self.layers[0].cmp = None
        ModelStartupLifecycle(allocator).attach_model(self)
        self.kv_cache = None
        if draft:
            self._mtp_topk_buffer_spec = ((3, 4), self.reference.device)
            self._mtp_shared_topk_indices = None

    def startup_forward_kind(self, inputs):
        return inputs


class Glm5StartupTest(unittest.TestCase):
    def runtime_dependencies(self, events):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.cp_buffers = {}
        self.indexer_buffers = {}

        def cp_init(pc, *, for_runtime=False):
            self.assertTrue(for_runtime)
            events.append("cp.runtime")
            self.cp_buffers["cp.window"] = torch.ones(4)

        def indexer(device):
            events.append("indexer.runtime")
            return self.indexer_buffers.setdefault(device, torch.ones(4))

        modules = {
            "rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors.mega_moe": types.SimpleNamespace(
                MegaMoeExecutor=Executor
            ),
            "rtp_llm.models_py.distributed.collective_torch": types.SimpleNamespace(
                _init_glm5_cp_comm=cp_init
            ),
            "rtp_llm.models_py.modules.base.cuda.indexer_workspace": types.SimpleNamespace(
                _get_topk_workspace=indexer,
                _persistent_topk_workspace=self.indexer_buffers,
            ),
            "rtp_llm.models_py.distributed.pynccl_cp": types.SimpleNamespace(
                startup_tensors=lambda device: iter(self.cp_buffers.items()),
                startup_runtime_pools=lambda device: iter(()),
            ),
        }
        stack.enter_context(mock.patch.dict(sys.modules, modules))
        stack.enter_context(
            mock.patch.object(
                importlib.import_module("rtp_llm.models_py.distributed"),
                "pynccl_cp",
                modules["rtp_llm.models_py.distributed.pynccl_cp"],
                create=True,
            )
        )

    def test_target_draft_runtime_after_both_weight_preparations_and_rebind(self):
        from rtp_llm.models_py.model_desc.glm5 import Glm5MoeDecoderLayer

        events = []
        self.runtime_dependencies(events)
        allocator = TensorAllocator(events)
        models = [Model(events, allocator), Model(events, allocator, draft=True)]
        # CMP is an ordinary Python owner on the registered decoder layer.
        layer = Glm5MoeDecoderLayer.__new__(Glm5MoeDecoderLayer)
        torch.nn.Module.__init__(layer)
        layer.mlp = models[0].layers[0].mlp
        packed = torch.arange(4)
        layer.cmp = types.SimpleNamespace(
            startup_tensors=lambda: (("packed", packed),),
            initialize_startup_runtime=lambda: events.append("cmp.runtime"),
        )
        models[0].layers[0] = layer
        for model in models:
            with model._startup_lifecycle.loading_weights():
                pass
        register_engine_models(models)
        resources = types.SimpleNamespace(
            kv_cache=None, is_speculative=True, is_decode_role=False
        )
        prepare_engine_models(models, resources)
        retire = events.index("retire")
        self.assertNotIn("convert_weights.enter", events)
        self.assertEqual(events[retire:].count("mega.runtime"), 2)
        draft = models[1]
        self.assertEqual(tuple(draft._mtp_shared_topk_indices.shape), (3, 4))
        self.assertEqual(draft._mtp_shared_topk_indices.dtype, torch.int32)
        self.assertEqual(int(draft._mtp_shared_topk_indices.sum()), 0)
        pointer = draft._mtp_shared_topk_indices.data_ptr()
        draft._mtp_shared_topk_indices.fill_(7)
        for model in models:
            model.initialize(resources)
        self.assertEqual(draft._mtp_shared_topk_indices.data_ptr(), pointer)
        self.assertEqual(int(draft._mtp_shared_topk_indices[0, 0]), 7)
        self.assertEqual(events.count("mega.runtime"), 2)
        self.assertEqual(events.count("cmp.runtime"), 1)
        self.assertGreater(events.index("cmp.runtime"), retire)
        self.assertIs(dict(models[0].startup_tensors())["layers.0.cmp.packed"], packed)
        names = dict(draft.startup_tensors())
        executor = draft.layers[0].mlp.fused_moe.fused_experts
        self.assertIs(
            names["layers.0.mlp.fused_moe.fused_experts._mega_buf.buffer"],
            executor._mega_buf.buffer,
        )
        self.assertIn("indexer.topk_workspace", names)
        self.assertIn("cp.window", names)
        self.assertNotIn("._mtp_shared_topk_indices", draft._startup_lifecycle._weights)
        self.assertIn(".reference", draft._startup_lifecycle._weights)

    def test_unadapted_executor_rejected_during_layer_construction(self):
        from rtp_llm.models_py.model_desc import glm5

        layer = types.SimpleNamespace(
            config=types.SimpleNamespace(quant_config=None, swiglu_limit=0),
            parallelism_config=object(),
            layer_idx=3,
        )
        with mock.patch.dict("os.environ", DSV4_PHASE_ALLOCATOR="1"), mock.patch.object(
            glm5, "MoEConfigAdapter"
        ), mock.patch.object(glm5, "FusedMoeFactory") as factory:
            factory.return_value.create_fused_moe.return_value = types.SimpleNamespace(
                fused_experts=torch.nn.Identity()
            )
            with self.assertRaisesRegex(ValueError, "MegaMoE"):
                glm5.Glm5MoeLayer._create_fused_moe(
                    layer, {}, types.SimpleNamespace(moe_strategy="mega_moe"), 1, False
                )

    def test_configuration_rejects_unqualified_profiles(self):
        from rtp_llm.models.glm5 import Glm5, Glm5Mtp

        for cls, name, strategy in (
            (Glm5, "glm_5", "mega_moe_fp8"),
            (Glm5Mtp, "glm_5_mtp", "mega_moe_se"),
        ):
            model = cls.__new__(cls)
            model.model_config = types.SimpleNamespace(model_type=name)
            model.moe_config = types.SimpleNamespace(moe_strategy=strategy)
            model._validate_phase_allocator()
            model.moe_config.moe_strategy = "auto"
            with self.assertRaisesRegex(ValueError, "MegaMoE"):
                model._validate_phase_allocator()
            model.model_config.model_type = "other"
            with self.assertRaisesRegex(ValueError, "not supported"):
                model._validate_phase_allocator()

    def test_handoff_initialized_inside_audited_resource_binding(self):
        events = []
        self.runtime_dependencies(events)
        model = Model(events, TensorAllocator(events))
        model.parallelism_config.prefill_cp_config.is_enabled = lambda: True
        model._bind_init_resources(
            types.SimpleNamespace(
                kv_cache=None, is_speculative=True, is_decode_role=False
            )
        )
        self.assertTrue(model.has_mtp_hidden_buffer())
        self.assertEqual(tuple(model._cp_mtp_hidden.shape), (0, 8))
        model.capture_cp_mtp_hidden(torch.ones(2, 8))
        model._bind_init_resources(
            types.SimpleNamespace(
                kv_cache=None, is_speculative=False, is_decode_role=False
            )
        )
        self.assertFalse(model.has_mtp_hidden_buffer())
        self.assertIsNone(model._cp_mtp_hidden)


if __name__ == "__main__":
    unittest.main()
