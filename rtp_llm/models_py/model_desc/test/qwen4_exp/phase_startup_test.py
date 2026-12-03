import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from rtp_llm.models.qwen4_exp.qwen4_exp import Qwen4Exp
from rtp_llm.models.qwen4_exp.qwen4_exp_mtp import Qwen4ExpMTP
from rtp_llm.models_py.model_desc.qwen4_exp import Qwen4ExpModel
from rtp_llm.models_py.model_desc.qwen4_exp_mtp import Qwen4ExpMTPModel
from rtp_llm.models_py.modules.factory.fused_moe.defs.fused_moe import FusedMoe
from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors.cutlass_nvfp4_executor import (
    CutlassNvfp4Executor,
)
from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.routers.pure_tp_router import (
    PureTpRouterNvfp4Cutlass,
)
from rtp_llm.models_py.modules.qwen4_exp.moe.shared_overlap import Qwen4MoeLayer
from rtp_llm.models_py.modules.qwen4_exp.ple.ple import Qwen4ExpNGramEmbedding
from rtp_llm.utils.model_startup import (
    ModelStartupLifecycle,
    assert_engine_models_ready,
    prepare_engine_models,
    register_engine_models,
)
from rtp_llm.utils.model_weight import W
from rtp_llm.utils.phase_allocator import PhaseAllocator


def make_expert_layer():
    # Construct the production views and scale products without launching a SM120 GEMM.
    config = SimpleNamespace(tp_size=1, ep_size=1, ep_rank=0, expert_num=2)
    weights = {
        name: torch.ones(2, 16, 16, dtype=torch.uint8, device="cuda")
        for name in (W.moe_w1, W.moe_w2, W.moe_s1, W.moe_s2)
    }
    for name in (W.moe_w1_i_s, W.moe_w2_i_s, W.moe_w1_s2, W.moe_w2_s2):
        weights[name] = torch.ones(2, device="cuda")
    layer = nn.Module()
    layer.mlp = Qwen4MoeLayer.__new__(Qwen4MoeLayer)
    nn.Module.__init__(layer.mlp)
    layer.mlp.parallelism_config = SimpleNamespace(role_type="PDFUSION")
    layer.mlp.shared_expert = None
    layer.mlp.fused_moe = FusedMoe(
        PureTpRouterNvfp4Cutlass(config, None),
        CutlassNvfp4Executor(config, None, weights),
        config.expert_num,
    )
    return layer, weights


class Qwen4PhaseStartupTest(unittest.TestCase):
    def test_loader_checks_target_and_draft_configuration(self):
        for cls, name in ((Qwen4Exp, "qwen4_exp"), (Qwen4ExpMTP, "qwen4_exp_mtp")):
            loader = cls.__new__(cls)
            loader.model_config = SimpleNamespace(
                model_type=name, _qwen4_full_fp8_nvfp4=True
            )
            loader.parallelism_config = SimpleNamespace(pp_size=1)
            loader.hw_kernel_config = SimpleNamespace(enable_cuda_graph=False)
            loader.moe_config = SimpleNamespace(moe_strategy="nvfp4_cutlass")
            loader._validate_phase_allocator()
            for owner, key, value in (
                (loader.hw_kernel_config, "enable_cuda_graph", True),
                (loader.parallelism_config, "pp_size", 2),
                (loader.moe_config, "moe_strategy", "auto"),
                (loader.model_config, "model_type", "qwen35_moe"),
                (loader.model_config, "_qwen4_full_fp8_nvfp4", False),
            ):
                with patch.object(owner, key, value), self.assertRaises(ValueError):
                    loader._validate_phase_allocator()

    def test_fallback_moe_is_rejected_before_runtime(self):
        model = Qwen4ExpModel.__new__(Qwen4ExpModel)
        nn.Module.__init__(model)
        model.layers = [SimpleNamespace(mlp=nn.Identity())]
        with self.assertRaisesRegex(ValueError, "nvfp4_cutlass at layer 0"):
            model._prepare_startup(SimpleNamespace(kv_cache=None))

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_ple_prefetch_and_kv_rebind_across_target_draft_retirement(self):
        # Use real allocations and PLE, without requiring SM120 expert kernels
        # or a checkpoint. The production smoke exercises those separately.
        with patch.dict(os.environ, {"DSV4_PHASE_ALLOCATOR": "1"}):
            allocator = PhaseAllocator("cuda")
            self.addCleanup(allocator.close)
            # The process-wide IPC communicator precedes model loading.
            ipc_workspace = torch.empty(
                8 * 1024 * 1024, dtype=torch.uint8, device="cuda"
            )
            models = []
            for cls in (Qwen4ExpModel, Qwen4ExpMTPModel):
                lc = ModelStartupLifecycle(allocator)
                with lc.loading_weights():
                    model = cls.__new__(cls)
                    nn.Module.__init__(model)
                    model._startup_lifecycle = lc
                    model.config = SimpleNamespace(is_mtp=bool(models))
                    model.parallelism_config = SimpleNamespace(role_type="PDFUSION")
                    model.kv_cache = None
                    model._target_reduce = None
                    layer, expert_weights = make_expert_layer()
                    model.layers = nn.ModuleList([layer])
                    model.embed_tokens = nn.Identity()
                    model.weight = SimpleNamespace(
                        weights=[expert_weights], global_weights={}
                    )
                    model.ple_layers = nn.ModuleDict()
                    if not models:
                        embedding = Qwen4ExpNGramEmbedding(
                            [torch.ones(8, 4, dtype=torch.bfloat16)],
                            torch.tensor([8], device="cuda"),
                            torch.tensor([0], device="cuda"),
                            torch.tensor([3, 5], device="cuda"),
                            ngram_size=2,
                            eos_token_id=7,
                            defer_prefetch=True,
                        )
                        ple = nn.Module()
                        ple.ple_embedding = embedding
                        model.ple_layers["0"] = ple
                    model.weight.global_weights["vocab"] = (
                        models[0].weight.global_weights["vocab"]
                        if models
                        else torch.ones(8, device="cuda")
                    )
                    models.append(model)
            self.assertIsNone(embedding._prefetcher)
            register_engine_models(models)
            with patch.object(
                Qwen4ExpModel, "_initialize_target_communication", autospec=True
            ) as comm:
                comm.side_effect = lambda model: setattr(
                    model,
                    "_target_reduce",
                    SimpleNamespace(
                        workspace=SimpleNamespace(
                            rank_data=torch.empty(8, device="cuda")
                        )
                    ),
                )
                self.assertTrue(prepare_engine_models(models, {"is_speculative": True}))
                self.assertEqual(comm.call_count, 2)
                self.assertTrue(assert_engine_models_ready(models))
            self.assertIsNotNone(embedding._prefetcher)
            self.addCleanup(embedding.close)
            ids = torch.tensor([0, 7], device="cuda")
            lookup = embedding.start_prefetch(ids)
            torch.testing.assert_close(lookup.wait(), torch.ones_like(lookup.rows))
            embedding.finish_prefetch()
            slots = dict(models[0].startup_tensors())
            allocator.inspect_tensors(
                [("shared_ipc", ipc_workspace), ("slot", slots["ple.0.prefetch.0"])],
                (0, 0),
            )
            for model in models:
                self.assertTrue(model._capture_mtp_target_hidden)
                self.assertEqual(model._startup_lifecycle.state, "ready")
                weights = model._startup_lifecycle._weights
                self.assertEqual(
                    weights["weights.global.vocab"]["pool_id"], allocator.pool_id
                )
                self.assertEqual(
                    weights["experts.0.quant_scales.2"]["pool_id"], allocator.pool_id
                )
                kv = torch.empty(8, device="cuda")
                group = SimpleNamespace(
                    tag="full", kv_cache_base=kv, kv_scale_base=None
                )
                cache = SimpleNamespace(
                    layer_count=1, get_layer_cache_groups=lambda _: [group]
                )
                model.initialize(SimpleNamespace(is_speculative=True, kv_cache=cache))
                model._ple_execution_runtime = SimpleNamespace(kv_cache=cache)
                model.initialize(SimpleNamespace(is_speculative=True, kv_cache=None))
                self.assertIsNone(model._ple_execution_runtime)
                model.initialize(SimpleNamespace(is_speculative=True, kv_cache=cache))
                with patch.object(model, "_forward_impl", return_value=kv):
                    for prefill in (True, False):
                        inputs = SimpleNamespace(
                            attention_inputs={
                                "full": SimpleNamespace(is_prefill=prefill)
                            }
                        )
                        self.assertIs(model.forward(inputs), kv)
                self.assertEqual(
                    model._startup_lifecycle._audited_forward_kinds,
                    {"prefill", "decode"},
                )


if __name__ == "__main__":
    unittest.main()
