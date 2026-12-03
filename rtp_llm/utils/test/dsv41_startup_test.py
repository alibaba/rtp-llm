"""Run actual V4.1 startup methods with native imports/factories isolated.

The installed engine bindings may lag this worktree. Only top-level imports
are replaced; the production classes and method bodies execute unchanged.
This is protocol coverage, not a checkpoint/attention-kernel test.
"""

import ast
import collections.abc
import dataclasses
import logging
import os
import sys
import types
import typing
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

import torch

from rtp_llm.utils.model_startup import (
    ModelStartupLifecycle,
    prepare_engine_models,
    register_engine_models,
)
from rtp_llm.utils.test.glm5_startup_test import TensorAllocator

ROOT = Path(__file__).resolve().parents[2]


def load_source(name, relative, namespace):
    tree = ast.parse((ROOT / relative).read_text())
    tree.body = [
        n for n in tree.body if not isinstance(n, (ast.Import, ast.ImportFrom))
    ]
    tree.body.insert(
        0,
        ast.ImportFrom(
            module="__future__", names=[ast.alias(name="annotations")], level=0
        ),
    )
    ast.fix_missing_locations(tree)
    module = types.ModuleType(name)
    module.__dict__.update(namespace)
    sys.modules[name] = module
    exec(compile(tree, str(ROOT / relative), "exec"), module.__dict__)
    return module


COMMON = dict(
    torch=torch,
    nn=torch.nn,
    logging=logging,
    os=os,
    dataclass=dataclasses.dataclass,
    contextmanager=contextmanager,
    Mapping=collections.abc.Mapping,
    **{k: getattr(typing, k) for k in ("Any", "Optional", "Tuple", "Dict")},
)
BASE = load_source(
    "dsv41_gpt_startup_under_test", "models_py/model_desc/module_base.py", COMMON
)
V41 = load_source(
    "dsv41_startup_under_test",
    "models_py/model_desc/deepseek_v41_base_model.py",
    {**COMMON, "GptModelBase": BASE.GptModelBase},
)
TARGET = load_source(
    "dsv41_target_startup_under_test",
    "models_py/model_desc/deepseek_v41_model.py",
    {**COMMON, "DeepSeekV4Model": V41.DeepSeekV4Model},
)
DRAFT = load_source(
    "dsv41_draft_startup_under_test",
    "models_py/model_desc/deepseek_v41_base_dspark_model.py",
    {
        **COMMON,
        "DeepSeekV4Model": V41.DeepSeekV4Model,
        "DSparkProposerMixin": type("DSparkMixin", (), {}),
    },
)


def embedding(config, parallelism, weight):
    module = torch.nn.Module()
    module.weight = weight
    return module


class Executor(torch.nn.Module):
    def __init__(self, events, allocator, weight):
        super().__init__()
        self.events, self.allocator = events, allocator
        self.weight = weight.clone()
        self._mega_buf = None

    def initialize_runtime(self):
        if self.allocator.state != "runtime":
            raise AssertionError("runtime allocated before retirement")
        self.events.append("mega.runtime")
        count = 3 * 1024**2 if self.weight.is_cuda else 8
        self._mega_buf = types.SimpleNamespace(
            buffer=torch.ones(count, dtype=torch.uint8, device=self.weight.device)
        )

    def extra_startup_tensors(self):
        if self._mega_buf is not None:
            yield "_mega_buf.buffer", self._mega_buf.buffer


class Transformer(torch.nn.Module):
    def __init__(self, model, weights):
        super().__init__()
        self.embed = torch.nn.Module()
        self.embed.weight = weights.global_weights["embedding"].clone()
        self.layers = torch.nn.ModuleList([torch.nn.Module()])
        layer = self.layers[0]
        layer.attn = torch.nn.Module()
        layer.attn.n_heads = 1
        layer.attn.init_rope_cache = lambda **_: model.events.append("rope.weights")
        if not model._v4_args.commit_only:
            layer.ffn = torch.nn.Module()
            layer.ffn.fused_moe = torch.nn.Module()
            layer.ffn.fused_moe.fused_experts = Executor(
                model.events, model.allocator, self.embed.weight
            )
            if model._startup_lifecycle is None:
                layer.ffn.fused_moe.fused_experts.initialize_runtime()
        else:
            layer.ffn = None
        self._mtp_hidden_buffer = None

    def set_aux_hidden_capture_layer_ids(self, ids):
        pass

    def _bind_prefill_workspace_dims(self, *dims):
        self.workspace_dims = dims

    def _bind_runtime_buffers(self, hidden):
        self._mtp_hidden_buffer = hidden


class Dsv41StartupTest(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.allocator = TensorAllocator(self.events)
        V41.Dsv4SharedRuntimeBufferStore._reset_for_test()
        self.addCleanup(V41.Dsv4SharedRuntimeBufferStore._reset_for_test)
        self.warmups = []

        def warmup(model, **kwargs):
            self.assertEqual(model.allocator.state, "runtime")
            self.warmups.append(model.kv_cache)

        self.stack = mock.patch.dict(
            sys.modules,
            {
                "rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors.mega_moe": types.SimpleNamespace(
                    MegaMoeExecutor=Executor
                ),
                "rtp_llm.models_py.modules.dsv41.utils": types.SimpleNamespace(
                    V41Embedding=embedding
                ),
                "rtp_llm.models_py.modules.dsv41.dsv41_kernel_jit_warmup": types.SimpleNamespace(
                    warmup_v41_prefill_jit=warmup, warmup_v41_decode_jit=warmup
                ),
            },
        )
        self.stack.start()
        self.addCleanup(self.stack.stop)
        # Budget arithmetic is already covered in its owning module; provide
        # deterministic boundaries so these tests isolate startup sequencing.
        for name, value in dict(
            cp_padded_tokens_per_rank_bound=lambda n, cp: n,
            cp_padded_batch_tokens_per_rank_bound=lambda n, cp, b: n,
            resolve_moe_max_tokens_per_rank=lambda **kw: kw[
                "current_max_tokens_per_rank"
            ],
            chunked_moe_enabled=lambda: False,
            dsv4_global_chunk_tokens_configured=lambda: False,
            moe_chunk_tokens_from_env=lambda: 16,
            model_warm_up_enabled=lambda: True,
        ).items():
            patcher = mock.patch.object(V41, name, value, create=True)
            patcher.start()
            self.addCleanup(patcher.stop)

    def model(self, commit=False):
        model = V41.DeepSeekV4Model.__new__(V41.DeepSeekV4Model)
        torch.nn.Module.__init__(model)
        model.events, model.allocator = self.events, self.allocator
        model.config = types.SimpleNamespace()
        model.parallelism_config = types.SimpleNamespace()
        model._v4_args = types.SimpleNamespace(
            commit_only=commit,
            v41_config={},
            dim=8,
            hc_mult=2,
            head_dim=8,
            max_seq_len=32,
            max_tokens_per_rank=32,
        )
        model._prefill_cp_size = 1
        model._max_generate_batch_size = 4
        model._gen_num_per_cycle = 2
        model._captures_aux_hidden = False
        model._capture_aux_hidden_layer_ids = ()
        model._shared_runtime_buffers = None
        model._engram_hash_state = None
        model._materialized = False
        model.kv_cache = None
        model._startup_lifecycle = ModelStartupLifecycle(self.allocator)
        model.weight = types.SimpleNamespace(
            global_weights={"embedding": torch.arange(8).float()}, weights=[{}]
        )
        model.v4 = None
        model._load_extra_weights = lambda weights: self.events.append("extra.weights")
        return model

    def prepare(self, models):
        # Production factory boundary builds native attention/MoE modules.
        with mock.patch.object(
            V41,
            "V4Transformer",
            side_effect=lambda args, mw: Transformer(
                next(m for m in models if m._v4_args is args), mw
            ),
            create=True,
        ):
            for model in models:
                with model._startup_lifecycle.loading_weights():
                    pass
            register_engine_models(models)
            return prepare_engine_models(
                models,
                dict(
                    is_speculative=len(models) > 1,
                    is_decode_role=False,
                    max_context_batch_size=2,
                    max_batch_tokens_size=24,
                ),
            )

    def test_target_and_commit_weights_precede_retirement_and_runtime(self):
        models = [self.model(), self.model(commit=True)]
        self.assertTrue(self.prepare(models))
        retire = self.events.index("retire")
        self.assertEqual(self.events[:retire].count("extra.weights"), 2)
        self.assertNotIn("mega.runtime", self.events[:retire])
        self.assertEqual(self.events.count("mega.runtime"), 1)
        self.assertTrue(all(m._materialized for m in models))
        self.assertTrue(all(not hasattr(m, "weight") for m in models))

    def test_kv_rebind_preserves_prepared_budget_and_readonly_storage(self):
        model = self.model()
        self.prepare([model])
        pointer = model.v4.embed.weight.data_ptr()
        group = types.SimpleNamespace(
            tag="swa", kv_cache_base=torch.ones(4, 8), kv_scale_base=None
        )
        cache = types.SimpleNamespace(
            layer_count=1, get_layer_cache_groups=lambda _: [group]
        )
        for kv in (cache, None, cache):
            model.initialize(
                types.SimpleNamespace(
                    kv_cache=kv,
                    is_speculative=False,
                    is_decode_role=False,
                    max_context_batch_size=2,
                )
            )
        self.assertEqual(model._max_prefill_batch_tokens, 24)
        self.assertEqual(model.v4.embed.weight.data_ptr(), pointer)
        self.assertEqual(self.events.count("extra.weights"), 1)
        self.assertEqual(self.events.count("mega.runtime"), 1)
        self.assertEqual(self.warmups.count(cache), 2)

    def test_direct_forward_guard_precedes_any_model_execution(self):
        model = self.model()
        with mock.patch.object(
            model,
            "_forward_impl",
            side_effect=AssertionError("model executed before ready"),
        ):
            with self.assertRaisesRegex(RuntimeError, "startup|ready"):
                model.forward(types.SimpleNamespace(input_ids=torch.ones(2)))

    def test_outer_engram_and_image_preparation_cannot_bypass_guard(self):
        model = TARGET.DeepSeekV41Model.__new__(TARGET.DeepSeekV41Model)
        torch.nn.Module.__init__(model)
        model._startup_lifecycle = ModelStartupLifecycle(self.allocator)
        model.kv_cache = object()
        model._prepare_engram = lambda _: self.fail("Engram ran before ready")
        model._prepare_image_features = lambda _: self.fail(
            "image preparation ran before ready"
        )
        with self.assertRaisesRegex(RuntimeError, "startup|ready"):
            model.forward(types.SimpleNamespace())

    def test_inventory_exposes_engram_constants_uva_and_hidden_runtime_objects(self):
        model = self.model()
        self.prepare([model])
        constants = torch.ones(4)
        uva = torch.ones(12)
        model._engram_hash_state = types.SimpleNamespace(
            _device_buffers={"cuda:0": (constants,)}
        )
        engram = torch.nn.Module()
        engram.embed_tokens = types.SimpleNamespace(_uva=(uva,))
        model.v4.layers[0].engram = engram
        workspace = types.SimpleNamespace(out_bf16=torch.ones(6))
        model.v4.layers[0].ffn._moe = types.SimpleNamespace(
            _shared_executor=types.SimpleNamespace(
                _fast_path=types.SimpleNamespace(_workspace=workspace)
            )
        )
        named = dict(model.startup_tensors())
        self.assertIs(named["engram.hash.cuda:0.0"], constants)
        self.assertIs(named["engram.0.host_uva.0"], uva)
        executor = model.v4.layers[0].ffn.fused_moe.fused_experts
        self.assertIs(
            named["v4.layers.0.ffn.fused_moe.fused_experts._mega_buf.buffer"],
            executor._mega_buf.buffer,
        )
        self.assertIs(named["shared_expert.0.out_bf16"], workspace.out_bf16)

    def test_unadapted_executor_is_rejected_before_loading_pool_retirement(self):
        model = self.model()

        def incompatible(args, mw):
            result = Transformer(model, mw)
            result.layers[0].ffn.fused_moe.fused_experts = torch.nn.Identity()
            return result

        with model._startup_lifecycle.loading_weights():
            pass
        with mock.patch.object(
            V41, "V4Transformer", side_effect=incompatible, create=True
        ):
            with self.assertRaisesRegex(ValueError, "MegaMoE"):
                prepare_engine_models(
                    [model],
                    dict(
                        is_speculative=False,
                        is_decode_role=False,
                        max_context_batch_size=2,
                        max_batch_tokens_size=24,
                    ),
                )
        self.assertNotIn("retire", self.events)

    def test_old_native_context_is_rejected_before_weight_conversion(self):
        model = self.model()
        with model._startup_lifecycle.loading_weights():
            pass
        with self.assertRaisesRegex(RuntimeError, "max_batch_tokens_size"):
            prepare_engine_models(
                [model],
                dict(
                    is_speculative=False, is_decode_role=False, max_context_batch_size=2
                ),
            )
        self.assertNotIn("extra.weights", self.events)
        self.assertNotIn("retire", self.events)

    def test_phase_disabled_rebind_preserves_legacy_weight_and_warmup_behavior(self):
        model = self.model()
        model._startup_lifecycle = None
        self.allocator.state = "runtime"
        resources = types.SimpleNamespace(
            kv_cache=None,
            is_speculative=False,
            is_decode_role=False,
            max_context_batch_size=2,
            max_batch_tokens_size=24,
        )
        with mock.patch.object(
            V41,
            "V4Transformer",
            side_effect=lambda args, mw: Transformer(model, mw),
            create=True,
        ):
            model.initialize(resources)
        pointer = model.v4.embed.weight.data_ptr()
        model.initialize(resources)
        self.assertEqual(model.v4.embed.weight.data_ptr(), pointer)
        self.assertEqual(self.events.count("extra.weights"), 1)
        self.assertEqual(self.events.count("mega.runtime"), 1)
        self.assertEqual(self.warmups, [None])

    def test_dspark_fixed_entrypoints_reject_forward_before_preparation(self):
        for name in ("forward_propose", "forward_commit"):
            draft = DRAFT.DeepSeekV4DSparkModel.__new__(DRAFT.DeepSeekV4DSparkModel)
            torch.nn.Module.__init__(draft)
            draft._startup_lifecycle = ModelStartupLifecycle(self.allocator)
            draft._forward_device = lambda: self.fail("DSpARK executed before ready")
            with self.subTest(entry=name), self.assertRaisesRegex(
                RuntimeError, "startup|ready"
            ):
                getattr(draft, name)(types.SimpleNamespace())

    def test_unqualified_configuration_is_rejected(self):
        from rtp_llm.models.deepseek_v41 import DeepSeekV41, DeepSeekV41DSpark

        for cls, name in (
            (DeepSeekV41, "deepseek_v41"),
            (DeepSeekV41DSpark, "deepseek_v41_dspark"),
        ):
            with self.subTest(model=name):
                model = cls.__new__(cls)
                model.model_config = types.SimpleNamespace(model_type=name)
                model.moe_config = types.SimpleNamespace(moe_strategy="mega_moe_se")
                model._validate_phase_allocator()
                model.moe_config.moe_strategy = "auto"
                with self.assertRaisesRegex(ValueError, "MegaMoE"):
                    model._validate_phase_allocator()
                model.moe_config.moe_strategy = "mega_moe"
                model.model_config.model_type = "deepseek_v4"
                with self.assertRaisesRegex(ValueError, "not supported"):
                    model._validate_phase_allocator()

    def test_unchunked_capacity_covers_scheduler_singletons_and_speculative_batches(
        self,
    ):
        source = (
            ROOT / "models_py/modules/factory/fused_moe/utils/fp8_fp4/chunked_layer.py"
        )
        functions = {
            "cp_padded_tokens_per_rank_bound",
            "cp_padded_batch_tokens_per_rank_bound",
            "resolve_moe_max_tokens_per_rank",
            "_should_chunk_moe",
            "run_moe_chunks",
        }
        tree = ast.parse(source.read_text())
        tree.body = [
            n
            for n in tree.body
            if isinstance(n, ast.FunctionDef) and n.name in functions
        ]
        tree.body.insert(
            0,
            ast.ImportFrom(
                module="__future__", names=[ast.alias(name="annotations")], level=0
            ),
        )
        ast.fix_missing_locations(tree)
        real = {
            **COMMON,
            "DEFAULT_MOE_CHUNK_TOKENS": 16384,
            "_CHUNKED_MOE_LOGGED": False,
        }
        exec(compile(tree, str(source), "exec"), real)
        with mock.patch.multiple(
            V41,
            **{
                name: real[name]
                for name in functions
                if name.startswith("cp_padded") or name.startswith("resolve_moe")
            },
        ), mock.patch.object(V41, "chunked_moe_enabled", return_value=False):
            for seq_len, prefill_budget, speculative, gamma, rows in (
                (8192, 512, False, 0, 4096),
                (8192, 512, True, 8, 1152),
                (128, 32, True, 8, 1152),
            ):
                with self.subTest(seq_len=seq_len, speculative=speculative):
                    model = self.model()
                    model._max_generate_batch_size = 128
                    model._gen_num_per_cycle = gamma
                    model._v4_args.max_seq_len = seq_len
                    model._v4_args.max_tokens_per_rank = seq_len
                    model._prepare_startup(
                        types.SimpleNamespace(
                            kv_cache=None,
                            is_speculative=speculative,
                            is_decode_role=False,
                            max_context_batch_size=128,
                            max_batch_tokens_size=prefill_budget,
                        )
                    )
                    capacity = model._v4_args.max_tokens_per_rank
                    x = torch.ones(rows, 1)

                    def invoke(start, end, out):
                        if end - start > capacity:
                            raise ValueError(
                                f"MoE capacity {capacity} too small for {end-start} rows"
                            )
                        return x[start:end]

                    result = real["run_moe_chunks"](
                        x, capacity, invoke, chunking_enabled=False
                    )
                    self.assertEqual(result.shape[0], rows)
                    self.assertGreaterEqual(capacity, rows)

    def test_dspark_commit_and_proposal_keep_independent_first_forward_audits(self):
        for previous, last in (
            ((("commit", "prefill"), ("propose", "decode")), ("commit", "decode")),
            ((("commit", "prefill"), ("commit", "decode")), ("propose", "decode")),
        ):
            with self.subTest(previous=previous):
                self.events = []
                self.allocator = TensorAllocator(self.events)
                V41.Dsv4SharedRuntimeBufferStore._reset_for_test()
                template = self.model()
                draft = DRAFT.DeepSeekV4DSparkModel.__new__(DRAFT.DeepSeekV4DSparkModel)
                draft.__dict__.update(template.__dict__)
                draft.startup_forward_kind = lambda inputs: inputs.kind
                self.prepare([draft])
                group = types.SimpleNamespace(
                    tag="swa", kv_cache_base=torch.ones(4, 8), kv_scale_base=None
                )
                cache = types.SimpleNamespace(
                    layer_count=1, get_layer_cache_groups=lambda _: [group]
                )
                draft.initialize(types.SimpleNamespace(kv_cache=cache))

                def body(inputs, *args):
                    if inputs.repack:
                        draft.v4.embed.weight = draft.v4.embed.weight.clone()
                    return torch.ones(1)

                draft.run_propose_step = body
                draft.run_commit_step = body
                for entry, kind in previous:
                    getattr(draft, "forward_" + entry)(
                        types.SimpleNamespace(kind=kind, repack=False)
                    )
                with self.assertRaisesRegex(RuntimeError, "Resident weight"):
                    getattr(draft, "forward_" + last[0])(
                        types.SimpleNamespace(kind=last[1], repack=True)
                    )


if __name__ == "__main__":
    unittest.main()
