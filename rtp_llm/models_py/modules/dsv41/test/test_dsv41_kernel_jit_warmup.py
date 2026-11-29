"""CPU-only contract tests: no CUDA contexts, allocations, or kernel launches."""

from __future__ import annotations

import ast
import copy
import logging
import os
import sys
import types
import unittest
from contextlib import ExitStack, nullcontext
from pathlib import Path
from unittest import mock

import torch
from torch import nn

_REPO = Path(__file__).resolve().parents[5]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))
for name in (
    "rtp_llm",
    "rtp_llm.models_py",
    "rtp_llm.models_py.modules",
    "rtp_llm.models_py.modules.dsv41",
):
    package = types.ModuleType(name)
    package.__path__ = [str(_REPO.joinpath(*name.split(".")))]
    sys.modules.setdefault(name, package)

from rtp_llm.models_py.modules.dsv41 import dsv41_kernel_jit_warmup as warmup


def fake_module(name, **attrs):
    module = types.ModuleType(name)
    module.__dict__.update(attrs)
    return module


def shaped_module(name, **attrs):
    result = type(name, (nn.Module,), {})()
    for key, value in attrs.items():
        setattr(result, key, value)
    return result


class V41KernelJitWarmupTest(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(
            mock.patch.object(warmup, "is_cuda", return_value=True)
        )
        self.stack.enter_context(mock.patch.dict(os.environ, {}, clear=True))
        self.stack.enter_context(mock.patch.object(warmup, "_DENSE_WARMED", set()))
        self.stack.enter_context(mock.patch.object(warmup, "_SHARED_WARMED", set()))
        self.stack.enter_context(mock.patch.object(warmup, "_ENGRAM_WARMED", set()))
        self.stack.enter_context(
            mock.patch.object(warmup, "_DECODE_QUERY_WARMED", set())
        )
        self.stack.enter_context(mock.patch.object(warmup, "_MEGA_WARMED", set()))
        self.stack.enter_context(
            mock.patch.object(torch.cuda, "get_device_capability", return_value=(10, 0))
        )
        # Fail immediately if this test accidentally touches the CUDA runtime.
        for name in ("_lazy_init", "init", "synchronize", "current_device"):
            self.stack.enter_context(
                mock.patch.object(
                    torch.cuda, name, side_effect=AssertionError("GPU call in CPU test")
                )
            )

    def test_default_gate_and_both_disable_switches(self):
        self.assertTrue(warmup.model_warm_up_enabled())
        for env in ({"WARM_UP": "0"}, {"MODEL_WARM_UP": "0"}):
            with self.subTest(env=env), mock.patch.dict(os.environ, env):
                self.assertFalse(warmup.model_warm_up_enabled())
                warmup.warmup_v41_dense_jit(object(), max_m=8, device="cuda:0")
                warmup.warmup_v41_shared_expert_jit(object(), max_m=8, device="cuda:0")
                warmup.warmup_v41_engram_jit(object(), max_m=8, device="cuda:0")
                warmup.warmup_v41_prefill_jit(object(), device="cuda:0")
                warmup.warmup_v41_decode_jit(object(), device="cuda:0")
                warmup.warmup_v41_decode_query_jit(object(), max_m=8, device="cuda:0")
                warmup.warmup_v41_mega_jit(
                    object(), max_m=8, device="cuda:0", decode=False
                )
        self.assertFalse(warmup._DENSE_WARMED)
        self.assertFalse(warmup._SHARED_WARMED)
        self.assertFalse(warmup._ENGRAM_WARMED)
        self.assertFalse(warmup._DECODE_QUERY_WARMED)

    def test_cp_positions_warmup_covers_engine_and_python_dtypes(self):
        build = mock.Mock(return_value=object())
        module = "rtp_llm.models_py.modules.dsv41._cp_metadata_triton"
        with mock.patch.dict(
            sys.modules,
            {module: fake_module(module, try_build_cp_full_prefill_positions=build)},
        ):
            for batch in warmup.common._cp_batch_block_warmup_sizes(64):
                lengths = torch.full((batch,), 3, dtype=torch.int64)
                prefixes = torch.arange(batch, dtype=torch.int64)
                build.reset_mock()
                self.assertTrue(
                    warmup.common._warm_cp_positions_jit(lengths, prefixes, 3 * batch)
                )
                self.assertEqual(
                    {(c.args[0].dtype, c.args[1].dtype) for c in build.call_args_list},
                    {
                        (length_dtype, prefix_dtype)
                        for length_dtype in (torch.int32, torch.int64)
                        for prefix_dtype in (torch.int32, torch.int64)
                    },
                )
                for call in build.call_args_list:
                    self.assertEqual(call.args[0].tolist(), lengths.tolist())
                    self.assertEqual(call.args[1].tolist(), prefixes.tolist())
                    self.assertEqual(call.kwargs["total_tokens"], 3 * batch)
            build.return_value = None
            self.assertFalse(
                warmup.common._warm_cp_positions_jit(lengths, prefixes, 3 * batch)
            )

    def mega_fixture(self):
        from rtp_llm.models_py.modules.dsv41.attn_type import SWA_KV

        operation = mock.Mock(return_value=True)
        package_name = "rtp_llm.models_py.modules.dsv41.fp8"
        mega_name = package_name + "._v41_mega_attention"
        cache_name = package_name + "._kv_cache_utils"
        mega = fake_module(mega_name, warmup=operation)
        package = fake_module(package_name, _v41_mega_attention=mega)
        package.__path__ = []
        from rtp_llm.models_py.modules.dsv41.fp8._kv_cache_utils import pool_entry_count

        cache_utils = fake_module(cache_name, pool_entry_count=pool_entry_count)
        self.stack.enter_context(
            mock.patch.dict(
                sys.modules,
                {
                    package_name: package,
                    mega_name: mega,
                    cache_name: cache_utils,
                },
            )
        )
        self.stack.enter_context(
            mock.patch.object(warmup.common, "_assert_not_capturing")
        )
        self.stack.enter_context(
            mock.patch.object(
                warmup.common,
                "_is_cuda_device",
                side_effect=lambda device: torch.device(device).type == "cuda",
            )
        )
        self.stack.enter_context(
            mock.patch.object(warmup.common, "_get_deep_gemm_num_sms", return_value=148)
        )
        sync = self.stack.enter_context(mock.patch.object(warmup.common, "_sync_cuda"))
        for name in (
            "_run_deepgemm_warmup_launch_with_retry",
            "_run_triton_warmup_launch_with_retry",
        ):
            self.stack.enter_context(
                mock.patch.object(
                    warmup.common,
                    name,
                    side_effect=lambda label, description, launch, **kwargs: launch(),
                )
            )
        self.stack.enter_context(
            mock.patch.object(
                warmup.common,
                "_run_deepgemm_warmup_launches_serialized",
                side_effect=lambda label, launch: launch(),
            )
        )
        stream = self.stack.enter_context(
            mock.patch.object(
                torch.cuda,
                "current_stream",
                return_value=types.SimpleNamespace(cuda_stream=11),
            )
        )
        grid = self.stack.enter_context(
            mock.patch.object(warmup, "_dense_m_grid", return_value=(1, 3))
        )
        layers = [
            types.SimpleNamespace(
                _mega_attention=types.SimpleNamespace(heads=16, groups=2),
                layer_id=i,
                wq_b=types.SimpleNamespace(N=8192, K=1536),
                wo_b=types.SimpleNamespace(N=5120, K=2048),
                o_lora_rank=1024,
                window_size=128,
                index_topk=128,
                compress_ratio=0,
            )
            for i in range(2)
        ]
        model = types.SimpleNamespace(
            named_modules=lambda: [("l0", layers[0]), ("l1", layers[1])], kv_cache=None
        )
        return model, layers, operation, stream, grid, sync

    def test_mega_gate_skips_before_cuda_or_private_warmup(self):
        for env, device, max_m in (
            ({"DSV41_MEGA_ATTENTION": "0"}, "cuda:0", 8),
            ({"DSV41_MEGA_ATTENTION": "1", "MODEL_WARM_UP": "0"}, "cuda:0", 8),
            ({"DSV41_MEGA_ATTENTION": "1", "WARM_UP": "0"}, "cuda:0", 8),
            ({}, "cpu", 8),
            ({}, "cuda:0", 0),
        ):
            with self.subTest(env=env, device=device, max_m=max_m), mock.patch.dict(
                os.environ, env, clear=True
            ):
                warmup.warmup_v41_mega_jit(
                    object(), max_m=max_m, device=device, decode=False
                )
        self.assertFalse(warmup._MEGA_WARMED)

    def test_default_mega_deduplicates_shapes_per_stream_and_actual_swa_page_entries(
        self,
    ):
        model, layers, operation, stream, _, _ = self.mega_fixture()
        with mock.patch.dict(os.environ, {}, clear=True):
            warmup.warmup_v41_mega_jit(model, max_m=8, device="cuda:0", decode=True)
        self.assertEqual(
            operation.call_args_list,
            [
                mock.call(layers[0], rows=1, decode=True, swa_entries=32),
                mock.call(layers[0], rows=3, decode=True, swa_entries=32),
            ],
        )
        warmup.warmup_v41_mega_jit(model, max_m=8, device="cuda:0", decode=True)
        self.assertEqual(operation.call_count, 2)
        stream.return_value.cuda_stream = 12
        warmup.warmup_v41_mega_jit(model, max_m=8, device="cuda:0", decode=True)
        self.assertEqual(operation.call_count, 4)
        base = torch.empty(1, 64 * 528, dtype=torch.uint8)
        model.kv_cache = types.SimpleNamespace(
            get_layer_cache=mock.Mock(
                return_value=types.SimpleNamespace(kv_cache_base=base)
            )
        )
        warmup.warmup_v41_mega_jit(model, max_m=8, device="cuda:0", decode=True)
        self.assertEqual(operation.call_count, 6)
        self.assertEqual(operation.call_args.kwargs["swa_entries"], 64)
        self.assertEqual(
            model.kv_cache.get_layer_cache.call_args_list,
            [mock.call(0, "swa_kv"), mock.call(1, "swa_kv")],
        )
        self.assertEqual(len(warmup._MEGA_WARMED), 3)

    def test_mega_uses_logical_cache_entries_and_decoder_swa_tag(self):
        model, layers, operation, _, _, _ = self.mega_fixture()
        # Aligned opaque pages may fit more bytes than their logical entries.
        base = torch.empty(1, 64 * 528 + 1024, dtype=torch.uint8)
        # No forward-scoped _swa_cache_region exists during startup.
        model.kv_cache = types.SimpleNamespace(
            group_tags=("swa_kv", "decoder_swa_kv"),
            get_layer_cache_groups=lambda layer_id: [
                types.SimpleNamespace(tag="decoder_swa_kv")
            ],
            get_layer_cache=mock.Mock(
                return_value=types.SimpleNamespace(kv_cache_base=base)
            ),
            get_entries_per_block=mock.Mock(return_value=64),
        )
        warmup.warmup_v41_mega_jit(model, max_m=8, device="cuda:0", decode=True)
        self.assertEqual(operation.call_count, 2)
        self.assertEqual(operation.call_args.kwargs["swa_entries"], 64)
        self.assertEqual(
            model.kv_cache.get_layer_cache.call_args_list,
            [mock.call(0, "decoder_swa_kv"), mock.call(1, "decoder_swa_kv")],
        )
        self.assertEqual(
            model.kv_cache.get_entries_per_block.call_args_list,
            [mock.call("decoder_swa_kv"), mock.call("decoder_swa_kv")],
        )

    def test_mega_prefill_grid_uses_attention_chunk_and_separates_global_shapes(self):
        from rtp_llm.models_py.modules.dsv41.chunk_env import FLASH_MLA_SPARSE_Q_CHUNK

        model, layers, operation, _, grid, _ = self.mega_fixture()
        layers[1].compress_ratio = 2
        warmup.warmup_v41_mega_jit(model, max_m=65536, device="cuda:0", decode=False)
        self.assertEqual(grid.call_args.args[0], FLASH_MLA_SPARSE_Q_CHUNK)
        self.assertEqual(operation.call_count, 4)
        self.assertIs(operation.call_args.args[0], layers[1])
        self.assertEqual(len(warmup._MEGA_WARMED), 2)

    def test_mega_failed_private_kernel_or_sync_does_not_mark_ready(self):
        model, _, operation, _, _, sync = self.mega_fixture()
        for failure in ("kernel", "sync"):
            with self.subTest(failure=failure):
                operation.side_effect = (
                    RuntimeError("mega compile failed") if failure == "kernel" else None
                )
                sync.side_effect = (
                    RuntimeError("mega sync failed") if failure == "sync" else None
                )
                with self.assertRaisesRegex(RuntimeError, "mega .* failed"):
                    warmup.warmup_v41_mega_jit(
                        model, max_m=8, device="cuda:0", decode=True
                    )
                self.assertFalse(warmup._MEGA_WARMED)
        operation.side_effect = sync.side_effect = None
        warmup.warmup_v41_mega_jit(model, max_m=8, device="cuda:0", decode=True)
        self.assertEqual(len(warmup._MEGA_WARMED), 1)

    def test_mega_grid_covers_q_grouped_wo_a_and_wo_b_signatures(self):
        model, _, operation, _, grid, _ = self.mega_fixture()
        grid.side_effect = lambda max_m, n, k, sms, groups=1: (
            (1,) if groups > 1 else (2,) if n == 8192 else (3,)
        )
        warmup.warmup_v41_mega_jit(model, max_m=8, device="cuda:0", decode=True)
        self.assertEqual(
            [call.kwargs["rows"] for call in operation.call_args_list], [1, 2, 3]
        )
        signatures = {
            (call.args[1], call.args[2], call.kwargs.get("groups", 1))
            for call in grid.call_args_list
        }
        self.assertEqual(
            signatures, {(8192, 1536, 1), (1024, 4096, 2), (5120, 2048, 1)}
        )

    def test_mega_invalid_bound_swa_cache_fails_before_private_launch(self):
        model, _, operation, _, _, _ = self.mega_fixture()
        model.kv_cache = types.SimpleNamespace(
            get_layer_cache=lambda *args: types.SimpleNamespace(kv_cache_base=None)
        )
        with self.assertRaisesRegex(RuntimeError, "allocated SWA pages"):
            warmup.warmup_v41_mega_jit(model, max_m=8, device="cuda:0", decode=True)
        operation.assert_not_called()
        self.assertFalse(warmup._MEGA_WARMED)

    def test_cpu_and_decode_skip_before_launch(self):
        model = types.SimpleNamespace(_is_decode_role=False)
        warmup.warmup_v41_dense_jit(model, max_m=8, device="cpu")
        warmup.warmup_v41_shared_expert_jit(model, max_m=8, device="cpu")
        warmup.warmup_v41_engram_jit(model, max_m=8, device="cpu")
        warmup.warmup_v41_prefill_jit(model, device="cpu")
        warmup.warmup_v41_decode_jit(model, device="cuda:0")
        warmup.warmup_v41_decode_query_jit(model, max_m=8, device="cpu")
        model._is_decode_role = True
        warmup.warmup_v41_prefill_jit(model, device="cuda:0")
        warmup.warmup_v41_decode_jit(model, device="cpu")

    def test_collector_deduplicates_mxfp8_and_keeps_group128_out(self):
        model = nn.Module()
        model.q = shaped_module("V41MXFP8Linear", N=32, K=128)
        model.k = shaped_module("V41MXFP8Linear", N=32, K=128)
        model.other = shaped_module("FP8Linear", N=64, K=128)
        weight = torch.empty((8, 32, 128))
        model.a = shaped_module("AttentionV41FP8", _wo_a_stk_w=weight)
        model.b = shaped_module("AttentionV41FP8", _wo_a_stk_w=weight.clone())
        model.c = shaped_module("AttentionV41FP8", _wo_a_stk_w=None)
        linears, outputs = warmup.collect_v41_dense_shapes(model)
        self.assertEqual(set(linears), {(32, 128)})
        self.assertEqual(linears[(32, 128)], ("q", model.q))
        self.assertEqual(set(outputs), {(8, 32, 128)})
        self.assertEqual(outputs[(8, 32, 128)], ("a", model.a))

    def test_m_grid_includes_both_quantizer_threshold_sides(self):
        with mock.patch.object(
            warmup.common, "_generate_dense_gemm_warmup_m_grid", return_value=(32, 64)
        ) as grid:
            result = warmup._dense_m_grid(1000, 384, 5120, 152)
        self.assertEqual(result, (1, 2, 3, 4, 16, 17, 32, 64, 819, 820))
        self.assertEqual(grid.call_args.kwargs["kind"], "v41_fp8")

    def test_grouped_grid_and_small_capacity_stay_bounded(self):
        with mock.patch.object(
            warmup.common, "_generate_dense_gemm_warmup_m_grid", return_value=(1, 4)
        ) as grid:
            result = warmup._dense_m_grid(4, 256, 4096, 152, groups=8)
        self.assertEqual(result, (1, 2, 3, 4))
        self.assertEqual(grid.call_args.kwargs["kind"], "v41_fp8_batched")
        self.assertEqual(grid.call_args.kwargs["num_groups"], 8)

    def test_sm90_grid_covers_quantizer_without_sm100_layout_scan(self):
        with mock.patch.object(
            warmup.common,
            "_generate_dense_gemm_warmup_m_grid",
            side_effect=AssertionError("SM100 layout scan on Hopper"),
        ):
            self.assertEqual(
                warmup._sm90_dense_m_grid(1000, 5120),
                (1, 2, 3, 4, 16, 17, 511, 512, 819, 820, 1000),
            )
            self.assertEqual(warmup._sm90_dense_m_grid(3, 5120), (1, 2, 3))
            self.assertEqual(warmup._sm90_dense_m_grid(0, 5120), ())

    def test_sm90_long_prefill_grid_bounds_allocations_and_keeps_quantizer_branches(
        self,
    ):
        # CP8 at 1M scheduler tokens must not allocate a 131072 x 32768
        # BF16 GEMM result merely to cover bounded kernel and quantizer signatures.
        grid = warmup._sm90_dense_m_grid(131072, 1280)
        self.assertEqual(grid, (1, 2, 3, 4, 16, 17, 511, 512, 3276, 3277, 4096))
        # Small-K linears still cover the activation quantizer's 4M boundary.
        small_k = warmup._sm90_dense_m_grid(131072, 512)
        self.assertIn(8191, small_k)
        self.assertIn(8192, small_k)
        self.assertEqual(max(small_k), 8192)

    def test_sm90_deepgemm_grid_covers_native_tile_boundaries_with_bounded_memory(self):
        grid = warmup._sm90_deepgemm_m_grid(131072, 1280)
        self.assertEqual(max(grid), 4096)
        for m in (1, 16, 17, 32, 33, 64, 65, 128, 129, 256, 257, 3276, 3277):
            self.assertIn(m, grid)
        self.assertEqual(warmup._sm90_deepgemm_m_grid(3, 1280), (1, 2, 3))
        self.assertEqual(warmup._sm90_deepgemm_m_grid(0, 1280), ())

    def test_sm90_backend_is_deepgemm_on_all_architectures_and_rejects_legacy(self):
        from rtp_llm.models_py.modules.dsv41 import sm90_deepgemm_dense as dense

        for arch in ("x86_64", "aarch64"):
            with mock.patch("platform.machine", return_value=arch):
                self.assertEqual(dense.select_sm90_dense_backend(5120, 8192), "deepgemm")
        with mock.patch.dict(
            os.environ, {"DSV41_SM90_DENSE_BACKEND_MAP": '{"5120x8192":"deepgemm"}'}
        ):
            self.assertEqual(dense.select_sm90_dense_backend(5120, 8192), "deepgemm")
        for env in (
            {"DSV41_SM90_DENSE_BACKEND": "humming"},
            {"DSV41_SM90_DENSE_BACKEND_MAP": '{"5120x8192":"humming"}'},
            {"DSV41_SM90_DENSE_BACKEND_MAP": '{"1x1":"humming"}'},
        ):
            with self.subTest(env=env), mock.patch.dict(os.environ, env):
                with self.assertRaisesRegex(ValueError, "deepgemm"):
                    dense.select_sm90_dense_backend(5120, 8192)

    def test_v41_single_accumulator_allows_n256_without_changing_v4(self):
        kwargs = dict(m_value=1024, n_value=32768, k_value=1536, num_sms=152)
        current = warmup.common._sm100_dense_layout_signature(kind="v41_fp8", **kwargs)
        legacy = warmup.common._sm100_dense_layout_signature(kind="fp8", **kwargs)
        self.assertEqual(current[:6], (0, 128, 256, 128, 2, 1))
        self.assertEqual(legacy[:6], (0, 128, 224, 128, 2, 1))
        grouped = warmup.common._sm100_dense_layout_signature(
            kind="v41_fp8_batched", num_groups=8, **kwargs
        )
        self.assertEqual(grouped[-2:], (8, 1))

    def dense_fixture(self, *, fails=False):
        operation = mock.Mock(
            side_effect=RuntimeError("compile failed") if fails else None
        )
        output_name = "rtp_llm.models_py.modules.dsv41.fp8._v41_output_projection"
        output = fake_module(output_name, is_supported=mock.Mock(return_value=False))
        package_name = output_name.rsplit(".", 1)[0]
        package = fake_module(package_name, _v41_output_projection=output)
        package.__path__ = []
        self.stack.enter_context(
            mock.patch.dict(sys.modules, {package_name: package, output_name: output})
        )
        replacements = {
            "_is_cuda_device": lambda device: True,
            "_assert_not_capturing": lambda: None,
            "_get_deep_gemm_num_sms": lambda device: 152,
            "_sync_cuda": lambda device: None,
            "_release_cuda_cache": lambda device: None,
            "_run_deepgemm_warmup_launches_serialized": lambda label, launch: launch(),
            "_run_deepgemm_warmup_launch_with_retry": lambda label, desc, launch, **kw: launch(),
        }
        for name, value in replacements.items():
            self.stack.enter_context(mock.patch.object(warmup.common, name, value))
        self.stack.enter_context(
            mock.patch.object(
                warmup,
                "collect_v41_dense_shapes",
                return_value=({(32, 128): ("q", operation)}, {}),
            )
        )
        self.stack.enter_context(
            mock.patch.object(warmup, "_dense_m_grid", return_value=(1, 3))
        )
        self.stack.enter_context(
            mock.patch.object(
                warmup.torch,
                "zeros",
                side_effect=lambda size, **kw: torch.empty(size, dtype=kw["dtype"]),
            )
        )
        return operation

    def test_dense_launches_actual_wrapper_and_memoizes_only_success(self):
        operation = self.dense_fixture()
        warmup.warmup_v41_dense_jit(object(), max_m=4, device="cuda:0")
        self.assertEqual(
            [tuple(c.args[0].shape) for c in operation.call_args_list],
            [(1, 128), (3, 128)],
        )
        self.assertTrue(
            all(c.args[0].dtype == torch.bfloat16 for c in operation.call_args_list)
        )
        warmup.warmup_v41_dense_jit(object(), max_m=4, device="cuda:0")
        self.assertEqual(operation.call_count, 2)
        # Retired A/B flags must not invalidate an otherwise identical warmup.
        with mock.patch.dict(os.environ, {"DSV41_FUSED_OUTPUT_PROJECTION": "0"}):
            warmup.warmup_v41_dense_jit(object(), max_m=4, device="cuda:0")
        self.assertEqual(operation.call_count, 2)
        with mock.patch.dict(os.environ, {"DSV4_FP8_QUANT_KERNEL": "v2"}):
            warmup.warmup_v41_dense_jit(object(), max_m=4, device="cuda:0")
        self.assertEqual(operation.call_count, 4)

    def test_dense_failed_compile_does_not_poison_retry(self):
        operation = self.dense_fixture(fails=True)
        with self.assertRaisesRegex(RuntimeError, "compile failed"):
            warmup.warmup_v41_dense_jit(object(), max_m=4, device="cuda:0")
        self.assertFalse(warmup._DENSE_WARMED)
        operation.side_effect = None
        warmup.warmup_v41_dense_jit(object(), max_m=4, device="cuda:0")
        self.assertEqual(len(warmup._DENSE_WARMED), 1)
        self.assertEqual(operation.call_count, 3)

    def test_dense_failed_sync_does_not_memoize(self):
        self.dense_fixture()
        with mock.patch.object(
            warmup.common, "_sync_cuda", side_effect=RuntimeError("sync failed")
        ):
            with self.assertRaisesRegex(RuntimeError, "sync failed"):
                warmup.warmup_v41_dense_jit(object(), max_m=4, device="cuda:0")
        self.assertFalse(warmup._DENSE_WARMED)

    def test_sm90_dense_warms_production_deepgemm_adapter(self):
        operation = self.dense_fixture()
        operation._sm90_linear = object()
        self.stack.enter_context(
            mock.patch.object(torch.cuda, "get_device_capability", return_value=(9, 0))
        )
        for name in (
            "_get_deep_gemm_num_sms",
            "_generate_dense_gemm_warmup_m_grid",
        ):
            self.stack.enter_context(
                mock.patch.object(
                    warmup.common, name, side_effect=AssertionError("SM100 layout discovery on SM90")
                )
            )
        self.stack.enter_context(
            mock.patch.object(
                warmup.common,
                "_run_triton_warmup_launch_with_retry",
                side_effect=lambda label, desc, launch, **kwargs: launch(),
            )
        )
        with mock.patch.object(
            warmup,
            "_run_sm90_dense_warmup_serialized",
            side_effect=lambda launch: launch(),
        ):
            warmup.warmup_v41_dense_jit(object(), max_m=4, device="cuda:0")
            warmup.warmup_v41_dense_jit(object(), max_m=4, device="cuda:0")
            self.assertEqual(operation.call_count, 4)
            # The same shape under another loaded SM90 adapter requires its
            # own warmup even if the environment is no longer set to opt-in.
            operation._sm90_linear = type("SelectedG32Adapter", (), {})()
            warmup.warmup_v41_dense_jit(object(), max_m=4, device="cuda:0")
            warmup.warmup_v41_dense_jit(object(), max_m=4, device="cuda:0")
        self.assertEqual(
            [call.args[0].shape[0] for call in operation.call_args_list],
            [1, 2, 3, 4, 1, 2, 3, 4],
        )

    def test_sm90_rejects_missing_output_projection_backend(self):
        _, attn = self.output_fixture()
        with mock.patch.object(
            torch.cuda, "get_device_capability", return_value=(9, 0)
        ):
            with self.assertRaisesRegex(RuntimeError, "no DeepGEMM fallback"):
                warmup.warmup_v41_dense_jit(object(), max_m=4, device="cuda:0")
        self.assertFalse(warmup._DENSE_WARMED)

    def test_sm90_rejects_missing_dense_adapter(self):
        operation = self.dense_fixture()
        operation._sm90_linear = None
        with mock.patch.object(
            torch.cuda, "get_device_capability", return_value=(9, 0)
        ):
            with self.assertRaisesRegex(RuntimeError, "no DeepGEMM adapter"):
                warmup.warmup_v41_dense_jit(object(), max_m=4, device="cuda:0")
        self.assertFalse(warmup._DENSE_WARMED)

    def output_fixture(self):
        self.dense_fixture()
        output = sys.modules[
            "rtp_llm.models_py.modules.dsv41.fp8._v41_output_projection"
        ]
        output.is_supported.return_value = True
        output.warmup_quantized_output = mock.Mock(return_value=False)
        output.grouped_output_projection = mock.Mock()
        attn = types.SimpleNamespace(
            _wo_a_stk_w=object(),
            _wo_a_stk_s=object(),
            n_heads=64,
            head_dim=512,
            rope_head_dim=64,
        )
        warmup.collect_v41_dense_shapes.return_value = (
            {},
            {(8, 1024, 4096): ("wo_a", attn)},
        )
        self.stack.enter_context(
            mock.patch.object(
                warmup.torch,
                "ones",
                side_effect=lambda size, **kw: torch.empty(size, dtype=kw["dtype"]),
            )
        )
        return output, attn

    def test_wo_a_epilogue_warmup_precedes_fallback_grid_and_memoizes(self):
        output, attn = self.output_fixture()
        calls = []
        output.warmup_quantized_output.side_effect = lambda *args: calls.append(
            "prepare"
        )
        output.grouped_output_projection.side_effect = lambda x, *args: calls.append(
            x.shape[0]
        )
        warmup.warmup_v41_dense_jit(object(), max_m=4, device="cuda:0")
        warmup.warmup_v41_dense_jit(object(), max_m=4, device="cuda:0")
        output.warmup_quantized_output.assert_called_once_with(
            attn._wo_a_stk_w, attn._wo_a_stk_s
        )
        self.assertEqual(calls, ["prepare", 1, 3])

    def test_wo_a_epilogue_warmup_failure_does_not_poison_retry(self):
        output, _ = self.output_fixture()
        output.warmup_quantized_output.side_effect = RuntimeError(
            "epilogue compile failed"
        )
        with self.assertRaisesRegex(RuntimeError, "epilogue compile failed"):
            warmup.warmup_v41_dense_jit(object(), max_m=4, device="cuda:0")
        self.assertFalse(warmup._DENSE_WARMED)
        output.grouped_output_projection.assert_not_called()
        output.warmup_quantized_output.side_effect = None
        warmup.warmup_v41_dense_jit(object(), max_m=4, device="cuda:0")
        self.assertEqual(output.warmup_quantized_output.call_count, 2)
        self.assertEqual(output.grouped_output_projection.call_count, 2)

    def sm90_grouped_output_fixture(self):
        output, attn = self.output_fixture()
        operation = mock.Mock()
        attn._sm90_wo_a = operation
        attn._wo_a_groups_v41 = []
        self.stack.enter_context(
            mock.patch.object(torch.cuda, "get_device_capability", return_value=(9, 0))
        )
        # Keep large quantizer-boundary shapes as metadata-only CPU fixtures.
        for name in ("zeros", "ones"):
            self.stack.enter_context(
                mock.patch.object(
                    warmup.torch,
                    name,
                    side_effect=lambda size, **kw: torch.empty(
                        size, dtype=kw["dtype"], device="meta"
                    ),
                )
            )
        for name in (
            "_get_deep_gemm_num_sms",
            "_generate_dense_gemm_warmup_m_grid",
        ):
            self.stack.enter_context(
                mock.patch.object(
                    warmup.common, name, side_effect=AssertionError("SM100 layout discovery on SM90")
                )
            )
        self.stack.enter_context(
            mock.patch.object(
                warmup,
                "_run_sm90_dense_warmup_serialized",
                side_effect=lambda launch: launch(),
            )
        )
        self.stack.enter_context(
            mock.patch.object(
                warmup.common,
                "_run_triton_warmup_launch_with_retry",
                side_effect=lambda label, desc, launch, **kwargs: launch(),
            )
        )
        return output, attn, operation

    def test_sm90_grouped_wo_a_warms_actual_grid_without_per_group_linears(self):
        output, attn, operation = self.sm90_grouped_output_fixture()
        with mock.patch.object(
            warmup, "_sm90_deepgemm_m_grid", wraps=warmup._sm90_deepgemm_m_grid
        ) as grid:
            warmup.warmup_v41_dense_jit(object(), max_m=1025, device="cuda:0")
            warmup.warmup_v41_dense_jit(object(), max_m=1025, device="cuda:0")
        grid.assert_called_once_with(1025, 4096)
        expected_m = list(warmup._sm90_deepgemm_m_grid(1025, 4096))
        for boundary in (32, 33, 64, 65, 128, 129, 256, 257, 1023, 1024, 1025):
            self.assertIn(boundary, expected_m)
        self.assertEqual(
            [call.args[0].shape[0] for call in operation.call_args_list], expected_m
        )
        for m, call in zip(expected_m, operation.call_args_list):
            x, freqs = call.args
            self.assertEqual(tuple(x.shape), (m, attn.n_heads, attn.head_dim))
            self.assertEqual(x.dtype, torch.bfloat16)
            self.assertEqual(tuple(freqs.shape), (m, attn.rope_head_dim // 2))
            self.assertEqual(freqs.dtype, torch.complex64)
        self.assertEqual(attn._wo_a_groups_v41, [])
        self.assertEqual(len(warmup._DENSE_WARMED), 1)
        output.warmup_quantized_output.assert_not_called()
        output.grouped_output_projection.assert_not_called()
        output.is_supported.assert_not_called()

    def test_sm90_grouped_wo_a_memoization_tracks_adapter_and_quantizer(self):
        _, attn, operation = self.sm90_grouped_output_fixture()
        warmup.warmup_v41_dense_jit(object(), max_m=3, device="cuda:0")
        warmup.warmup_v41_dense_jit(object(), max_m=3, device="cuda:0")
        self.assertEqual(operation.call_count, 3)

        class ReplacementGroupedAdapter:
            def __init__(self):
                self.calls = mock.Mock()

            def __call__(self, *args, **kwargs):
                return self.calls(*args, **kwargs)

        replacement = ReplacementGroupedAdapter()
        attn._sm90_wo_a = replacement
        warmup.warmup_v41_dense_jit(object(), max_m=3, device="cuda:0")
        warmup.warmup_v41_dense_jit(object(), max_m=3, device="cuda:0")
        self.assertEqual(replacement.calls.call_count, 3)
        with mock.patch.dict(os.environ, {"DSV4_FP8_QUANT_KERNEL": "v2"}):
            warmup.warmup_v41_dense_jit(object(), max_m=3, device="cuda:0")
            warmup.warmup_v41_dense_jit(object(), max_m=3, device="cuda:0")
        self.assertEqual(replacement.calls.call_count, 6)
        self.assertEqual(len(warmup._DENSE_WARMED), 3)

    def test_sm90_native_backend_uses_deepgemm_retry_and_memoizes(self):
        _, attn, operation = self.sm90_grouped_output_fixture()
        attn._sm90_wo_a.backend = "deepgemm"
        with mock.patch.object(
            warmup.common,
            "_run_deepgemm_warmup_launch_with_retry",
            side_effect=lambda label, desc, launch, **kwargs: launch(),
        ) as retry:
            warmup.warmup_v41_dense_jit(object(), max_m=3, device="cuda:0")
            self.assertEqual(retry.call_count, 3)
        with mock.patch.object(
            warmup.common, "_run_triton_warmup_launch_with_retry",
            side_effect=AssertionError("Unexpected alternate GEMM retry path"),
        ):
            warmup.warmup_v41_dense_jit(object(), max_m=3, device="cuda:0")
        self.assertEqual(operation.call_count, 3)
        self.assertEqual(len(warmup._DENSE_WARMED), 1)

    def test_sm90_grouped_wo_a_compile_failure_does_not_poison_retry(self):
        output, _, operation = self.sm90_grouped_output_fixture()
        operation.side_effect = RuntimeError("grouped compile failed")
        with self.assertRaisesRegex(RuntimeError, "grouped compile failed"):
            warmup.warmup_v41_dense_jit(object(), max_m=3, device="cuda:0")
        self.assertFalse(warmup._DENSE_WARMED)
        operation.side_effect = None
        warmup.warmup_v41_dense_jit(object(), max_m=3, device="cuda:0")
        self.assertEqual(operation.call_count, 4)
        self.assertEqual(len(warmup._DENSE_WARMED), 1)
        output.warmup_quantized_output.assert_not_called()

    def test_sm90_grouped_wo_a_sync_failure_does_not_poison_retry(self):
        _, _, operation = self.sm90_grouped_output_fixture()
        with mock.patch.object(
            warmup.common, "_sync_cuda", side_effect=RuntimeError("grouped sync failed")
        ):
            with self.assertRaisesRegex(RuntimeError, "grouped sync failed"):
                warmup.warmup_v41_dense_jit(object(), max_m=3, device="cuda:0")
        self.assertFalse(warmup._DENSE_WARMED)
        warmup.warmup_v41_dense_jit(object(), max_m=3, device="cuda:0")
        self.assertEqual(operation.call_count, 6)
        self.assertEqual(len(warmup._DENSE_WARMED), 1)

    def prefill_fixture(self):
        calls = {}
        for name in (
            "_assert_not_capturing",
            "_sync_cuda",
            "_release_cuda_cache",
            "warmup_prefill_cp_metadata_jit",
            "warmup_dense_gemm_jit",
        ):
            calls[name] = self.stack.enter_context(
                mock.patch.object(warmup.common, name)
            )
        calls["legacy_shapes"] = [("shared_expert", 512, 1024)]
        self.stack.enter_context(
            mock.patch.object(
                warmup.common,
                "_collect_dsv4_dense_gemm_shapes",
                return_value=calls["legacy_shapes"],
            )
        )
        self.stack.enter_context(
            mock.patch.object(warmup.common, "_is_cuda_device", return_value=True)
        )
        self.stack.enter_context(
            mock.patch.object(warmup.common, "_dist_rank", return_value=6)
        )
        for name in (
            "warmup_v41_dense_jit",
            "warmup_v41_shared_expert_jit",
            "warmup_v41_engram_jit",
            "warmup_v41_mega_jit",
        ):
            calls[name] = self.stack.enter_context(mock.patch.object(warmup, name))
        calls["attention"] = mock.Mock()
        calls["hc"] = mock.Mock()
        modules = {
            "rtp_llm.models_py.modules.dsv41.fp8._v41_attention_jit_warmup": fake_module(
                "attention", warmup_v41_attention_jit=calls["attention"]
            ),
            "rtp_llm.models_py.modules.dsv41.hc.v41_jit_warmup": fake_module(
                "hc", warmup_v41_hc_jit=calls["hc"]
            ),
        }
        self.stack.enter_context(mock.patch.dict(sys.modules, modules))
        model = types.SimpleNamespace(
            _is_decode_role=False,
            parallelism_config=types.SimpleNamespace(
                tp_size=4,
                prefill_cp_config=types.SimpleNamespace(
                    is_enabled=lambda: True, kv_cache_sharded=True
                ),
            ),
            _max_context_batch_size=8,
            _max_generate_batch_size=16,
            _resolve_prefill_q_token_capacity=lambda: 131080,
            _v4_args=types.SimpleNamespace(
                max_seq_len=524288, max_tokens_per_rank=4096
            ),
            v4=object(),
            kv_cache=None,
        )
        return model, calls

    def test_prefill_capacity_cp_rank_and_second_cache_binding(self):
        model, calls = self.prefill_fixture()
        warmup.warmup_v41_prefill_jit(model, device="cuda:0")
        cache = object()
        model.kv_cache = cache
        warmup.warmup_v41_prefill_jit(model, device="cuda:0")
        self.assertEqual(calls["attention"].call_count, 2)
        before, after = calls["attention"].call_args_list
        self.assertIsNone(before.kwargs["kv_cache"])
        self.assertIs(after.kwargs["kv_cache"], cache)
        self.assertEqual(after.kwargs["max_m"], 131080)
        self.assertEqual(after.kwargs["max_batch_size"], 16)
        self.assertEqual(after.kwargs["cp_size"], 4)
        self.assertEqual(after.kwargs["cp_rank"], 2)
        self.assertTrue(after.kwargs["kv_cache_sharded"])
        self.assertFalse(
            calls["warmup_prefill_cp_metadata_jit"].call_args.kwargs["fp8_kv_cache"]
        )
        self.assertEqual(calls["hc"].call_args.kwargs["max_m"], 131080)
        calls["warmup_v41_shared_expert_jit"].assert_called_with(
            model, max_m=131080, device=torch.device("cuda:0")
        )
        self.assertEqual(
            calls["warmup_dense_gemm_jit"].call_args.args, (calls["legacy_shapes"],)
        )
        self.assertEqual(
            calls["warmup_dense_gemm_jit"].call_args.kwargs["max_m"], 131080
        )

    def test_sm90_prefill_rejects_legacy_kernels_instead_of_skipping_them(self):
        model, calls = self.prefill_fixture()
        with mock.patch.object(
            torch.cuda, "get_device_capability", return_value=(9, 0)
        ):
            with self.assertRaisesRegex(RuntimeError, "legacy DeepGEMM"):
                warmup.warmup_v41_prefill_jit(model, device="cuda:0")
            calls["warmup_dense_gemm_jit"].assert_not_called()
            calls["warmup_v41_dense_jit"].assert_not_called()
            warmup.common._collect_dsv4_dense_gemm_shapes.return_value = {}
            warmup.warmup_v41_prefill_jit(model, device="cuda:0")
            calls["warmup_dense_gemm_jit"].assert_not_called()
            calls["warmup_v41_dense_jit"].assert_called_once()
            calls["attention"].assert_called_once()

    def test_prefill_row_limit_tracks_scheduler_tokens_cp_and_concurrency(self):
        model, _ = self.prefill_fixture()
        cases = (
            # token budget, CP, context cap, generation cap, expected local rows
            (4096, 1, 1, 16, 4096),
            (4096, 4, 1, 16, 1054),
            (4096, 4, 1, 1, 1024),
            (4097, 4, 8, 4, 1040),
            (4, 4, 16, 16, 8),
            (1, 8, 16, 16, 2),
            (524288, 4, 1, 16, 131080),
            (0, 4, 1, 16, 131080),
        )
        for tokens, cp, context, generation, expected in cases:
            with self.subTest(tokens=tokens, cp=cp, context=context, gen=generation):
                model._max_prefill_batch_tokens = tokens
                model._max_context_batch_size = context
                model._max_generate_batch_size = generation
                self.assertEqual(
                    warmup.resolve_v41_prefill_warmup_max_m(model, cp), expected
                )

    def test_prefill_passes_one_runtime_bound_to_each_kernel_family(self):
        model, calls = self.prefill_fixture()
        model._max_prefill_batch_tokens = 4096
        warmup.warmup_v41_prefill_jit(model, device="cuda:0")
        for name in (
            "warmup_dense_gemm_jit",
            "warmup_v41_dense_jit",
            "warmup_v41_shared_expert_jit",
            "warmup_v41_engram_jit",
            "warmup_v41_mega_jit",
            "hc",
            "attention",
        ):
            self.assertEqual(calls[name].call_args.kwargs["max_m"], 1054, name)
        self.assertEqual(calls["attention"].call_args.kwargs["max_batch_size"], 16)

    def engram_fixture(self):
        layout = types.SimpleNamespace(
            layer_ids=(1,), n_hash_cols=64, head_dim=32, max_ngram_size=3
        )
        state = types.SimpleNamespace(layout=layout)
        state.hash_token_windows = mock.Mock(
            side_effect=RuntimeError("hash compile failed")
        )
        embed = mock.Mock()
        embed.weight = torch.empty((2, 32))
        embed.table_shape = tuple(embed.weight.shape)
        embed._num_sms = 2
        layer = types.SimpleNamespace(
            embed_tokens=embed,
            q_weight=torch.ones((4, 8)),
            k_weight=torch.ones((4, 8)),
            eps=1e-20,
            layer_hash_index=0,
            prepare_lookup_prefetch=mock.Mock(),
            _lookup_stream=None,
        )
        model = types.SimpleNamespace(
            _engram_hash_state=state,
            v4=types.SimpleNamespace(layers=[types.SimpleNamespace(engram=layer)]),
        )
        gate = mock.Mock()
        name = "rtp_llm.models_py.modules.dsv41.engram"
        self.stack.enter_context(
            mock.patch.dict(
                sys.modules,
                {
                    name: fake_module(
                        name,
                        gated_engram_residual=gate,
                        prepare_engram_cpu_lookup=mock.Mock(),
                        engram_lookup_prefetch_enabled=lambda: os.getenv(
                            "DSV41_ASYNC_ENGRAM_LOOKUP", "0"
                        )
                        == "1",
                    )
                },
            )
        )
        for name, replacement in {
            "_is_cuda_device": lambda device: True,
            "_assert_not_capturing": lambda: None,
            "_get_deep_gemm_num_sms": mock.Mock(
                side_effect=AssertionError("lookup must use HostEngramEmbedding SMs")
            ),
            "_sync_cuda": lambda device: None,
            "_run_triton_warmup_launch_with_retry": lambda label, desc, launch, **kw: launch(),
        }.items():
            self.stack.enter_context(
                mock.patch.object(warmup.common, name, replacement)
            )
        cpu_zeros, cpu_ones = torch.zeros, torch.ones
        self.stack.enter_context(
            mock.patch.object(
                warmup.torch,
                "zeros",
                side_effect=lambda *args, **kw: cpu_zeros(
                    *args, **{k: v for k, v in kw.items() if k != "device"}
                ),
            )
        )
        self.stack.enter_context(
            mock.patch.object(
                warmup.torch,
                "ones",
                side_effect=lambda *args, **kw: cpu_ones(
                    *args, **{k: v for k, v in kw.items() if k != "device"}
                ),
            )
        )
        return model, state, embed, gate

    def test_engram_failure_is_not_memoized_and_retry_finishes(self):
        model, state, embed, gate = self.engram_fixture()
        with self.assertRaisesRegex(RuntimeError, "hash compile failed"):
            warmup.warmup_v41_engram_jit(model, max_m=3, device="cuda:0")
        self.assertFalse(warmup._ENGRAM_WARMED)
        model.v4.layers[0].engram.prepare_lookup_prefetch.assert_not_called()
        state.hash_token_windows.side_effect = lambda windows, **kw: torch.empty(
            (windows.shape[0], 1, 64), dtype=torch.int64
        )
        warmup.warmup_v41_engram_jit(model, max_m=3, device="cuda:0")
        self.assertEqual(len(warmup._ENGRAM_WARMED), 1)
        self.assertEqual(embed.call_count, 3)
        self.assertEqual(gate.call_count, 2)
        self.assertIsNone(gate.call_args_list[0].args[-1])
        self.assertEqual(gate.call_args_list[1].args[-1].dtype, torch.bool)
        warmup.warmup_v41_engram_jit(model, max_m=3, device="cuda:0")
        self.assertEqual(embed.call_count, 3)
        self.assertEqual(
            model.v4.layers[0].engram.prepare_lookup_prefetch.call_count, 2
        )

    def test_engram_uses_physical_sm_limit_and_memoizes_it(self):
        model, state, embed, _ = self.engram_fixture()
        embed._num_sms = 148
        state.hash_token_windows.side_effect = lambda windows, **kw: torch.empty(
            (windows.shape[0], 1, 64), dtype=torch.int64
        )
        warmup.warmup_v41_engram_jit(model, max_m=128, device="cuda:0")
        # Physical lookup saturation is ceil(148*16/64)=37 rows; include the
        # following 16 rows for runtime scalar/alignment variants.
        self.assertEqual(embed.call_count, 53)
        self.assertEqual(
            [c.args[0].shape[0] for c in embed.call_args_list], list(range(1, 54))
        )
        warmup.warmup_v41_engram_jit(model, max_m=128, device="cuda:0")
        self.assertEqual(embed.call_count, 53)
        embed._num_sms = 132
        warmup.warmup_v41_engram_jit(model, max_m=128, device="cuda:0")
        self.assertEqual(embed.call_count, 53 + 49)
        self.assertEqual(len(warmup._ENGRAM_WARMED), 2)

    def test_engram_prefetch_warms_its_grid_and_memoizes_launch_config(self):
        model, state, embed, _ = self.engram_fixture()
        embed._num_sms = 148
        state.layout.n_hash_cols = 24
        state.hash_token_windows.side_effect = lambda windows, **kw: torch.empty(
            (windows.shape[0], 1, 24), dtype=torch.int64
        )
        name = "rtp_llm.models_py.modules.dsv41._engram_triton"
        kernel = fake_module(
            name, PREFETCH_LOOKUP_CONFIG=(4, 4), PREFETCH_LOOKUP_CARVEOUT=100
        )
        with (
            mock.patch.dict(
                os.environ,
                {"DSV41_ASYNC_ENGRAM_LOOKUP": "1", "DSV41_CPU_ENGRAM_LOOKUP": "0"},
            ),
            mock.patch.dict(sys.modules, {name: kernel}),
        ):
            warmup.warmup_v41_engram_jit(model, max_m=32768, device="cuda:0")
            sync_rows = [call.args[0].shape[0] for call in embed.call_args_list]
            async_rows = [
                call.args[0].shape[0] for call in embed.warmup_prefetch.call_args_list
            ]
            self.assertEqual(sync_rows, list(range(1, 116)))
            self.assertEqual(async_rows, list(range(1, 42)))
            warmed_grids = {min((rows * 24 + 3) // 4, 148) for rows in async_rows}
            runtime_grids = {min((rows * 24 + 3) // 4, 148) for rows in range(1, 32769)}
            self.assertEqual(warmed_grids, runtime_grids)
            self.assertEqual({rows % 16 for rows in async_rows[25:]}, set(range(16)))
            calls = embed.call_count
            warmup.warmup_v41_engram_jit(model, max_m=32768, device="cuda:0")
            self.assertEqual(embed.call_count, calls)
            kernel.PREFETCH_LOOKUP_CONFIG = (4, 1)
            warmup.warmup_v41_engram_jit(model, max_m=32768, device="cuda:0")
            self.assertEqual(len(warmup._ENGRAM_WARMED), 2)
            self.assertEqual(embed.call_count, calls * 2)
            kernel.PREFETCH_LOOKUP_CARVEOUT = 99
            warmup.warmup_v41_engram_jit(model, max_m=32768, device="cuda:0")
            self.assertEqual(len(warmup._ENGRAM_WARMED), 3)

    def test_engram_prefetch_compile_failure_cannot_mark_stream_ready(self):
        model, state, embed, _ = self.engram_fixture()
        state.hash_token_windows.side_effect = lambda windows, **kw: torch.empty(
            (windows.shape[0], 1, 64), dtype=torch.int64
        )

        embed.warmup_prefetch.side_effect = RuntimeError("prefetch compile failed")
        name = "rtp_llm.models_py.modules.dsv41._engram_triton"
        with (
            mock.patch.dict(
                os.environ,
                {"DSV41_ASYNC_ENGRAM_LOOKUP": "1", "DSV41_CPU_ENGRAM_LOOKUP": "0"},
            ),
            mock.patch.dict(
                sys.modules,
                {
                    name: fake_module(
                        name,
                        PREFETCH_LOOKUP_CONFIG=(4, 4),
                        PREFETCH_LOOKUP_CARVEOUT=100,
                    )
                },
            ),
            self.assertRaisesRegex(RuntimeError, "prefetch compile failed"),
        ):
            warmup.warmup_v41_engram_jit(model, max_m=3, device="cuda:0")
        model.v4.layers[0].engram.prepare_lookup_prefetch.assert_not_called()
        self.assertFalse(warmup._ENGRAM_WARMED)

    def test_engram_prefetch_carveout_failure_cannot_mark_stream_ready(self):
        model, state, embed, _ = self.engram_fixture()
        state.hash_token_windows.side_effect = lambda windows, **kw: torch.empty(
            (windows.shape[0], 1, 64), dtype=torch.int64
        )
        embed.warmup_prefetch.side_effect = RuntimeError(
            "Engram prefetch carveout verification failed"
        )
        name = "rtp_llm.models_py.modules.dsv41._engram_triton"
        with (
            mock.patch.dict(
                os.environ,
                {"DSV41_ASYNC_ENGRAM_LOOKUP": "1", "DSV41_CPU_ENGRAM_LOOKUP": "0"},
            ),
            mock.patch.dict(
                sys.modules,
                {
                    name: fake_module(
                        name,
                        PREFETCH_LOOKUP_CONFIG=(4, 4),
                        PREFETCH_LOOKUP_CARVEOUT=100,
                    )
                },
            ),
            self.assertRaisesRegex(RuntimeError, "carveout verification failed"),
        ):
            warmup.warmup_v41_engram_jit(model, max_m=3, device="cuda:0")
        model.v4.layers[0].engram.prepare_lookup_prefetch.assert_not_called()
        self.assertFalse(warmup._ENGRAM_WARMED)

    def shared_fixture(self):
        model = nn.Module()
        shared = shaped_module(
            "W13SharedExpert",
            w13=shaped_module("V41MXFP8Linear", N=24, K=8),
            w2=shaped_module("V41MXFP8Linear", N=8, K=12),
            swiglu_limit=7.0,
        )
        model.moe = shaped_module(
            "MoE",
            shared_experts=shared,
            _shared_executor=types.SimpleNamespace(name="mxfp8", _out=object()),
            _routed_includes_shared=False,
            _strategy=types.SimpleNamespace(
                name="mega",
                _mega_y=torch.full((8, 16), 3.0, dtype=torch.bfloat16)[:, ::2],
            ),
        )
        silu, combine = mock.Mock(), mock.Mock()
        base = "rtp_llm.models_py.modules.dsv41"
        modules = {
            f"{base}.moe._silu_mul_bf16_triton": fake_module(
                "silu",
                silu_mul_fp8_g32_quant=silu,
                silu_mul_fp8_g32_quant_mn_major=silu,
            ),
            f"{base}.moe._shared_expert_triton": fake_module(
                "combine", fused_moe_epilogue=combine
            ),
        }
        self.stack.enter_context(mock.patch.dict(sys.modules, modules))
        for name, replacement in {
            "_is_cuda_device": lambda device: True,
            "_assert_not_capturing": lambda: None,
            "_sync_cuda": lambda device: None,
            "_run_triton_warmup_launch_with_retry": lambda label, desc, launch, **kw: launch(),
        }.items():
            self.stack.enter_context(
                mock.patch.object(warmup.common, name, replacement)
            )
        for name in ("zeros", "empty_strided"):
            factory = getattr(torch, name)
            self.stack.enter_context(
                mock.patch.object(
                    torch,
                    name,
                    side_effect=lambda *args, _factory=factory, **kw: _factory(
                        *args, **{k: v for k, v in kw.items() if k != "device"}
                    ),
                )
            )
        return model, silu, combine

    def decode_fixture(self):
        model, calls = self.prefill_fixture()
        model._is_decode_role = True
        model._is_speculative = False
        model._gen_num_per_cycle = 5
        calls["query"] = self.stack.enter_context(
            mock.patch.object(warmup, "warmup_v41_decode_query_jit")
        )
        return model, calls

    def test_sm90_shared_expert_keeps_mega_bf16_routed_contract(self):
        model, _, combine = self.shared_fixture()
        model.moe._strategy = types.SimpleNamespace(name="mega")
        signatures = warmup._shared_expert_signatures(model)
        # The scale-store variant is part of the kernel contract: this fixture's
        # w2 has no SM90 adapter, so it keeps the packed UE8M0 store.
        self.assertEqual(
            set(signatures), {(8, 12, 7.0, torch.bfloat16, (8, 1), False)}
        )
        warmup.warmup_v41_shared_expert_jit(model, max_m=4, device="cuda:0")
        routed, shared, output_dtype = combine.call_args.args
        self.assertEqual(routed.dtype, torch.bfloat16)
        self.assertEqual(shared.dtype, torch.bfloat16)
        self.assertEqual(output_dtype, torch.bfloat16)

    def test_decode_row_bound_covers_target_verify_and_draft(self):
        model, _ = self.decode_fixture()
        for batch, gamma, speculative, expected in (
            (8, 5, False, 48),
            (8, 5, True, 48),
            (128, 5, False, 768),
            (3, 0, False, 3),
            (3, -1, False, 3),
        ):
            with self.subTest(batch=batch, gamma=gamma, speculative=speculative):
                model._max_generate_batch_size = batch
                model._gen_num_per_cycle = gamma
                model._is_speculative = speculative
                self.assertEqual(
                    warmup.resolve_v41_decode_warmup_max_m(model), expected
                )

    def test_decode_local_families_warm_before_and_after_cache_binding(self):
        model, calls = self.decode_fixture()
        cache = mock.Mock()
        cache.get_layer_cache.side_effect = AssertionError("live cache accessed")
        for bound_cache in (None, cache):
            model.kv_cache = bound_cache
            warmup.warmup_v41_decode_jit(model, device="cuda:0")
        for name in (
            "warmup_v41_dense_jit",
            "warmup_v41_shared_expert_jit",
            "warmup_v41_mega_jit",
            "hc",
            "query",
        ):
            self.assertEqual(calls[name].call_count, 2, name)
            self.assertEqual(calls[name].call_args.kwargs["max_m"], 96, name)
        calls["hc"].assert_called_with(
            model.v4, max_m=96, device=torch.device("cuda:0")
        )
        calls["attention"].assert_not_called()
        calls["warmup_prefill_cp_metadata_jit"].assert_not_called()
        calls["warmup_v41_engram_jit"].assert_not_called()
        cache.get_layer_cache.assert_not_called()
        self.assertEqual(calls["_sync_cuda"].call_count, 2)

    def test_decode_local_failure_does_not_report_completion(self):
        model, calls = self.decode_fixture()
        calls["hc"].side_effect = RuntimeError("HC compile failed")
        with self.assertRaisesRegex(RuntimeError, "HC compile failed"):
            warmup.warmup_v41_decode_jit(model, device="cuda:0")
        calls["query"].assert_not_called()
        calls["_sync_cuda"].assert_not_called()
        calls["_release_cuda_cache"].assert_not_called()

    def query_fixture(self):
        model = nn.Module()
        model.attn = shaped_module(
            "AttentionV41FP8",
            q_lora_rank=128,
            q_norm=torch.ones(128, dtype=torch.bfloat16),
            eps=1e-6,
            wq_a_wkv=shaped_module("V41MXFP8Linear", N=640),
            wq_b=shaped_module("V41MXFP8Linear"),
        )
        model.other = copy.deepcopy(model.attn)
        operation = mock.Mock()
        name = "rtp_llm.models_py.modules.dsv41._v41_query_quant"
        self.stack.enter_context(
            mock.patch.dict(
                sys.modules,
                {
                    name: fake_module(
                        name,
                        query_norm_quant=operation,
                        query_norm_quant_mn_major=operation,
                    )
                },
            )
        )
        for name, replacement in {
            "_is_cuda_device": lambda device: True,
            "_assert_not_capturing": lambda: None,
            "_sync_cuda": lambda device: None,
            "_run_triton_warmup_launch_with_retry": lambda label, desc, launch, **kw: launch(),
        }.items():
            self.stack.enter_context(
                mock.patch.object(warmup.common, name, replacement)
            )
        factory = torch.zeros
        self.stack.enter_context(
            mock.patch.object(
                torch,
                "zeros",
                side_effect=lambda *args, **kw: factory(
                    *args,
                    **{key: value for key, value in kw.items() if key != "device"},
                ),
            )
        )
        return model, operation

    def test_decode_query_warms_private_strided_inputs_and_alignment_classes(self):
        model, operation = self.query_fixture()
        norm_before = model.attn.q_norm.clone()
        warmup.warmup_v41_decode_query_jit(model, max_m=768, device="cuda:0")
        self.assertEqual(
            [call.args[0].shape[0] for call in operation.call_args_list],
            [1, 2, 3, 4, 16, 17],
        )
        for call in operation.call_args_list:
            query, norm, eps = call.args
            self.assertEqual(query.shape[1], 128)
            self.assertEqual(query.stride(), (640, 1))
            self.assertEqual(query.dtype, torch.bfloat16)
            self.assertIs(norm, model.attn.q_norm)
            self.assertEqual(eps, 1e-6)
            self.assertNotEqual(query.data_ptr(), norm.data_ptr())
        torch.testing.assert_close(model.attn.q_norm, norm_before)
        warmup.warmup_v41_decode_query_jit(model, max_m=768, device="cuda:0")
        self.assertEqual(operation.call_count, 6)

    def test_decode_query_disable_small_bound_and_failed_compile(self):
        model, operation = self.query_fixture()
        for env in (
            {"DSV41_FUSED_QUERY_QUANT": "0"},
            {"DSV4_FP8_QUANT_KERNEL": "v2"},
        ):
            with mock.patch.dict(os.environ, env):
                warmup.warmup_v41_decode_query_jit(model, max_m=3, device="cuda:0")
        operation.assert_not_called()
        operation.side_effect = RuntimeError("query compile failed")
        with self.assertRaisesRegex(RuntimeError, "query compile failed"):
            warmup.warmup_v41_decode_query_jit(model, max_m=3, device="cuda:0")
        self.assertFalse(warmup._DECODE_QUERY_WARMED)
        operation.reset_mock(side_effect=True)
        warmup.warmup_v41_decode_query_jit(model, max_m=3, device="cuda:0")
        self.assertEqual(
            [call.args[0].shape[0] for call in operation.call_args_list], [1, 2, 3]
        )

    def test_shared_private_shapes_dtype_stride_and_success_memo(self):
        model, silu, combine = self.shared_fixture()
        # Another layer with the same kernel contract must not duplicate JIT.
        model.other = copy.deepcopy(model.moe)
        original_output = model.moe._shared_executor._out
        original_routed = model.moe._strategy._mega_y.clone()
        warmup.warmup_v41_shared_expert_jit(model, max_m=8192, device="cuda:0")
        self.assertEqual(
            [tuple(c.args[0].shape) for c in silu.call_args_list],
            [(1, 24)],
        )
        for call in silu.call_args_list:
            (gate_up,) = call.args
            self.assertEqual(gate_up.dtype, torch.bfloat16)
            self.assertTrue(gate_up.is_contiguous())
            self.assertEqual(call.kwargs, {"clamp_limit": 7.0, "round_to_bf16": False})
        combine.assert_called_once()
        routed, shared, out_dtype = combine.call_args.args
        self.assertEqual(routed.shape, (2, 8))
        self.assertEqual(routed.stride(), (16, 2))
        self.assertEqual(routed.dtype, torch.bfloat16)
        self.assertEqual(shared.stride(), (8, 1))
        self.assertEqual(shared.dtype, torch.bfloat16)
        self.assertEqual(out_dtype, torch.bfloat16)
        self.assertNotEqual(routed.data_ptr(), model.moe._strategy._mega_y.data_ptr())
        self.assertIs(model.moe._shared_executor._out, original_output)
        torch.testing.assert_close(model.moe._strategy._mega_y, original_routed)
        warmup.warmup_v41_shared_expert_jit(model, max_m=8192, device="cuda:0")
        self.assertEqual(silu.call_count, 1)
        combine.assert_called_once()

    def test_shared_minimum_capacity_and_fp32_routed(self):
        model, silu, combine = self.shared_fixture()
        model.moe._strategy = types.SimpleNamespace(name="grouped_fp4")
        model.moe.shared_experts.swiglu_limit = 0.0
        warmup.warmup_v41_shared_expert_jit(model, max_m=1, device="cuda:0")
        self.assertEqual(silu.call_count, 1)
        self.assertEqual(silu.call_args.args[0].shape, (1, 24))
        self.assertEqual(silu.call_args.kwargs["clamp_limit"], 0.0)
        self.assertEqual(combine.call_args.args[0].dtype, torch.float32)

    def test_shared_failure_and_failed_sync_do_not_memoize(self):
        model, silu, combine = self.shared_fixture()
        silu.side_effect = RuntimeError("silu compile failed")
        with self.assertRaisesRegex(RuntimeError, "silu compile failed"):
            warmup.warmup_v41_shared_expert_jit(model, max_m=16, device="cuda:0")
        self.assertFalse(warmup._SHARED_WARMED)
        combine.assert_not_called()
        silu.side_effect = None
        with mock.patch.object(
            warmup.common, "_sync_cuda", side_effect=RuntimeError("sync failed")
        ), self.assertRaisesRegex(RuntimeError, "sync failed"):
            warmup.warmup_v41_shared_expert_jit(model, max_m=16, device="cuda:0")
        self.assertFalse(warmup._SHARED_WARMED)
        warmup.warmup_v41_shared_expert_jit(model, max_m=16, device="cuda:0")
        self.assertEqual(len(warmup._SHARED_WARMED), 1)

    def test_shared_fused_strategy_skip_and_eager_add_switch(self):
        model, silu, combine = self.shared_fixture()
        model.moe._routed_includes_shared = True
        warmup.warmup_v41_shared_expert_jit(model, max_m=16, device="cuda:0")
        silu.assert_not_called()
        combine.assert_not_called()
        self.assertFalse(warmup._SHARED_WARMED)
        model.moe._routed_includes_shared = False
        with mock.patch.dict(os.environ, {"DSV4_SHARED_EXPERT_BF16_ADD": "1"}):
            warmup.warmup_v41_shared_expert_jit(model, max_m=16, device="cuda:0")
        self.assertEqual(silu.call_count, 1)
        combine.assert_not_called()
        warmup.warmup_v41_shared_expert_jit(model, max_m=16, device="cuda:0")
        combine.assert_called_once()

    def test_commit_only_has_no_shared_expert_launches(self):
        model, silu, combine = self.shared_fixture()
        commit = nn.Module()
        commit.layers = nn.ModuleList([nn.Module()])
        commit.layers[0].attn = nn.Module()
        warmup.warmup_v41_shared_expert_jit(commit, max_m=512, device="cuda:0")
        silu.assert_not_called()
        combine.assert_not_called()
        self.assertFalse(warmup._SHARED_WARMED)

    def test_shared_geometry_change_rewarms_and_invalid_geometry_fails(self):
        model, silu, combine = self.shared_fixture()
        warmup.warmup_v41_shared_expert_jit(model, max_m=4, device="cuda:0")
        self.assertEqual(silu.call_count, 1)
        model.moe.shared_experts.w13.N = 32
        model.moe.shared_experts.w2.K = 16
        model.moe.shared_experts.swiglu_limit = 0.0
        warmup.warmup_v41_shared_expert_jit(model, max_m=32, device="cuda:0")
        self.assertEqual(silu.call_count, 2)
        self.assertEqual(silu.call_args.args[0].shape, (1, 32))
        self.assertEqual(silu.call_args.kwargs["clamp_limit"], 0.0)
        self.assertEqual(len(warmup._SHARED_WARMED), 2)
        model.moe.shared_experts.w13.N = 31
        with self.assertRaisesRegex(ValueError, "geometry"):
            warmup.warmup_v41_shared_expert_jit(model, max_m=32, device="cuda:0")
        self.assertEqual(silu.call_count, 2)

    def test_prefill_failure_propagates_before_final_sync(self):
        model, calls = self.prefill_fixture()
        calls["attention"].side_effect = RuntimeError("attention compile failed")
        with self.assertRaisesRegex(RuntimeError, "attention compile failed"):
            warmup.warmup_v41_prefill_jit(model, device="cuda:0")
        calls["_sync_cuda"].assert_not_called()
        calls["_release_cuda_cache"].assert_not_called()

    def test_non_cp_topology_does_not_use_tensor_parallel_size(self):
        model = types.SimpleNamespace(
            parallelism_config=types.SimpleNamespace(tp_size=4, prefill_cp_config=None)
        )
        self.assertEqual(warmup._prefill_topology(model), (1, False))

    def model_initialize_fixture(self):
        source = _REPO / "rtp_llm/models_py/model_desc/deepseek_v41_base_model.py"
        tree = ast.parse(source.read_text())
        method = copy.deepcopy(
            next(
                node
                for node in ast.walk(tree)
                if isinstance(node, ast.FunctionDef) and node.name == "_initialize_impl"
            )
        )
        for arg in method.args.args:
            arg.annotation = None
        method.returns = None
        # Execute the real early-return branch without importing model bindings.
        cls = ast.ClassDef(
            name="Extracted",
            bases=[ast.Name(id="Base", ctx=ast.Load())],
            keywords=[],
            body=[method],
            decorator_list=[],
        )
        module = ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[]))

        class Base:
            def initialize(self, resource):
                self.kv_cache = resource.kv_cache

        namespace = {"Base": Base, "torch": torch, "os": os, "logging": logging}
        exec(compile(module, str(source), "exec"), namespace)
        instance = namespace["Extracted"]()
        instance._materialized = True
        instance._is_decode_role = False
        instance._v4_args = types.SimpleNamespace(v41_config={}, commit_only=False)
        instance.v4 = types.SimpleNamespace(
            embed=types.SimpleNamespace(weight=types.SimpleNamespace(device="cuda:0"))
        )
        return instance

    def test_initialize_materialized_branch_warms_after_base_binds_cache(self):
        instance = self.model_initialize_fixture()
        self.stack.enter_context(
            mock.patch.object(torch.cuda, "is_available", return_value=False)
        )
        for commit_only in (False, True):
            with self.subTest(commit_only=commit_only):
                instance._v4_args = types.SimpleNamespace(
                    v41_config=object(), commit_only=commit_only
                )
                instance.v4 = types.SimpleNamespace(
                    embed=(
                        None
                        if commit_only
                        else types.SimpleNamespace(
                            weight=types.SimpleNamespace(device="cuda:0")
                        )
                    )
                )
                instance.main_proj = types.SimpleNamespace(
                    weight=types.SimpleNamespace(device="cuda:3")
                )
                cache = object()
                seen = []
                with mock.patch.object(
                    warmup,
                    "warmup_v41_prefill_jit",
                    side_effect=lambda model, **kw: seen.append(
                        (model.kv_cache, kw["device"])
                    ),
                ):
                    self.assertTrue(
                        instance._initialize_impl(types.SimpleNamespace(kv_cache=cache))
                    )
                self.assertEqual(seen, [(cache, "cuda:3" if commit_only else "cuda:0")])

        instance._is_decode_role = True
        instance._v4_args.commit_only = False
        instance.v4.embed = types.SimpleNamespace(
            weight=types.SimpleNamespace(device="cuda:1")
        )
        with mock.patch.object(
            warmup, "warmup_v41_decode_jit"
        ) as decode, mock.patch.object(warmup, "warmup_v41_prefill_jit") as prefill:
            cache = object()
            self.assertTrue(
                instance._initialize_impl(types.SimpleNamespace(kv_cache=cache))
            )
        self.assertIs(instance.kv_cache, cache)
        decode.assert_called_once_with(instance, device="cuda:1")
        prefill.assert_not_called()

    def test_initialize_pdl_policy_precedes_warmup(self):
        for decode in (False, True):
            for setting in (None, "0", "1"):
                with self.subTest(decode=decode, setting=setting), ExitStack() as stack:
                    instance = self.model_initialize_fixture()
                    instance._is_decode_role = decode
                    expected = setting != "0"
                    state = {"pdl": not expected}
                    setter = mock.Mock(
                        side_effect=lambda value: state.update(pdl=value)
                    )
                    stack.enter_context(mock.patch.dict(os.environ, {}, clear=True))
                    if setting is not None:
                        os.environ["DSV41_PDL"] = setting
                    stack.enter_context(
                        mock.patch.dict(
                            sys.modules,
                            {"deep_gemm": fake_module("deep_gemm", set_pdl=setter)},
                        )
                    )
                    stack.enter_context(mock.patch.object(torch.version, "hip", None))
                    stack.enter_context(
                        mock.patch.object(torch.cuda, "is_available", return_value=True)
                    )
                    stack.enter_context(
                        mock.patch.object(
                            torch.cuda, "get_device_capability", return_value=(10, 3)
                        )
                    )
                    warm = stack.enter_context(
                        mock.patch.object(
                            warmup,
                            (
                                "warmup_v41_decode_jit"
                                if decode
                                else "warmup_v41_prefill_jit"
                            ),
                            side_effect=lambda *a, **kw: self.assertIs(
                                state["pdl"], expected
                            ),
                        )
                    )
                    self.assertTrue(
                        instance._initialize_impl(types.SimpleNamespace(kv_cache=None))
                    )
                    setter.assert_called_once_with(expected)
                    warm.assert_called_once()

    def test_initialize_pdl_hardware_and_model_guards(self):
        for config, cuda, hip, major, enabled in (
            ({}, True, None, 9, True),
            ({}, True, None, 8, False),
            ({}, False, None, 10, False),
            ({}, True, "7.0", 10, False),
            (None, True, None, 10, False),
        ):
            with self.subTest(config=config, cuda=cuda, hip=hip, major=major):
                instance = self.model_initialize_fixture()
                instance._v4_args.v41_config = config
                setter = mock.Mock()
                with mock.patch.dict(
                    sys.modules,
                    {"deep_gemm": fake_module("deep_gemm", set_pdl=setter)},
                ), mock.patch.object(torch.version, "hip", hip), mock.patch.object(
                    torch.cuda, "is_available", return_value=cuda
                ), mock.patch.object(
                    torch.cuda, "get_device_capability", return_value=(major, 0)
                ), mock.patch.object(
                    warmup, "warmup_v41_prefill_jit"
                ):
                    self.assertTrue(
                        instance._initialize_impl(types.SimpleNamespace(kv_cache=None))
                    )
                if enabled:
                    setter.assert_called_once_with(True)
                else:
                    setter.assert_not_called()

    def test_initial_model_warmup_dispatches_by_role(self):
        source = _REPO / "rtp_llm/models_py/model_desc/deepseek_v41_base_model.py"
        tree = ast.parse(source.read_text())
        branch = next(
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.If)
            and isinstance(node.test, ast.BoolOp)
            and "device_str.startswith" in ast.unparse(node.test)
            and "v41_config" in ast.unparse(node.test)
            and any(
                isinstance(child, ast.Call)
                and isinstance(child.func, ast.Name)
                and child.func.id == "warmup_v41_decode_jit"
                for child in ast.walk(node)
            )
        )
        module = ast.fix_missing_locations(
            ast.Module(body=[copy.deepcopy(branch)], type_ignores=[])
        )
        for decode_role in (False, True):
            with self.subTest(decode_role=decode_role):
                instance = types.SimpleNamespace(
                    _is_decode_role=decode_role,
                    _v4_args=types.SimpleNamespace(v41_config=object()),
                )
                with mock.patch.object(
                    warmup, "warmup_v41_decode_jit"
                ) as decode, mock.patch.object(
                    warmup, "warmup_v41_prefill_jit"
                ) as prefill:
                    exec(
                        compile(module, str(source), "exec"),
                        {
                            "self": instance,
                            "torch": torch,
                            "device_str": "cuda:2",
                            "model_warm_up": True,
                        },
                    )
                selected, skipped = (
                    (decode, prefill) if decode_role else (prefill, decode)
                )
                selected.assert_called_once_with(
                    instance, device=torch.device("cuda:2")
                )
                skipped.assert_not_called()

    def test_commit_initial_warmup_occurs_after_fc_load_and_buffer_bind(self):
        source = _REPO / "rtp_llm/models_py/model_desc/deepseek_v41_base_model.py"
        method = copy.deepcopy(
            next(
                node
                for node in ast.walk(ast.parse(source.read_text()))
                if isinstance(node, ast.FunctionDef)
                and node.name == "_initialize_commit_only"
            )
        )
        for arg in method.args.args:
            arg.annotation = None
        method.returns = None
        tree = ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[]))
        events = []
        attn = types.SimpleNamespace(init_rope_cache=lambda **kw: events.append("rope"))
        transformer = types.SimpleNamespace(
            layers=[types.SimpleNamespace(attn=attn)], embed=None
        )
        namespace = {
            "logging": mock.Mock(),
            "torch": torch,
            "model_build_scope": lambda token: nullcontext(),
            "V4Transformer": lambda *args, **kw: transformer,
        }
        exec(compile(tree, str(source), "exec"), namespace)
        instance = types.SimpleNamespace(
            weight=types.SimpleNamespace(weights=[object()], global_weights={}),
            _build_scope_token=object(),
            _v4_args=types.SimpleNamespace(v41_config=object()),
            _resolve_prefill_q_token_capacity=lambda: 321,
            _materialized=False,
        )

        def load_fc(weight):
            self.assertIs(weight, instance.weight)
            instance._fc = object()
            events.append("fc")

        def bind(device):
            self.assertTrue(hasattr(instance, "_fc"))
            self.assertEqual(device, torch.device("cuda:3"))
            events.append("bind")

        def run_warmup(model, *, device):
            self.assertIs(model, instance)
            self.assertFalse(hasattr(model, "weight"))
            self.assertTrue(hasattr(model, "_fc"))
            self.assertFalse(model._materialized)
            self.assertEqual(device, torch.device("cuda:3"))
            events.append("warmup")

        instance._load_scoped_extra_weights = load_fc
        instance._bind_runtime_buffers = bind
        with mock.patch.object(
            warmup, "warmup_v41_prefill_jit", side_effect=run_warmup
        ):
            self.assertTrue(
                namespace["_initialize_commit_only"](instance, object(), "cuda:3")
            )
        self.assertEqual(events, ["rope", "fc", "bind", "warmup"])
        self.assertTrue(instance._materialized)

    def test_decode_warmup_runs_sm90_engram_and_decode_attention_only_on_sm90(self):
        fake_attn_warmup = fake_module(
            "rtp_llm.models_py.modules.dsv41.fp8._v41_attention_jit_warmup",
            warmup_v41_sm90_decode_attention_jit=mock.Mock(),
        )
        fake_hc_warmup = fake_module(
            "rtp_llm.models_py.modules.dsv41.hc.v41_jit_warmup",
            warmup_v41_hc_jit=mock.Mock(),
        )
        fake_model = types.SimpleNamespace(
            _is_decode_role=True,
            kv_cache=None,
            v4=object(),
            _v4_args=types.SimpleNamespace(max_seq_len=128),
        )
        with (
            mock.patch.object(warmup, "resolve_v41_decode_warmup_max_m", return_value=8),
            mock.patch.object(warmup.common, "_is_cuda_device", return_value=True),
            mock.patch.object(warmup.common, "_assert_not_capturing"),
            mock.patch.object(warmup.common, "_sync_cuda"),
            mock.patch.object(warmup.common, "_release_cuda_cache"),
            mock.patch.object(warmup, "warmup_v41_dense_jit"),
            mock.patch.object(warmup, "warmup_v41_shared_expert_jit"),
            mock.patch.object(warmup, "warmup_v41_decode_query_jit"),
            mock.patch.object(warmup, "warmup_v41_mega_jit"),
            mock.patch.object(warmup, "warmup_v41_engram_jit") as engram_jit,
            mock.patch.dict(
                sys.modules,
                {
                    "rtp_llm.models_py.modules.dsv41.fp8._v41_attention_jit_warmup": fake_attn_warmup,
                    "rtp_llm.models_py.modules.dsv41.hc.v41_jit_warmup": fake_hc_warmup,
                },
            ),
        ):
            with mock.patch.object(torch.cuda, "get_device_capability", return_value=(10, 0)):
                warmup.warmup_v41_decode_jit(fake_model, device="cuda:0")
            engram_jit.assert_not_called()
            fake_attn_warmup.warmup_v41_sm90_decode_attention_jit.assert_not_called()

            with mock.patch.object(torch.cuda, "get_device_capability", return_value=(9, 0)):
                warmup.warmup_v41_decode_jit(fake_model, device="cuda:0")
            engram_jit.assert_called_once()
            fake_attn_warmup.warmup_v41_sm90_decode_attention_jit.assert_called_once()


if __name__ == "__main__":
    unittest.main()
