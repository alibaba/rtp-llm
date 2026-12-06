"""CPU contracts for sparse attention selection, provider validation, and projections."""

import sys
import types
import unittest
from unittest.mock import Mock, patch

import torch

from rtp_llm.models_py.model_desc import deepseek_v4_model
from rtp_llm.models_py.modules.dsv4.fp8 import attention_backend
from rtp_llm.models_py.modules.dsv4.fp8.attention_backend import (
    _SM120,
    FlashMlaSparseAttentionBackend,
    SparsePrefillInputs,
)
from rtp_llm.models_py.utils import arch


class BackendContractsTest(unittest.TestCase):
    def setUp(self):
        for cached in (
            attention_backend._is_cuda_runtime,
            arch.get_sm,
            deepseek_v4_model._validate_execution_providers,
            attention_backend._backend_for_cuda,
        ):
            cached.cache_clear()
            self.addCleanup(cached.cache_clear)

    def test_selection_uses_operand_device_without_loading_kernel_providers(self):
        device = torch.device("cuda:7")
        with (
            patch.object(attention_backend, "is_cuda", return_value=True),
            patch.object(
                attention_backend, "is_sm120", side_effect=lambda d: d == device
            ) as sm120_fn,
            patch.object(
                torch.cuda,
                "current_device",
                side_effect=AssertionError("implicit device"),
            ),
        ):
            for _ in range(2):
                self.assertIs(
                    attention_backend.get_sparse_attention_backend(device), _SM120
                )
                self.assertIsNot(
                    attention_backend.get_sparse_attention_backend(
                        torch.device("cuda:1")
                    ),
                    _SM120,
                )
                self.assertIsNot(
                    attention_backend.get_sparse_attention_backend(torch.device("cpu")),
                    _SM120,
                )
            self.assertEqual(
                [call.args[0] for call in sm120_fn.call_args_list],
                [device, torch.device("cuda:1")],
            )

    def test_indexless_alias_tracks_current_device_and_caches_canonical_index(self):
        with (
            patch.object(attention_backend, "is_cuda", return_value=True),
            patch.object(
                attention_backend, "is_sm120", side_effect=lambda d: d.index == 1
            ) as sm120_fn,
            patch.object(torch.cuda, "current_device", side_effect=[1, 0]) as current,
        ):
            alias = torch.device("cuda")
            self.assertIs(attention_backend.get_sparse_attention_backend(alias), _SM120)
            self.assertIsNot(
                attention_backend.get_sparse_attention_backend(alias), _SM120
            )
            self.assertEqual(current.call_count, 2)
            self.assertEqual(
                [call.args[0].index for call in sm120_fn.call_args_list], [1, 0]
            )

    def test_non_nvidia_cuda_alias_does_not_probe_device(self):
        with (
            patch.object(attention_backend, "is_cuda", return_value=False),
            patch.object(
                torch.cuda,
                "current_device",
                side_effect=AssertionError("non-NVIDIA probe"),
            ),
            patch.object(attention_backend, "is_sm120") as sm120_fn,
        ):
            for device in (
                torch.device("cuda"),
                torch.device("cuda:0"),
                torch.device("cpu"),
            ):
                self.assertIsNot(
                    attention_backend.get_sparse_attention_backend(device), _SM120
                )
            sm120_fn.assert_not_called()

    def test_only_exact_sm120_selects_sm120(self):
        with (
            patch.object(attention_backend, "is_cuda", return_value=True),
            patch.object(arch, "is_cuda", return_value=True),
            patch.object(
                arch,
                "get_sm",
                side_effect=lambda d: {0: (12, 0), 1: (12, 1), 2: (10, 0), 3: (9, 0)}[
                    d.index
                ],
            ),
        ):
            for index in range(4):
                self.assertEqual(
                    attention_backend.get_sparse_attention_backend(
                        torch.device("cuda", index)
                    )
                    is _SM120,
                    index == 0,
                )

    def test_head_dependent_prefix_and_positive_decode_window_guards(self):
        default = FlashMlaSparseAttentionBackend()
        for heads in (8, 16, 32, 64, 128):
            self.assertFalse(default.uses_packed_fp8_prefill_kv(heads))
            self.assertTrue(default.uses_flash_mla_prefill(heads))
            self.assertTrue(_SM120.uses_packed_fp8_prefill_kv(heads))
            self.assertFalse(_SM120.uses_flash_mla_prefill(heads))
        self.assertFalse(_SM120.uses_packed_fp8_prefill_kv(12))
        self.assertFalse(_SM120.uses_flash_mla_prefill(12))
        with self.assertRaises(ValueError):
            _SM120.validate_heads(12)

    def test_default_prefill_keeps_flashmla_views_lengths_and_sink(self):
        q = torch.randn(5, 2, 4, dtype=torch.bfloat16)
        kv = torch.randn(7, 1, 4, dtype=torch.bfloat16)
        indices = torch.zeros(5, 1, 3, dtype=torch.int32)
        lengths = torch.tensor([1, 2, 3, 2, 1], dtype=torch.int32)
        sink = torch.randn(2)
        kernel = Mock(side_effect=lambda **kw: (kw["q"].clone(), None, None))
        module = types.SimpleNamespace(flash_mla_sparse_fwd=kernel)
        with patch.dict(
            sys.modules, {"rtp_llm.models_py.utils.flash_mla_legacy": module}
        ):
            prepared = FlashMlaSparseAttentionBackend().prepare_prefill(
                q=q,
                kv=kv,
                indices=indices,
                topk_length=lengths,
                attn_sink=sink,
                softmax_scale=0.5,
            )
            output = prepared.forward(1, 4)
        self.assertFalse(prepared.request_aligned)
        torch.testing.assert_close(output, q[1:4], rtol=0, atol=0)
        args = kernel.call_args.kwargs
        self.assertEqual(args["q"].data_ptr(), q[1:].data_ptr())
        self.assertIs(args["kv"], kv)
        self.assertIs(args["attn_sink"], sink)
        torch.testing.assert_close(args["topk_length"], lengths[1:4])
        self.assertEqual(args["sm_scale"], 0.5)

    def test_sm120_paged_prefill_keeps_live_padding_and_length_mask(self):
        from rtp_llm.models_py.modules.dsv4.fp8 import flashinfer_sparse_mla

        q = torch.zeros(3, 8, 512, dtype=torch.bfloat16)
        cache = torch.zeros(2, 64, 584, dtype=torch.uint8)
        indices = torch.tensor([[65, -1], [70, 71], [80, -1]], dtype=torch.int32)
        lengths = torch.tensor([1, 2, 1], dtype=torch.int32)
        sink = torch.arange(8, dtype=torch.bfloat16)
        kernel = Mock(side_effect=lambda **kw: kw["out"].fill_(9))
        with patch.object(flashinfer_sparse_mla, "run", kernel):
            prepared = _SM120.prepare_prefill(
                n_heads=8,
                q=q,
                kv=None,
                indices=indices,
                topk_length=lengths,
                head_dim=512,
                softmax_scale=0.25,
                attn_sink=sink,
                prefill_workspace=None,
                backend_inputs=SparsePrefillInputs(swa_cache=cache),
            )
            output = prepared.forward(1, 3)
        self.assertTrue(prepared.request_aligned)
        torch.testing.assert_close(output, torch.full_like(q[1:3], 9))
        args = kernel.call_args.kwargs
        self.assertIs(args["swa_cache"], cache)
        torch.testing.assert_close(args["swa_lens"], lengths[1:3])
        self.assertEqual(args["swa_indices"].shape, (2, 128))
        self.assertTrue(torch.all(args["swa_indices"][0, 2:] == 70))
        self.assertTrue(torch.all(args["swa_indices"][1, 1:] == 80))
        torch.testing.assert_close(args["sinks"], sink.float())
        self.assertTrue(args["is_prefill"])

    _DEEPGEMM_SYMBOLS = (
        "fp8_gemm_nt",
        "fp8_einsum",
        "tf32_hc_prenorm_gemm",
        "fp8_fp4_mqa_logits",
        "fp8_fp4_paged_mqa_logits",
        "get_paged_mqa_logits_metadata",
    )

    def _provider_modules(
        self,
        deep_gemm=True,
        sparse_mla=True,
        grouped_fp4=True,
        flashinfer_decode=True,
        missing_symbol=None,
    ):
        deep_gemm_mod = None
        if deep_gemm:
            deep_gemm_mod = types.ModuleType("deep_gemm")
            for sym in self._DEEPGEMM_SYMBOLS:
                if sym != missing_symbol:
                    deep_gemm_mod.__dict__[sym] = Mock()
        sparse_mla_mod = types.ModuleType(
            "rtp_llm.models_py.modules.dsv4.fp8.flashinfer_sparse_mla"
        )
        sparse_mla_mod.sparse_mla_available = Mock(return_value=sparse_mla)
        grouped_fp4_mod = types.ModuleType(
            "rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors.grouped_fp4"
        )
        grouped_fp4_mod.has_fp8_fp4_grouped_kernel = Mock(return_value=grouped_fp4)
        flashinfer_decode_mod = types.ModuleType(
            "rtp_llm.models_py.modules.factory.fused_moe.utils.fp8_fp4.flashinfer_decode"
        )
        flashinfer_decode_mod.flashinfer_decode_available = Mock(
            return_value=flashinfer_decode
        )
        stubs = {
            "deep_gemm": deep_gemm_mod,
            sparse_mla_mod.__name__: sparse_mla_mod,
            grouped_fp4_mod.__name__: grouped_fp4_mod,
            flashinfer_decode_mod.__name__: flashinfer_decode_mod,
        }
        return stubs, (
            deep_gemm_mod,
            sparse_mla_mod,
            grouped_fp4_mod,
            flashinfer_decode_mod,
        )

    def test_non_sm120_device_imports_and_probes_no_provider(self):
        stubs, modules = self._provider_modules()
        for module in modules[1:]:
            for probe in vars(module).values():
                if Mock in type(probe).__mro__:
                    probe.side_effect = AssertionError("provider probed")
        with (
            patch.object(attention_backend, "is_cuda", return_value=True),
            patch.object(deepseek_v4_model, "is_sm120", return_value=False),
            patch.dict(sys.modules, stubs),
        ):
            self.assertIsNone(
                deepseek_v4_model.validate_execution_providers(torch.device("cuda", 0))
            )
            self.assertIsNone(
                deepseek_v4_model.validate_execution_providers(torch.device("cpu"))
            )

    def test_complete_provider_set_admits_and_caches(self):
        stubs, modules = self._provider_modules()
        with (
            patch.object(attention_backend, "is_cuda", return_value=True),
            patch.object(deepseek_v4_model, "is_sm120", return_value=True),
            patch.dict(sys.modules, stubs),
        ):
            device = torch.device("cuda", 0)
            self.assertIsNone(deepseek_v4_model.validate_execution_providers(device))
            self.assertIsNone(deepseek_v4_model.validate_execution_providers(device))
        modules[1].sparse_mla_available.assert_called_once_with()
        modules[2].has_fp8_fp4_grouped_kernel.assert_called_once_with(device)
        modules[3].flashinfer_decode_available.assert_called_once_with(device)

    def _validate_with_stubs(self, stubs):
        deepseek_v4_model._validate_execution_providers.cache_clear()
        with (
            patch.object(attention_backend, "is_cuda", return_value=True),
            patch.object(deepseek_v4_model, "is_sm120", return_value=True),
            patch.dict(sys.modules, stubs),
        ):
            with self.assertRaises(RuntimeError) as raised:
                deepseek_v4_model.validate_execution_providers(
                    torch.device("cuda", 0), model_name="DeepSeek-V4.1"
                )
        return str(raised.exception)

    def test_validate_execution_providers_reports_missing_operations(self):
        names = (
            "the SM120 DeepGEMM operations",
            "the SM120 sparse MLA operation",
            "the DeepGEMM grouped FP8xFP4 MoE operation",
            "the SM120 FlashInfer decode MoE providers",
        )
        for missing in range(len(names)):
            with self.subTest(missing=names[missing]):
                available = [True] * len(names)
                available[missing] = False
                stubs, _ = self._provider_modules(*available)
                message = self._validate_with_stubs(stubs)
                self.assertIn("DeepSeek-V4.1", message)
                self.assertIn("x86 CUDA 13", message)
                self.assertIn(names[missing], message)
                for other in range(len(names)):
                    if other != missing:
                        self.assertNotIn(names[other], message)

        stubs, _ = self._provider_modules(
            deep_gemm=True, sparse_mla=True, missing_symbol=self._DEEPGEMM_SYMBOLS[-1]
        )
        message = self._validate_with_stubs(stubs)
        self.assertIn("the SM120 DeepGEMM operations", message)
        self.assertNotIn("the SM120 sparse MLA operation", message)

        stubs, _ = self._provider_modules(False, False, False, False)
        message = self._validate_with_stubs(stubs)
        for name in names:
            self.assertIn(name, message)

    def test_tma_aligned_size_fallback_uses_elem_size(self):
        cases = (
            (1, 1, 16),
            (16, 1, 16),
            (17, 1, 32),
            (1, 2, 8),
            (9, 2, 16),
            (5, 4, 8),
            (3, 8, 4),
            (3, 16, 3),
            (1, 0, 16),
        )
        with patch.object(
            attention_backend, "_deep_gemm_layout_module", return_value=None
        ):
            for n, elem_size, expected in cases:
                with self.subTest(n=n, elem_size=elem_size):
                    self.assertEqual(
                        attention_backend._tma_aligned_size(n, elem_size), expected
                    )

    def test_validate_execution_providers_skips_decode_moe_for_prefill_role(self):
        from rtp_llm.models_py.model_desc import deepseek_v4_model
        from rtp_llm.models_py.modules.dsv4.fp8 import attention_backend
        from rtp_llm.ops import RoleType

        stubs, _ = self._provider_modules(True, True, True, False)
        deepseek_v4_model._validate_execution_providers.cache_clear()
        with (
            patch.object(attention_backend, "is_cuda", return_value=True),
            patch.object(deepseek_v4_model, "is_sm120", return_value=True),
            patch.dict(sys.modules, stubs),
        ):
            deepseek_v4_model.validate_execution_providers(
                torch.device("cuda", 0),
                model_name="DeepSeek-V4.1",
                role_type=RoleType.PREFILL,
            )


if __name__ == "__main__":
    unittest.main()
