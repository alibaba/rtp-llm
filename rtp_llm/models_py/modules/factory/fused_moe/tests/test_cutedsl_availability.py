"""Selection guard tests for the optional CuTeDSL FP4 backend."""

import importlib
import sys
import unittest
from unittest.mock import MagicMock, patch

from rtp_llm.models_py.kernels.cuda import fp4_kernel
from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors.cutedsl_fp4_executor import (
    CutedslFp4Executor,
)
from rtp_llm.models_py.modules.factory.fused_moe.utils.condition_checker import (
    ConditionChecker,
)
from rtp_llm.models_py.utils import arch


class CutedslAvailabilityTest(unittest.TestCase):
    def _conditions_pass(self, available: bool) -> bool:
        checker = ConditionChecker("CutedslFp4Executor.check_conditions")
        with patch(
            "rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors."
            "cutedsl_fp4_executor.is_flashinfer_cutedsl_fp4_available",
            return_value=available,
        ), patch(
            "rtp_llm.models_py.modules.factory.fused_moe.utils.config_resolver."
            "MoeConfigResolver.is_bf16",
            return_value=True,
        ), patch(
            "rtp_llm.models_py.modules.factory.fused_moe.utils.config_resolver."
            "MoeConfigResolver.has_quantization",
            return_value=True,
        ), patch(
            "rtp_llm.models_py.modules.factory.fused_moe.utils.config_resolver."
            "MoeConfigResolver.get_quant_method",
            return_value="modelopt_fp4",
        ):
            CutedslFp4Executor.check_conditions(checker, MagicMock())
        return checker.all_passed()

    def test_missing_backend_is_rejected_before_executor_construction(self) -> None:
        self.assertFalse(self._conditions_pass(available=False))

    def test_loaded_backend_remains_selectable(self) -> None:
        self.assertTrue(self._conditions_pass(available=True))

    def test_cutedsl_module_and_conditions_import_without_flashinfer(self) -> None:
        import rtp_llm.models_py.kernels.cuda as cuda_pkg
        import rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors as executors_pkg

        exec_mod = "rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors.cutedsl_fp4_executor"
        fp4_mod = "rtp_llm.models_py.kernels.cuda.fp4_kernel"
        flashinfer_moe_mod = f"{fp4_mod}.flashinfer_cutedsl_moe"
        saved_mods = {
            name: sys.modules.pop(name, None)
            for name in (exec_mod, fp4_mod, flashinfer_moe_mod)
        }
        try:
            orig_exec_attr = executors_pkg.cutedsl_fp4_executor
        except AttributeError:
            orig_exec_attr = None
        try:
            orig_fp4_attr = cuda_pkg.fp4_kernel
        except AttributeError:
            orig_fp4_attr = None
        try:
            with (
                patch.dict(
                    sys.modules,
                    {
                        "flashinfer": None,
                        "flashinfer.cute_dsl": None,
                        "flashinfer.cute_dsl.blockscaled_gemm": None,
                    },
                ),
                patch.object(arch, "is_sm10x", return_value=False),
            ):
                reloaded_fp4 = importlib.import_module(fp4_mod)
                self.assertFalse(reloaded_fp4.is_flashinfer_cutedsl_fp4_available())
                reloaded = importlib.import_module(exec_mod)
                checker = ConditionChecker("CutedslFp4Executor.check_conditions")
                with (
                    patch(
                        "rtp_llm.models_py.modules.factory.fused_moe.utils.config_resolver."
                        "MoeConfigResolver.is_bf16",
                        return_value=True,
                    ),
                    patch(
                        "rtp_llm.models_py.modules.factory.fused_moe.utils.config_resolver."
                        "MoeConfigResolver.has_quantization",
                        return_value=True,
                    ),
                    patch(
                        "rtp_llm.models_py.modules.factory.fused_moe.utils.config_resolver."
                        "MoeConfigResolver.get_quant_method",
                        return_value="modelopt_fp4",
                    ),
                ):
                    reloaded.CutedslFp4Executor.check_conditions(checker, MagicMock())
                self.assertFalse(checker.all_passed())
        finally:
            for name, mod in saved_mods.items():
                if mod is not None:
                    sys.modules[name] = mod
                else:
                    sys.modules.pop(name, None)
            if orig_exec_attr is not None:
                executors_pkg.cutedsl_fp4_executor = orig_exec_attr
            if orig_fp4_attr is not None:
                cuda_pkg.fp4_kernel = orig_fp4_attr

    def test_imported_wrappers_require_device_and_native_quantization(self) -> None:
        with (
            patch.object(arch, "is_cuda", return_value=True),
            patch.multiple(
                fp4_kernel,
                is_cuda=lambda: True,
                scaled_fp4_grouped_quant=MagicMock(),
                silu_and_mul_scaled_fp4_grouped_quant=MagicMock(),
                flashinfer_cutedsl_moe_masked=MagicMock(),
            ),
        ):
            for capability in ((9, 0), (10, 0), (10, 3), (12, 0), (12, 1)):
                for native_quant in (False, True):
                    with (
                        self.subTest(capability=capability, native_quant=native_quant),
                        patch.object(arch, "get_sm", return_value=capability),
                        patch.object(
                            fp4_kernel, "_cutedsl_quant_available", native_quant
                        ),
                    ):
                        self.assertEqual(
                            fp4_kernel.is_flashinfer_cutedsl_fp4_available(),
                            capability[0] == 10 and native_quant,
                        )


if __name__ == "__main__":
    unittest.main()
