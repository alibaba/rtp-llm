# type: ignore
"""Tests for FP8 already-quantized direct-read paths in the new loader.

Covers:
- Fp8LinearMethod (key="fp8"): per-tensor compressed ckpt -> ColumnParallel.
- Fp8PerChannelLinearMethod (key="fp8_per_channel"): per-channel compressed
  / Quark ckpt -> ColumnParallel / RowParallel.
- MergedColumnParallelLinear: per-channel weight_scale cat across shards,
  per-tensor weight_scale max-merge across shards.
- QKVParallelLinear: per-channel weight_scale cat across q/k/v.

The forward (`apply`) path uses `torch._scaled_mm` and requires CUDA; those
tests are gated by `torch.cuda.is_available()`. Layer-level load_weights
routing tests run on CPU.
"""
import subprocess
import sys
import unittest
from types import SimpleNamespace
from typing import Optional
from unittest import mock

import torch

from rtp_llm.config.quant_config import Fp8PerTensorCompressedQuantConfig
from rtp_llm.models_py.kernels.cuda.fp8_quant import (
    create_per_token_group_quant_fp8_output_scale,
    require_cuda_fp8_quant_helpers,
    scaled_fp8_per_tensor_quant,
    scaled_fp8_per_token_quant,
    sgl_per_token_group_quant_fp8,
)
from rtp_llm.models_py.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from rtp_llm.models_py.quant_methods.base import QuantizationConfig
from rtp_llm.models_py.quant_methods.fp8 import (
    Fp8BlockLinearMethod,
    Fp8LinearMethod,
    Fp8OnlineLinearMethod,
    Fp8PerChannelLinearMethod,
    Fp8PerChannelOnlineLinearMethod,
    _convert_e4m3fn_to_fnuz,
    _is_hip_runtime,
    _resolve_per_tensor_quant,
    _runtime_fp8_dtype,
    _select_fp8_runtime_backend,
    is_deep_gemm_e8m0_used,
    per_block_quant_like_legacy,
)
from rtp_llm.models_py.quant_methods.unquantized import UnquantizedLinearMethod


def _make_qc(
    quant_type: str,
    activation_dynamic: Optional[bool] = None,
    hw_kernel_config=None,
) -> QuantizationConfig:
    source_config = None
    if activation_dynamic is not None:
        source_config = Fp8PerTensorCompressedQuantConfig(
            is_quanted=True,
            dynamic=activation_dynamic,
        )
    return QuantizationConfig(
        quant_type=quant_type,
        source_config=source_config,
        hw_kernel_config=hw_kernel_config,
    )


def _runtime_scale(scale: torch.Tensor) -> torch.Tensor:
    return scale.float()


class _LoadBackendMixin:
    runtime_backend = "cuda_scaled_mm"

    def setUp(self):
        self._platform_patchers = [
            mock.patch(
                "rtp_llm.models_py.quant_methods.fp8._select_fp8_runtime_backend",
                return_value=self.runtime_backend,
            ),
            mock.patch(
                "rtp_llm.models_py.quant_methods.fp8._is_hip_runtime",
                return_value=False,
            ),
            mock.patch(
                "rtp_llm.models_py.quant_methods.fp8._runtime_fp8_dtype",
                return_value=torch.float8_e4m3fn,
            ),
            mock.patch(
                "rtp_llm.models_py.quant_methods.fp8.is_deep_gemm_e8m0_used",
                return_value=False,
            ),
            mock.patch(
                "rtp_llm.models_py.quant_methods.fp8._shuffle_rocm_fp8_weight",
                side_effect=AssertionError(
                    "CPU routing tests must not invoke ROCm weight shuffle"
                ),
            ),
            mock.patch(
                "rtp_llm.models_py.quant_methods.fp8._resolve_requant_weight_ue8m0",
                side_effect=AssertionError(
                    "CPU routing tests must not invoke SM100 UE8M0 conversion"
                ),
            ),
        ]
        for patcher in self._platform_patchers:
            patcher.start()
        super().setUp()

    def tearDown(self):
        for patcher in reversed(self._platform_patchers):
            patcher.stop()
        super().tearDown()


def _channel_scale_shape(channels: int):
    return (1, channels)


class TestQuantMethodDispatch(unittest.TestCase):
    def test_only_online_fp8_methods_require_staged_postprocess(self):
        expected = {
            "fp8": False,
            "fp8_per_channel": False,
            "fp8_block": False,
            "fp8_online": True,
            "fp8_per_channel_online": True,
            "fp8_block_online": True,
        }
        layer = SimpleNamespace(shard_names=[])
        for quant_type, staged in expected.items():
            with self.subTest(quant_type=quant_type):
                method = QuantizationConfig(quant_type).get_quant_method(
                    layer, "layers.0.proj"
                )
                self.assertEqual(method.requires_staged_device_postprocess, staged)

    def test_cuda_quant_helpers_reject_invalid_native_kernel_inputs(self):
        with self.assertRaisesRegex(ValueError, "requires 2D"):
            scaled_fp8_per_tensor_quant(torch.ones(4))
        with self.assertRaisesRegex(ValueError, "requires 2D"):
            scaled_fp8_per_token_quant(torch.ones(4))
        with self.assertRaisesRegex(ValueError, "must be divisible"):
            sgl_per_token_group_quant_fp8(
                torch.ones(2, 192),
                group_size=128,
            )
        with self.assertRaisesRegex(ValueError, "must be even"):
            sgl_per_token_group_quant_fp8(
                torch.ones(2, 255),
                group_size=1,
                fuse_silu_and_mul=True,
            )
        with self.assertRaisesRegex(ValueError, r"requires group_size in \(32, 128\)"):
            create_per_token_group_quant_fp8_output_scale(
                (2, 256),
                torch.device("cpu"),
                group_size=64,
                column_major_scales=True,
                scale_tma_aligned=True,
                scale_ue8m0=True,
            )
        for valid_group_size in (32, 128):
            packed = create_per_token_group_quant_fp8_output_scale(
                (2, 256),
                torch.device("cpu"),
                group_size=valid_group_size,
                column_major_scales=True,
                scale_tma_aligned=True,
                scale_ue8m0=True,
            )
            self.assertEqual(packed.dtype, torch.int32)

    def test_runtime_dtype_and_ue8m0_probe_use_target_device(self):
        gfx942 = SimpleNamespace(gcnArchName="gfx942:sramecc+:xnack-")
        gfx950 = SimpleNamespace(gcnArchName="gfx950:sramecc+:xnack-")
        with mock.patch.object(torch.version, "hip", "7.0"), mock.patch.object(
            torch.cuda,
            "get_device_properties",
            side_effect=lambda index: gfx950 if index == 1 else gfx942,
        ):
            self.assertEqual(
                _runtime_fp8_dtype(torch.device("cuda:0")),
                torch.float8_e4m3fnuz,
            )
            self.assertEqual(
                _runtime_fp8_dtype(torch.device("cuda:1")),
                torch.float8_e4m3fn,
            )

        with mock.patch(
            "rtp_llm.models_py.quant_methods.fp8._device_arch",
            return_value=((10, 0), ""),
        ) as device_arch:
            self.assertTrue(is_deep_gemm_e8m0_used(torch.device("cuda:1")))
            device_arch.assert_called_once_with(torch.device("cuda:1"))

    def test_implicit_ue8m0_layout_tracks_current_device(self):
        with mock.patch.object(torch.version, "hip", None), mock.patch.object(
            torch.cuda, "is_initialized", return_value=False
        ), mock.patch.object(
            torch.cuda, "is_available", side_effect=[False, True, True]
        ), mock.patch.object(
            torch.cuda, "get_device_capability", side_effect=[(10, 0), (9, 0)]
        ):
            self.assertFalse(is_deep_gemm_e8m0_used())
            self.assertTrue(is_deep_gemm_e8m0_used())
            self.assertFalse(is_deep_gemm_e8m0_used())

    def test_unquantized_dispatch_does_not_import_fp8_provider(self):
        script = """
import sys
from types import SimpleNamespace

from rtp_llm.models_py.quant_methods.base import QuantizationConfig

method = QuantizationConfig("none").get_quant_method(
    SimpleNamespace(shard_names=[]), "proj"
)
assert type(method).__name__ == "UnquantizedLinearMethod"
assert "rtp_llm.models_py.quant_methods.fp8" not in sys.modules
"""
        completed = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_canonical_fp8_aliases_dispatch_to_expected_methods(self):
        layer = SimpleNamespace(shard_names=[])
        expected = {
            "FP8_PER_TENSOR_COMPRESSED": Fp8LinearMethod,
            "FP8_DYNAMIC_PER_TENSOR": Fp8OnlineLinearMethod,
            "FP8_PER_BLOCK": Fp8BlockLinearMethod,
            "FP8_PER_CHANNEL_COMPRESSED": Fp8PerChannelLinearMethod,
            "FP8_PER_CHANNEL_QUARK": Fp8PerChannelLinearMethod,
        }
        for quant_type, method_type in expected.items():
            with self.subTest(quant_type=quant_type):
                method = QuantizationConfig(quant_type).get_quant_method(
                    layer, "layers.0.self_attn.q_proj"
                )
                self.assertIsInstance(method, method_type)

    def test_index_template_excludes_parent_and_child_projections(self):
        cases = (
            (
                "model.layers.{i}.mlp",
                "layers.3.mlp.down_proj",
                (),
            ),
            (
                "model.layers.{i}.mlp",
                "layers.3.mlp.gate_up_proj",
                ("gate_proj", "up_proj"),
            ),
            (
                "model.layers.{i}.self_attn",
                "layers.2.self_attn.o_proj",
                (),
            ),
            (
                "model.layers.{i}.self_attn",
                "layers.2.self_attn.qkv_proj",
                ("q_proj", "k_proj", "v_proj"),
            ),
        )
        for pattern, prefix, shard_names in cases:
            with self.subTest(pattern=pattern, prefix=prefix):
                method = QuantizationConfig(
                    "fp8", ignored_layers=[pattern]
                ).get_quant_method(SimpleNamespace(shard_names=shard_names), prefix)
                self.assertIsInstance(method, UnquantizedLinearMethod)

    def test_non_block_fp8_dispatch_does_not_import_deepgemm_wrapper(self):
        script = """
import builtins
from types import SimpleNamespace

real_import = builtins.__import__
def guarded_import(name, *args, **kwargs):
    if name == "rtp_llm.models_py.kernels.cuda.deepgemm_wrapper":
        raise AssertionError("non-block FP8 imported DeepGEMM")
    return real_import(name, *args, **kwargs)

builtins.__import__ = guarded_import
from rtp_llm.models_py.quant_methods.base import QuantizationConfig

for quant_type in ("fp8", "fp8_per_channel"):
    QuantizationConfig(quant_type).get_quant_method(
        SimpleNamespace(shard_names=[]), "layers.0.self_attn.q_proj"
    )
"""
        completed = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_cuda_124_126_preflight_does_not_require_rtp_kernel(self):
        script = r"""
import builtins
import sys
import types
from types import SimpleNamespace
from unittest import mock

import torch

real_import = builtins.__import__
def guarded_import(name, *args, **kwargs):
    if name == "rtp_kernel" or name.startswith("rtp_kernel."):
        raise AssertionError(f"FP8 quant helper imported {name}")
    if name == "rtp_llm.models_py.kernels.cuda.fp8_kernel" or name.startswith(
        "rtp_llm.models_py.kernels.cuda.fp8_kernel."
    ):
        raise AssertionError(f"newloader imported grouped-GEMM package {name}")
    return real_import(name, *args, **kwargs)

builtins.__import__ = guarded_import
if getattr(torch.version, "hip", None) is not None:
    compute_ops = types.ModuleType("librtp_compute_ops.rtp_llm_ops")
    for op_name in (
        "per_tensor_quant_fp8",
        "per_token_quant_fp8",
        "per_token_group_quant_fp8",
        "per_token_group_quant_fp8_v2",
    ):
        setattr(compute_ops, op_name, lambda *args, **kwargs: None)
    sys.modules["librtp_compute_ops.rtp_llm_ops"] = compute_ops

from rtp_llm.models_py.quant_methods import fp8

properties = SimpleNamespace(gcnArchName="")
for cuda_version in ("12.4", "12.6"):
    with mock.patch.object(torch.version, "cuda", cuda_version), mock.patch.object(
        torch.cuda, "is_available", return_value=True
    ), mock.patch.object(
        torch.cuda, "get_device_capability", return_value=(8, 9)
    ), mock.patch.object(
        torch.cuda, "get_device_properties", return_value=properties
    ), mock.patch.object(
        torch, "_scaled_mm", create=True
    ), mock.patch.object(
        fp8, "_is_hip_runtime", return_value=False
    ), mock.patch.object(
        fp8, "require_cuda_fp8_quant_helpers"
    ):
        assert fp8._select_fp8_runtime_backend(
            torch.device("cuda:0"), "per_tensor"
        ) == "cuda_scaled_mm"
        assert fp8._select_fp8_runtime_backend(
            torch.device("cuda:0"), "per_channel"
        ) == "cuda_scaled_mm"

        with mock.patch.object(
            fp8, "is_deep_gemm_runtime_available", return_value=True
        ), mock.patch.object(fp8, "_resolve_fp8_gemm_nt", return_value=lambda: None):
            assert fp8._select_fp8_runtime_backend(
                torch.device("cuda:0"), "block"
            ) == "cuda_deep_gemm"

assert "rtp_llm.models_py.kernels.cuda.fp8_kernel" not in sys.modules
assert "rtp_llm.ops.compute_ops" not in sys.modules
assert not any(name == "rtp_kernel" or name.startswith("rtp_kernel.") for name in sys.modules)
"""
        completed = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_cuda_helper_failure_is_reported_by_backend_preflight(self):
        properties = SimpleNamespace(gcnArchName="")
        with mock.patch.object(
            torch.cuda, "is_available", return_value=True
        ), mock.patch.object(
            torch.cuda, "get_device_capability", return_value=(8, 9)
        ), mock.patch.object(
            torch.cuda, "get_device_properties", return_value=properties
        ), mock.patch.object(
            torch, "_scaled_mm", create=True
        ), mock.patch(
            "rtp_llm.models_py.quant_methods.fp8._is_hip_runtime",
            return_value=False,
        ), mock.patch(
            "rtp_llm.models_py.quant_methods.fp8.require_cuda_fp8_quant_helpers",
            side_effect=ImportError("per_tensor_quant_fp8 missing"),
        ):
            with self.assertRaisesRegex(
                RuntimeError, "per_tensor CUDA helper is unavailable"
            ):
                _select_fp8_runtime_backend(torch.device("cuda:0"), "per_tensor")

    def test_group_preflight_requires_masked_v2_helper(self):
        def resolve(name):
            if name == "per_token_group_quant_fp8_v2":
                raise ImportError(f"{name} is unavailable")
            return lambda: None

        with mock.patch(
            "rtp_llm.models_py.kernels.cuda.fp8_quant._resolve_compute_op",
            side_effect=resolve,
        ):
            with self.assertRaisesRegex(ImportError, "per_token_group_quant_fp8_v2"):
                require_cuda_fp8_quant_helpers("group")

    def test_fp8_compressed_configs_ignore_checkpoint_group_size(self):
        config = Fp8PerTensorCompressedQuantConfig(group_size=128)
        self.assertEqual(config.group_size(), 0)

    def test_fused_layer_requires_consistent_exclusions(self):
        layer = SimpleNamespace(shard_names=["gate_proj", "up_proj"])
        prefix = "layers.0.mlp.gate_up_proj"

        fully_ignored = QuantizationConfig(
            "fp8",
            ignored_layers=[
                "layers.0.mlp.gate_proj",
                "layers.0.mlp.up_proj",
            ],
        )
        self.assertIsInstance(
            fully_ignored.get_quant_method(layer, prefix), UnquantizedLinearMethod
        )

        partially_ignored = QuantizationConfig(
            "fp8", ignored_layers=["layers.0.mlp.gate_proj"]
        )
        with self.assertRaisesRegex(ValueError, "partially match fused layer"):
            partially_ignored.get_quant_method(layer, prefix)

        with self.assertRaisesRegex(ValueError, "stable module prefix"):
            partially_ignored.get_quant_method(layer)

    def test_rocm_ptpc_selector_honors_swizzle_configuration(self):
        properties = SimpleNamespace(gcnArchName="gfx942:sramecc+:xnack-")
        with mock.patch.object(
            torch.cuda, "is_available", return_value=True
        ), mock.patch.object(
            torch.cuda, "get_device_capability", return_value=(9, 4)
        ), mock.patch.object(
            torch.cuda, "get_device_properties", return_value=properties
        ), mock.patch(
            "rtp_llm.models_py.quant_methods.fp8._is_hip_runtime",
            return_value=True,
        ), mock.patch(
            "rtp_llm.models_py.quant_methods.fp8._aiter_has_symbol",
            return_value=True,
        ), mock.patch(
            "rtp_llm.models_py.quant_methods.fp8._rocm_cktile_ptpc_available",
            return_value=True,
        ), mock.patch(
            "rtp_llm.models_py.quant_methods.fp8._rocm_ptpc_executor_available",
            return_value=True,
        ):
            self.assertEqual(
                _select_fp8_runtime_backend(
                    torch.device("cuda:0"),
                    "per_channel",
                    SimpleNamespace(use_swizzleA=False),
                ),
                "rocm_aiter_ptpc",
            )
            self.assertEqual(
                _select_fp8_runtime_backend(
                    torch.device("cuda:0"),
                    "per_channel",
                    SimpleNamespace(use_swizzleA=True),
                ),
                "rocm_hipblaslt_ptpc",
            )

    def test_rocm_swizzle_selector_does_not_require_cktile(self):
        properties = SimpleNamespace(gcnArchName="gfx942:sramecc+:xnack-")
        with mock.patch.object(
            torch.cuda, "is_available", return_value=True
        ), mock.patch.object(
            torch.cuda, "get_device_capability", return_value=(9, 4)
        ), mock.patch.object(
            torch.cuda, "get_device_properties", return_value=properties
        ), mock.patch(
            "rtp_llm.models_py.quant_methods.fp8._is_hip_runtime",
            return_value=True,
        ), mock.patch(
            "rtp_llm.models_py.quant_methods.fp8._aiter_has_symbol",
            return_value=True,
        ), mock.patch(
            "rtp_llm.models_py.quant_methods.fp8._rocm_cktile_ptpc_available",
            side_effect=AssertionError("swizzle path must not import CKTile"),
        ), mock.patch(
            "rtp_llm.models_py.quant_methods.fp8._rocm_ptpc_executor_available",
            return_value=True,
        ):
            self.assertEqual(
                _select_fp8_runtime_backend(
                    torch.device("cuda:0"),
                    "per_channel",
                    SimpleNamespace(use_swizzleA=True),
                ),
                "rocm_hipblaslt_ptpc",
            )


class TestFp8PerTensorLoad(_LoadBackendMixin, unittest.TestCase):
    """Already-quantized FP8 per-tensor compressed -> ColumnParallel."""

    def test_load_into_column_parallel(self):
        N, K = 16, 32
        qc = _make_qc("fp8")
        layer = ColumnParallelLinear(
            input_size=K,
            output_size=N,
            tp_size=1,
            tp_rank=0,
            quant_config=qc,
            prefix="test",
            params_dtype=torch.bfloat16,
        )
        # Hand-craft an "already-quantized" ckpt:
        weight_bf16 = torch.randn(N, K, dtype=torch.bfloat16)
        scale = (weight_bf16.abs().max() / 448.0).float()
        fp8_weight = (weight_bf16 / scale).to(torch.float8_e4m3fn)

        layer.load_weights(
            {
                "test.weight": fp8_weight,
                "test.weight_scale": scale.reshape(1),
                "test.input_scale": torch.tensor([1.0], dtype=torch.float32),
            }
        )
        layer.process_weights_after_loading()

        self.assertEqual(layer.weight.dtype, torch.float8_e4m3fn)
        self.assertEqual(layer.weight.shape, (N, K))
        self.assertEqual(layer.weight_scale.shape, (1,))
        self.assertAlmostEqual(
            layer.weight_scale.item(), _runtime_scale(scale).item(), places=4
        )

    def test_static_input_scale_is_required_but_dynamic_scale_is_not(self):
        weight = torch.ones(4, 4, dtype=torch.float8_e4m3fn)
        weight_scale = torch.tensor([0.25], dtype=torch.float32)

        for activation_dynamic in (True, False):
            with self.subTest(activation_dynamic=activation_dynamic):
                layer = ColumnParallelLinear(
                    input_size=4,
                    output_size=4,
                    quant_config=_make_qc("fp8", activation_dynamic),
                    prefix="test",
                    params_dtype=torch.bfloat16,
                )
                layer.load_weights(
                    {
                        "test.weight": weight,
                        "test.weight_scale": weight_scale,
                    }
                )
                if activation_dynamic:
                    layer.validate_weights_loaded()
                else:
                    with self.assertRaisesRegex(RuntimeError, "input_scale"):
                        layer.validate_weights_loaded()
                    layer.load_weights(
                        {"test.input_scale": torch.tensor([0.5], dtype=torch.float32)}
                    )
                    layer.validate_weights_loaded()

    def test_static_input_scale_must_be_finite_and_positive(self):
        for input_scale in (0.0, -0.5, float("nan"), float("inf")):
            with self.subTest(input_scale=input_scale):
                layer = ColumnParallelLinear(
                    input_size=4,
                    output_size=4,
                    quant_config=_make_qc("fp8", activation_dynamic=False),
                    prefix="test",
                    params_dtype=torch.bfloat16,
                )
                layer.load_weights(
                    {
                        "test.weight": torch.ones(4, 4, dtype=torch.float8_e4m3fn),
                        "test.weight_scale": torch.tensor([0.25], dtype=torch.float32),
                        "test.input_scale": torch.tensor(
                            [input_scale], dtype=torch.float32
                        ),
                    }
                )
                layer.validate_weights_loaded()
                with self.assertRaisesRegex(ValueError, "finite and positive"):
                    layer.process_weights_after_loading()


class TestFp8PerChannelLoad(_LoadBackendMixin, unittest.TestCase):
    """Already-quantized FP8 per-channel (compressed/Quark) -> {Col,Row}Parallel."""

    def test_e4m3fn_to_fnuz_matches_legacy_bit_conversion(self):
        source_bits = torch.tensor([-128, -1, 0, 1, 127], dtype=torch.int8)
        weight = source_bits.view(torch.float8_e4m3fn)
        scale = torch.tensor([[0.5]], dtype=torch.float32)

        converted, converted_scale = _convert_e4m3fn_to_fnuz(weight, scale)

        self.assertEqual(converted.dtype, torch.float8_e4m3fnuz)
        torch.testing.assert_close(
            converted.view(torch.int8),
            torch.tensor([0, -1, 0, 1, 127], dtype=torch.int8),
        )
        torch.testing.assert_close(converted_scale, torch.tensor([[1.0]]))

    def test_load_into_column_parallel_normalize_1d_scale(self):
        N, K = 16, 32
        qc = _make_qc("fp8_per_channel")
        layer = ColumnParallelLinear(
            input_size=K,
            output_size=N,
            tp_size=1,
            tp_rank=0,
            quant_config=qc,
            prefix="test",
            params_dtype=torch.bfloat16,
        )
        # ckpt scale comes as [N] (1D); process_weights_after_loading should
        # normalize it to [N, 1].
        scale_1d = torch.rand(N, dtype=torch.float32) + 0.01
        fp8_weight = torch.zeros(N, K, dtype=torch.float8_e4m3fn)

        layer.load_weights(
            {
                "test.weight": fp8_weight,
                "test.weight_scale": scale_1d,
            }
        )
        layer.process_weights_after_loading()

        self.assertEqual(layer.weight_scale.shape, _channel_scale_shape(N))
        torch.testing.assert_close(
            layer.weight_scale.flatten(), _runtime_scale(scale_1d), rtol=0, atol=0
        )

    def test_load_into_row_parallel_no_scale_shard(self):
        # RowParallel splits along input dim; per-channel weight_scale
        # is on output side and must NOT be sharded.
        N, K = 16, 64
        tp = 2
        qc = _make_qc("fp8_per_channel")
        layer = RowParallelLinear(
            input_size=K,
            output_size=N,
            tp_size=tp,
            tp_rank=1,
            quant_config=qc,
            prefix="test",
            params_dtype=torch.bfloat16,
        )
        fp8_weight = torch.zeros(N, K, dtype=torch.float8_e4m3fn)
        # weight is sharded along K (dim 1), so ckpt has full K.
        # weight_scale is per output-channel, full N.
        scale_2d = torch.rand(N, 1, dtype=torch.float32) + 0.01

        layer.load_weights(
            {
                "test.weight": fp8_weight,
                "test.weight_scale": scale_2d,
            }
        )
        layer.process_weights_after_loading()

        self.assertEqual(layer.weight.shape, (N, K // tp))
        self.assertEqual(layer.weight_scale.shape, _channel_scale_shape(N))
        torch.testing.assert_close(
            layer.weight_scale.flatten(),
            _runtime_scale(scale_2d).flatten(),
            rtol=0,
            atol=0,
        )

    def test_rocm_process_preshuffles_weight(self):
        N, K = 16, 32
        layer = ColumnParallelLinear(
            input_size=K,
            output_size=N,
            quant_config=_make_qc("fp8_per_channel"),
            prefix="test",
            params_dtype=torch.bfloat16,
        )
        weight = torch.zeros(N, K, dtype=torch.float8_e4m3fn)
        scale = torch.ones(N, 1, dtype=torch.float32)
        layer.load_weights({"test.weight": weight, "test.weight_scale": scale})

        executor = mock.Mock()
        with mock.patch(
            "rtp_llm.models_py.quant_methods.fp8._select_fp8_runtime_backend",
            return_value="rocm_aiter_ptpc",
        ), mock.patch(
            "rtp_llm.models_py.quant_methods.fp8._is_hip_runtime",
            return_value=True,
        ), mock.patch(
            "rtp_llm.models_py.quant_methods.fp8._runtime_fp8_dtype",
            return_value=torch.float8_e4m3fn,
        ), mock.patch(
            "rtp_llm.models_py.quant_methods.fp8._prepare_rocm_fp8_ptpc_executor",
            return_value=executor,
        ) as prepare:
            layer.process_weights_after_loading()

        prepare.assert_called_once()
        self.assertIs(layer.quant_method._rocm_executor, executor)
        self.assertEqual(layer.weight_scale.shape, (N, 1))

    def test_rocm_apply_uses_legacy_aiter_ptpc_path(self):
        N, K = 16, 32
        expected = torch.randn(2, N, dtype=torch.bfloat16)
        method = Fp8PerChannelLinearMethod()
        method._runtime_backend = "rocm_aiter_ptpc"
        method._rocm_executor = mock.Mock(return_value=expected)
        layer = SimpleNamespace(
            weight=torch.zeros(N, K, dtype=torch.float8_e4m3fn),
            weight_scale=torch.ones(N, 1, dtype=torch.float32),
            prefix="test",
            output_size=N,
        )
        x = torch.randn(2, K, dtype=torch.bfloat16)
        actual = method.apply(layer, x)

        method._rocm_executor.assert_called_once()
        torch.testing.assert_close(method._rocm_executor.call_args.args[0], x)
        torch.testing.assert_close(actual, expected)


@unittest.skipUnless(
    torch.cuda.is_available() and _is_hip_runtime(),
    "requires a ROCm GPU and AITer",
)
class TestRocmFp8PerChannelOnline(unittest.TestCase):

    def test_swizzle_pads_local_k_and_preserves_logical_output(self):
        # 11008 / TP8 leaves K=1376, not a complete 64-column FP8 tile.
        # A non-tile N also checks that fake output channels never escape.
        k, n = 1376, 37
        for method in ("fp8_per_channel_online", "fp8_per_channel"):
            with self.subTest(method=method):
                layer = ColumnParallelLinear(
                    input_size=k,
                    output_size=n,
                    prefix="proj",
                    bias=True,
                    quant_config=_make_qc(
                        method, hw_kernel_config=SimpleNamespace(use_swizzleA=True)
                    ),
                    params_dtype=torch.bfloat16,
                ).cuda()
                w = torch.zeros(n, k, dtype=torch.bfloat16, device="cuda")
                w[:, -1] = torch.arange(n, device=w.device) % 2 + 1
                bias = torch.ones(n, dtype=w.dtype, device=w.device)
                state = {"proj.weight": w, "proj.bias": bias}
                if method == "fp8_per_channel":
                    state["proj.weight"] = w.to(torch.float8_e4m3fn)
                    state["proj.weight_scale"] = torch.ones(n, 1, device=w.device)
                layer.load_weights(state)
                layer.process_weights_after_loading()
                self.assertEqual(tuple(layer.weight.shape), (1408, 48))
                x = torch.ones(3, k, dtype=w.dtype, device=w.device)
                ref = x @ w.T + bias
                torch.testing.assert_close(layer(x), ref, rtol=0.02, atol=0.02)
                torch.testing.assert_close(
                    layer.forward_with_bias_gelu(x),
                    torch.nn.functional.gelu(ref),
                    rtol=0.02,
                    atol=0.02,
                )

    def test_fp16_bf16_tp_weights_use_ptpc_runtime(self):
        import aiter
        from aiter.ops.shuffle import shuffle_weight

        from rtp_llm.models_py.kernels.rocm.fp8_kernel import rocm_per_token_quant_fp8

        # Match the production PTPC shape family used by the tuned AITer path:
        # TP=2 leaves each rank with N=1024 and K=1024.
        output_size, input_size, batch = 2048, 1024, 4
        for use_swizzle_a in (False, True):
            for dtype in (torch.float16, torch.bfloat16):
                with self.subTest(dtype=dtype, use_swizzleA=use_swizzle_a):
                    self._check_online_ptpc_runtime(
                        aiter,
                        shuffle_weight,
                        rocm_per_token_quant_fp8,
                        output_size,
                        input_size,
                        batch,
                        dtype,
                        use_swizzle_a,
                    )

    def _check_online_ptpc_runtime(
        self,
        aiter,
        shuffle_weight,
        rocm_per_token_quant_fp8,
        output_size,
        input_size,
        batch,
        dtype,
        use_swizzle_a,
    ):
        weight = torch.randn(
            output_size,
            input_size,
            dtype=dtype,
            device="cuda",
        )
        layer = ColumnParallelLinear(
            input_size=input_size,
            output_size=output_size,
            tp_size=2,
            tp_rank=1,
            quant_config=_make_qc(
                "fp8_per_channel_online",
                hw_kernel_config=SimpleNamespace(use_swizzleA=use_swizzle_a),
            ),
            prefix="test",
            params_dtype=dtype,
        ).to("cuda")
        layer.load_weights({"test.weight": weight})
        layer.process_weights_after_loading()

        self.assertIsInstance(layer.quant_method, Fp8PerChannelOnlineLinearMethod)
        expected_executor = (
            "RocmFp8PTPCLinearWithSwizzle"
            if use_swizzle_a
            else "run_rocm_fp8_ptpc_no_swizzle"
        )
        actual_executor = (
            type(layer.quant_method._rocm_executor).__name__
            if use_swizzle_a
            else layer.quant_method._rocm_executor.__name__
        )
        self.assertEqual(
            actual_executor,
            expected_executor,
        )

        local_weight = weight[output_size // 2 :].contiguous()
        quant_input = (
            local_weight if dtype == torch.bfloat16 else local_weight.to(torch.bfloat16)
        )
        expected_weight, expected_weight_scale = rocm_per_token_quant_fp8(
            quant_input,
            eps=1e-10,
        )
        expected_weight = shuffle_weight(expected_weight, layout=(16, 16))
        x = torch.randn(batch, input_size, dtype=dtype, device="cuda")
        actual = layer(x)
        x_bf16 = x if dtype == torch.bfloat16 else x.to(torch.bfloat16)
        qinput, x_scale = rocm_per_token_quant_fp8(x_bf16, eps=1e-10)
        expected = aiter.gemm_a8w8_bpreshuffle(
            qinput,
            expected_weight,
            x_scale.to(torch.float32),
            expected_weight_scale.to(torch.float32),
            None,
            torch.bfloat16,
        )
        if dtype == torch.float16:
            expected = expected.to(dtype)
        self.assertEqual(actual.dtype, dtype)
        torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.02)


class TestMergedColumnPerChannelScale(_LoadBackendMixin, unittest.TestCase):
    """gate_up_proj per-channel weight_scale should cat across shards."""

    def test_merged_column_per_channel_scale_cat(self):
        H = 32  # input
        N = 16  # gate/up shard size, total 2*N output
        qc = _make_qc("fp8_per_channel")
        layer = MergedColumnParallelLinear(
            input_size=H,
            output_size=2 * N,
            tp_size=1,
            tp_rank=0,
            quant_config=qc,
            prefix="gate_up_proj",
            shard_names=["gate_proj", "up_proj"],
            params_dtype=torch.bfloat16,
        )
        gate_w = torch.zeros(N, H, dtype=torch.float8_e4m3fn)
        up_w = torch.zeros(N, H, dtype=torch.float8_e4m3fn)
        gate_scale = torch.full((N,), 0.1, dtype=torch.float32)
        up_scale = torch.full((N,), 0.2, dtype=torch.float32)

        layer.load_weights(
            {
                "gate_up_proj.gate_proj.weight": gate_w,
                "gate_up_proj.gate_proj.weight_scale": gate_scale,
                "gate_up_proj.up_proj.weight": up_w,
                "gate_up_proj.up_proj.weight_scale": up_scale,
            }
        )
        layer.process_weights_after_loading()

        # process_weights_after_loading reshapes [2N] -> [2N, 1]
        self.assertEqual(layer.weight_scale.shape, _channel_scale_shape(2 * N))
        loaded_scale = layer.weight_scale.flatten()
        torch.testing.assert_close(
            loaded_scale[:N], _runtime_scale(gate_scale), rtol=0, atol=0
        )
        torch.testing.assert_close(
            loaded_scale[N:], _runtime_scale(up_scale), rtol=0, atol=0
        )

    def test_merged_column_per_tensor_scale_max_merge(self):
        H = 32
        N = 16
        qc = _make_qc("fp8")
        layer = MergedColumnParallelLinear(
            input_size=H,
            output_size=2 * N,
            tp_size=1,
            tp_rank=0,
            quant_config=qc,
            prefix="gate_up_proj",
            shard_names=["gate_proj", "up_proj"],
            params_dtype=torch.bfloat16,
        )
        gate_w = torch.zeros(N, H, dtype=torch.float8_e4m3fn)
        up_w = torch.zeros(N, H, dtype=torch.float8_e4m3fn)
        gate_scale = torch.tensor([0.1], dtype=torch.float32)
        up_scale = torch.tensor([0.3], dtype=torch.float32)

        layer.load_weights(
            {
                "gate_up_proj.gate_proj.weight": gate_w,
                "gate_up_proj.gate_proj.weight_scale": gate_scale,
                "gate_up_proj.up_proj.weight": up_w,
                "gate_up_proj.up_proj.weight_scale": up_scale,
            }
        )
        layer.process_weights_after_loading()

        expected = _runtime_scale(torch.tensor([0.3])).item()
        self.assertAlmostEqual(layer.weight_scale.item(), expected, places=5)


class TestQkvPerChannelScale(_LoadBackendMixin, unittest.TestCase):
    """q_proj/k_proj/v_proj per-channel weight_scale should cat in qkv order."""

    def test_qkv_per_channel_scale_cat(self):
        hidden = 32
        head_dim = 8
        num_heads = 4  # q_size = 32
        num_kv_heads = 2  # kv_size = 16

        qc = _make_qc("fp8_per_channel")
        layer = QKVParallelLinear(
            hidden_size=hidden,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            tp_size=1,
            tp_rank=0,
            quant_config=qc,
            prefix="qkv_proj",
            params_dtype=torch.bfloat16,
        )

        q_w = torch.zeros(num_heads * head_dim, hidden, dtype=torch.float8_e4m3fn)
        k_w = torch.zeros(num_kv_heads * head_dim, hidden, dtype=torch.float8_e4m3fn)
        v_w = torch.zeros(num_kv_heads * head_dim, hidden, dtype=torch.float8_e4m3fn)

        q_scale = torch.full((num_heads * head_dim,), 0.1, dtype=torch.float32)
        k_scale = torch.full((num_kv_heads * head_dim,), 0.2, dtype=torch.float32)
        v_scale = torch.full((num_kv_heads * head_dim,), 0.3, dtype=torch.float32)

        layer.load_weights(
            {
                "qkv_proj.q_proj.weight": q_w,
                "qkv_proj.q_proj.weight_scale": q_scale,
                "qkv_proj.k_proj.weight": k_w,
                "qkv_proj.k_proj.weight_scale": k_scale,
                "qkv_proj.v_proj.weight": v_w,
                "qkv_proj.v_proj.weight_scale": v_scale,
            }
        )
        layer.process_weights_after_loading()

        total = num_heads * head_dim + 2 * num_kv_heads * head_dim
        self.assertEqual(layer.weight_scale.shape, _channel_scale_shape(total))
        loaded_scale = layer.weight_scale.flatten()
        # q segment
        torch.testing.assert_close(
            loaded_scale[: num_heads * head_dim],
            _runtime_scale(q_scale),
            rtol=0,
            atol=0,
        )
        # k segment
        torch.testing.assert_close(
            loaded_scale[
                num_heads * head_dim : num_heads * head_dim + num_kv_heads * head_dim
            ],
            _runtime_scale(k_scale),
            rtol=0,
            atol=0,
        )
        # v segment
        torch.testing.assert_close(
            loaded_scale[num_heads * head_dim + num_kv_heads * head_dim :],
            _runtime_scale(v_scale),
            rtol=0,
            atol=0,
        )


class TestFp8BlockLoad(_LoadBackendMixin, unittest.TestCase):
    """Already-quantized FP8 per-block (128x128) -> {Col,Row,Merged,QKV}Parallel.

    The ckpt provides:
      - weight: float8_e4m3fn [N, K]
      - weight_scale_inv: fp32 [ceil(N/128), ceil(K/128)]
    Load-routing tests use an explicit fake backend; real CUDA and ROCm block
    kernels are exercised by TestFp8BlockForward.
    """

    BLOCK = 128
    runtime_backend = "cuda_deep_gemm"

    def test_qkv_scale_extent_comes_from_projection_not_checkpoint(self):
        for tp, local in ((1, False), (2, True), (2, False)):
            layer = QKVParallelLinear(
                hidden_size=256,
                num_heads=4,
                num_kv_heads=2,
                head_dim=128,
                tp_size=tp,
                tp_rank=tp - 1,
                quant_config=_make_qc("fp8_block"),
                prefix="qkv",
                params_dtype=torch.bfloat16,
            )
            rows = 4 // tp if local else 4
            for bad_rows in (rows - 1, rows + 1):
                with self.subTest(tp=tp, local=local, rows=bad_rows):
                    bad = torch.full((bad_rows, 2), 7.0)
                    with self.assertRaisesRegex(ValueError, "Shape mismatch"):
                        layer._dispatch_qkv_shard(
                            "q", "weight_scale_inv", bad, local_shard=local
                        )
                    loaded_shards = layer._loaded_parameter_shards
                    self.assertFalse(
                        loaded_shards["weight_scale_inv"]
                        if "weight_scale_inv" in loaded_shards
                        else None
                    )
                    self.assertTrue(bool((layer.weight_scale_inv == 1).all()))
            layer._dispatch_qkv_shard(
                "q", "weight_scale_inv", torch.full((rows, 2), 7.0), local_shard=local
            )

    def test_online_moe_partial_gate_up_uses_fused_scale_grid(self):
        from rtp_llm.models_py.quant_methods.fp8 import per_block_quant_like_legacy
        from rtp_llm.models_py.quant_methods.fp8_moe import Fp8MoEMethod

        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            layer = torch.nn.Module()
            layer._quant_family = "fp8_per_block_online"
            layer._FP8_BLOCK_SIZE = 128
            layer._quant_state = None
            layer.num_local_experts = 1
            method = Fp8MoEMethod()
            method.create_weights(layer, 1, 128, 160, torch.bfloat16)
            layer.to(device)
            # Middle tile spans the boundary between two very different planes.
            up = torch.full((160, 128), 0.125, dtype=torch.bfloat16, device=device)
            gate = torch.full_like(up, 32.0)
            layer.w13[0].copy_(torch.cat([up, gate]))
            layer.w2.fill_(1)
            method._online_per_block(layer)
            expected = (
                [gate, up] if device == "cuda" and torch.version.hip else [up, gate]
            )
            w, s = per_block_quant_like_legacy(torch.cat(expected), 128)
            self.assertEqual(tuple(layer.w13_scale.shape), (1, 3, 1))
            torch.testing.assert_close(
                layer.w13[0].view(torch.uint8), w.view(torch.uint8)
            )
            torch.testing.assert_close(layer.w13_scale[0], s)
            if layer._quant_state.gate_first:
                from rtp_llm.models_py.quant_methods.moe_layout import (
                    prepare_moe_weight_layout,
                    undo_rocm_moe_matrix_tiles,
                )

                shuffled = prepare_moe_weight_layout(
                    layer.w13, projection="gate_up", gate_first=True
                )
                torch.testing.assert_close(
                    undo_rocm_moe_matrix_tiles(shuffled.view(torch.uint8))[0],
                    w.view(torch.uint8),
                )
                scales = prepare_moe_weight_layout(
                    layer.w13_scale,
                    projection="gate_up",
                    is_scale=True,
                    gate_first=True,
                )
                torch.testing.assert_close(scales[0], s)

    def test_noncanonical_block_size_fails_before_weight_allocation(self):
        from rtp_llm.config.quant_config import Fp8BlockWiseQuantConfig

        source = Fp8BlockWiseQuantConfig(bits=8, group_size=128, is_quanted=True)
        source.weight_block_size = [64, 128]
        quant_config = QuantizationConfig(
            "fp8_block",
            source_config=source,
        )
        with self.assertRaisesRegex(ValueError, "supports only.*128, 128"):
            ColumnParallelLinear(
                input_size=256,
                output_size=256,
                quant_config=quant_config,
                prefix="test",
                params_dtype=torch.bfloat16,
            )

    def _assert_runtime_state(self, layer, expected_scale):
        with self.assertRaises(AttributeError):
            _ = layer.weight_scale_inv
        self.assertTrue(layer.quant_method._use_deep_gemm)
        self.assertEqual(layer.weight.dtype, torch.float8_e4m3fn)
        torch.testing.assert_close(layer.weight_scale, expected_scale, rtol=0, atol=0)

    def test_unsupported_runtime_fails_before_expanding_block_weights(self):
        with mock.patch(
            "rtp_llm.models_py.quant_methods.fp8._select_fp8_runtime_backend",
            side_effect=RuntimeError("unsupported FP8 block runtime"),
        ):
            online = ColumnParallelLinear(
                input_size=self.BLOCK,
                output_size=self.BLOCK,
                quant_config=_make_qc("fp8_block_online"),
                prefix="online",
                params_dtype=torch.bfloat16,
            )
            online.load_weights(
                {
                    "online.weight": torch.ones(
                        self.BLOCK, self.BLOCK, dtype=torch.bfloat16
                    )
                }
            )
            with self.assertRaisesRegex(RuntimeError, "unsupported FP8 block"):
                online.process_weights_after_loading()

            offline = ColumnParallelLinear(
                input_size=self.BLOCK,
                output_size=self.BLOCK,
                quant_config=_make_qc("fp8_block"),
                prefix="offline",
                params_dtype=torch.bfloat16,
            )
            offline.load_weights(
                {
                    "offline.weight": torch.zeros(
                        self.BLOCK, self.BLOCK, dtype=torch.float8_e4m3fn
                    ),
                    "offline.weight_scale_inv": torch.ones(1, 1, dtype=torch.float32),
                }
            )
            with self.assertRaisesRegex(RuntimeError, "unsupported FP8 block"):
                offline.process_weights_after_loading()

        self.assertEqual(online.weight.dtype, torch.bfloat16)
        _ = online.weight_scale
        self.assertEqual(offline.weight.dtype, torch.float8_e4m3fn)
        _ = offline.weight_scale_inv

    def test_scaled_mm_rejects_unsupported_cuda_architecture(self):
        properties = SimpleNamespace(gcnArchName="")
        with mock.patch.object(
            torch.cuda, "is_available", return_value=True
        ), mock.patch.object(
            torch.cuda, "get_device_capability", return_value=(8, 0)
        ), mock.patch.object(
            torch.cuda, "get_device_properties", return_value=properties
        ), mock.patch(
            "rtp_llm.models_py.quant_methods.fp8._is_hip_runtime",
            return_value=False,
        ), mock.patch.object(
            torch, "_scaled_mm", create=True
        ):
            with self.assertRaisesRegex(RuntimeError, "SM89 or newer"):
                _select_fp8_runtime_backend(torch.device("cuda:0"), "per_tensor")

    def test_rocm_block_requires_aiter_kernel_symbol(self):
        properties = SimpleNamespace(gcnArchName="gfx942:sramecc+:xnack-")
        with mock.patch.object(
            torch.cuda, "is_available", return_value=True
        ), mock.patch.object(
            torch.cuda, "get_device_capability", return_value=(9, 4)
        ), mock.patch.object(
            torch.cuda, "get_device_properties", return_value=properties
        ), mock.patch(
            "rtp_llm.models_py.quant_methods.fp8._is_hip_runtime",
            return_value=True,
        ), mock.patch(
            "rtp_llm.models_py.quant_methods.fp8._aiter_has_symbol",
            return_value=False,
        ):
            with self.assertRaisesRegex(RuntimeError, "requires the AITer block"):
                _select_fp8_runtime_backend(torch.device("cuda:0"), "block")

    def test_rocm_preflight_requires_selected_quant_helpers(self):
        properties = SimpleNamespace(gcnArchName="gfx942:sramecc+:xnack-")
        with mock.patch.object(
            torch.cuda, "is_available", return_value=True
        ), mock.patch.object(
            torch.cuda, "get_device_capability", return_value=(9, 4)
        ), mock.patch.object(
            torch.cuda, "get_device_properties", return_value=properties
        ), mock.patch.object(
            torch, "_scaled_mm", create=True
        ), mock.patch(
            "rtp_llm.models_py.quant_methods.fp8._is_hip_runtime",
            return_value=True,
        ), mock.patch(
            "rtp_llm.models_py.quant_methods.fp8._aiter_has_symbol",
            return_value=True,
        ), mock.patch(
            "rtp_llm.models_py.quant_methods.fp8._rocm_quant_helpers_available",
            return_value=False,
        ):
            with self.assertRaisesRegex(RuntimeError, "dynamic/static quantization"):
                _select_fp8_runtime_backend(torch.device("cuda:0"), "per_tensor")
            with self.assertRaisesRegex(RuntimeError, "group quantization"):
                _select_fp8_runtime_backend(torch.device("cuda:0"), "block")

    def test_runtime_predicate_resolves_only_required_symbol(self):
        from rtp_llm.models_py.quant_methods import fp8

        # A dense-only installation is executable without any grouped symbols.
        for library, expected in (
            (SimpleNamespace(fp8_gemm_nt=lambda *args: None), True),
            (SimpleNamespace(fp8_gemm_nt=None), False),
            (SimpleNamespace(), False),
        ):
            with self.subTest(library=library), mock.patch.dict(
                sys.modules, {"deep_gemm": library}
            ), mock.patch.object(fp8, "fp8_gemm_nt", None), mock.patch.object(
                torch.cuda, "is_available", return_value=True
            ), mock.patch.object(
                fp8, "_is_hip_runtime", return_value=False
            ), mock.patch.object(
                fp8, "_device_arch", return_value=((9, 0), "")
            ):
                self.assertEqual(
                    fp8.is_deep_gemm_runtime_available(torch.device("cuda:0")), expected
                )
                self.assertFalse(
                    fp8.is_deep_gemm_runtime_available(torch.device("cpu"))
                )

        with mock.patch.object(
            torch.cuda, "is_available", return_value=True
        ), mock.patch.object(
            fp8, "_is_hip_runtime", return_value=False
        ), mock.patch.object(
            fp8, "_device_arch", return_value=((8, 9), "")
        ), mock.patch.object(
            fp8, "_resolve_fp8_gemm_nt"
        ) as resolve:
            self.assertFalse(fp8.is_deep_gemm_runtime_available(torch.device("cuda:0")))
            resolve.assert_not_called()

    def test_load_into_column_parallel(self):
        N, K = 256, 256  # 2 blocks each
        qc = _make_qc("fp8_block")
        layer = ColumnParallelLinear(
            input_size=K,
            output_size=N,
            tp_size=1,
            tp_rank=0,
            quant_config=qc,
            prefix="test",
            params_dtype=torch.bfloat16,
        )
        fp8_weight = torch.zeros(N, K, dtype=torch.float8_e4m3fn)
        scale_inv = (
            torch.rand(N // self.BLOCK, K // self.BLOCK, dtype=torch.float32) + 0.01
        )

        layer.load_weights(
            {
                "test.weight": fp8_weight,
                "test.weight_scale_inv": scale_inv,
            }
        )
        torch.testing.assert_close(layer.weight_scale_inv, scale_inv, rtol=0, atol=0)
        layer.process_weights_after_loading()

        self.assertEqual(layer.weight.shape, (N, K))
        self._assert_runtime_state(layer, scale_inv)

    def test_load_into_column_parallel_tp(self):
        N, K = 512, 256  # N=4 blocks total, 2 blocks per rank
        tp = 2
        qc = _make_qc("fp8_block")
        layer = ColumnParallelLinear(
            input_size=K,
            output_size=N,
            tp_size=tp,
            tp_rank=1,
            quant_config=qc,
            prefix="test",
            params_dtype=torch.bfloat16,
        )
        fp8_weight = torch.zeros(N, K, dtype=torch.float8_e4m3fn)
        scale_inv = (
            torch.arange(
                (N // self.BLOCK) * (K // self.BLOCK), dtype=torch.float32
            ).reshape(N // self.BLOCK, K // self.BLOCK)
            + 0.01
        )

        layer.load_weights(
            {
                "test.weight": fp8_weight,
                "test.weight_scale_inv": scale_inv,
            }
        )
        expected_scale = scale_inv[2:4, :]
        torch.testing.assert_close(
            layer.weight_scale_inv, expected_scale, rtol=0, atol=0
        )
        layer.process_weights_after_loading()

        self._assert_runtime_state(layer, expected_scale)

    def test_load_into_row_parallel_tp(self):
        N, K = 256, 512  # K=4 blocks, 2 per rank along K
        tp = 2
        qc = _make_qc("fp8_block")
        layer = RowParallelLinear(
            input_size=K,
            output_size=N,
            tp_size=tp,
            tp_rank=1,
            quant_config=qc,
            prefix="test",
            params_dtype=torch.bfloat16,
        )
        fp8_weight = torch.zeros(N, K, dtype=torch.float8_e4m3fn)
        scale_inv = (
            torch.arange(
                (N // self.BLOCK) * (K // self.BLOCK), dtype=torch.float32
            ).reshape(N // self.BLOCK, K // self.BLOCK)
            + 0.01
        )

        layer.load_weights(
            {
                "test.weight": fp8_weight,
                "test.weight_scale_inv": scale_inv,
            }
        )
        expected_scale = scale_inv[:, 2:4]
        torch.testing.assert_close(
            layer.weight_scale_inv, expected_scale, rtol=0, atol=0
        )
        layer.process_weights_after_loading()

        self._assert_runtime_state(layer, expected_scale)

    def test_load_into_merged_column(self):
        H = 256  # input
        N = 256  # gate/up shard size each (= 2 blocks); total 4 blocks output
        qc = _make_qc("fp8_block")
        layer = MergedColumnParallelLinear(
            input_size=H,
            output_size=2 * N,
            tp_size=1,
            tp_rank=0,
            quant_config=qc,
            prefix="gate_up_proj",
            shard_names=["gate_proj", "up_proj"],
            params_dtype=torch.bfloat16,
        )
        gate_w = torch.zeros(N, H, dtype=torch.float8_e4m3fn)
        up_w = torch.zeros(N, H, dtype=torch.float8_e4m3fn)
        gate_scale = torch.full(
            (N // self.BLOCK, H // self.BLOCK), 0.1, dtype=torch.float32
        )
        up_scale = torch.full(
            (N // self.BLOCK, H // self.BLOCK), 0.2, dtype=torch.float32
        )

        layer.load_weights(
            {
                "gate_up_proj.gate_proj.weight": gate_w,
                "gate_up_proj.gate_proj.weight_scale_inv": gate_scale,
                "gate_up_proj.up_proj.weight": up_w,
                "gate_up_proj.up_proj.weight_scale_inv": up_scale,
            }
        )
        expected_scale = torch.cat([gate_scale, up_scale])
        torch.testing.assert_close(
            layer.weight_scale_inv, expected_scale, rtol=0, atol=0
        )
        layer.process_weights_after_loading()

        self._assert_runtime_state(layer, expected_scale)

    def test_load_into_qkv_parallel(self):
        hidden = 256  # K = 2 blocks
        head_dim = 128
        num_heads = 4  # q_size = 512 = 4 blocks
        num_kv_heads = 2  # kv_size = 256 = 2 blocks per kv shard

        qc = _make_qc("fp8_block")
        layer = QKVParallelLinear(
            hidden_size=hidden,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            tp_size=1,
            tp_rank=0,
            quant_config=qc,
            prefix="qkv_proj",
            params_dtype=torch.bfloat16,
        )

        q_w = torch.zeros(num_heads * head_dim, hidden, dtype=torch.float8_e4m3fn)
        k_w = torch.zeros(num_kv_heads * head_dim, hidden, dtype=torch.float8_e4m3fn)
        v_w = torch.zeros(num_kv_heads * head_dim, hidden, dtype=torch.float8_e4m3fn)

        q_scale = torch.full(
            (num_heads * head_dim // self.BLOCK, hidden // self.BLOCK),
            0.1,
            dtype=torch.float32,
        )
        k_scale = torch.full(
            (num_kv_heads * head_dim // self.BLOCK, hidden // self.BLOCK),
            0.2,
            dtype=torch.float32,
        )
        v_scale = torch.full(
            (num_kv_heads * head_dim // self.BLOCK, hidden // self.BLOCK),
            0.3,
            dtype=torch.float32,
        )

        layer.load_weights(
            {
                "qkv_proj.q_proj.weight": q_w,
                "qkv_proj.q_proj.weight_scale_inv": q_scale,
                "qkv_proj.k_proj.weight": k_w,
                "qkv_proj.k_proj.weight_scale_inv": k_scale,
                "qkv_proj.v_proj.weight": v_w,
                "qkv_proj.v_proj.weight_scale_inv": v_scale,
            }
        )
        expected_scale = torch.cat([q_scale, k_scale, v_scale])
        torch.testing.assert_close(
            layer.weight_scale_inv, expected_scale, rtol=0, atol=0
        )
        layer.process_weights_after_loading()

        self._assert_runtime_state(layer, expected_scale)

    def test_qkv_tp2_square_q_weight_keeps_output_row_layout(self):
        hidden = 256
        head_dim = 128
        num_heads = 2
        num_kv_heads = 2

        def row_pattern(rows, offset):
            values = (torch.arange(rows) % 16 + offset).view(rows, 1)
            return values.expand(rows, hidden).to(torch.float8_e4m3fn)

        q_w = row_pattern(num_heads * head_dim, 1)
        k_w = row_pattern(num_kv_heads * head_dim, 33)
        v_w = row_pattern(num_kv_heads * head_dim, 65)
        q_scale = torch.arange(4, dtype=torch.float32).view(2, 2) + 1
        k_scale = q_scale + 10
        v_scale = q_scale + 20

        for rank in range(2):
            layer = QKVParallelLinear(
                hidden_size=hidden,
                num_heads=num_heads,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                tp_size=2,
                tp_rank=rank,
                quant_config=_make_qc("fp8_block"),
                prefix="qkv_proj",
                params_dtype=torch.bfloat16,
            )
            layer.load_weights(
                {
                    "qkv_proj.q_proj.weight": q_w,
                    "qkv_proj.q_proj.weight_scale_inv": q_scale,
                    "qkv_proj.k_proj.weight": k_w,
                    "qkv_proj.k_proj.weight_scale_inv": k_scale,
                    "qkv_proj.v_proj.weight": v_w,
                    "qkv_proj.v_proj.weight_scale_inv": v_scale,
                }
            )

            start = rank * head_dim
            expected_weight = torch.cat(
                [
                    q_w[start : start + head_dim],
                    k_w[start : start + head_dim],
                    v_w[start : start + head_dim],
                ]
            )
            expected_scale = torch.cat(
                [
                    q_scale[rank : rank + 1],
                    k_scale[rank : rank + 1],
                    v_scale[rank : rank + 1],
                ]
            )
            torch.testing.assert_close(layer.weight, expected_weight, rtol=0, atol=0)
            torch.testing.assert_close(
                layer.weight_scale_inv, expected_scale, rtol=0, atol=0
            )


@unittest.skipUnless(torch.cuda.is_available(), "requires a CUDA/ROCm accelerator")
class TestFp8BlockForward(unittest.TestCase):
    """End-to-end: load fp8-block ckpt vs online path, forward should match."""

    def setUp(self):
        try:
            _select_fp8_runtime_backend(torch.device("cuda"), "block")
        except RuntimeError as error:
            self.skipTest(str(error))

    def test_forward_matches_online_path(self):
        # K must exceed 512: one packed UE8M0 column is also contiguous and
        # cannot expose accidental destruction of the MN-major scale strides.
        N, K, M = 256, 1024, 32
        device = "cuda"

        weight_bf16 = torch.randn(N, K, dtype=torch.bfloat16, device=device) * 0.05
        fp8_weight, scale = per_block_quant_like_legacy(weight_bf16, 128)

        # Offline path
        offline = ColumnParallelLinear(
            input_size=K,
            output_size=N,
            tp_size=1,
            tp_rank=0,
            quant_config=_make_qc("fp8_block"),
            prefix="off",
            params_dtype=torch.bfloat16,
        ).to(device)
        offline.load_weights(
            {
                "off.weight": fp8_weight,
                "off.weight_scale_inv": scale,
            }
        )
        offline.process_weights_after_loading()

        # Online path
        online = ColumnParallelLinear(
            input_size=K,
            output_size=N,
            tp_size=1,
            tp_rank=0,
            quant_config=_make_qc("fp8_block_online"),
            prefix="on",
            params_dtype=torch.bfloat16,
        ).to(device)
        online.load_weights({"on.weight": weight_bf16})
        online.process_weights_after_loading()

        self.assertEqual(offline.weight.dtype, _runtime_fp8_dtype())
        self.assertEqual(online.weight.dtype, _runtime_fp8_dtype())
        _ = offline.weight_scale
        _ = online.weight_scale

        if is_deep_gemm_e8m0_used():
            self.assertEqual(offline.weight_scale.dtype, torch.int32)
            self.assertEqual(online.weight_scale.dtype, torch.int32)
            self.assertGreater(online.weight_scale.shape[-1], 1)
            self.assertEqual(offline.weight_scale.stride(-2), 1)
            self.assertEqual(online.weight_scale.stride(-2), 1)
        else:
            self.assertEqual(offline.weight_scale.dtype, torch.float32)
            self.assertEqual(online.weight_scale.dtype, torch.float32)

        x = torch.randn(M, K, dtype=torch.bfloat16, device=device) * 0.1
        out_offline = offline(x)
        out_online = online(x)

        if is_deep_gemm_e8m0_used():
            # Main directly quantizes the online BF16 source. An offline
            # float-scale checkpoint necessarily retains its earlier rounding;
            # it is not a byte-equivalent reference for that source anymore.
            from rtp_llm.models_py.kernels.cuda.fp8_quant import (
                _transform_scale_ue8m0,
                quant_weight_ue8m0,
            )

            expected_weight, expected_scale = quant_weight_ue8m0(
                weight_bf16, [128, 128]
            )
            torch.testing.assert_close(
                online.weight.view(torch.uint8),
                expected_weight.view(torch.uint8),
                rtol=0,
                atol=0,
            )
            torch.testing.assert_close(
                online.weight_scale,
                _transform_scale_ue8m0(expected_scale, N),
                rtol=0,
                atol=0,
            )
            # Use the already initialized backend as a controlled GEMM
            # reference, supplying independently quantized main source weights.
            offline.weight.data = expected_weight
            offline.weight_scale.data = _transform_scale_ue8m0(expected_scale, N)
            torch.testing.assert_close(offline(x), out_online, rtol=0, atol=0)
        else:
            torch.testing.assert_close(out_offline, out_online, rtol=0.02, atol=0.005)


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA + torch._scaled_mm")
class TestFp8AlreadyQuantizedForward(unittest.TestCase):
    """End-to-end: load already-quantized ckpt -> forward via _scaled_mm."""

    def setUp(self):
        try:
            _select_fp8_runtime_backend(torch.device("cuda"), "per_tensor")
        except RuntimeError as error:
            self.skipTest(str(error))

    @unittest.skipIf(_is_hip_runtime(), "CUDA scaled GEMM only")
    def test_cuda_per_channel_fp16_with_bias(self):
        for method in ("fp8_per_channel", "fp8_per_channel_online"):
            with self.subTest(method=method):
                layer = ColumnParallelLinear(
                    input_size=64, output_size=32, tp_size=1, tp_rank=0,
                    quant_config=_make_qc(method), params_dtype=torch.float16,
                    prefix="proj", bias=True,
                ).cuda()
                g = torch.Generator(device="cuda").manual_seed(728)
                # A maximum code of 7 encodes to 448, so every integer code
                # below encodes exactly. Use a different real scale per row.
                codes = torch.randint(-7, 8, (32, 64), generator=g, device="cuda")
                codes[:, 0] = 7
                factors = (1 + torch.arange(32, device="cuda") % 7)[:, None] / 8
                w = (codes * factors).half()
                bias = torch.linspace(-1.5, 2.5, 32, device="cuda").half()
                values = {"proj.weight": w, "proj.bias": bias}
                if method == "fp8_per_channel":
                    values["proj.weight"], values["proj.weight_scale"] = (
                        scaled_fp8_per_token_quant(w)
                    )
                layer.load_weights(values)
                layer.process_weights_after_loading()
                codes = torch.randint(-7, 8, (32, 64), generator=g, device="cuda")
                codes[:, 0] = 7
                x = (codes * factors.flip(0)).half().view(4, 8, 64)
                expected = (x.float() @ w.float().T + bias).half()
                torch.testing.assert_close(layer(x), expected, rtol=0, atol=0)

                # For mixed exponents Hopper's FP8 tensor-core dot product
                # can differ from a dense FP32 GEMM even with FP32 output.
                # Check the scales, bias and final rounding against that GEMM.
                x = torch.randn(4, 8, 64, generator=g, device="cuda").half()
                qx, sx = scaled_fp8_per_token_quant(x.view(-1, 64))
                unit = sx.new_ones(1)
                accum = torch._scaled_mm(
                    qx, layer.weight.T, scale_a=unit, scale_b=unit, out_dtype=torch.float32
                )
                if issubclass(type(accum), tuple):
                    accum = accum[0]
                expected = (accum * sx * layer.weight_scale + bias).half()
                torch.testing.assert_close(layer(x), expected.view(4, 8, 32), rtol=0, atol=0)

    def test_cuda_quant_helpers_validate_native_layout_contract(self):
        empty_group_input = torch.empty(0, 128, device="cuda")
        empty_output, empty_scale = sgl_per_token_group_quant_fp8(
            empty_group_input, group_size=128
        )
        self.assertEqual(tuple(empty_output.shape), (0, 128))
        self.assertEqual(tuple(empty_scale.shape), (0, 1))

        non_contiguous = torch.ones(8, 8, device="cuda").T
        with self.assertRaisesRegex(ValueError, "must be contiguous"):
            scaled_fp8_per_tensor_quant(non_contiguous)

        misaligned = torch.ones(2, 3, dtype=torch.float16, device="cuda")
        with self.assertRaisesRegex(ValueError, "native vector width"):
            scaled_fp8_per_tensor_quant(misaligned)

        invalid_width = torch.ones(2, 10, device="cuda")
        with self.assertRaisesRegex(ValueError, "divisible by 8"):
            scaled_fp8_per_token_quant(invalid_width)

        input_tensor = torch.ones(2, 8, device="cuda")
        invalid_scale = torch.ones(1, dtype=torch.float16, device="cuda")
        with self.assertRaisesRegex(TypeError, "contiguous float32"):
            scaled_fp8_per_tensor_quant(input_tensor, invalid_scale)

    def test_fp8_per_tensor_static_and_dynamic_forward_match_reference(self):
        N, K, M = 32, 64, 8
        device = "cuda"
        weight_bf16 = torch.randn(N, K, dtype=torch.bfloat16, device=device)
        scale = (weight_bf16.abs().max() / 448.0).float()
        fp8_weight = (weight_bf16 / scale).to(torch.float8_e4m3fn)
        x = torch.randn(M, K, dtype=torch.bfloat16, device=device)
        dynamic_scale = (x.abs().max() / 448.0).float().reshape(1)
        static_scale = dynamic_scale * 2.0

        for activation_dynamic in (True, False):
            with self.subTest(activation_dynamic=activation_dynamic):
                layer = ColumnParallelLinear(
                    input_size=K,
                    output_size=N,
                    tp_size=1,
                    tp_rank=0,
                    quant_config=_make_qc("fp8", activation_dynamic),
                    prefix="test",
                    params_dtype=torch.bfloat16,
                ).to(device)
                checkpoint = {
                    "test.weight": fp8_weight.to(device),
                    "test.weight_scale": scale.reshape(1).to(device),
                }
                if not activation_dynamic:
                    checkpoint["test.input_scale"] = static_scale
                layer.load_weights(checkpoint)
                layer.validate_weights_loaded()
                layer.process_weights_after_loading()

                out = layer(x)
                expected_input_scale = None if activation_dynamic else layer.input_scale
                qinput, x_scale = _resolve_per_tensor_quant()(x, expected_input_scale)
                if not activation_dynamic:
                    expected_runtime_scale = static_scale
                    if _runtime_fp8_dtype() == torch.float8_e4m3fnuz:
                        expected_runtime_scale = static_scale * 2.0
                    torch.testing.assert_close(x_scale, expected_runtime_scale)
                input_dequant = qinput.float() * x_scale.float()
                weight_dequant = layer.weight.float() * layer.weight_scale.float()
                ref = torch.nn.functional.linear(input_dequant, weight_dequant).to(
                    out.dtype
                )

                # _scaled_mm and the BF16 reference differ only in accumulation.
                torch.testing.assert_close(out, ref, rtol=0.05, atol=0.05)

    @unittest.skipUnless(_is_hip_runtime(), "requires ROCm")
    def test_static_rocm_forward_does_not_revalidate_scale(self):
        N, K = 32, 64
        weight_scale = torch.tensor([0.25], dtype=torch.float32, device="cuda")
        layer = ColumnParallelLinear(
            input_size=K,
            output_size=N,
            quant_config=_make_qc("fp8", activation_dynamic=False),
            prefix="static",
            params_dtype=torch.bfloat16,
        ).to("cuda")
        layer.load_weights(
            {
                "static.weight": torch.ones(
                    N, K, dtype=torch.float8_e4m3fn, device="cuda"
                ),
                "static.weight_scale": weight_scale,
                "static.input_scale": torch.tensor(
                    [0.5], dtype=torch.float32, device="cuda"
                ),
            }
        )
        layer.validate_weights_loaded()
        layer.process_weights_after_loading()

        with mock.patch.object(
            torch,
            "isfinite",
            side_effect=AssertionError("forward must not validate static scale"),
        ):
            output = layer(torch.ones(2, K, dtype=torch.bfloat16, device="cuda"))
        self.assertEqual(tuple(output.shape), (2, N))


if __name__ == "__main__":
    unittest.main()
