"""Real scratch/FST CPU preparation, not a GPU forward or golden test."""

import math
import struct
import tempfile
import types
import unittest
from unittest import mock

import torch
from safetensors.torch import save_file

from rtp_llm.config.quant_config import Fp8DynamicPerTensorQuantConfig
from rtp_llm.models_py.checkpoint_reader_test_support import checkpoint_readers
from rtp_llm.models_py.layers.linear import ColumnParallelLinear
from rtp_llm.models_py.layers.moe_experts import BaseMoEExperts
from rtp_llm.models_py.model_loader import NewLoaderConfig, NewModelLoader
from rtp_llm.models_py.module_base import CheckpointModelMixin, RtpModule
from rtp_llm.models_py.quant_methods.base import QuantizationConfig
from rtp_llm.models_py.quant_methods.fp8_cpu import quantize_weight_per_tensor_cpu
from rtp_llm.models_py.registry import MODEL_REGISTRY


def reference_quantize(weight):
    """Independent scalar IEEE-FP32 and E4M3FN nearest-even reference.

    No production quantizer, legacy loader, native library or FP8 conversion op
    is used to generate expected bytes for checkpoint fixtures.
    """

    def f32(value):
        return struct.unpack("<f", struct.pack("<f", value))[0]

    values = weight.flatten().tolist()
    scale = max(f32(max(abs(v) for v in values) / 448), f32(1 / (512 * 448)))
    positive = [
        (byte & 7) / 512 if byte < 8 else (1 + (byte & 7) / 8) * 2 ** ((byte >> 3) - 7)
        for byte in range(127)
    ]
    encoded = []
    for value in values:
        target = min(abs(f32(value / scale)), 448)
        byte = min(range(127), key=lambda b: (abs(positive[b] - target), b & 1))
        encoded.append(byte | (128 if math.copysign(1, value) < 0 else 0))
    return torch.tensor(encoded, dtype=torch.uint8).reshape(weight.shape).view(
        torch.float8_e4m3fn
    ), torch.tensor(scale, dtype=torch.float32)


class Tiny(CheckpointModelMixin, RtpModule):
    supports_expert_parallel = True

    def __init__(self, config, loading):
        super().__init__()
        self.dense = ColumnParallelLinear(
            8, 8, quant_config=loading.quant_config, params_dtype=torch.bfloat16
        )
        self.ordinary = ColumnParallelLinear(8, 8, params_dtype=torch.bfloat16)
        self.block = ColumnParallelLinear(
            8,
            8,
            quant_config=QuantizationConfig("fp8_block_online"),
            params_dtype=torch.bfloat16,
        )
        parallel = types.SimpleNamespace(
            dp_size=1,
            dp_rank=0,
            world_size=loading.ep_size,
            local_world_size=loading.ep_size,
            pp_size=1,
        )
        self.experts = BaseMoEExperts(
            num_experts=4,
            top_k=1,
            hidden_size=8,
            moe_intermediate_size=8,
            tp_size=1,
            tp_rank=0,
            ep_size=loading.ep_size,
            ep_rank=loading.ep_rank,
            params_dtype=torch.bfloat16,
            model_config=config,
            parallelism_config=parallel,
            moe_config=None,
            quant_config=loading.quant_config,
            layer_idx=0,
            prefix="experts",
        )


class CpuPhaseComplete(Exception):
    pass


def source_weights():
    # A small maximum exercises the main CPU scale floor. Every expert and
    # projection has a distinct pattern; up/gate order cannot accidentally pass.
    base = (torch.arange(64).reshape(8, 8) - 32).float() / 65536
    values = {
        name + ".weight": base.to(torch.bfloat16)
        for name in ("dense", "ordinary", "block")
    }
    for expert in range(4):
        for i, name in enumerate(("gate_proj", "up_proj", "down_proj")):
            values[f"experts.{expert}.{name}.weight"] = (
                base * (expert + 1) + i / 65536
            ).to(torch.bfloat16)
    return values


class CpuFp8LoadTest(unittest.TestCase):
    def test_tp1_split_and_fused_ffn_keep_native_block_scales(self):
        from safetensors.torch import load_file
        from rtp_llm.models_py.fst_range_reader import iter_fst_range_tensors
        from rtp_llm.models_py.layers.groupwise_ffn import merged_ffn_linear

        width, k, tile = 96, 128, 128
        for fused in (False, True):
            names = ("",) if fused else ("gate_proj.", "up_proj.")
            scales = ([2., 5.],) if fused else ([2.], [5.])
            tensors = {}
            expected = []
            for prefix, factors in zip(names, scales):
                n = 2 * width if fused else width
                weight = (torch.arange(n * k).reshape(n, k) % 5).to(torch.float8_e4m3fn)
                scale = torch.tensor(factors).unsqueeze(1)
                tensors[prefix + "weight"] = weight
                tensors[prefix + "weight_scale_inv"] = scale
                expected.append(weight.float() * scale.repeat_interleave(tile, 0)[:n])
            with tempfile.TemporaryDirectory() as root:
                path = root + "/model.safetensors"
                save_file(tensors, path)
                for reader in checkpoint_readers("scratch", "fst"):
                    layer = merged_ffn_linear(input_size=k, output_size=2 * width,
                        tp_size=1, tp_rank=0, quant_config=QuantizationConfig("fp8_block"),
                        prefix="mlp.gate_up_proj", shard_names=["gate_proj", "up_proj"])
                    values = (load_file(path).items() if reader == "scratch"
                              else iter_fst_range_tensors([path]))
                    for key, value in values:
                        layer.load_weights({key: value})
                    layer.validate_weights_loaded()
                    matrix = layer.weight.float() * layer.weight_scale_inv.float().repeat_interleave(tile, 0)
                    reference = torch.cat(expected)
                    self.assertTrue(torch.equal(matrix.index_select(0, layer.output_rows), reference))
                    with mock.patch.object(layer.quant_method, "apply",
                            side_effect=lambda mod, x, bias: x @ matrix.T):
                        x = torch.ones(1, k)
                        self.assertTrue(torch.equal(layer(x), x @ reference.T))

    def test_dense_block_fp8_resident_replay(self):
        from rtp_llm.models_py import resident_checkpoint
        from rtp_llm.models_py.new_models.resident_decoder import ResidentDecoderOwner
        from rtp_llm.resident_weights import GLOBAL_SCOPE

        class DenseBlockDecoder(ResidentDecoderOwner, RtpModule):
            def __init__(self):
                super().__init__()
                self.proj = ColumnParallelLinear(
                    128,
                    128,
                    quant_config=QuantizationConfig("fp8_block"),
                    params_dtype=torch.bfloat16,
                    prefix="proj",
                )

        cold = DenseBlockDecoder()
        weight = (torch.arange(128 * 128).reshape(128, 128) % 7 + 1).to(
            torch.float8_e4m3fn
        )
        scale = torch.tensor([[2.5]], dtype=torch.float32)
        cold.proj.load_weights({"weight": weight, "weight_scale_inv": scale})
        cold.proj.validate_weights_loaded()
        with (
            mock.patch(
                "rtp_llm.models_py.quant_methods.fp8._select_fp8_runtime_backend",
                return_value="cuda_deep_gemm",
            ),
            mock.patch(
                "rtp_llm.models_py.quant_methods.fp8.is_deep_gemm_e8m0_used",
                return_value=False,
            ),
        ):
            cold.prepare_resident_weights()
        _ = cold.proj.weight_scale
        with self.assertRaises(AttributeError):
            _ = cold.proj.weight_scale_inv
        state = cold.resident_constructor_state()
        manager = mock.Mock()
        manager.init_scalar.side_effect = lambda scope, name, build: (
            "[]" if name == "native.consumed" else "{}"
        )
        resident_checkpoint.record(
            cold, manager, types.SimpleNamespace(value="scratch")
        )
        entries = [
            types.SimpleNamespace(scope=GLOBAL_SCOPE, name=name, tensor=value.clone())
            for name, value in cold._resident_bank.global_weights.items()
        ]
        self.assertEqual(
            {entry.name for entry in entries}, {"proj.weight", "proj.weight_scale"}
        )

        warm = DenseBlockDecoder()
        resident_checkpoint.restore(warm, manager, entries, "cpu", construction=state)
        _ = warm.proj.weight_scale
        with self.assertRaises(AttributeError):
            _ = warm.proj.weight_scale_inv
        warm.proj.validate_weights_loaded()
        for entry in entries:
            name = entry.name.split(".")[-1]
            self.assertEqual(
                warm.proj.get_parameter(name).data_ptr(), entry.tensor.data_ptr()
            )
        torch.testing.assert_close(warm.proj.weight_scale, scale)

    def test_tp1_nonaligned_block_fp8_gate_up_online_update(self):
        from rtp_llm.models_py.layers.groupwise_ffn import merged_ffn_linear
        from rtp_llm.models_py.new_weight_manager import NewLoaderWeightManager

        from rtp_llm.models_py.module_base import RtpModelMixin

        width, k, tile = 96, 128, 128

        class TinyGateUpModel(RtpModelMixin, RtpModule):
            supports_checkpoint_weight_updates = True

            def __init__(self):
                super().__init__()
                self.mlp = RtpModule()
                self.mlp.gate_up_proj = merged_ffn_linear(
                    input_size=k,
                    output_size=2 * width,
                    tp_size=1,
                    tp_rank=0,
                    quant_config=QuantizationConfig("fp8_block"),
                    prefix="mlp.gate_up_proj",
                    shard_names=["gate_proj", "up_proj"],
                )

            def runtime_weight_view(self):
                return {}

        model = TinyGateUpModel()
        gate_w = (torch.arange(width * k).reshape(width, k) % 5 + 1).to(
            torch.float8_e4m3fn
        )
        up_w = ((torch.arange(width * k).reshape(width, k) + 2) % 5 + 1).to(
            torch.float8_e4m3fn
        )
        model.load_weights(
            {
                "mlp.gate_proj.weight": gate_w,
                "mlp.gate_proj.weight_scale_inv": torch.tensor([[2.0]]),
                "mlp.up_proj.weight": up_w,
                "mlp.up_proj.weight_scale_inv": torch.tensor([[3.0]]),
            }
        )
        with (
            mock.patch(
                "rtp_llm.models_py.quant_methods.fp8._select_fp8_runtime_backend",
                return_value="cuda_deep_gemm",
            ),
            mock.patch(
                "rtp_llm.models_py.quant_methods.fp8.is_deep_gemm_e8m0_used",
                return_value=False,
            ),
        ):
            model.mlp.gate_up_proj.process_weights_after_loading()
            loader = types.SimpleNamespace(
                model_config=types.SimpleNamespace(num_layers=1),
                load_config=types.SimpleNamespace(compute_dtype=torch.bfloat16),
                _mapped_checkpoint_name=lambda m, name: name,
            )
            manager = NewLoaderWeightManager(model, loader)
            orig_rows_ptr = model.mlp.gate_up_proj.output_rows.data_ptr()

            # Update with fused gate_up_proj tensors (changes output_rows layout).
            fused_w = (torch.arange(2 * width * k).reshape(2 * width, k) % 4 + 1).to(
                torch.float8_e4m3fn
            )
            fused_s = torch.tensor([[4.0], [5.0]])
            manager.update_tensors(
                {
                    "mlp.gate_up_proj.weight": fused_w,
                    "mlp.gate_up_proj.weight_scale_inv": fused_s,
                }
            )
            self.assertEqual(
                model.mlp.gate_up_proj.output_rows.data_ptr(), orig_rows_ptr
            )
            torch.testing.assert_close(
                model.mlp.gate_up_proj.output_rows, torch.arange(2 * width)
            )
            matrix = (
                model.mlp.gate_up_proj.weight.float()
                * model.mlp.gate_up_proj.weight_scale.float().repeat_interleave(
                    tile, 0
                )
            )
            expected_fused = fused_w.float() * fused_s.repeat_interleave(tile, 0)[
                : 2 * width
            ]
            self.assertTrue(
                torch.equal(
                    matrix.index_select(0, model.mlp.gate_up_proj.output_rows),
                    expected_fused,
                )
            )

            # Update back to split gate_proj + up_proj tensors.
            manager.update_tensors(
                {
                    "mlp.gate_proj.weight": gate_w,
                    "mlp.gate_proj.weight_scale_inv": torch.tensor([[6.0]]),
                    "mlp.up_proj.weight": up_w,
                    "mlp.up_proj.weight_scale_inv": torch.tensor([[7.0]]),
                }
            )
            expected_rows = torch.cat(
                [torch.arange(width), torch.arange(tile, tile + width)]
            )
            torch.testing.assert_close(
                model.mlp.gate_up_proj.output_rows, expected_rows
            )
            matrix = (
                model.mlp.gate_up_proj.weight.float()
                * model.mlp.gate_up_proj.weight_scale.float().repeat_interleave(
                    tile, 0
                )
            )
            expected_split = torch.cat([gate_w.float() * 6.0, up_w.float() * 7.0])
            self.assertTrue(
                torch.equal(
                    matrix.index_select(0, model.mlp.gate_up_proj.output_rows),
                    expected_split,
                )
            )

    def test_custom_block_expert_resident_replay(self):
        from safetensors import safe_open

        from rtp_llm.config.quant_config import Fp8BlockWiseQuantConfig
        from rtp_llm.models_py import resident_checkpoint
        from rtp_llm.models_py.new_models.resident_decoder import ResidentDecoderOwner
        from rtp_llm.models_py.scratch_moe_tp import read_parts
        from rtp_llm.resident_weights import GLOBAL_SCOPE

        class Decoder(ResidentDecoderOwner, RtpModule):
            def __init__(self, tp, m, block):
                super().__init__()
                source = Fp8BlockWiseQuantConfig(group_size=block, is_quanted=True)
                cfg = types.SimpleNamespace(
                    num_layers=1,
                    activation_type="SiGLU",
                    quant_config=source,
                    eplb_config=None,
                    phy2log_path="",
                )
                self.experts = BaseMoEExperts(
                    num_experts=1,
                    top_k=1,
                    hidden_size=128,
                    moe_intermediate_size=m,
                    tp_size=tp,
                    tp_rank=tp - 1,
                    ep_size=1,
                    ep_rank=0,
                    params_dtype=torch.bfloat16,
                    model_config=cfg,
                    parallelism_config=types.SimpleNamespace(
                        dp_size=1,
                        dp_rank=0,
                        world_size=tp,
                        local_world_size=tp,
                        pp_size=1,
                    ),
                    moe_config=None,
                    quant_config=QuantizationConfig("fp8_block", source),
                    layer_idx=0,
                )

        # TP1 ends both source and destination tiles mid-projection. TP2 reads
        # only this rank's scale rows/columns through the scratch fast path.
        for tp, m, block in ((1, 160, 64), (2, 384, 64), (1, 160, 128)):
            with self.subTest(tp=tp, block=block), tempfile.TemporaryDirectory() as root:
                model = Decoder(tp, m, block)
                leaf = model.experts
                hf, expected = {}, {}
                for i, p in enumerate(leaf.PROJ_NAMES):
                    n, k = (128, m) if p == "down_proj" else (m, 128)
                    nr, nc = math.ceil(n / block), math.ceil(k / block)
                    scale = 2.0 ** ((torch.arange(nr * nc).reshape(nr, nc) % 4) + i)
                    hf[f"0.{p}.weight_scale_inv"] = scale
                    hf[f"0.{p}.weight"] = torch.ones(n, k).to(torch.float8_e4m3fn)
                    decoded = scale.repeat_interleave(block, 0).repeat_interleave(block, 1)
                    expected[p] = decoded[:n, :k].chunk(tp, int(p == "down_proj"))[-1]
                path = f"{root}/model.safetensors"
                save_file(hf, path)
                with safe_open(path, framework="pt", device="cpu") as file:
                    for key in file.keys():
                        parts = read_parts(leaf, key, key, file.get_slice(key))
                        self.assertEqual(parts is None, tp == 1)
                        leaf.load_weights(dict(parts or [(key, file.get_tensor(key))]))
                leaf.validate_weights_loaded()
                # Exercise the real transform on CPU; do not probe ROCm devices.
                with mock.patch(
                    "rtp_llm.models_py.quant_methods.fp8_moe._runtime_fp8_dtype",
                    return_value=torch.float8_e4m3fn,
                ):
                    leaf.quant_method.process_weights_after_loading(leaf)
                leaf._expert_layout_ready = True
                state = model.resident_constructor_state()
                manager = mock.Mock()
                manager.init_scalar.side_effect = lambda scope, name, build: (
                    "[]" if name == "native.consumed" else "{}"
                )
                resident_checkpoint.record(
                    model, manager, types.SimpleNamespace(value="scratch")
                )
                entries = [
                    types.SimpleNamespace(
                        scope=GLOBAL_SCOPE, name=name, tensor=value.clone()
                    )
                    for name, value in model._resident_bank.global_weights.items()
                ]
                self.assertEqual(
                    {entry.name for entry in entries},
                    {"experts." + n for n in ("w13", "w2", "w13_scale", "w2_scale")},
                )

                def check_layout(owner):
                    from rtp_llm.models_py.quant_methods.state import Fp8MoEState

                    state = owner._quant_state
                    self.assertIsNone(
                        state.source_grids
                        if issubclass(type(state), Fp8MoEState)
                        else None
                    )
                    owner.validate_weights_loaded()
                    for weight, scales, reference in (
                        (
                            owner.w13,
                            owner.w13_scale,
                            torch.cat((expected["up_proj"], expected["gate_proj"])),
                        ),
                        (owner.w2, owner.w2_scale, expected["down_proj"]),
                    ):
                        n, k = reference.shape
                        grid = scales[0].repeat_interleave(128, 0).repeat_interleave(
                            128, 1
                        )
                        torch.testing.assert_close(
                            weight[0].float() * grid[:n, :k], reference
                        )

                with self.subTest(worker="cold"):
                    check_layout(leaf)
                with self.subTest(worker="warm"):
                    warm = Decoder(tp, m, block)
                    resident_checkpoint.restore(
                        warm, manager, entries, "cpu", construction=state
                    )
                    warm_tensors = {
                        **warm.experts._parameters,
                        **warm.experts._buffers,
                    }
                    for entry in entries:
                        name = entry.name.split(".")[-1]
                        self.assertEqual(
                            warm_tensors[name].data_ptr(),
                            entry.tensor.data_ptr(),
                        )
                    check_layout(warm.experts)

    def test_online_moe_block_fnuz_preserves_extrema_and_scales(self):
        from rtp_llm.models_py.quant_methods import fp8_moe

        method = fp8_moe.Fp8MoEMethod(
            types.SimpleNamespace(
                quant_type="fp8_block_online",
                source_config=None,
                weight_block_size=[2, 2],
            )
        )
        weight = torch.tensor([[[448.0, -448.0], [0.0, 224.0]]])
        layer = types.SimpleNamespace(
            _FP8_BLOCK_SIZE=2,
            _quant_config=None,
            _quant_family="fp8_per_block_online",
            _quant_state=None,
            num_local_experts=1,
            w13=weight.clone(),
            w2=weight.clone() * 2,
            w13_scale=torch.empty(1, 1, 1),
            w2_scale=torch.empty(1, 1, 1),
        )
        with mock.patch.object(
            fp8_moe, "_runtime_fp8_dtype", return_value=torch.float8_e4m3fnuz
        ):
            method._online_per_block(layer)
            method._requant_per_block_if_needed(layer)
        for param, scale, expected in (
            (layer.w13, layer.w13_scale, weight),
            (layer.w2, layer.w2_scale, weight * 2),
        ):
            self.assertEqual(param.dtype, torch.float8_e4m3fnuz)
            torch.testing.assert_close(param.float() * scale, expected, rtol=0, atol=0)

    def test_fixed_main_bf16_vectors_exact_bytes_and_scale(self):
        # Captured with actual main f559bb4 quantize_weight_to_fp8 on CPU.
        # First vector covers the scale floor and signed zero; second covers a
        # BF16 midpoint where division differs from reciprocal multiplication.
        vectors = (
            (
                [
                    0,
                    32768,
                    14979,
                    47747,
                    14546,
                    47314,
                    14674,
                    47442,
                    12425,
                    45193,
                    12567,
                    45335,
                ],
                [0, 128, 118, 246, 91, 219, 99, 227, 0, 128, 0, 128],
                915556645,
            ),
            (
                [
                    0,
                    32768,
                    15821,
                    48589,
                    13773,
                    46541,
                    15173,
                    47941,
                    15396,
                    48164,
                    15693,
                    48461,
                ],
                [0, 128, 126, 254, 4, 132, 85, 213, 99, 227, 118, 246],
                963266853,
            ),
        )
        for source_bits, expected_bytes, scale_bits in vectors:
            weight = (
                torch.tensor(source_bits, dtype=torch.uint16)
                .view(torch.bfloat16)
                .reshape(3, 4)
            )
            for quantizer in (quantize_weight_per_tensor_cpu, reference_quantize):
                actual, scale = quantizer(weight)
                self.assertEqual(
                    actual.view(torch.uint8).flatten().tolist(), expected_bytes
                )
                self.assertEqual(scale.view(torch.int32).item(), scale_bits)

    def test_independent_reference_exact_bytes_and_scale(self):
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            for maximum in (0, 0.001, 0.1, 1):
                weight = (
                    torch.linspace(-maximum, maximum, 256).reshape(16, 16).to(dtype)
                )
                expected, scale = reference_quantize(weight)
                actual, actual_scale = quantize_weight_per_tensor_cpu(weight)
                torch.testing.assert_close(
                    actual.view(torch.uint8), expected.view(torch.uint8), rtol=0, atol=0
                )
                torch.testing.assert_close(actual_scale, scale, rtol=0, atol=0)

    def stage(self, method, force, rank=0):
        model = None

        def stop_before_runtime(loaded, device, *, defer_executor=False):
            nonlocal model
            self.assertFalse(defer_executor)
            model = loaded
            raise CpuPhaseComplete

        with tempfile.TemporaryDirectory() as directory:
            values = source_weights()
            save_file(
                {k: v for i, (k, v) in enumerate(values.items()) if i % 2 == 0},
                directory + "/one.safetensors",
            )
            save_file(
                {k: v for i, (k, v) in enumerate(values.items()) if i % 2 == 1},
                directory + "/two.safetensors",
            )
            cfg = types.SimpleNamespace(
                model_type="_tiny_cpu_fp8_stage",
                model_path=directory,
                activation_type="SiGLU",
                expert_num=4,
                moe_layer_index=[0],
                num_layers=1,
                quant_config=Fp8DynamicPerTensorQuantConfig(is_quanted=False),
                eplb_config=None,
                phy2log_path="",
                ptuning_path="",
                lora_infos={},
                is_mtp=False,
                moe_style=0,
            )
            loading = NewLoaderConfig(
                device="cpu",
                load_method=method,
                force_cpu_load_weights=force,
                ep_size=2,
                ep_rank=rank,
                compute_dtype=torch.bfloat16,
                quant_config=QuantizationConfig("fp8_online"),
            )
            loader = NewModelLoader(cfg, loading, model_path=directory)
            # Deliberately stop after real CPU reading/dispatch/conversion. No
            # pretend GPU backend, migration, or forward result is produced.
            with mock.patch.dict(
                MODEL_REGISTRY, {"_tiny_cpu_fp8_stage": Tiny}
            ), mock.patch.object(
                loader, "_validate_runtime_backends"
            ), mock.patch.object(
                loader, "_migrate_staged_modules", side_effect=stop_before_runtime
            ):
                with self.assertRaises(CpuPhaseComplete):
                    loader.load()
        return model, values

    def test_real_scratch_and_native_fst_cpu_stage_matches_main(self):
        for method in checkpoint_readers("scratch", "fastsafetensors"):
            for rank in (0, 1):
                with self.subTest(method=method, ep_rank=rank):
                    model, values = self.stage(method, True, rank)
                    expected, scale = reference_quantize(values["dense.weight"])
                    torch.testing.assert_close(
                        model.dense.weight.view(torch.uint8),
                        expected.view(torch.uint8),
                        rtol=0,
                        atol=0,
                    )
                    torch.testing.assert_close(
                        model.dense.weight_scale.reshape(()), scale, rtol=0, atol=0
                    )
                    for local, logical in enumerate(range(rank * 2, rank * 2 + 2)):
                        prefix = f"experts.{logical}."
                        upgate = torch.cat(
                            [
                                values[prefix + "up_proj.weight"],
                                values[prefix + "gate_proj.weight"],
                            ]
                        )
                        for weight_tensor, scale_tensor, source in (
                            (model.experts.w13, model.experts.w13_scale, upgate),
                            (
                                model.experts.w2,
                                model.experts.w2_scale,
                                values[prefix + "down_proj.weight"],
                            ),
                        ):
                            expected, scale = reference_quantize(source)
                            torch.testing.assert_close(
                                weight_tensor[local].view(torch.uint8),
                                expected.view(torch.uint8),
                                rtol=0,
                                atol=0,
                            )
                            torch.testing.assert_close(
                                scale_tensor[local],
                                scale,
                                rtol=0,
                                atol=0,
                            )
                    from rtp_llm.models_py.quant_methods.state import (
                        Fp8LinearState,
                        Fp8MoEState,
                    )

                    for leaf in (model.block, model.ordinary):
                        self.assertEqual(leaf.weight.dtype, torch.bfloat16)
                        self.assertFalse(
                            leaf._quant_state.cpu_weight_prepared
                            if issubclass(type(leaf._quant_state), Fp8LinearState)
                            else False
                        )

    def test_force_false_keeps_existing_online_device_quantization(self):
        from rtp_llm.models_py.quant_methods.state import Fp8LinearState, Fp8MoEState

        model, values = self.stage("scratch", False)
        self.assertEqual(model.dense.weight.dtype, torch.bfloat16)
        self.assertEqual(model.experts.w13.dtype, torch.bfloat16)
        self.assertFalse(
            model.dense._quant_state.cpu_weight_prepared
            if issubclass(type(model.dense._quant_state), Fp8LinearState)
            else False
        )
        self.assertFalse(
            model.experts._quant_state.cpu_weight_prepared
            if issubclass(type(model.experts._quant_state), Fp8MoEState)
            else False
        )

    def test_prepared_cpu_quantization_is_idempotent(self):
        model, _ = self.stage("scratch", True)
        for leaf in (model.dense, model.experts):
            pointers = {name: p.data_ptr() for name, p in leaf.named_parameters()}
            leaf.quant_method.prepare_weights_on_cpu(leaf)
            self.assertEqual(
                pointers, {name: p.data_ptr() for name, p in leaf.named_parameters()}
            )

    def test_prepared_weights_are_not_quantized_twice_at_runtime_transition(self):
        model, _ = self.stage("scratch", True)
        # Contract-only transition test, not a GPU execution result. The actual
        # method conversion runs; only native backend selection is isolated.
        with mock.patch(
            "rtp_llm.models_py.quant_methods.fp8._select_fp8_runtime_backend",
            return_value="cuda_scaled_mm",
        ), mock.patch(
            "rtp_llm.models_py.quant_methods.fp8._runtime_fp8_dtype",
            return_value=torch.float8_e4m3fn,
        ), mock.patch(
            "rtp_llm.models_py.quant_methods.fp8._resolve_per_tensor_quant",
            side_effect=AssertionError("must not requantize FP8"),
        ):
            for leaf in (model.dense, model.experts):
                before = {
                    name: p.detach().clone() for name, p in leaf.named_parameters()
                }
                leaf.quant_method.process_weights_after_loading(leaf)
                for name, param in leaf.named_parameters():
                    original = before[name]
                    if original.dtype == torch.float8_e4m3fn:
                        torch.testing.assert_close(
                            param.view(torch.uint8),
                            original.view(torch.uint8),
                            rtol=0,
                            atol=0,
                        )
                    else:
                        torch.testing.assert_close(param, original, rtol=0, atol=0)
                self.assertFalse(leaf._quant_state.cpu_weight_prepared)


class Review7034NonBlockingRegressionTest(unittest.TestCase):
    def test_ignored_layers_wrapper_only_does_not_disable_all_quantization(self):
        from rtp_llm.models_py.quant_methods.base import QuantizationConfig

        cfg = QuantizationConfig("fp8", ignored_layers=["model", "language_model"])
        self.assertFalse(cfg.is_layer_ignored("layers.0.self_attn.qkv_proj"))
        self.assertFalse(cfg.is_layer_ignored("lm_head"))

    def test_online_quant_merged_and_qkv_reject_checkpoint_weight_scale(self):
        from rtp_llm.models_py.layers.linear import (
            MergedColumnParallelLinear,
            QKVParallelLinear,
        )
        from rtp_llm.models_py.quant_methods.base import QuantizationConfig

        cfg = QuantizationConfig("fp8_online")
        merged = MergedColumnParallelLinear(
            input_size=16,
            output_size=32,
            tp_size=1,
            tp_rank=0,
            quant_config=cfg,
            prefix="layers.0.mlp.gate_up_proj",
            shard_names=["gate_proj", "up_proj"],
            params_dtype=torch.bfloat16,
        )
        with self.assertRaisesRegex(RuntimeError, "Online quantization"):
            merged.load_weights({"gate_proj.weight_scale": torch.tensor([1.0])})

        qkv = QKVParallelLinear(
            hidden_size=16,
            head_dim=8,
            num_heads=2,
            num_kv_heads=2,
            tp_size=1,
            tp_rank=0,
            quant_config=cfg,
            prefix="layers.0.self_attn.qkv_proj",
            params_dtype=torch.bfloat16,
        )
        with self.assertRaisesRegex(RuntimeError, "Online quantization"):
            qkv.load_weights({"q_proj.weight_scale": torch.tensor([1.0])})

    def test_fp8_moe_plane_requant_validates_scales_and_short_circuits(self):
        from rtp_llm.models_py.quant_methods.fp8_moe import (
            _requant_per_channel_to_runtime_fp8,
            _requant_per_tensor_to_runtime_fp8,
        )

        w = torch.zeros((2, 4, 4), dtype=torch.float8_e4m3fn)
        s_pt = torch.tensor([0.5, 1.5], dtype=torch.float32)
        s_pc = torch.ones((2, 4), dtype=torch.float32)
        with mock.patch(
            "rtp_llm.models_py.quant_methods.fp8_moe._runtime_fp8_dtype",
            return_value=torch.float8_e4m3fn,
        ):
            rw, rs = _requant_per_tensor_to_runtime_fp8(w, s_pt)
            self.assertEqual(rw.dtype, torch.float8_e4m3fn)
            torch.testing.assert_close(rs, s_pt)
            rw2, rs2 = _requant_per_channel_to_runtime_fp8(w, s_pc)
            self.assertEqual(rw2.dtype, torch.float8_e4m3fn)
            torch.testing.assert_close(rs2, s_pc)
            with self.assertRaises(ValueError):
                _requant_per_tensor_to_runtime_fp8(w, torch.tensor([1.0, 0.0]))
            with self.assertRaises(ValueError):
                _requant_per_channel_to_runtime_fp8(
                    w, torch.tensor([[1.0, float("nan"), 1.0, 1.0], [1.0, 1.0, 1.0, 1.0]])
                )

    def test_deepseek_direct_q_and_padded_kv_b(self):
        from rtp_llm.models_py.new_models.deepseek_v3.attention import (
            DeepSeekV32MlaAttention,
        )
        from rtp_llm.models_py.quant_methods.base import QuantizationConfig
        from rtp_llm.models_py.quant_methods.fp8 import Fp8BlockLinearMethod

        block_cfg = QuantizationConfig("fp8_block")
        attn = DeepSeekV32MlaAttention(
            hidden_size=128,
            num_heads=2,
            q_lora_rank=0,
            kv_lora_rank=128,
            nope_head_dim=64,
            rope_head_dim=64,
            v_head_dim=64,
            layer_idx=0,
            quant_config=block_cfg,
            params_dtype=torch.bfloat16,
        )
        self.assertIsInstance(attn.q_a_proj.quant_method, Fp8BlockLinearMethod)
        attn._fused_qkv_a_w = torch.zeros((384, 128), dtype=torch.bfloat16)
        attn._kc_w = torch.zeros((2, 64, 128), dtype=torch.bfloat16)
        attn._vc_w = torch.zeros((2, 128, 64), dtype=torch.bfloat16)
        from rtp_llm.models_py.quant_methods.state import (
            Fp8LinearState,
            ensure_linear_quant_state,
        )

        ensure_linear_quant_state(
            attn.kv_b_proj, Fp8LinearState
        ).logical_output_size = attn.kv_b_proj.weight.shape[0] - 8
        weights = attn._build_mla_kernel_weights()
        try:
            kv_b_projection = weights.kv_b_projection
        except AttributeError:
            kv_b_projection = None
        self.assertIs(kv_b_projection, attn.kv_b_proj)

    def test_resident_checkpoint_root_prefix(self):
        from rtp_llm.models_py.module_base import ResidentParameterBinderMixin, RtpModule
        from rtp_llm.models_py.resident_checkpoint import _Bank

        class RootOwner(ResidentParameterBinderMixin, RtpModule):
            def __init__(self):
                super().__init__()
                self.seen_prefix = None

            def bind_resident_parameters(self, global_weights, prefix):
                self.seen_prefix = prefix

        owner = RootOwner()
        _Bank({}).bind_executors(owner)
        self.assertEqual(owner.seen_prefix, "")


class Review7045BlockingRegressionTest(unittest.TestCase):
    def test_dsv4_and_v41_rope_scaling_with_default_style_enables_yarn(self):
        from types import SimpleNamespace

        from rtp_llm.models_py.model_desc.deepseek_v41_base_model import (
            _args_from_model_config as build_v41_args,
        )
        from rtp_llm.models_py.model_desc.deepseek_v4_model import (
            _args_from_model_config as build_v4_args,
        )
        from rtp_llm.ops import KvCacheDataType, RopeStyle

        def make_cfg(style, max_pos=4096, scale=40.0):
            rope = SimpleNamespace(
                style=style,
                base=10000.0,
                scale=scale,
                factor1=1,
                factor2=32,
                max_pos=max_pos,
            )
            attn = SimpleNamespace(
                rope_config=rope,
                kv_cache_dtype=KvCacheDataType.BASE,
                head_num=16,
                q_lora_rank=1536,
                size_per_head=128,
                rope_head_dim=64,
                o_groups=1,
                o_lora_rank=0,
                sliding_window=4096,
                kernel_tokens_per_block=64,
                layer_compress_ratios=[1],
                compress_rope_theta=10000.0,
                indexer_head_num=4,
                indexer_head_dim=64,
                indexer_topk=64,
            )
            return SimpleNamespace(
                attn_config=attn,
                vocab_size=1024,
                hidden_size=512,
                num_layers=1,
                inter_size=1024,
                moe_inter_size=512,
                expert_num=8,
                eplb_config=SimpleNamespace(phy_exp_num=lambda n: n),
                n_shared_experts=2,
                moe_k=2,
                scoring_func=1,
                routed_scaling_factor=1.0,
                swiglu_limit=7.0,
                num_hash_layers=0,
                hc_mult=1,
                hc_sinkhorn_iters=1,
                hc_eps=1e-6,
                layernorm_eps=1e-6,
                max_seq_len=4096,
                moe_prefill_max_tokens_per_rank=4096,
            )

        for name, builder in (("v4", build_v4_args), ("v41", build_v41_args)):
            with self.subTest(builder=name):
                # _from_hf leaves style=RopeStyle.No while populating max_pos/scale.
                args = builder(make_cfg(RopeStyle.No, max_pos=4096, scale=40.0))
                self.assertEqual(args.original_seq_len, 4096)
                self.assertEqual(args.rope_factor, 40.0)
                args_plain = builder(make_cfg(RopeStyle.Base, max_pos=0, scale=40.0))
                self.assertEqual(args_plain.original_seq_len, 0)
                self.assertEqual(args_plain.rope_factor, 1.0)
                with self.assertRaisesRegex(ValueError, "RopeStyle"):
                    builder(make_cfg(RopeStyle.DynamicNTK, max_pos=4096, scale=2.0))

    def test_pre_write_rejections_leave_live_weights_unchanged(self):
        from types import SimpleNamespace

        from rtp_llm.models_py.module_base import RtpModelMixin
        from rtp_llm.models_py.new_weight_manager import NewLoaderWeightManager

        class TinyModel(RtpModelMixin, torch.nn.Module):
            supports_checkpoint_weight_updates = True

            def __init__(self):
                super().__init__()
                self.w = torch.nn.Parameter(torch.zeros(2, 2), requires_grad=False)

            def runtime_weight_view(self):
                return {"w": self.w}

        loader = SimpleNamespace(
            model_config=SimpleNamespace(num_layers=1),
            _mapped_checkpoint_name=lambda model, name: name,
        )
        # 1) Resident mode rejects online updates before writing live weights.
        resident_model = TinyModel()
        resident_mgr = NewLoaderWeightManager(
            resident_model, loader, resident_weights_enabled=True
        )
        self.assertTrue(resident_mgr._full_model_contract)
        with self.assertRaisesRegex(RuntimeError, "resident weights"):
            resident_mgr.update({"name": "w", "method": "shm", "desc": "x"})
        torch.testing.assert_close(resident_model.w, torch.zeros(2, 2))

        # 2) Unsupported transport & empty field rejections fail pre-write.
        live_model = TinyModel()
        live_mgr = NewLoaderWeightManager(live_model, loader)
        self.assertTrue(live_mgr._full_model_contract)
        for bad_req in (
            {"name": "", "method": "shm", "desc": "x"},
            {"name": "w", "method": "adam_optimizer", "desc": "x"},
        ):
            with self.assertRaises(ValueError):
                live_mgr.update(bad_req)
        torch.testing.assert_close(live_model.w, torch.zeros(2, 2))


if __name__ == "__main__":
    unittest.main()
