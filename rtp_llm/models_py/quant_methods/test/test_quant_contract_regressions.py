"""Pure-CPU regression tests for quantization P0/P1 fixes and _quant_state contracts."""

import importlib
import importlib.util
import json
import sys
import types
import unittest
from unittest import mock

import torch

from rtp_llm.config.quant_config import (
    AWQConfig,
    Fp8BlockWiseQuantConfig,
    GPTQConfig,
    ModelOptFp4Config,
    MXFp4QuarkQuantConfig,
)
from rtp_llm.models_py.kernels.cuda import fp8_quant
from rtp_llm.models_py.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from rtp_llm.models_py.layers.moe_experts import BaseMoEExperts
from rtp_llm.models_py.quant_methods import fp4, fp4_moe, fp8, groupwise_runtime
from rtp_llm.models_py.quant_methods.base import QuantizationConfig
from rtp_llm.models_py.quant_methods.groupwise_checkpoint import (
    GroupwiseCheckpointLayout,
)
from rtp_llm.models_py.quant_methods.state import (
    Fp8LinearState,
    Fp8MoEState,
    GroupwiseLinearState,
    GroupwiseMoEState,
    ensure_linear_quant_state,
    ensure_moe_quant_state,
)
from rtp_llm.models_py.quant_methods.test.groupwise_runtime_test import (
    checkpoint as groupwise_checkpoint,
)
from rtp_llm.models_py.quant_methods.w4a8_utils import quantize_weight_to_int4b


_FP4_E2M1_LUT = torch.tensor(
    [
        0.0,
        0.5,
        1.0,
        1.5,
        2.0,
        3.0,
        4.0,
        6.0,
        -0.0,
        -0.5,
        -1.0,
        -1.5,
        -2.0,
        -3.0,
        -4.0,
        -6.0,
    ],
    dtype=torch.float32,
)


def _dequant_nvfp4(
    packed_weight: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_scale_2: torch.Tensor,
) -> torch.Tensor:
    low = (packed_weight & 0x0F).to(torch.long)
    high = ((packed_weight >> 4) & 0x0F).to(torch.long)
    codes = torch.stack((low, high), dim=-1).reshape(
        packed_weight.shape[0], packed_weight.shape[1] * 2
    )
    vals = _FP4_E2M1_LUT[codes]
    scales = weight_scale.float().repeat_interleave(16, dim=-1)
    return vals * scales * weight_scale_2.float()


def _pack_ue8m0_cpu(scale: torch.Tensor, mn: int) -> torch.Tensor:
    exponents = (scale.view(torch.int32) >> 23).to(torch.int64)
    exponents = exponents.repeat_interleave(128, dim=0)[:mn]
    exponents = torch.nn.functional.pad(exponents, (0, (-exponents.shape[1]) % 4))
    parts = exponents.reshape(mn, -1, 4)
    packed = sum(parts[..., i] << (8 * i) for i in range(4)).to(torch.int32)
    aligned_mn = (mn + 3) // 4 * 4
    k_packed = packed.shape[1]
    storage = torch.zeros((k_packed, aligned_mn), dtype=torch.int32)
    storage[:, :mn].copy_(packed.T)
    return storage.T[:mn, :]


def _make_moe_model_config(
    *,
    quant_config=None,
    num_experts: int = 2,
    hidden_size: int = 64,
    moe_inter_size: int = 64,
    eplb_config=None,
):
    return types.SimpleNamespace(
        model_type="qwen3_moe",
        activation_type="SiGLU",
        quant_config=quant_config,
        phy2log_path="",
        ptuning_path="",
        is_mtp=False,
        lora_infos={},
        expert_num=num_experts,
        moe_style=0,
        moe_layer_index=[],
        num_layers=1,
        hidden_size=hidden_size,
        moe_inter_size=moe_inter_size,
        eplb_config=eplb_config,
    )


class _CaptureFp4Executor:
    def __init__(self, **weights):
        self.weights = weights


def _fake_fp4_validate(method, device):
    method._backend = "cutlass"
    method._executor_type = _CaptureFp4Executor


class QuantContractRegressionsTest(unittest.TestCase):
    def test_p0_6_mxfp4_quark_moe_with_none_parallelism_config(self):
        source = MXFp4QuarkQuantConfig(is_quanted=True, group_size=32)
        quant = QuantizationConfig("mxfp4_quark", source_config=source)
        layer = BaseMoEExperts(
            num_experts=2,
            top_k=1,
            hidden_size=64,
            moe_intermediate_size=64,
            tp_size=1,
            tp_rank=0,
            ep_size=1,
            ep_rank=0,
            params_dtype=torch.bfloat16,
            model_config=_make_moe_model_config(quant_config=source),
            parallelism_config=None,
            moe_config=None,
            quant_config=quant,
            layer_idx=0,
            prefix="experts",
        )
        self.assertEqual(layer.quant_method._runtime_topology, (1, 1))
        self.assertEqual(tuple(layer.w13.shape), (2, 128, 32))
        self.assertEqual(tuple(layer.w13_scale.shape), (2, 128, 2))

    def test_p0_9_merged_and_qkv_reprocess_when_runtime_layout_not_ready(self):
        layers = [
            MergedColumnParallelLinear(
                input_size=16,
                output_size=32,
                shard_names=["gate_proj", "up_proj"],
                prefix="mlp.gate_up_proj",
                params_dtype=torch.bfloat16,
            ),
            QKVParallelLinear(
                hidden_size=16,
                num_heads=2,
                num_kv_heads=2,
                head_dim=8,
                prefix="attn.qkv_proj",
                params_dtype=torch.bfloat16,
            ),
        ]
        for layer in layers:
            with self.subTest(layer=type(layer).__name__):
                layout_ready = [True]
                method_calls = []
                before_calls = []
                orig_before = layer._before_quant_postprocess

                def tracked_before():
                    before_calls.append(1)
                    orig_before()

                def tracked_postprocess(target):
                    method_calls.append(target)

                with mock.patch.object(
                    layer, "_before_quant_postprocess", side_effect=tracked_before
                ), mock.patch.object(
                    layer.quant_method,
                    "process_weights_after_loading",
                    side_effect=tracked_postprocess,
                ), mock.patch.object(
                    layer.quant_method,
                    "runtime_layout_is_ready",
                    side_effect=lambda _layer: layout_ready[0],
                ):
                    layer.process_weights_after_loading()
                    self.assertEqual(len(method_calls), 1)
                    self.assertEqual(len(before_calls), 1)
                    self.assertTrue(layer._post_load_done)

                    # Ready layout remains idempotent.
                    layer.process_weights_after_loading()
                    self.assertEqual(len(method_calls), 1)
                    self.assertEqual(len(before_calls), 1)

                    # After CPU staging -> device migration, runtime_layout_is_ready
                    # becomes False and must re-run quant_method postprocess.
                    layout_ready[0] = False
                    layer.process_weights_after_loading()
                    self.assertEqual(len(method_calls), 2)
                    self.assertEqual(len(before_calls), 1)

    def test_p0_10_eplb_dynamic_routing_spreads_top1_hot_expert_across_replicas(self):
        num_tokens = 16
        base_row = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7], dtype=torch.int64)
        topk_ids = base_row.unsqueeze(0).expand(num_tokens, 8).contiguous()

        for replica_count in (2, 4):
            with self.subTest(replica_count=replica_count):
                redundant = replica_count - 1
                eplb_cfg = types.SimpleNamespace(
                    enable_eplb=lambda: True,
                    eplb_mode="EPLB",
                    redundant_expert=redundant,
                    phy_exp_num=lambda n, r=redundant: n + r,
                )
                layer = BaseMoEExperts(
                    num_experts=8,
                    top_k=8,
                    hidden_size=16,
                    moe_intermediate_size=16,
                    tp_size=1,
                    tp_rank=0,
                    ep_size=1,
                    ep_rank=0,
                    params_dtype=torch.bfloat16,
                    model_config=_make_moe_model_config(
                        num_experts=8,
                        hidden_size=16,
                        moe_inter_size=16,
                        eplb_config=eplb_cfg,
                    ),
                    parallelism_config=None,
                    moe_config=None,
                    quant_config=None,
                    layer_idx=0,
                    prefix="experts",
                )
                counts = torch.ones(8, dtype=torch.int32)
                counts[0] = replica_count
                expected_replicas = [0] + list(range(8, 8 + redundant))
                log2phy = torch.zeros((8, replica_count), dtype=torch.int32)
                for slot, phy_id in enumerate(expected_replicas):
                    log2phy[0, slot] = phy_id
                for logical in range(1, 8):
                    log2phy[logical, 0] = logical
                layer._dynamic_eplb_enabled = True
                layer._eplb_logic_expert_cnt = counts
                layer._eplb_log2phy = log2phy
                layer._eplb_active.fill_(True)

                physical = layer._map_logical_to_physical(topk_ids)
                top1_physical = physical[:, 0]
                for phy_id in expected_replicas:
                    hits = int((top1_physical == phy_id).sum().item())
                    self.assertEqual(hits, num_tokens // replica_count)

    def test_p0_11_nvfp4_dense_rescale_unequal_weight_scale_2(self):
        quant = QuantizationConfig("modelopt_fp4")

        # QKV with unequal weight_scale_2 (powers of 2 -> exact FP8 rescaling)
        qkv = QKVParallelLinear(
            hidden_size=32,
            num_heads=4,
            num_kv_heads=2,
            head_dim=8,
            tp_size=1,
            tp_rank=0,
            quant_config=quant,
            params_dtype=torch.bfloat16,
            prefix="attn.qkv_proj",
        )
        qkv_specs = [
            ("q_proj", 32, 0.25, 8.0),
            ("k_proj", 16, 0.5, 4.0),
            ("v_proj", 16, 1.0, 2.0),
        ]
        ref_parts = []
        payload = {}
        for idx, (proj, rows, s2, s1) in enumerate(qkv_specs):
            w = ((torch.arange(rows * 16) + idx * 5) % 256).to(torch.uint8).reshape(rows, 16)
            ws = torch.full((rows, 2), s1, dtype=torch.float8_e4m3fn)
            ws2 = torch.tensor(s2, dtype=torch.float32)
            payload[f"{proj}.weight"] = w
            payload[f"{proj}.weight_scale"] = ws
            payload[f"{proj}.weight_scale_2"] = ws2
            payload[f"{proj}.input_scale"] = torch.tensor(1.0, dtype=torch.float32)
            ref_parts.append(_dequant_nvfp4(w, ws, ws2))
        qkv.load_weights(payload)
        with mock.patch.object(
            fp4.ModelOptFp4LinearMethod, "validate_runtime_device", _fake_fp4_validate
        ), mock.patch.object(fp4, "swizzle_nvfp4_scales", side_effect=lambda s: s):
            qkv.process_weights_after_loading()
        self.assertEqual(qkv.weight_scale_2.item(), 1.0)
        torch.testing.assert_close(
            _dequant_nvfp4(qkv.weight, qkv.weight_scale, qkv.weight_scale_2),
            torch.cat(ref_parts, dim=0),
            rtol=0,
            atol=0,
        )

        # Merged (gate/up) with unequal weight_scale_2
        merged = MergedColumnParallelLinear(
            input_size=32,
            output_size=64,
            shard_names=["gate_proj", "up_proj"],
            tp_size=1,
            tp_rank=0,
            quant_config=quant,
            params_dtype=torch.bfloat16,
            prefix="mlp.gate_up_proj",
        )
        merged_specs = [("gate_proj", 32, 0.5, 4.0), ("up_proj", 32, 2.0, 2.0)]
        merged_refs = []
        merged_payload = {}
        for idx, (proj, rows, s2, s1) in enumerate(merged_specs):
            w = ((torch.arange(rows * 16) + idx * 11) % 256).to(torch.uint8).reshape(rows, 16)
            ws = torch.full((rows, 2), s1, dtype=torch.float8_e4m3fn)
            ws2 = torch.tensor(s2, dtype=torch.float32)
            merged_payload[f"{proj}.weight"] = w
            merged_payload[f"{proj}.weight_scale"] = ws
            merged_payload[f"{proj}.weight_scale_2"] = ws2
            merged_payload[f"{proj}.input_scale"] = torch.tensor(1.0, dtype=torch.float32)
            merged_refs.append(_dequant_nvfp4(w, ws, ws2))
        merged.load_weights(merged_payload)
        with mock.patch.object(
            fp4.ModelOptFp4LinearMethod, "validate_runtime_device", _fake_fp4_validate
        ), mock.patch.object(fp4, "swizzle_nvfp4_scales", side_effect=lambda s: s):
            merged.process_weights_after_loading()
        self.assertEqual(merged.weight_scale_2.item(), 2.0)
        torch.testing.assert_close(
            _dequant_nvfp4(merged.weight, merged.weight_scale, merged.weight_scale_2),
            torch.cat(merged_refs, dim=0),
            rtol=0,
            atol=0,
        )

        # Extreme ratio underflowing all non-zero FP8 scales must raise ValueError
        underflow = MergedColumnParallelLinear(
            input_size=32,
            output_size=64,
            shard_names=["gate_proj", "up_proj"],
            tp_size=1,
            tp_rank=0,
            quant_config=quant,
            params_dtype=torch.bfloat16,
            prefix="mlp.underflow",
        )
        for proj, s2 in (("gate_proj", 1e-10), ("up_proj", 1.0)):
            underflow.load_weights(
                {
                    f"{proj}.weight": torch.zeros((32, 16), dtype=torch.uint8),
                    f"{proj}.weight_scale": torch.full(
                        (32, 2), 0.25, dtype=torch.float8_e4m3fn
                    ),
                    f"{proj}.weight_scale_2": torch.tensor(s2, dtype=torch.float32),
                    f"{proj}.input_scale": torch.tensor(1.0, dtype=torch.float32),
                }
            )
        with mock.patch.object(
            fp4.ModelOptFp4LinearMethod, "validate_runtime_device", _fake_fp4_validate
        ), mock.patch.object(fp4, "swizzle_nvfp4_scales", side_effect=lambda s: s):
            with self.assertRaisesRegex(ValueError, "underflowed"):
                underflow.process_weights_after_loading()

    def test_p0_11_nvfp4_moe_rescale_unequal_weight_scale_2_both_directions(self):
        source = ModelOptFp4Config(bits=4, group_size=16, is_quanted=True)
        quant = QuantizationConfig("modelopt_fp4", source_config=source)
        layer = BaseMoEExperts(
            num_experts=2,
            top_k=1,
            hidden_size=32,
            moe_intermediate_size=16,
            tp_size=1,
            tp_rank=0,
            ep_size=1,
            ep_rank=0,
            params_dtype=torch.bfloat16,
            model_config=_make_moe_model_config(
                quant_config=source, num_experts=2, hidden_size=32, moe_inter_size=16
            ),
            parallelism_config=None,
            moe_config=types.SimpleNamespace(fp4_moe_op="cutedsl", moe_strategy="auto"),
            quant_config=quant,
            layer_idx=0,
            prefix="experts",
        )
        # Expert 0 has gate_s2 < up_s2; expert 1 has up_s2 < gate_s2.
        # This verifies neither gate nor up offset in w13 is inverted.
        expert_scales = [
            {"gate_proj": (0.25, 8.0), "up_proj": (1.0, 2.0), "down_proj": (0.5, 4.0)},
            {"gate_proj": (2.0, 2.0), "up_proj": (0.5, 8.0), "down_proj": (1.0, 4.0)},
        ]
        ref_gate = []
        ref_up = []
        weights = {}
        for expert in range(2):
            for proj, (s2, s1) in expert_scales[expert].items():
                rows, cols = (32, 16) if proj == "down_proj" else (16, 32)
                w = (
                    (torch.arange(rows * (cols // 2)) + expert * 13 + len(proj)) % 256
                ).to(torch.uint8).reshape(rows, cols // 2)
                ws = torch.full((rows, cols // 16), s1, dtype=torch.float8_e4m3fn)
                ws2 = torch.tensor(s2, dtype=torch.float32)
                weights[f"{expert}.{proj}.weight"] = w
                weights[f"{expert}.{proj}.weight_scale"] = ws
                weights[f"{expert}.{proj}.weight_scale_2"] = ws2
                weights[f"{expert}.{proj}.input_scale"] = torch.tensor(1.0)
                if proj == "gate_proj":
                    ref_gate.append(_dequant_nvfp4(w, ws, ws2))
                elif proj == "up_proj":
                    ref_up.append(_dequant_nvfp4(w, ws, ws2))
        layer.load_weights(weights)
        with mock.patch.object(
            fp4_moe, "swizzle_nvfp4_scales", side_effect=lambda s: s
        ):
            layer.quant_method.process_weights_after_loading(layer)
        torch.testing.assert_close(layer.w13_scale_2, torch.tensor([1.0, 2.0]))
        for expert in range(2):
            # CuteDSL postprocess flips [up | gate] to [gate | up].
            expected = torch.cat((ref_gate[expert], ref_up[expert]), dim=0)
            actual = _dequant_nvfp4(
                layer.w13[expert], layer.w13_scale[expert], layer.w13_scale_2[expert]
            )
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

        # MoE underflow guard
        bad_layer = BaseMoEExperts(
            num_experts=1,
            top_k=1,
            hidden_size=32,
            moe_intermediate_size=16,
            tp_size=1,
            tp_rank=0,
            ep_size=1,
            ep_rank=0,
            params_dtype=torch.bfloat16,
            model_config=_make_moe_model_config(
                quant_config=source, num_experts=1, hidden_size=32, moe_inter_size=16
            ),
            parallelism_config=None,
            moe_config=types.SimpleNamespace(fp4_moe_op="cutedsl", moe_strategy="auto"),
            quant_config=quant,
            layer_idx=0,
            prefix="experts_bad",
        )
        bad_weights = {}
        for proj, s2 in (("gate_proj", 1e-10), ("up_proj", 1.0), ("down_proj", 1.0)):
            rows, cols = (32, 16) if proj == "down_proj" else (16, 32)
            bad_weights[f"0.{proj}.weight"] = torch.zeros(
                (rows, cols // 2), dtype=torch.uint8
            )
            bad_weights[f"0.{proj}.weight_scale"] = torch.full(
                (rows, cols // 16), 0.25, dtype=torch.float8_e4m3fn
            )
            bad_weights[f"0.{proj}.weight_scale_2"] = torch.tensor(s2, dtype=torch.float32)
            bad_weights[f"0.{proj}.input_scale"] = torch.tensor(1.0)
        bad_layer.load_weights(bad_weights)
        with mock.patch.object(
            fp4_moe, "swizzle_nvfp4_scales", side_effect=lambda s: s
        ):
            with self.assertRaisesRegex(ValueError, "underflowed"):
                bad_layer.quant_method.process_weights_after_loading(bad_layer)

    def test_p0_12_smooth_omni_cpu_forward_and_padding_cache(self):
        for method in ("smooth_quant", "omni_quant"):
            with self.subTest(method=method):
                layer = RowParallelLinear(
                    12,
                    10,
                    quant_config=QuantizationConfig(method),
                    prefix="self_attn.o_proj",
                    params_dtype=torch.float16,
                )
                w = (torch.arange(120).reshape(12, 10) % 23 - 11).to(torch.int8)
                s = torch.linspace(0.12, 0.28, 10)
                smooth = torch.linspace(0.5, 1.75, 12)
                tensors = {"qweight": w, "scales": s, "smoother": smooth}
                if method == "omni_quant":
                    tensors["shift"] = torch.linspace(-0.75, 0.25, 12)
                    tensors["bias"] = torch.arange(10, dtype=torch.float16)
                layer.load_weights(tensors)
                layer.process_weights_after_loading()
                self.assertIsNone(layer.quant_method._padded_weight)

                for tokens in (1, 5):
                    x = (torch.arange(tokens * 12).reshape(tokens, 12).half() / 13) - 1
                    z = x / smooth.half()
                    if method == "omni_quant":
                        z = z + tensors["shift"].half()
                    rows_ref = []
                    for row in z:
                        peak = row.abs().max().float().clamp_min(1e-6)
                        q = (row.float() * (127.0 / peak)).round().clamp(-128, 127).int()
                        acc = q @ w.int()
                        rows_ref.append((acc.float() * (peak / 127.0) * s).half())
                    expected = torch.stack(rows_ref)
                    if method == "omni_quant":
                        expected = expected + tensors["bias"]
                    actual = layer(x)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_p0_13_w4a8_quantize_matches_legacy_scale_parity(self):
        fake_gemm = types.SimpleNamespace(
            unified_encode_int4b=lambda t: t,
            reorder_tensor=lambda t: t,
            pack_scale_fp8=lambda t: t,
        )
        fake_pkg = types.SimpleNamespace(w4a8_group_gemm=fake_gemm)
        # amax = 7 * 0.179 = 1.253 -> raw scale = 0.179, fp8 scale = 0.171875.
        # Legacy LoadW4a8Int4PerChannelQuantWeight divides by the pre-FP8 scale:
        # round(0.61 / 0.179) = 3 (vs 4 if rounded with fp8 scale 0.171875).
        weight = torch.zeros((2, 16), dtype=torch.float32)
        weight[0, 0] = 0.61
        weight[0, 1] = 1.253
        weight[0, 2] = -0.61
        with mock.patch.dict(
            sys.modules,
            {
                "rtp_kernel": fake_pkg,
                "rtp_kernel.w4a8_group_gemm": fake_gemm,
            },
        ):
            packed_int4, packed_scale = quantize_weight_to_int4b(weight, group_size=16)
        raw_bytes = packed_int4.to(torch.uint8)
        lo = (raw_bytes & 0x0F).to(torch.int8)
        hi = ((raw_bytes >> 4) & 0x0F).to(torch.int8)
        lo = torch.where(lo >= 8, lo - 16, lo)
        hi = torch.where(hi >= 8, hi - 16, hi)
        unpacked = torch.stack((lo, hi), dim=-1).reshape(2, 16)

        raw_scale = (weight[0:1].abs().amax(dim=-1, keepdim=True) / 7.0).clamp(
            min=1e-12, max=torch.finfo(torch.float8_e4m3fn).max / 8.0
        )
        expected_row0 = (
            torch.round(weight[0:1] / raw_scale).clamp(-8, 7).to(torch.int8)
        )
        expected_fp8_scale = raw_scale.to(torch.float8_e4m3fn)
        self.assertEqual(int(unpacked[0, 0].item()), 3)
        self.assertEqual(int(unpacked[0, 2].item()), -3)
        torch.testing.assert_close(unpacked[0:1], expected_row0, rtol=0, atol=0)
        torch.testing.assert_close(
            packed_scale[:, 0:1].t().float(), expected_fp8_scale.float(), rtol=0, atol=0
        )
        # All-zero group must stay zero without NaN.
        torch.testing.assert_close(
            unpacked[1], torch.zeros(16, dtype=torch.int8), rtol=0, atol=0
        )

    def test_p1_6_linear_online_fp8_rejects_scale_qkv_dup_and_row_scale_tp2(self):
        online_cfg = QuantizationConfig("fp8_online")
        col = ColumnParallelLinear(
            16, 16, quant_config=online_cfg, prefix="col", params_dtype=torch.bfloat16
        )
        row = RowParallelLinear(
            16, 16, quant_config=online_cfg, prefix="row", params_dtype=torch.bfloat16
        )
        merged = MergedColumnParallelLinear(
            16,
            32,
            shard_names=["gate_proj", "up_proj"],
            quant_config=online_cfg,
            prefix="merged",
            params_dtype=torch.bfloat16,
        )
        qkv = QKVParallelLinear(
            hidden_size=16,
            num_heads=2,
            num_kv_heads=2,
            head_dim=8,
            quant_config=online_cfg,
            prefix="qkv",
            params_dtype=torch.bfloat16,
        )
        for layer, key in (
            (col, "weight_scale"),
            (row, "weight_scale"),
            (merged, "weight_scale"),
            (merged, "gate_proj.weight_scale"),
            (qkv, "weight_scale"),
            (qkv, "q_proj.weight_scale"),
        ):
            with self.subTest(layer=layer.prefix, key=key):
                with self.assertRaisesRegex(RuntimeError, "Online quantization"):
                    layer.load_weights({key: torch.tensor([1.0])})

        # QKV fused duplicate check must fail before mutating original buffer.
        qkv_dup = QKVParallelLinear(
            hidden_size=16,
            num_heads=4,
            num_kv_heads=2,
            head_dim=4,
            tp_size=1,
            tp_rank=0,
            prefix="qkv_dup",
            params_dtype=torch.bfloat16,
        )
        original = torch.ones((32, 16), dtype=torch.bfloat16)
        qkv_dup.load_weights({"weight": original})
        with self.assertRaisesRegex(RuntimeError, "Duplicate"):
            qkv_dup.load_weights({"weight": torch.full((32, 16), 9.0, dtype=torch.bfloat16)})
        torch.testing.assert_close(qkv_dup.weight, original, rtol=0, atol=0)

        # [1, N] per-channel scale splits correctly across TP=2.
        pc_cfg = QuantizationConfig("fp8_per_channel")
        for rank in (0, 1):
            col_tp = ColumnParallelLinear(
                16,
                16,
                tp_size=2,
                tp_rank=rank,
                quant_config=pc_cfg,
                prefix="col_tp",
                params_dtype=torch.bfloat16,
            )
            full_col_scale = torch.arange(1, 17, dtype=torch.float32).unsqueeze(0)
            col_tp.load_weights({"weight_scale": full_col_scale})
            torch.testing.assert_close(
                col_tp.weight_scale.reshape(-1),
                full_col_scale.squeeze(0).chunk(2)[rank],
                rtol=0,
                atol=0,
            )

            merged_tp = MergedColumnParallelLinear(
                16,
                16,
                shard_names=["gate_proj", "up_proj"],
                tp_size=2,
                tp_rank=rank,
                quant_config=pc_cfg,
                prefix="merged_tp",
                params_dtype=torch.bfloat16,
            )
            full_merged_scale = torch.arange(1, 17, dtype=torch.float32).unsqueeze(0)
            merged_tp.load_weights({"weight_scale": full_merged_scale})
            expected_merged = torch.cat(
                [
                    full_merged_scale.squeeze(0)[0:8].chunk(2)[rank],
                    full_merged_scale.squeeze(0)[8:16].chunk(2)[rank],
                ]
            )
            torch.testing.assert_close(
                merged_tp.weight_scale.reshape(-1), expected_merged, rtol=0, atol=0
            )

            qkv_tp = QKVParallelLinear(
                hidden_size=16,
                num_heads=4,
                num_kv_heads=2,
                head_dim=4,
                tp_size=2,
                tp_rank=rank,
                quant_config=pc_cfg,
                prefix="qkv_tp",
                params_dtype=torch.bfloat16,
            )
            full_qkv_scale = torch.arange(1, 33, dtype=torch.float32).unsqueeze(0)
            qkv_tp.load_weights({"weight_scale": full_qkv_scale})
            s_vec = full_qkv_scale.squeeze(0)
            expected_qkv = torch.cat(
                [
                    s_vec[0:16].chunk(2)[rank],
                    s_vec[16:24].chunk(2)[rank],
                    s_vec[24:32].chunk(2)[rank],
                ]
            )
            torch.testing.assert_close(
                qkv_tp.weight_scale.reshape(-1), expected_qkv, rtol=0, atol=0
            )

    def test_p1_7_groupwise_prefill_matmul_divisibility_and_gptq_v2_propagation(self):
        # 1. Unified K % group_size == 0 contract across checkpoint & runtime
        for method in ("awq", "gptq"):
            with self.assertRaisesRegex(ValueError, "divisible by group_size"):
                GroupwiseCheckpointLayout(method, 4, 16, 40, 32)
            with self.assertRaisesRegex(ValueError, "divisible by group_size"):
                groupwise_runtime.GroupwiseLayout.parse(
                    dict(
                        method=method,
                        bits=4,
                        group_size=16,
                        input_size=40,
                        output_size=32,
                    )
                )

        # 2. uses_gptq_v2 propagation across dense linear, configure_checkpoint_shards & MoE
        v2_source = GPTQConfig(
            bits=4, group_size=16, is_quanted=True, checkpoint_format="gptq_v2"
        )
        v2_quant = QuantizationConfig("gptq", source_config=v2_source)
        dense_layers = [
            ColumnParallelLinear(64, 64, tp_size=2, tp_rank=0, quant_config=v2_quant),
            RowParallelLinear(64, 64, tp_size=2, tp_rank=0, quant_config=v2_quant),
            MergedColumnParallelLinear(
                64,
                128,
                shard_names=["gate_proj", "up_proj"],
                tp_size=2,
                tp_rank=0,
                quant_config=v2_quant,
            ),
            QKVParallelLinear(
                hidden_size=64,
                num_heads=4,
                num_kv_heads=2,
                head_dim=16,
                tp_size=2,
                tp_rank=0,
                quant_config=v2_quant,
            ),
        ]
        for layer in dense_layers:
            self.assertTrue(layer._quant_state.checkpoint_layout.gptq_v2)
            for source_layout, *_ in layer._quant_state.sources.values():
                self.assertTrue(source_layout.gptq_v2)
        dense_layers[0].quant_method.configure_checkpoint_shards(
            dense_layers[0], {"part_a": 32, "part_b": 32}, dim=1, tp=2, rank=0
        )
        for source_layout, *_ in dense_layers[0]._quant_state.sources.values():
            self.assertTrue(source_layout.gptq_v2)

        moe_layer = BaseMoEExperts(
            num_experts=2,
            top_k=1,
            hidden_size=64,
            moe_intermediate_size=64,
            tp_size=1,
            tp_rank=0,
            ep_size=1,
            ep_rank=0,
            params_dtype=torch.float16,
            model_config=_make_moe_model_config(quant_config=v2_source),
            parallelism_config=None,
            moe_config=None,
            quant_config=v2_quant,
            layer_idx=0,
            prefix="experts",
        )
        for layout in moe_layer._quant_state.checkpoint_layouts.values():
            self.assertTrue(layout.gptq_v2)
        for proj in ("gate_proj", "up_proj", "down_proj"):
            self.assertTrue(moe_layer.quant_method._source(moe_layer, proj)[0].gptq_v2)

        # 3. groupwise_triton prefill matmul path equivalence (dense & MoE, chunked N)
        from contextlib import nullcontext

        stub_modules = {}
        if importlib.util.find_spec("triton") is None:
            fake_tl = types.SimpleNamespace(constexpr=object)
            fake_triton = types.SimpleNamespace(
                jit=lambda fn: fn,
                cdiv=lambda a, b: (a + b - 1) // b,
                language=fake_tl,
            )
            stub_modules = {"triton": fake_triton, "triton.language": fake_tl}

        with (mock.patch.dict(sys.modules, stub_modules) if stub_modules else nullcontext()):
            groupwise_triton = importlib.import_module(
                "rtp_llm.models_py.quant_methods.groupwise_triton"
            )
            with mock.patch.object(groupwise_triton, "_DEQUANT_N_CHUNK", 16):
                for method, bits, max_zero in (
                    ("awq", 4, False),
                    ("gptq", 4, False),
                    ("gptq", 4, True),
                    ("gptq", 8, False),
                ):
                    q, z, s, layout, values, zero = groupwise_checkpoint(
                        method, bits, maximum_zero=max_zero, k=32, n=32
                    )
                    state = groupwise_runtime.prepare_groupwise_state(
                        q, z, s.half(), layout
                    )
                    x = torch.randn(20, 32, dtype=torch.float16) / 8
                    ids = torch.zeros((20, 1), dtype=torch.int32)
                    weights = torch.ones((20, 1), dtype=torch.float32)
                    self.assertTrue(
                        groupwise_triton._should_use_prefill_matmul(state, ids)
                    )
                    self.assertFalse(
                        groupwise_triton._should_use_prefill_matmul(state, ids[:4])
                    )
                    actual = groupwise_triton._project_prefill_matmul(
                        state, x, ids, weights, input_top_k=1, multiply_weights=False
                    )[:, 0]
                    expected_w = (
                        (values.float() - zero.repeat_interleave(8, 0).float())
                        * s.half().float().repeat_interleave(8, 0)
                    ).half()
                    expected = torch.matmul(x, expected_w)
                    torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-3)

                # Multi-expert MoE prefill with inactive -1 slots and router weights
                fixtures = [
                    groupwise_checkpoint("gptq", 4, expert=e, k=32, n=32)
                    for e in range(2)
                ]
                moe_state = groupwise_runtime.prepare_groupwise_state(
                    torch.stack([f[0] for f in fixtures]),
                    torch.stack([f[1] for f in fixtures]),
                    torch.stack([f[2].bfloat16() for f in fixtures]),
                    fixtures[0][3],
                )
                x = torch.randn(20, 32, dtype=torch.bfloat16) / 8
                ids = torch.tensor(
                    [[0, 1] if i % 3 == 0 else [1, -1] if i % 3 == 1 else [-1, 0] for i in range(20)],
                    dtype=torch.int32,
                )
                router_w = torch.linspace(0.2, 0.9, 40, dtype=torch.float32).reshape(20, 2)
                self.assertTrue(
                    groupwise_triton._should_use_prefill_matmul(moe_state, ids)
                )
                self.assertFalse(
                    groupwise_triton._should_use_prefill_matmul(moe_state, ids[:8])
                )
                actual_moe = groupwise_triton._project_prefill_matmul(
                    moe_state, x, ids, router_w, input_top_k=2, multiply_weights=True
                )
                expected_moe = torch.zeros_like(actual_moe)
                for token in range(20):
                    for slot in range(2):
                        expert = int(ids[token, slot].item())
                        if expert >= 0:
                            _, _, s, _, values, zero = fixtures[expert]
                            w_e = (
                                (values.float() - zero.repeat_interleave(8, 0).float())
                                * s.bfloat16().float().repeat_interleave(8, 0)
                            ).bfloat16()
                            expected_moe[token, slot] = (
                                (x[token] @ w_e).float() * router_w[token, slot]
                            ).bfloat16()
                torch.testing.assert_close(actual_moe, expected_moe, rtol=2e-2, atol=2e-3)

    def test_p1_8_fp8_moe_blackwell_direct_ue8m0_one_step(self):
        fp8_src = Fp8BlockWiseQuantConfig(bits=8, group_size=128, is_quanted=False)
        quant = QuantizationConfig("fp8_block_online", source_config=fp8_src)
        # hidden_size=640 gives 5 K-blocks -> k_packed=2 > 1 so MN-major
        # stride(-2)==1 / stride(-1)==256 is genuinely exercised.
        layer = BaseMoEExperts(
            num_experts=2,
            top_k=1,
            hidden_size=640,
            moe_intermediate_size=128,
            tp_size=1,
            tp_rank=0,
            ep_size=1,
            ep_rank=0,
            params_dtype=torch.bfloat16,
            model_config=_make_moe_model_config(
                quant_config=fp8_src,
                num_experts=2,
                hidden_size=640,
                moe_inter_size=128,
            ),
            parallelism_config=None,
            moe_config=None,
            quant_config=quant,
            layer_idx=0,
            prefix="experts",
        )
        # Fill with values that distinguish single-pass UE8M0 from two-step round-trip.
        w13_src = torch.stack(
            [
                (torch.arange(256 * 640).reshape(256, 640).float().sin() * (e + 1.37)).bfloat16()
                for e in range(2)
            ]
        )
        w2_src = torch.stack(
            [
                (torch.arange(640 * 128).reshape(640, 128).float().cos() * (e + 1.73)).bfloat16()
                for e in range(2)
            ]
        )
        layer.w13.data.copy_(w13_src)
        layer.w2.data.copy_(w2_src)

        expected_w13_list, expected_s13_list = [], []
        roundtrip_w13_list = []
        for e in range(2):
            ew, es = fp8_quant.per_block_cast_to_fp8(w13_src[e], use_ue8m0=True)
            expected_w13_list.append(ew)
            expected_s13_list.append(_pack_ue8m0_cpu(es, mn=w13_src.shape[1]))
            first_w, first_s = fp8.per_block_quant_like_legacy(w13_src[e], 128)
            restored = fp8_quant.block_quant_dequant(
                first_w, first_s, [128, 128], torch.bfloat16
            )
            rt_w, _ = fp8_quant.per_block_cast_to_fp8(restored, use_ue8m0=True)
            roundtrip_w13_list.append(rt_w)
        # Verify the fixture actually distinguishes one-step from two-step.
        self.assertTrue(
            torch.any(
                torch.stack(expected_w13_list).view(torch.uint8)
                != torch.stack(roundtrip_w13_list).view(torch.uint8)
            )
        )

        with mock.patch.object(torch.version, "hip", None), mock.patch.object(
            fp8, "is_deep_gemm_e8m0_used", return_value=True
        ), mock.patch.object(
            fp8,
            "_resolve_requant_weight_ue8m0",
            side_effect=AssertionError("online Blackwell MoE must not run two-step requant"),
        ), mock.patch.object(
            fp8_quant, "_transform_scale_ue8m0", side_effect=_pack_ue8m0_cpu
        ):
            layer.quant_method.process_weights_after_loading(layer)

        self.assertEqual(layer.w13.dtype, torch.float8_e4m3fn)
        self.assertEqual(layer.w2.dtype, torch.float8_e4m3fn)
        self.assertEqual(layer.w13_scale.dtype, torch.int32)
        self.assertEqual(layer.w2_scale.dtype, torch.int32)
        self.assertEqual(layer.w13_scale.shape, (2, 256, 2))
        self.assertEqual(layer.w13_scale.stride(-2), 1)
        self.assertEqual(layer.w13_scale.stride(-1), 256)
        self.assertEqual(layer.w2_scale.stride(-2), 1)
        for e in range(2):
            torch.testing.assert_close(
                layer.w13[e].view(torch.uint8),
                expected_w13_list[e].view(torch.uint8),
                rtol=0,
                atol=0,
            )
            torch.testing.assert_close(
                layer.w13_scale[e], expected_s13_list[e], rtol=0, atol=0
            )

    def test_resident_state_roundtrip_for_fp8_groupwise_and_wo_int8(self):
        # 1. FP8 block linear
        fp8_cfg = QuantizationConfig("fp8_block")
        cold_fp8 = ColumnParallelLinear(
            128, 128, quant_config=fp8_cfg, prefix="proj", params_dtype=torch.bfloat16
        )
        cold_fp8.quant_method._use_deep_gemm = True
        cold_fp8.quant_method._runtime_backend = "cuda_deep_gemm"
        fp8_state = ensure_linear_quant_state(cold_fp8, Fp8LinearState)
        fp8_state.logical_input_size = 120
        fp8_state.logical_output_size = 112
        exported = json.loads(
            json.dumps(cold_fp8.quant_method.export_resident_state(cold_fp8))
        )
        warm_fp8 = ColumnParallelLinear(
            128, 128, quant_config=fp8_cfg, prefix="proj", params_dtype=torch.bfloat16
        )
        warm_fp8.quant_method.restore_resident_state(warm_fp8, exported, {}, "proj.")
        self.assertTrue(warm_fp8.quant_method._use_deep_gemm)
        self.assertEqual(warm_fp8.quant_method._runtime_backend, "cuda_deep_gemm")
        self.assertEqual(warm_fp8._quant_state.logical_input_size, 120)
        self.assertEqual(warm_fp8._quant_state.logical_output_size, 112)
        with self.assertRaises(ValueError):
            warm_fp8.quant_method.restore_resident_state(
                warm_fp8, {"_use_deep_gemm": "not_bool"}, {}, "proj."
            )

        # 2. FP8 MoE
        fp8_moe_src = Fp8BlockWiseQuantConfig(bits=8, group_size=128, is_quanted=False)
        moe_cfg = QuantizationConfig("fp8_block_online", source_config=fp8_moe_src)
        cold_moe = BaseMoEExperts(
            num_experts=2,
            top_k=1,
            hidden_size=128,
            moe_intermediate_size=128,
            tp_size=1,
            tp_rank=0,
            ep_size=1,
            ep_rank=0,
            params_dtype=torch.bfloat16,
            model_config=_make_moe_model_config(
                quant_config=fp8_moe_src, hidden_size=128, moe_inter_size=128
            ),
            parallelism_config=None,
            moe_config=None,
            quant_config=moe_cfg,
            layer_idx=0,
            prefix="experts",
        )
        ensure_moe_quant_state(cold_moe, Fp8MoEState).gate_first = True
        cold_moe.quant_method._use_deep_gemm = True
        cold_moe.quant_method._runtime_backend = "cuda_deep_gemm"
        moe_exported = json.loads(
            json.dumps(cold_moe.quant_method.export_resident_state(cold_moe))
        )
        warm_moe = BaseMoEExperts(
            num_experts=2,
            top_k=1,
            hidden_size=128,
            moe_intermediate_size=128,
            tp_size=1,
            tp_rank=0,
            ep_size=1,
            ep_rank=0,
            params_dtype=torch.bfloat16,
            model_config=_make_moe_model_config(
                quant_config=fp8_moe_src, hidden_size=128, moe_inter_size=128
            ),
            parallelism_config=None,
            moe_config=None,
            quant_config=moe_cfg,
            layer_idx=0,
            prefix="experts",
        )
        warm_moe.quant_method.restore_resident_state(
            warm_moe, moe_exported, {}, "experts."
        )
        self.assertTrue(warm_moe._quant_state.gate_first)
        self.assertTrue(warm_moe.quant_method._use_deep_gemm)
        self.assertEqual(warm_moe.quant_method._runtime_backend, "cuda_deep_gemm")

        # 3. Groupwise linear
        awq_src = AWQConfig(bits=4, group_size=8, is_quanted=True)
        awq_cfg = QuantizationConfig("awq", source_config=awq_src)
        cold_gw = ColumnParallelLinear(
            32, 16, quant_config=awq_cfg, prefix="gw", params_dtype=torch.float16
        )
        q, z, s, layout, _, _ = groupwise_checkpoint("awq", 4, k=32, n=16)
        rt_state = groupwise_runtime.prepare_groupwise_state(q, z, s.half(), layout)
        installed = groupwise_runtime._install_state(
            cold_gw, ("qweight", "qzeros", "scales"), rt_state
        )
        gw_state = ensure_linear_quant_state(cold_gw, GroupwiseLinearState)
        gw_state.runtime = installed
        gw_state.runtime_metadata = installed.metadata
        gw_exported = json.loads(
            json.dumps(cold_gw.quant_method.export_resident_state(cold_gw))
        )
        warm_gw = ColumnParallelLinear(
            32, 16, quant_config=awq_cfg, prefix="gw", params_dtype=torch.float16
        )
        warm_gw.qweight.data = cold_gw.qweight.data.clone()
        warm_gw.qzeros.data = cold_gw.qzeros.data.clone()
        warm_gw.scales.data = cold_gw.scales.data.clone()
        warm_gw.quant_method.restore_resident_state(warm_gw, gw_exported, {}, "gw.")
        self.assertIsInstance(warm_gw._quant_state, GroupwiseLinearState)
        self.assertIs(warm_gw._quant_state.runtime.weight, warm_gw.qweight)
        self.assertEqual(warm_gw._quant_state.runtime.runtime_bits, 4)
        self.assertEqual(warm_gw._quant_state.runtime_metadata, installed.metadata)

        # 4. Groupwise MoE
        cold_gw_moe = BaseMoEExperts(
            num_experts=2,
            top_k=1,
            hidden_size=32,
            moe_intermediate_size=16,
            tp_size=1,
            tp_rank=0,
            ep_size=1,
            ep_rank=0,
            params_dtype=torch.float16,
            model_config=_make_moe_model_config(
                quant_config=awq_src, hidden_size=32, moe_inter_size=16
            ),
            parallelism_config=None,
            moe_config=None,
            quant_config=awq_cfg,
            layer_idx=0,
            prefix="gw_experts",
        )
        w13_fix = [groupwise_checkpoint("awq", 4, expert=e, k=32, n=32) for e in range(2)]
        w2_fix = [groupwise_checkpoint("awq", 4, expert=e, k=16, n=32) for e in range(2)]
        w13_rt = groupwise_runtime.prepare_groupwise_state(
            torch.stack([f[0] for f in w13_fix]),
            torch.stack([f[1] for f in w13_fix]),
            torch.stack([f[2].half() for f in w13_fix]),
            w13_fix[0][3],
        )
        w2_rt = groupwise_runtime.prepare_groupwise_state(
            torch.stack([f[0] for f in w2_fix]),
            torch.stack([f[1] for f in w2_fix]),
            torch.stack([f[2].half() for f in w2_fix]),
            w2_fix[0][3],
        )
        moe_installed = {
            "w13": groupwise_runtime._install_state(
                cold_gw_moe, ("w13", "w13_qzeros", "w13_scales"), w13_rt
            ),
            "w2": groupwise_runtime._install_state(
                cold_gw_moe, ("w2", "w2_qzeros", "w2_scales"), w2_rt
            ),
        }
        gw_moe_state = ensure_moe_quant_state(cold_gw_moe, GroupwiseMoEState)
        gw_moe_state.runtime = moe_installed
        gw_moe_state.runtime_metadata = {
            k: v.metadata for k, v in moe_installed.items()
        }
        gw_moe_exported = json.loads(
            json.dumps(cold_gw_moe.quant_method.export_resident_state(cold_gw_moe))
        )
        warm_gw_moe = BaseMoEExperts(
            num_experts=2,
            top_k=1,
            hidden_size=32,
            moe_intermediate_size=16,
            tp_size=1,
            tp_rank=0,
            ep_size=1,
            ep_rank=0,
            params_dtype=torch.float16,
            model_config=_make_moe_model_config(
                quant_config=awq_src, hidden_size=32, moe_inter_size=16
            ),
            parallelism_config=None,
            moe_config=None,
            quant_config=awq_cfg,
            layer_idx=0,
            prefix="gw_experts",
        )
        for pname in ("w13", "w13_qzeros", "w13_scales", "w2", "w2_qzeros", "w2_scales"):
            warm_gw_moe._parameters[pname].data = cold_gw_moe._parameters[pname].data.clone()
        warm_gw_moe.quant_method.restore_resident_state(
            warm_gw_moe, gw_moe_exported, {}, "gw_experts."
        )
        self.assertEqual(set(warm_gw_moe._quant_state.runtime), {"w13", "w2"})
        self.assertIs(warm_gw_moe._quant_state.runtime["w13"].weight, warm_gw_moe.w13)
        self.assertEqual(
            warm_gw_moe._quant_state.runtime_metadata["w2"],
            moe_installed["w2"].metadata,
        )

        # 5. Weight-only INT8 linear & MoE
        from rtp_llm.config.quant_config import DEFAULT_WEIGHT_ONLY_INT8_PER_CHANNEL_QUANT_CONFIG

        wo_src = DEFAULT_WEIGHT_ONLY_INT8_PER_CHANNEL_QUANT_CONFIG
        wo_cfg = QuantizationConfig("INT8", source_config=wo_src)
        wo_lin = ColumnParallelLinear(
            64, 64, quant_config=wo_cfg, prefix="wo_lin", params_dtype=torch.bfloat16
        )
        self.assertEqual(wo_lin.quant_method.export_resident_state(wo_lin), {})
        with self.assertRaises(ValueError):
            wo_lin.quant_method.restore_resident_state(
                wo_lin, {"unexpected": 1}, {}, "wo_lin."
            )
        cold_wo = BaseMoEExperts(
            num_experts=2,
            top_k=1,
            hidden_size=32,
            moe_intermediate_size=16,
            tp_size=1,
            tp_rank=0,
            ep_size=1,
            ep_rank=0,
            params_dtype=torch.bfloat16,
            model_config=_make_moe_model_config(
                quant_config=wo_src, hidden_size=32, moe_inter_size=16
            ),
            parallelism_config=None,
            moe_config=None,
            quant_config=wo_cfg,
            layer_idx=0,
            prefix="wo_experts",
        )
        cold_wo.w13.data.normal_()
        cold_wo.w2.data.normal_()
        cold_wo.quant_method.process_weights_after_loading(cold_wo)
        wo_exported = json.loads(
            json.dumps(cold_wo.quant_method.export_resident_state(cold_wo))
        )
        warm_wo = BaseMoEExperts(
            num_experts=2,
            top_k=1,
            hidden_size=32,
            moe_intermediate_size=16,
            tp_size=1,
            tp_rank=0,
            ep_size=1,
            ep_rank=0,
            params_dtype=torch.bfloat16,
            model_config=_make_moe_model_config(
                quant_config=wo_src, hidden_size=32, moe_inter_size=16
            ),
            parallelism_config=None,
            moe_config=None,
            quant_config=wo_cfg,
            layer_idx=0,
            prefix="wo_experts",
        )
        warm_wo.w13.data = cold_wo.w13.data.clone()
        warm_wo.w2.data = cold_wo.w2.data.clone()
        for buf in ("w13_int8_scale", "w13_int8_zero", "w2_int8_scale", "w2_int8_zero"):
            warm_wo.register_buffer(buf, cold_wo._buffers[buf].clone())
        warm_wo.quant_method.restore_resident_state(
            warm_wo, wo_exported, {}, "wo_experts."
        )
        self.assertIsInstance(warm_wo._quant_state, GroupwiseMoEState)
        self.assertEqual(set(warm_wo._quant_state.runtime), {"w13", "w2"})
        self.assertIs(warm_wo._quant_state.runtime["w13"].weight, warm_wo.w13)
        self.assertIs(
            warm_wo._quant_state.runtime["w13"].scale, warm_wo._buffers["w13_int8_scale"]
        )

    def test_r2_p0_2_groupwise_triton_skips_prefill_under_cuda_graph_and_avoids_dense_d2h(
        self,
    ):
        import importlib
        import importlib.util
        import sys
        import types

        from contextlib import nullcontext

        from rtp_llm.models_py.quant_methods import groupwise_runtime

        stub_modules = {}
        if importlib.util.find_spec("triton") is None:
            fake_tl = types.SimpleNamespace(constexpr=object)
            fake_triton = types.SimpleNamespace(
                jit=lambda fn: fn,
                cdiv=lambda a, b: (a + b - 1) // b,
                language=fake_tl,
            )
            stub_modules = {"triton": fake_triton, "triton.language": fake_tl}

        with (mock.patch.dict(sys.modules, stub_modules) if stub_modules else nullcontext()):
            groupwise_triton = importlib.import_module(
                "rtp_llm.models_py.quant_methods.groupwise_triton"
            )
            q, z, s, layout, values, zero = groupwise_checkpoint(
                "gptq", 4, maximum_zero=False, k=32, n=32
            )
            state = groupwise_runtime.prepare_groupwise_state(q, z, s.half(), layout)
            x = torch.randn(20, 32, dtype=torch.float16) / 8
            ids = torch.zeros((20, 1), dtype=torch.int32)
            weights = torch.ones((20, 1), dtype=torch.float32)

            # CUDA Graph capture must disable the prefill matmul fallback.
            fake_cuda_ids = mock.MagicMock()
            fake_cuda_ids.is_cuda = True
            fake_cuda_ids.numel.return_value = 32
            with mock.patch.object(
                torch.cuda, "is_current_stream_capturing", return_value=True
            ):
                self.assertFalse(
                    groupwise_triton._should_use_prefill_matmul(state, fake_cuda_ids)
                )

            # Dense all_zero_expert=True must not touch torch.nonzero or D2H sync.
            with mock.patch.object(
                torch,
                "nonzero",
                side_effect=AssertionError("dense all_zero_expert must not call nonzero"),
            ):
                actual = groupwise_triton._project_prefill_matmul(
                    state,
                    x,
                    ids,
                    weights,
                    input_top_k=1,
                    multiply_weights=False,
                    all_zero_expert=True,
                )[:, 0]
            expected_w = (
                (values.float() - zero.repeat_interleave(8, 0).float())
                * s.half().float().repeat_interleave(8, 0)
            ).half()
            torch.testing.assert_close(actual, torch.matmul(x, expected_w), rtol=1e-2, atol=1e-3)

    def test_r2_p0_4_fp8_quant_and_kernel_contracts(self):
        import inspect

        from rtp_llm.models_py.kernels.cuda import fp8_quant
        from rtp_llm.models_py.kernels.cuda.fp8_kernel import fp8_kernel

        # 1) quant_weight_ue8m0 accepts float16, bfloat16, and float32.
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            w = torch.randn((128, 128), dtype=dtype)
            qw, qs = fp8_quant.quant_weight_ue8m0(w, [128, 128])
            self.assertEqual(qw.dtype, torch.float8_e4m3fn)
            self.assertEqual(tuple(qw.shape), (128, 128))
            self.assertEqual(tuple(qs.shape), (1, 1))

        # 2) per_block_cast_to_fp8 clamps extreme inputs so no inf/NaN escapes.
        extreme = torch.tensor(
            [[1e38, -1e38] + [0.0] * 126] + [[0.0] * 128 for _ in range(127)],
            dtype=torch.float32,
        )
        qw_ext, _ = fp8_quant.per_block_cast_to_fp8(extreme, use_ue8m0=False)
        self.assertTrue(torch.isfinite(qw_ext.float()).all())

        # 3) fp8_kernel.scaled_fp8_per_token_quant preserves (input, output=None) signature.
        params = list(inspect.signature(fp8_kernel.scaled_fp8_per_token_quant).parameters)
        self.assertEqual(params, ["input", "output"])

    def test_r2_p1_2_online_per_channel_scale_rejected_and_fused_duplicate_atomic(self):
        from rtp_llm.models_py.layers.linear import (
            MergedColumnParallelLinear,
            QKVParallelLinear,
        )

        pc_cfg = QuantizationConfig("fp8_per_channel_online")
        merged = MergedColumnParallelLinear(
            input_size=16,
            output_size=32,
            tp_size=1,
            tp_rank=0,
            quant_config=pc_cfg,
            prefix="layers.0.mlp.gate_up_proj",
            shard_names=["gate_proj", "up_proj"],
            params_dtype=torch.bfloat16,
        )
        with self.assertRaisesRegex(RuntimeError, "Online quantization"):
            merged.load_weights(
                {"gate_proj.weight_scale": torch.ones((16,), dtype=torch.float32)}
            )

        qkv = QKVParallelLinear(
            hidden_size=16,
            head_dim=8,
            num_heads=2,
            num_kv_heads=2,
            tp_size=1,
            tp_rank=0,
            quant_config=pc_cfg,
            prefix="layers.0.self_attn.qkv_proj",
            params_dtype=torch.bfloat16,
        )
        with self.assertRaisesRegex(RuntimeError, "Online quantization"):
            qkv.load_weights(
                {"q_proj.weight_scale": torch.ones((16,), dtype=torch.float32)}
            )

        # Duplicate fused weight_scale must reject before overwriting parameter data.
        dense_merged = MergedColumnParallelLinear(
            input_size=16,
            output_size=32,
            tp_size=1,
            tp_rank=0,
            quant_config=QuantizationConfig("fp8_per_channel"),
            prefix="layers.0.mlp.gate_up_proj",
            shard_names=["gate_proj", "up_proj"],
            params_dtype=torch.bfloat16,
        )
        first_scale = torch.full((32, 1), 2.0, dtype=torch.float32)
        second_scale = torch.full((32, 1), 9.0, dtype=torch.float32)
        dense_merged.load_weights({"gate_up_proj.weight_scale": first_scale})
        with self.assertRaisesRegex(RuntimeError, "Duplicate"):
            dense_merged.load_weights({"gate_up_proj.weight_scale": second_scale})
        torch.testing.assert_close(dense_merged.weight_scale, first_scale)


if __name__ == "__main__":
    unittest.main()
