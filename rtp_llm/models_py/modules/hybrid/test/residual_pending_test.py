import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from rtp_llm.models_py.model_desc.qwen4_exp import Qwen4ExpDecoderLayer, Qwen4ExpModel
from rtp_llm.models_py.modules.hybrid.gated_residual import inject_into_residual
from rtp_llm.models_py.modules.hybrid.test import residual_fixtures as hc_fixture
from rtp_llm.models_py.modules.qwen4_exp.gated_residual import Qwen4GatedResidual
from rtp_llm.ops.compute_ops import PyAttentionInputs, PyModelInputs


class _Attention(nn.Module):
    def forward(self, hidden_states, **kwargs):
        return hidden_states * 0.125


class _Mlp(nn.Module):
    def forward(self, hidden_states):
        return hidden_states * 0.25


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
class ResidualPendingTest(unittest.TestCase):
    def layer(self, unit=None):
        if unit is None:
            unit = hc_fixture.ResidualFp8Fixture().module
        layer = Qwen4ExpDecoderLayer.__new__(Qwen4ExpDecoderLayer)
        nn.Module.__init__(layer)
        layer.attn_hyper_connection = unit()
        layer.mlp_hyper_connection = unit()
        layer.self_attn = _Attention()
        layer.mlp = _Mlp()
        return layer

    def test_model_business_rows_defer_cross_layer_injection(self):
        if torch.cuda.get_device_capability() != (12, 0):
            self.skipTest("model residual deferral is specific to SM120")
        torch.manual_seed(7383)
        first, second = self.layer(), self.layer()
        inputs = PyModelInputs()
        inputs.attention_inputs = PyAttentionInputs()
        for rows, graph, deferred in (
            (64, False, True),
            (1023, False, True),
            (1024, False, True),
            (1024, True, False),
            (1025, False, False),
            (16384, False, False),
            (24576, False, False),
            (32768, False, False),
            (49152, False, False),
            (49153, False, False),
            (16, True, False),
        ):
            with self.subTest(rows=rows, graph=graph):
                x = torch.randn(rows, 10240, device="cuda", dtype=torch.bfloat16)
                expected = second(first(x, None), None)
                model = SimpleNamespace(
                    ple_layers={},
                    layers=[first, second],
                    kv_cache=None,
                    _capture_mtp_target_hidden=True,
                    _start_eager_ple_prefetch=lambda *_: {},
                    _try_fp8_hyper_embedding=lambda *_: None,
                    word_embedding=lambda _: x,
                    _initial_hyper_states=lambda value: value,
                    _build_attn_meta=lambda *_: None,
                    _layer_fmha_impl=lambda *_: None,
                    hyper_connection_mixer=lambda value: (value[:, :2560], None, None),
                )
                with patch(
                    "rtp_llm.models_py.model_desc.qwen4_exp._is_cuda_graph_forward",
                    return_value=graph,
                ), patch.object(
                    second.attn_hyper_connection,
                    "forward_with_injection",
                    wraps=second.attn_hyper_connection.forward_with_injection,
                ) as injected:
                    actual = Qwen4ExpModel._forward_with_ple_prefetch(
                        model, inputs, object()
                    )
                self.assertEqual(injected.call_count, int(deferred))
                torch.testing.assert_close(
                    actual.mtp_target_hidden_states, expected, rtol=0, atol=0
                )
                torch.testing.assert_close(
                    actual.hidden_states, expected[:, :2560], rtol=0, atol=0
                )

    def test_two_layers_and_materialized_ple_mtp_boundaries(self):
        torch.manual_seed(7382)
        first, second = self.layer(), self.layer()
        for rows in (4, 16, 4096, 12288, 16384, 24576, 32768, 49152):
            x = torch.randn(rows, 10240, device="cuda", dtype=torch.bfloat16)
            expected = second(first(x, None), None)
            base, output, gate = first.forward_deferred(x, None)
            base, output, gate = second.forward_deferred(
                base, None, pending_injection=(output, gate)
            )
            actual = inject_into_residual(base, output, gate)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            # A lexical injection consumes the materialized BF16 stream.
            lexical = torch.randn_like(x) * 0.01
            expected = second(first(x, None) + lexical, None)
            base, output, gate = first.forward_deferred(x, None)
            materialized = inject_into_residual(base, output, gate)
            base, output, gate = second.forward_deferred(materialized + lexical, None)
            torch.testing.assert_close(
                inject_into_residual(base, output, gate), expected, rtol=0, atol=0
            )

    @torch.inference_mode()
    def test_bf16_verify_graph_materializes_ple_and_target_hidden(self):
        if torch.cuda.get_device_capability() != (12, 0):
            self.skipTest("SM120 is required")
        torch.manual_seed(35719)

        def weight(*shape):
            return torch.randn(*shape, device="cuda", dtype=torch.bfloat16) * 0.02

        def unit(inject=True):
            return Qwen4GatedResidual(
                weight(10240),
                weight(320, 10240),
                weight(10240, 320),
                weight(4, 10240) if inject else None,
                hc_mult=4,
                norm_eps=1e-6,
                role="DECODE",
            )

        model = Qwen4ExpModel.__new__(Qwen4ExpModel)
        nn.Module.__init__(model)
        model.config = SimpleNamespace(is_mtp=False)
        model.layers = nn.ModuleList(self.layer(unit) for _ in range(3))
        model.hyper_connection_mixer = unit(inject=False)
        model.ple_layers = nn.ModuleDict({"1": nn.Identity()})
        model.kv_cache = SimpleNamespace(get_layer_cache=lambda *args: None)
        model._capture_mtp_target_hidden = True
        model._build_attn_meta = lambda *args: SimpleNamespace(is_target_verify=True)
        model._attention_tag = lambda *args: "full"
        model._layer_fmha_impl = lambda *args: None
        model._ple_input_ids = lambda inputs: inputs.input_ids
        model._start_eager_ple_prefetch = lambda *args: {}

        group = PyAttentionInputs()
        group.is_cuda_graph = True
        group.is_target_verify = True
        inputs = PyModelInputs()
        inputs.attention_inputs = group
        for rows in (32, 64):
            hidden, lexical = weight(rows, 10240), weight(rows, 10240)
            model._try_fp8_hyper_embedding = lambda inputs: hidden
            model._apply_ple = lambda i, x, *args, **kwargs: x + lexical
            forward = lambda: model._forward_with_ple_prefetch(inputs, object())
            forward()
            last = model.layers[-1].attn_hyper_connection
            with patch.object(
                last, "forward_with_injection", wraps=last.forward_with_injection
            ) as cross_layer:
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    out = forward()
                cross_layer.assert_called_once()
            for _ in range(3):
                hidden.normal_()
                lexical.normal_()
                graph.replay()
                residual = model.layers[0](hidden, None) + lexical
                residual = model.layers[2](model.layers[1](residual, None), None)
                expected, _, _ = model.hyper_connection_mixer(residual)
                torch.testing.assert_close(out.hidden_states, expected, rtol=0, atol=0)
                torch.testing.assert_close(
                    out.mtp_target_hidden_states, residual, rtol=0, atol=0
                )


if __name__ == "__main__":
    unittest.main()
