import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from rtp_llm.models_py.model_desc.generic_moe import GenericMoeLayer
from rtp_llm.models_py.modules.base import FusedSiluAndMul, SigmoidGateScaleAdd
from rtp_llm.models_py.modules.base.common.fp8_linear import Fp8Linear
from rtp_llm.models_py.modules.qwen4_exp.dense_mlp import Qwen4DenseMLP as DenseMLP
from rtp_llm.models_py.modules.qwen4_exp.moe.shared_overlap import (
    Qwen4MoeLayer,
    _shared_stream_for_device,
)


def make_layer():
    """Real shared FFN/gate/merge; isolate stream ownership from EP routing."""
    torch.manual_seed(600)
    layer = Qwen4MoeLayer.__new__(Qwen4MoeLayer)
    torch.nn.Module.__init__(layer)
    shared = DenseMLP.__new__(DenseMLP)
    torch.nn.Module.__init__(shared)

    def linear(n, k):
        w = (torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * 0.2).to(
            torch.float8_e4m3fn
        )
        return Fp8Linear(w, torch.tensor([0.05], device="cuda"))

    shared.is_gated = True
    shared.up_proj = linear(1280, 2560)
    shared.down_proj = linear(2560, 640)
    shared.act_fn = FusedSiluAndMul()
    shared.parallelism_config = SimpleNamespace(get_ffn_tp_size=lambda: 1)
    layer.shared_expert = shared
    layer.shared_expert_gate = linear(1, 2560)
    layer.sigmoid_gate_scale_add = SigmoidGateScaleAdd()
    layer.use_ep_shared_allreduce = False
    layer.use_unified_tp_allreduce = False
    layer._forward_routed = lambda x, expert_load=None: x * 0.7
    layer._shared_stream = torch.cuda.Stream()
    layer._shared_input_ready = torch.cuda.Event()
    layer._shared_output_ready = torch.cuda.Event()
    return layer


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class SharedExpertOverlapTest(unittest.TestCase):
    def test_shared_dense_mlp_fuses_activation_and_quant_before_down_gemm(self):
        import flashinfer

        shared = make_layer().shared_expert
        for rows in (4, 8, 12, 16):
            x = torch.randn(rows, 2560, device="cuda", dtype=torch.bfloat16)

            def legacy():
                return shared.down_proj(shared.act_fn(shared.up_proj(x)))

            expected = legacy()
            with patch.object(
                flashinfer.activation,
                "silu_and_mul",
                side_effect=AssertionError("separate activation kernel"),
            ):
                actual = shared(x, skip_allreduce=True)
            self.assertTrue(
                torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
            )
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                captured = shared(x, skip_allreduce=True)
            for gain in (0.01, 0.5, 2.0):
                x.normal_(0, gain)
                expected = legacy()
                graph.replay()
                self.assertTrue(
                    torch.equal(captured.view(torch.uint8), expected.view(torch.uint8))
                )
            graph.reset()

    def test_dynamic_graph_exact_fused_merge_and_live_weights(self):
        layer = make_layer()
        for rows in (1, 4, 16, 32):
            x = torch.randn(rows, 2560, device="cuda", dtype=torch.bfloat16)
            for _ in range(3):
                layer(x)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                output = layer(x)
            for gain in (0.01, 0.5, 2.0):
                x.normal_(0, gain)
                layer.shared_expert_gate.compute_weight.mul_(0.9)
                expected = GenericMoeLayer.forward(layer, x)
                graph.replay()
                self.assertTrue(
                    torch.equal(output.view(torch.uint8), expected.view(torch.uint8))
                )
            graph.reset()

    def test_two_graph_keys_do_not_reuse_another_keys_output(self):
        layer = make_layer()
        graphs = []
        for rows in (4, 16):
            x = torch.randn(rows, 2560, device="cuda", dtype=torch.bfloat16)
            for _ in range(3):
                layer(x)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                y = layer(x)
            graphs.append((graph, x, y))
        for key in (0, 1, 1, 0):
            graph, x, y = graphs[key]
            x.normal_()
            graph.replay()
            self.assertTrue(torch.equal(y, GenericMoeLayer.forward(layer, x)))
        for graph, _, _ in graphs:
            graph.reset()

    def test_eager_temporaries_survive_allocator_reuse(self):
        layer = make_layer()
        for _ in range(12):
            x = torch.randn(4, 2560, device="cuda", dtype=torch.bfloat16)
            expected = GenericMoeLayer.forward(layer, x)
            actual = layer(x)
            del x
            with torch.cuda.stream(layer._shared_stream):
                trash = torch.empty((256, 2560), device="cuda", dtype=torch.bfloat16)
                trash.fill_(123)
            self.assertTrue(torch.equal(actual, expected))

    def test_routed_exception_joins_aux_work(self):
        layer = make_layer()
        x = torch.randn(4, 2560, device="cuda", dtype=torch.bfloat16)
        with patch.object(layer, "_forward_routed", side_effect=RuntimeError("route")):
            with self.assertRaisesRegex(RuntimeError, "route"):
                layer(x)
        torch.cuda.current_stream().synchronize()
        self.assertTrue(layer._shared_output_ready.query())
        self.assertTrue(torch.equal(layer(x), GenericMoeLayer.forward(layer, x)))

    def test_shared_exception_joins_aux_work(self):
        layer = make_layer()
        x = torch.randn(4, 2560, device="cuda", dtype=torch.bfloat16)
        original = layer.shared_expert.forward

        def fail(*args, **kwargs):
            original(*args, **kwargs)
            raise RuntimeError("shared")

        with patch.object(layer.shared_expert, "forward", side_effect=fail):
            with self.assertRaisesRegex(RuntimeError, "shared"):
                layer(x)
        torch.cuda.current_stream().synchronize()
        self.assertTrue(layer._shared_output_ready.query())

    def test_reused_stream_multi_layer_two_graph_keys(self):
        layers = [make_layer() for _ in range(3)]
        for layer in layers:
            layer._reused_shared_stream = _shared_stream_for_device(
                torch.cuda.current_device()
            )
        self.assertIs(layers[0]._reused_shared_stream, layers[-1]._reused_shared_stream)
        self.assertIsNot(layers[0]._shared_input_ready, layers[-1]._shared_input_ready)
        graphs = []
        for rows in (1, 4, 16):
            x = torch.randn(rows, 2560, device="cuda", dtype=torch.bfloat16)

            def call(reference=False):
                value = x
                for layer in layers:
                    value = (
                        GenericMoeLayer.forward(layer, value)
                        if reference
                        else layer(value)
                    )
                return value

            for _ in range(3):
                call()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                actual = call()
            graphs.append((rows, graph, x, actual))
        for generation in range(32):
            rows, graph, x, actual = graphs[generation % 3]
            x.normal_(0, (0.01, 0.2, 2.0)[generation % 3])
            expected = x
            for layer in layers:
                expected = GenericMoeLayer.forward(layer, expected)
            graph.replay()
            self.assertTrue(
                torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
            )
        for _, graph, _, _ in graphs:
            graph.reset()

    def test_reused_stream_only_for_measured_rows_and_exception_join(self):
        layer = make_layer()
        layer._reused_shared_stream = _shared_stream_for_device(
            torch.cuda.current_device()
        )
        for rows in (1, 3, 4, 8, 16, 32):
            x = torch.randn(rows, 2560, device="cuda", dtype=torch.bfloat16)
            with patch.object(
                torch.cuda, "stream", wraps=torch.cuda.stream
            ) as use_stream:
                actual = layer(x)
            use_stream.assert_called_once_with(
                layer._reused_shared_stream if rows in (1, 4) else layer._shared_stream
            )
            self.assertTrue(torch.equal(actual, GenericMoeLayer.forward(layer, x)))
        x = torch.randn(4, 2560, device="cuda", dtype=torch.bfloat16)
        with patch.object(layer, "_forward_routed", side_effect=RuntimeError("route")):
            with self.assertRaisesRegex(RuntimeError, "route"):
                layer(x)
        torch.cuda.current_stream().synchronize()
        self.assertTrue(layer._shared_output_ready.query())
        self.assertTrue(torch.equal(layer(x), GenericMoeLayer.forward(layer, x)))

    def test_unqualified_inputs_and_disabled_initialization_fall_back(self):
        layer = make_layer()
        sentinel = object()
        inputs = [
            torch.empty(0, 2560, device="cuda", dtype=torch.bfloat16),
            torch.empty(33, 2560, device="cuda", dtype=torch.bfloat16),
            torch.empty(4, 2560, device="cuda", dtype=torch.float32),
            torch.empty(4, 5120, device="cuda", dtype=torch.bfloat16)[:, ::2],
            torch.empty(4, 2560, dtype=torch.bfloat16),
        ]
        with patch.object(
            GenericMoeLayer, "forward", return_value=sentinel
        ) as fallback:
            for x in inputs:
                self.assertIs(layer(x), sentinel)
            self.assertEqual(fallback.call_count, len(inputs))

    def test_tp_fp8_packed_shared_overlap_preserves_branch_rounding_and_replay(self):
        layer = make_layer()
        layer._shared_stream = None
        layer._ep_shared_stream = _shared_stream_for_device(torch.cuda.current_device())
        layer._ep_shared_input_ready = torch.cuda.Event()
        layer._ep_shared_output_ready = torch.cuda.Event()
        layer._ep_shared_max_tokens = 128
        layer._tp_shared_pack_reduce = True
        layer.fused_moe = SimpleNamespace(
            __call__=lambda x, *a, **kw: x * 0.35,
        )
        with patch.object(
            GenericMoeLayer,
            "_forward_routed",
            side_effect=lambda x, skip_tp_allreduce=False: (
                x * 0.35 if skip_tp_allreduce else (x * 0.35) * 2.0
            ),
        ):
            comm = SimpleNamespace(
                should_use=lambda t: t.shape[0] <= 256,
                all_reduce=lambda t: t * 2.0,
            )
            layer._tp_shared_packed_comm = comm
            for rows in (1, 4, 32, 128):
                x = torch.randn(rows, 2560, device="cuda", dtype=torch.bfloat16)
                for _ in range(2):
                    layer(x)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    captured = layer(x)
                x.normal_()
                graph.replay()
                routed_ref = (x * 0.35) * 2.0
                shared_local = layer._gate_shared_expert_output(
                    x, layer.shared_expert(x, skip_allreduce=True)
                )
                expected = routed_ref + shared_local * 2.0
                self.assertTrue(
                    torch.equal(captured.view(torch.uint8), expected.view(torch.uint8))
                )
                graph.reset()

    def test_tp_fp8_overlap_and_gate_fusion_support_qwen4_dense_mlp_and_bf16_gate(self):
        from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.executors.deepgemm_masked_executor_v2 import (
            DeepGemmMaskedExecutorV2,
        )
        from rtp_llm.models_py.modules.factory.fused_moe.impl.cuda.routers.pure_tp_router import (
            PureTpRouterFp8PerBlock,
        )
        from rtp_llm.models_py.modules.factory.linear.impl.cuda.f16_linear import (
            CudaF16Linear,
        )
        from rtp_llm.models_py.modules.qwen4_exp.dense_mlp import Qwen4DenseMLP
        from rtp_llm.models_py.modules.qwen4_exp.moe import shared_overlap

        layer = Qwen4MoeLayer.__new__(Qwen4MoeLayer)
        torch.nn.Module.__init__(layer)
        layer._sm90_mega_moe = None
        layer._fuse_ep_shared_gate = True
        layer.parallelism_config = SimpleNamespace(
            tp_size=2, ep_size=2, dp_size=1, local_world_size=2
        )
        layer.use_ep_shared_allreduce = True
        layer.use_unified_tp_allreduce = False
        layer.config = SimpleNamespace(
            eplb_config=SimpleNamespace(enable_eplb=lambda: False)
        )
        layer.fake_balance_expert = None
        router = PureTpRouterFp8PerBlock.__new__(PureTpRouterFp8PerBlock)
        self.assertTrue(router.supports_skip_tp_allreduce)
        executor = DeepGemmMaskedExecutorV2.__new__(DeepGemmMaskedExecutorV2)
        layer.fused_moe = SimpleNamespace(router=router, fused_experts=executor)

        shared = Qwen4DenseMLP.__new__(Qwen4DenseMLP)
        torch.nn.Module.__init__(shared)
        shared.up_proj = Fp8Linear(
            torch.zeros(640, 2560, device="cuda", dtype=torch.float8_e4m3fn),
            torch.tensor([0.05], device="cuda"),
        )
        shared.down_proj = Fp8Linear(
            torch.zeros(2560, 320, device="cuda", dtype=torch.float8_e4m3fn),
            torch.tensor([0.05], device="cuda"),
        )
        layer.shared_expert = shared
        gate_w = torch.randn(2560, 1, device="cuda", dtype=torch.bfloat16) * 0.1
        layer.shared_expert_gate = CudaF16Linear(gate_w)

        with (
            patch.object(
                shared_overlap, "cached_device_capability", return_value=(9, 0)
            ),
            patch(
                "rtp_llm.models_py.modules.qwen4_exp.moe.moe_tp_reduce.prepare_moe_communicator",
                return_value=None,
            ),
        ):
            self.assertTrue(layer._prepare_tp_fp8_shared_overlap())

        x = torch.randn(4, 2560, device="cuda", dtype=torch.bfloat16)
        shared_out = torch.randn(4, 2560, device="cuda", dtype=torch.bfloat16)
        sentinel = torch.empty_like(shared_out)
        with patch.object(
            shared_overlap, "try_linear_shared_sigmoid_mul", return_value=sentinel
        ) as fused_linear:
            got = layer._gate_shared_expert_output(x, shared_out)
            self.assertIs(got, sentinel)
            fused_linear.assert_called_once()
            self.assertIs(fused_linear.call_args[0][1], layer.shared_expert_gate.weight)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_prequantized_input_scale_survives_intervening_dynamic_quant(self):
        """Rows > 512 share main stream: down_proj must not clobber gate's scale."""
        from rtp_llm.models_py.modules.base.common.fp8_linear import (
            _prequantized_fp8_input,
            prequantize_fp8_linear_input,
        )

        torch.manual_seed(0)
        x = torch.randn(600, 2560, device="cuda", dtype=torch.bfloat16)
        gate_w = (torch.randn(512, 2560, device="cuda") * 0.2).to(torch.float8_e4m3fn)
        down_w = (torch.randn(2560, 320, device="cuda") * 0.2).to(torch.float8_e4m3fn)
        gate = Fp8Linear(gate_w, torch.tensor([0.05], device="cuda"))
        down = Fp8Linear(down_w, torch.tensor([0.05], device="cuda"))

        expected = gate(x)
        entry = prequantize_fp8_linear_input(gate, x)
        self.assertIsNotNone(entry)
        scope = _prequantized_fp8_input.set(entry)
        try:
            # Intervening dynamic per-tensor FP8 quant on the same stream with
            # a 50x different magnitude (simulating shared_expert.down_proj).
            activated = torch.randn(600, 320, device="cuda", dtype=torch.bfloat16) * 50.0
            _ = down(activated)
            actual = gate(x)
        finally:
            _prequantized_fp8_input.reset(scope)

        self.assertTrue(
            torch.equal(actual.view(torch.uint8), expected.view(torch.uint8)),
            f"max abs diff={(actual.float() - expected.float()).abs().max().item()}",
        )


if __name__ == "__main__":
    unittest.main()
