"""Cross-layer delayed mHC boundaries, fallback, and graph replay."""

import os
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import torch

from rtp_llm.models_py.modules.dsv41 import _prefill_stream
from rtp_llm.models_py.modules.dsv41.block import AttentionCapabilities, Block
from rtp_llm.models_py.modules.dsv41.hc import decode_transition as transition
from rtp_llm.models_py.modules.dsv41.hc.delayed import DelayedHCHead, DelayedHCUnit
from rtp_llm.models_py.modules.dsv41.prefill_layer_plan import PrefillAttentionLayout

_ENV = {"DSV41_FUSED_CROSS_LAYER_MHC": "1", "DSV41_MEGA_MHC": "1"}


class PrefillStreamTest(unittest.TestCase):
    def test_only_the_proven_thread_device_and_stream_borrow_eager(self):
        check = _prefill_stream.prefill_stream_is_capturing
        main = (0, 0, 1)
        device = torch.device("cuda:0")
        eager = _prefill_stream.is_default_eager_prefill
        with patch.object(
            _prefill_stream, "_current_stream", return_value=main
        ) as current, patch.object(
            torch.cuda, "is_current_stream_capturing", return_value=True
        ) as capture:
            self.assertTrue(check())
            self.assertFalse(eager(device))
            with _prefill_stream.default_eager_prefill(True):
                self.assertFalse(check())
                self.assertTrue(eager(device))
                self.assertFalse(eager(torch.device("cuda:1")))
                with ThreadPoolExecutor(1) as worker:
                    self.assertTrue(worker.submit(check).result())
                    self.assertFalse(worker.submit(eager, device).result())
                for other in ((0, 1, 1), (17, 0, 1)):
                    current.return_value = other
                    self.assertTrue(check())
                    self.assertFalse(eager(device))
                current.return_value = main
                with self.assertRaisesRegex(ValueError, "nested"):
                    with _prefill_stream.default_eager_prefill(False):
                        self.assertTrue(check())
                        raise ValueError("nested")
                self.assertFalse(check())
            self.assertTrue(check())
            self.assertEqual(capture.call_count, 6)
        with patch.object(_prefill_stream, "_current_stream", None), patch.object(
            torch.cuda, "is_current_stream_capturing", return_value=True
        ):
            with _prefill_stream.default_eager_prefill(True):
                self.assertTrue(check())

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_real_capture_on_a_side_stream_inside_default_prefill(self):
        from rtp_llm.models_py.modules.dsv41.hc.v41_mega_mhc import prefill_mhc_stream

        device = torch.device("cuda", torch.cuda.current_device())
        main = torch.cuda.default_stream(device)
        side = torch.cuda.Stream(device=device)
        out = torch.zeros(1, device=device)
        graph = torch.cuda.CUDAGraph()
        check = _prefill_stream.prefill_stream_is_capturing
        with torch.cuda.stream(main), prefill_mhc_stream(device, reuse_capture=True):
            with patch.object(
                torch.cuda,
                "is_current_stream_capturing",
                wraps=torch.cuda.is_current_stream_capturing,
            ) as native:
                self.assertFalse(check())
                native.assert_not_called()
                with torch.cuda.stream(side):
                    self.assertFalse(check())
                native.assert_called_once_with()
                native.reset_mock()
                if torch.cuda.device_count() > 1:
                    other = (device.index + 1) % torch.cuda.device_count()
                    with torch.cuda.device(other):
                        self.assertFalse(check())
                    native.assert_called_once_with()
            with torch.cuda.stream(side), prefill_mhc_stream(
                device, reuse_capture=True
            ):
                self.assertFalse(check())
                with torch.cuda.graph(graph, stream=side):
                    self.assertTrue(check())
                    with prefill_mhc_stream(device, reuse_capture=True):
                        self.assertTrue(check())
                    out.add_(1)
            self.assertFalse(check())
        graph.replay()
        torch.cuda.synchronize(device)
        self.assertEqual(out.item(), 1)


class ReferenceNorm(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("weight", torch.ones(8))

    def forward(self, x):
        value = x.float()
        return (value * torch.rsqrt(value.square().mean(-1, keepdim=True) + 1e-6)).to(
            x.dtype
        )


class TestAttention(torch.nn.Module):
    def can_fuse_prefill_attn_norm_input_quant(self, *_args):
        return False

    def forward(self, x, _positions, **_kwargs):
        return x * 0.25

    def forward_decode(self, x, _metadata, kv_cache=None):
        return x * 0.25


def bind_v41_attention(block):
    block.attn = TestAttention()
    block._attention_capabilities = AttentionCapabilities(
        block.attn, PrefillAttentionLayout.V41_FLAT
    )


class TestFFN(torch.nn.Module):
    def forward(self, x, input_ids, expert_load):
        return (
            x.float() * 0.125 + input_ids.reshape(*x.shape[:-1], 1).float() * 0.01
        ).to(x.dtype)


class TestEngram(torch.nn.Module):
    def forward(self, x, _hashes, _mask):
        return x + 0.125


def make_blocks(dim=8, device="cpu", count=3, engram_layers=()):
    torch.manual_seed(413)
    blocks = []
    previous = None
    for index in range(count):
        block = Block.__new__(Block)
        torch.nn.Module.__init__(block)
        block.layer_id = index
        block.engram = TestEngram() if index in engram_layers else None
        block.engram_hashes = torch.empty(0, device=device)
        block.engram_token_mask = None
        block.attn = TestAttention()
        block.ffn = TestFFN()
        for name in ("attn", "ffn"):
            unit = DelayedHCUnit(
                torch.randn(24, 4 * dim, device=device) * 0.003,
                torch.randn(24, device=device) * 0.1,
                torch.tensor([0.2, 0.4, 0.3], device=device),
                dim=dim,
                hc_mult=4,
                hc_sinkhorn_iters=20,
                norm_eps=1e-6,
                hc_eps=1e-6,
                layer_id=index,
                name=name,
            )
            unit.set_previous(previous)
            setattr(block, name + "_hc", unit)
            previous = unit
            if device == "cpu":
                norm = ReferenceNorm()
            else:
                from rtp_llm.models_py.modules.base.cuda.norm import RMSNorm

                norm = RMSNorm(
                    torch.ones(dim, device=device, dtype=torch.bfloat16), 1e-6
                )
            setattr(block, name + "_norm", norm)
        block._delayed_hc_units = (block.attn_hc, block.ffn_hc)
        blocks.append(block)
    return blocks


def run_blocks(blocks, hidden, input_ids, captures=(), attn_fn=None):
    hidden = hidden.clone()
    captured = []
    post_state = transition.DecodePostState(native_blocks=blocks)
    for index, block in enumerate(blocks):
        hidden = transition.forward_decode_layer(
            block,
            hidden,
            None,
            input_ids,
            next_layer=blocks[index + 1] if index + 1 < len(blocks) else None,
            post_state=post_state,
            preserve_output=index in captures,
            attn_fn=attn_fn,
            expert_load=None,
        )
        if index in captures:
            assert isinstance(hidden, torch.Tensor)
            captured.append(hidden.clone())
    assert isinstance(hidden, torch.Tensor)
    return hidden, DelayedHCHead(blocks[-1].ffn_hc).head(hidden), *captured


def reference_transition(
    output,
    residual,
    post,
    comb,
    previous,
    next_hc,
    norm,
    *,
    output_fp8=False,
    use_prepared=False,
):
    assert not output_fp8
    residual = previous.post(output, residual, post, comb)
    x, post, comb = next_hc.pre(residual)
    normalized = norm(x.reshape(-1, x.shape[-1])).reshape(x.shape)
    return residual, normalized, post, comb


class CrossLayerMHCCPUTest(unittest.TestCase):
    def test_prefill_fast_prepared_transition_matches_materialized_path(self):
        ids = torch.arange(10)
        positions = ids.clone()
        cu_seqlens = torch.tensor([0, 10])
        hidden = torch.randn(10, 4, 8, dtype=torch.bfloat16)
        baseline = make_blocks(count=2)
        candidate = make_blocks(count=2)
        for block in (*baseline, *candidate):
            block._cp_sync_after_attn_done = True
        first = baseline[0]._forward_prefill_fast_fp8(
            hidden, ids, positions, cu_seqlens, expert_load=None
        )
        expected = baseline[1]._forward_prefill_fast_fp8(
            first, ids, positions, cu_seqlens, expert_load=None
        )
        saved = []
        output = candidate[0]._forward_prefill_fast_fp8(
            hidden,
            ids,
            positions,
            cu_seqlens,
            expert_load=None,
            _save_ffn_post=saved.append,
        )
        (pending,) = saved
        self.assertIs(pending.output, output)
        prepared = reference_transition(
            pending.output,
            pending.residual,
            pending.post,
            pending.comb,
            pending.previous,
            candidate[1].attn_hc,
            candidate[1].attn_norm,
        )
        actual = candidate[1]._forward_prefill_fast_fp8(
            prepared[0],
            ids,
            positions,
            cu_seqlens,
            expert_load=None,
            _prepared_attn=prepared,
        )
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(
            candidate[1].attn_hc.pre_mix_out,
            baseline[1].attn_hc.pre_mix_out,
            rtol=0,
            atol=0,
        )

    def test_prefill_fast_engram_matches_regular_path_and_defers_post(self):
        ids = torch.arange(10)
        hidden = torch.randn(10, 4, 8, dtype=torch.bfloat16)
        baseline = make_blocks(count=2, engram_layers=(1,))
        candidate = make_blocks(count=2, engram_layers=(1,))
        bind_v41_attention(candidate[1])
        self.assertIsNotNone(candidate[1].prefill_fast_callable())
        for block in (*baseline, *candidate):
            block._cp_sync_after_attn_done = True
        args = (ids, ids.clone(), torch.tensor([0, 10]))
        expected = baseline[1].forward(
            baseline[0].forward(hidden, *args, expert_load=None),
            *args,
            expert_load=None,
        )
        first = candidate[0]._forward_prefill_fast_fp8(hidden, *args, expert_load=None)
        saved = []
        output = candidate[1]._forward_prefill_fast_fp8(
            first, *args, expert_load=None, _save_ffn_post=saved.append
        )
        (pending,) = saved
        self.assertIs(pending.output, output)
        torch.testing.assert_close(pending.materialize(), expected, rtol=0, atol=0)

    def setUp(self):
        env = patch.dict(os.environ, _ENV)
        env.start()
        self.addCleanup(env.stop)
        self.hidden = torch.randn(2, 5, 4, 8, dtype=torch.bfloat16)
        self.ids = torch.arange(10).reshape(2, 5)

    def compare(self, *, captures=(), engram_layers=(), backend=None, attn_fn=None):
        baseline = make_blocks(engram_layers=engram_layers)
        candidate = make_blocks(engram_layers=engram_layers)
        with patch.dict(os.environ, {"DSV41_FUSED_CROSS_LAYER_MHC": "0"}):
            expected = run_blocks(baseline, self.hidden, self.ids, captures, attn_fn)
        with patch.object(
            transition, "try_fused_post_pre", side_effect=backend
        ) as fused:
            actual = run_blocks(candidate, self.hidden, self.ids, captures, attn_fn)
        for got, ref in zip(actual, expected):
            torch.testing.assert_close(got, ref, rtol=0, atol=0)
        for a, b in zip(candidate, baseline):
            torch.testing.assert_close(
                a.attn_hc.pre_mix_out, b.attn_hc.pre_mix_out, rtol=0, atol=0
            )
            torch.testing.assert_close(
                a.ffn_hc.pre_mix_out, b.ffn_hc.pre_mix_out, rtol=0, atol=0
            )
        return fused.call_count

    def test_prequantized_input_reaches_attention_and_preserves_fallback(self):
        quantized = (torch.empty(3, 2, 8), torch.empty(6, 1))
        seen = []

        class QuantizedAttention(TestAttention):
            def forward_decode(
                self, x, metadata, kv_cache=None, shared_input_quant=None
            ):
                seen.append(shared_input_quant)
                return super().forward_decode(x, metadata, kv_cache)

        blocks = make_blocks()
        for block in blocks:
            block.attn = QuantizedAttention()

        def backend(*args, output_fp8=False, use_prepared=False):
            self.assertTrue(use_prepared)
            self.assertTrue(output_fp8)
            return (*reference_transition(*args), quantized)

        with patch.object(
            transition, "_can_quantize_attention_input", return_value=True
        ), patch.object(transition, "try_fused_post_pre", side_effect=backend):
            got = run_blocks(blocks, self.hidden, self.ids)
        self.assertIsNone(seen[0])
        self.assertIs(seen[1], quantized)
        self.assertIs(seen[2], quantized)
        with patch.dict(os.environ, {"DSV41_FUSED_CROSS_LAYER_MHC": "0"}):
            expected = run_blocks(make_blocks(), self.hidden, self.ids)
        for value, ref in zip(got, expected):
            torch.testing.assert_close(value, ref, rtol=0, atol=0)

    def test_fp8_gate_preserves_overrides_and_non_native_attention(self):
        layer = make_blocks()[0]
        self.assertFalse(
            transition._can_quantize_attention_input(layer, self.hidden, lambda x: x)
        )
        self.assertFalse(
            transition._can_quantize_attention_input(layer, self.hidden, None)
        )

    def test_native_fp8_is_independent_of_standalone_quant_backend(self):
        from rtp_llm.models_py.modules.dsv41.fp8.attention_v41 import AttentionV41FP8

        layer = make_blocks()[0]
        layer.attn = AttentionV41FP8.__new__(AttentionV41FP8)
        torch.nn.Module.__init__(layer.attn)
        layer._attention_capabilities = AttentionCapabilities(
            layer.attn,
            PrefillAttentionLayout.V41_FLAT,
            layer.attn.supports_delayed_decode_quant,
        )
        layer.attn.wq_a_wkv = None
        layer.attn.q_norm = torch.ones(8)
        layer.attn.q_lora_rank = 8
        with patch(
            "rtp_llm.models_py.modules.dsv41._v41_fused_qkv.is_supported",
            return_value=True,
        ):
            for backend in ("auto", "legacy", "v2", "v3"):
                with self.subTest(backend=backend), patch.dict(
                    os.environ, {"DSV4_FP8_QUANT_KERNEL": backend}
                ):
                    self.assertTrue(
                        transition._can_quantize_attention_input(
                            layer, self.hidden, None
                        )
                    )

    def test_two_transitions_and_final_delayed_head(self):
        self.assertEqual(self.compare(backend=reference_transition), 2)

    def test_deferred_and_materialized_layers_capture_the_same_entry(self):
        def run(blocks, capture_state):
            hidden = self.hidden.clone()
            entries = []
            for index, block in enumerate(blocks):
                hidden = transition.forward_decode_layer(
                    block,
                    hidden,
                    None,
                    self.ids,
                    expert_load=None,
                    next_layer=blocks[index + 1] if index + 1 < len(blocks) else None,
                    post_state=capture_state,
                    capture_input=lambda value: entries.append(value.clone()),
                )
            return [*entries, hidden]

        eager = run(make_blocks(), None)
        for backend in (reference_transition, lambda *args, **kwargs: None):
            blocks = make_blocks()
            state = transition.DecodePostState(native_blocks=blocks)
            with patch.object(
                transition, "try_fused_post_pre", side_effect=backend
            ) as fused:
                outputs = run(blocks, state)
            self.assertEqual(fused.call_count, 2)
            self.assertIsNone(state.pending)
            for actual, expected in zip(outputs, eager):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_attention_override_uses_prepared_input(self):
        self.assertEqual(
            self.compare(backend=reference_transition, attn_fn=lambda x: x * 0.5), 2
        )

    def test_engram_and_aux_capture_boundaries(self):
        self.assertEqual(
            self.compare(engram_layers=(1,), backend=reference_transition), 1
        )
        self.assertEqual(self.compare(captures=(1,), backend=reference_transition), 1)
        self.assertEqual(
            self.compare(
                captures=(1,), engram_layers=(1,), backend=reference_transition
            ),
            0,
        )

    def test_unsupported_backend_materializes_original_post(self):
        self.assertEqual(self.compare(backend=lambda *args, **kwargs: None), 2)

    def test_post_is_materialized_before_an_engram_layer(self):
        left, right = make_blocks(count=2, engram_layers=(1,))
        self.assertFalse(transition.can_defer_decode_post(left, right, False))

    def test_pending_values_do_not_escape_a_forward(self):
        blocks = make_blocks()
        with patch.object(
            transition, "try_fused_post_pre", side_effect=reference_transition
        ):
            first = run_blocks(blocks, self.hidden, self.ids)
            second = run_blocks(blocks, self.hidden * -0.75, self.ids + 1)
        with patch.dict(os.environ, {"DSV41_FUSED_CROSS_LAYER_MHC": "0"}):
            expected = run_blocks(make_blocks(), self.hidden * -0.75, self.ids + 1)
        self.assertFalse(torch.equal(first[0], second[0]))
        for got, ref in zip(second, expected):
            torch.testing.assert_close(got, ref, rtol=0, atol=0)

    def test_prefill_norm_calls_only_the_bound_inplace_implementation(self):
        class InplaceNorm(ReferenceNorm):
            def forward_allow_inplace(self, x):
                return x.mul_(2)

        block = make_blocks(count=1)[0]
        block.attn_norm = InplaceNorm()
        block.ffn_norm = InplaceNorm()
        block._prefill_norms = (block.attn_norm, block.ffn_norm)
        value = torch.ones(1, 8)
        self.assertIs(block._prefill_attn_norm(value), value)
        self.assertIs(block._prefill_ffn_norm(value), value)
        torch.testing.assert_close(value, torch.full_like(value, 4))
        block.attn_norm = ReferenceNorm()
        expected = block.attn_norm(value)
        torch.testing.assert_close(block._prefill_attn_norm(value), expected)

    def test_prefill_post_boundaries_follow_cached_layer_calls(self):
        from rtp_llm.models_py.modules.dsv41.transformer import V4Transformer

        def model_for(layers):
            model = V4Transformer.__new__(V4Transformer)
            torch.nn.Module.__init__(model)
            model.fp8_kv_cache = True
            model.native_blocks = tuple(layers)
            model.layers = torch.nn.ModuleList(layers)
            return model

        layers = make_blocks(count=5, engram_layers=(3,))
        for block in layers:
            bind_v41_attention(block)
            block._supports_prefill_transitions = True
        model = model_for(layers)
        with patch.dict(os.environ, {"DSV41_FUSED_CROSS_LAYER_MHC": "0"}):
            plan = model.prefill_layer_plan
        self.assertEqual(plan.post_boundaries, (True, True, False, True, False))
        self.assertIs(model.prefill_layer_plan, plan)

        layers[2].attn_hc.set_previous(layers[0].ffn_hc)
        layers[4]._supports_prefill_transitions = False
        rebuilt = model_for(layers).prefill_layer_plan
        self.assertEqual(rebuilt.post_boundaries, (True, False, False, False, None))
        custom = model_for(layers)
        custom.layers[0] = torch.nn.Identity()
        self.assertIsNone(custom.prefill_layer_plan)
        layers[4].attn = TestAttention()
        self.assertIsNone(model_for(layers).prefill_layer_plan)

    def test_enable_gate_and_predecessor_guards(self):
        left, right, _ = make_blocks()
        self.assertTrue(transition.can_defer_decode_post(left, right, False))
        self.assertFalse(transition.can_defer_decode_post(left, right, True))
        self.assertFalse(transition.can_defer_decode_post(left, None, False))
        for variable in _ENV:
            with patch.dict(os.environ, {variable: "0"}):
                self.assertFalse(transition.can_defer_decode_post(left, right, False))
        right.attn_hc.set_previous(left.attn_hc)
        self.assertFalse(transition.can_defer_decode_post(left, right, False))
        right.attn_hc.set_previous(left.ffn_hc)
        right.attn_hc = torch.nn.Identity()
        self.assertFalse(transition.can_defer_decode_post(left, right, False))

    def test_backend_error_propagates_without_materializing_post(self):
        blocks = make_blocks()
        post_state = transition.DecodePostState(native_blocks=blocks)
        hidden = transition.forward_decode_layer(
            blocks[0],
            self.hidden,
            None,
            self.ids,
            next_layer=blocks[1],
            expert_load=None,
            post_state=post_state,
        )
        pending = post_state.pending
        self.assertIsNotNone(pending)
        with patch.object(
            transition,
            "try_fused_post_pre",
            side_effect=RuntimeError("backend failure"),
        ), patch.object(pending.previous, "post", wraps=pending.previous.post) as post:
            with self.assertRaisesRegex(RuntimeError, "backend failure"):
                transition.forward_decode_layer(
                    blocks[1],
                    hidden,
                    None,
                    self.ids,
                    expert_load=None,
                    post_state=post_state,
                )
            post.assert_not_called()

    def test_monitor_context_follows_each_decode_call_through_fused_boundary(self):
        blocks = make_blocks(count=2)
        received = []

        class RecordingFFN(TestFFN):
            def forward(self, x, input_ids, expert_load):
                received.append(expert_load)
                return super().forward(x, input_ids, expert_load=expert_load)

        for block in blocks:
            block.ffn = RecordingFFN()
        contexts = [object() for _ in range(4)]
        with patch.object(
            transition, "try_fused_post_pre", side_effect=reference_transition
        ):
            for step in range(2):
                hidden = self.hidden
                post_state = transition.DecodePostState(native_blocks=blocks)
                for index, block in enumerate(blocks):
                    hidden = transition.forward_decode_layer(
                        block,
                        hidden,
                        None,
                        self.ids,
                        next_layer=blocks[1] if index == 0 else None,
                        expert_load=contexts[step * 2 + index],
                        post_state=post_state,
                    )
        self.assertEqual(received, contexts)
        for block in blocks:
            with self.assertRaises(AttributeError):
                _ = block.ffn.expert_load_recorder

    def test_replaced_layer_materializes_pending_post_before_ordinary_entry(self):
        class CustomLayer:
            def forward_decode(self, hidden, metadata, ids, *, expert_load, kv_cache):
                return hidden

        left, right = make_blocks(count=2)
        state = transition.DecodePostState(native_blocks=(left, right))
        hidden = transition.forward_decode_layer(
            left, self.hidden, None, self.ids, None, next_layer=right, post_state=state
        )
        self.assertIsNotNone(state.pending)
        expected = state.pending.materialize()
        actual = transition.forward_decode_layer(
            CustomLayer(), hidden, None, self.ids, None, post_state=state
        )
        self.assertIsNone(state.pending)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_custom_block_receives_disabled_monitor_context(self):
        class CustomBlock:
            def forward_decode(
                self, hidden, metadata, input_ids, expert_load, kv_cache=None
            ):
                self.expert_load = expert_load
                return hidden + 1

        block = CustomBlock()
        result = transition.forward_decode_layer(
            block, self.hidden, None, self.ids, expert_load=None
        )
        self.assertIsNone(block.expert_load)
        torch.testing.assert_close(result, self.hidden + 1, rtol=0, atol=0)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class CrossLayerMHCCudaTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if torch.cuda.get_device_capability()[0] != 10:
            raise unittest.SkipTest("mega_mhc requires Blackwell")

    def setUp(self):
        env = patch.dict(os.environ, {**_ENV, "MOEDBG": "0"})
        env.start()
        self.addCleanup(env.stop)

    def assert_close(self, actual, expected):
        for got, ref in zip(actual, expected):
            torch.testing.assert_close(got, ref, rtol=0.04, atol=0.0625)
            rms = (got.float() - ref.float()).square().mean().sqrt()
            bound = 1e-5 + 0.01 * ref.float().square().mean().sqrt()
            self.assertLessEqual(rms.item(), bound.item())

    @torch.no_grad()
    def test_proposal_and_verify_layouts(self):
        for batch, width in ((1, 5), (4, 5), (4, 6), (8, 6)):
            with self.subTest(batch=batch, width=width):
                baseline = make_blocks(5120, "cuda")
                candidate = make_blocks(5120, "cuda")
                hidden = torch.randn(
                    batch, width, 4, 5120, device="cuda", dtype=torch.bfloat16
                )
                ids = torch.arange(batch * width, device="cuda").view(batch, width)
                with patch.dict(os.environ, {"DSV41_FUSED_CROSS_LAYER_MHC": "0"}):
                    expected = run_blocks(baseline, hidden, ids)
                with patch.object(
                    transition,
                    "try_fused_post_pre",
                    wraps=transition.try_fused_post_pre,
                ) as fused:
                    actual = run_blocks(candidate, hidden, ids)
                self.assertEqual(fused.call_count, 2)
                self.assert_close(actual, expected)

    @torch.no_grad()
    def test_graph_replays_updated_inputs_with_boundary_and_head(self):
        baseline = make_blocks(5120, "cuda", count=5, engram_layers=(1,))
        candidate = make_blocks(5120, "cuda", count=5, engram_layers=(1,))
        hidden = torch.randn(4, 6, 4, 5120, device="cuda", dtype=torch.bfloat16)
        ids = torch.arange(24, device="cuda").view(4, 6)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                run_blocks(candidate, hidden, ids, captures=(3,))
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            actual = run_blocks(candidate, hidden, ids, captures=(3,))
        initial = None
        for scale in (1.0, -0.75, 2.0):
            hidden.copy_(torch.randn_like(hidden) * scale)
            ids.add_(1)
            with patch.dict(os.environ, {"DSV41_FUSED_CROSS_LAYER_MHC": "0"}):
                expected = run_blocks(baseline, hidden, ids, captures=(3,))
            graph.replay()
            self.assert_close(actual, expected)
            if initial is None:
                initial = actual[1].clone()
            else:
                self.assertFalse(torch.equal(initial, actual[1]))


if __name__ == "__main__":
    unittest.main()
