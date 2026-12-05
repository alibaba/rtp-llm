import unittest
from dataclasses import replace
from unittest.mock import patch

import torch
from torch import nn

from rtp_llm.models_py.modules.dsv41._rope_only_triton import (
    rope_only_inplace,
    rope_prefix_reorder_inplace,
)
from rtp_llm.models_py.modules.dsv41.rope import precompute_freqs_cis
from rtp_llm.models_py.modules.minimax_m3pro.attention import m3pro_sparse_attention
from rtp_llm.models_py.modules.minimax_m3pro.cache_codec import (
    MAIN_ENTRY_BYTES,
    PAGE_SIZE,
    read_main_k,
)
from rtp_llm.models_py.modules.minimax_m3pro.model_attention import (
    M3ProAttentionMetadata,
    M3ProGemmaRMSNorm,
    M3ProGemmaRMSResNorm,
    M3ProModelAttention,
)
from rtp_llm.models_py.modules.minimax_m3pro.layer_stack import (
    run_m3pro_layer_stack,
)
from rtp_llm.models_py.modules.minimax_m3pro.lookahead import (
    EagerLookaheadSelectionRing,
)
from rtp_llm.models_py.modules.minimax_m3pro.model_metadata import build_query_metadata


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class M3ProQueryMetadataTest(unittest.TestCase):
    def test_shared_metadata_handles_padded_rows_and_distinct_cache_tables_in_graph(self):
        device = "cuda"
        cu_query = torch.tensor([0, 0, 2, 4], dtype=torch.int32, device=device)
        positions = torch.tensor([0, 16, 15, 32, -1], dtype=torch.int64, device=device)
        lengths = torch.tensor([1, 40, 48], dtype=torch.int32, device=device)
        main = torch.tensor([[2, 3, 4], [5, 6, 7], [8, 9, 10]], device=device)
        index = main[:, ::2].to(torch.int32)

        def run():
            return build_query_metadata(main, index, cu_query, positions, lengths, PAGE_SIZE)

        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            result = run()
        graph.replay()
        self.assertEqual(result.batch_ids.tolist(), [1, 1, 2, 2, 2])
        self.assertEqual(result.main_slots.tolist(), [80, 96, 143, 160, -1])
        self.assertEqual(result.index_slots.tolist(), [80, 112, 143, -1, -1])
        cu_query[1] = 1
        graph.replay()
        self.assertEqual(result.batch_ids.tolist(), [0, 1, 2, 2, 2])
        self.assertEqual(result.main_slots[0].item(), 32)
        self.assertEqual(result.index_slots[0].item(), 32)


class _Projection(nn.Module):
    def __init__(self, output):
        super().__init__()
        self.output = output
        self.calls = 0

    def forward(self, _hidden):
        self.calls += 1
        return self.output.clone()


class _IdentityNorm(nn.Module):
    def forward(self, values):
        return values


class _OutputProjection(nn.Module):
    def __init__(self):
        super().__init__()
        self.input = None

    def forward(self, values):
        self.input = values
        return values[:, :7168].contiguous()


class _RecordingAttention:
    def __init__(self, layer_idx, calls, shared_freqs):
        self.layer_idx = layer_idx
        self.calls = calls
        self.shared_freqs = shared_freqs

    def rope_freqs(self, positions):
        self.calls.append(("freqs", self.layer_idx, positions))
        return self.shared_freqs

    def select_for_this_layer(self, hidden, metadata, rope_freqs):
        del hidden, metadata
        self.calls.append(("select", self.layer_idx, rope_freqs))
        return torch.zeros(1, 1, dtype=torch.int32)


    def prefetch_main_kv(self, metadata, selected):
        return None


class _RecordingLayer:
    def __init__(self, layer_idx, calls, shared_freqs):
        self.layer_idx = layer_idx
        self.calls = calls
        self.self_attn = _RecordingAttention(layer_idx, calls, shared_freqs)

    def prepare_attention(self, hidden, residual, *, capture_residual=None):
        if capture_residual is not None:
            torch.add(hidden, residual, out=capture_residual)
        return hidden, residual

    def normalize_index_input(self, residual):
        return residual

    def run_attention(self, hidden, metadata, selected, rope_freqs, *, host_prefetch=None):
        del metadata, selected
        self.calls.append(("attention", self.layer_idx, rope_freqs))
        return hidden

    def prepare_ffn(self, hidden, residual):
        return hidden, residual

    def run_ffn(self, hidden):
        return hidden


class M3ProLayerStackTest(unittest.TestCase):
    def test_layer_stack_indexes_rope_frequencies_once(self):
        calls = []
        shared_freqs = object()
        positions = torch.tensor([3], dtype=torch.int32)
        layers = [_RecordingLayer(i, calls, shared_freqs) for i in range(3)]
        metadata = [type("Metadata", (), {"query_positions": positions})()] * 3

        run_m3pro_layer_stack(
            layers,
            torch.zeros(1, 1),
            torch.zeros(1, 1),
            metadata,
            EagerLookaheadSelectionRing(3),
            forward_epoch=1,
            cache_epoch=1,
        )

        frequency_calls = [call for call in calls if call[0] == "freqs"]
        self.assertEqual(frequency_calls, [("freqs", 0, positions)])
        for kind, _, freqs in calls:
            if kind in ("select", "attention"):
                self.assertIs(freqs, shared_freqs)

    def test_layer_stack_passes_aux_slot_to_input_norm(self):
        layers = [_RecordingLayer(i, [], object()) for i in range(3)]
        positions = torch.tensor([3], dtype=torch.int32)
        metadata = [type("Metadata", (), {"query_positions": positions})()] * 3
        slot = torch.full((1, 1), -1.0)
        requested_layers = []

        def input_capture(layer_idx):
            requested_layers.append(layer_idx)
            return slot if layer_idx == 1 else None

        run_m3pro_layer_stack(
            layers,
            torch.full((1, 1), 2.0),
            torch.full((1, 1), 3.0),
            metadata,
            EagerLookaheadSelectionRing(3),
            forward_epoch=1,
            cache_epoch=1,
            input_capture=input_capture,
        )

        self.assertEqual(requested_layers, [0, 1, 2])
        torch.testing.assert_close(slot, torch.full((1, 1), 5.0))


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class M3ProModelAttentionTest(unittest.TestCase):
    def test_raw_gemma_norm_preserves_sub_bf16_unit_offsets(self):
        raw = torch.tensor(
            [0.001953125, -0.99609375], dtype=torch.bfloat16, device="cuda"
        )
        values = torch.ones(1, 2, dtype=torch.bfloat16, device="cuda")
        norm = M3ProGemmaRMSNorm(raw, 1e-6)
        actual = norm(values).float()
        inverse_rms = torch.rsqrt(
            values.float().square().mean(-1, keepdim=True) + 1e-6
        )
        expected = (
            values.float() * inverse_rms * (1.0 + raw.float())
        ).to(torch.bfloat16).float()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertEqual(norm._effective_weight().dtype, torch.float32)
        self.assertNotEqual(
            float(norm._effective_weight()[0]), float((raw + 1.0)[0])
        )

    def test_raw_gemma_res_norm_preserves_sub_bf16_unit_offsets(self):
        raw = torch.tensor(
            [0.001953125, -0.99609375], dtype=torch.bfloat16, device="cuda"
        )
        hidden = torch.ones(1, 2, dtype=torch.bfloat16, device="cuda")
        residual = torch.zeros_like(hidden)
        norm = M3ProGemmaRMSResNorm(raw, 1e-6)
        actual, actual_residual = norm(hidden, residual)
        inverse_rms = torch.rsqrt(
            hidden.float().square().mean(-1, keepdim=True) + 1e-6
        )
        expected = (
            hidden.float() * inverse_rms * (1.0 + raw.float())
        ).to(torch.bfloat16)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(actual_residual, hidden, rtol=0, atol=0)

    def test_fused_gemma_res_norm_matches_production_width_without_mutation(self):
        torch.manual_seed(19)
        raw = (
            torch.randn(7168, dtype=torch.float32, device="cuda") * 0.01
        ).to(torch.bfloat16)
        hidden = torch.randn(3, 7168, dtype=torch.bfloat16, device="cuda")
        residual = torch.randn_like(hidden)
        hidden_before = hidden.clone()
        residual_before = residual.clone()
        norm = M3ProGemmaRMSResNorm(raw, 1e-6)

        actual, actual_residual = norm(hidden, residual)

        expected_residual = (hidden_before + residual_before).to(torch.bfloat16)
        expected_fp32 = expected_residual.float()
        expected = (
            expected_fp32
            * torch.rsqrt(expected_fp32.square().mean(-1, keepdim=True) + 1e-6)
            * (1.0 + raw.float())
        ).to(torch.bfloat16)
        torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.02)
        torch.testing.assert_close(actual_residual, expected_residual, rtol=0, atol=0)
        torch.testing.assert_close(hidden, hidden_before, rtol=0, atol=0)
        torch.testing.assert_close(residual, residual_before, rtol=0, atol=0)

    def _attention(self, tokens=2):
        torch.manual_seed(73)
        module = M3ProModelAttention.__new__(M3ProModelAttention)
        nn.Module.__init__(module)
        module.q_proj = _Projection(
            torch.randn(tokens, 128 * 256, device="cuda", dtype=torch.bfloat16)
        )
        module.k_proj = _Projection(
            torch.randn(tokens, 256, device="cuda", dtype=torch.bfloat16)
        )
        module.index_q_proj = _Projection(
            torch.randn(tokens, 16 * 128, device="cuda", dtype=torch.bfloat16)
        )
        module.index_k_proj = _Projection(
            torch.randn(tokens, 128, device="cuda", dtype=torch.bfloat16)
        )
        module.o_proj = _OutputProjection()
        module.q_norm = _IdentityNorm()
        module.k_norm = _IdentityNorm()
        module.index_q_norm = _IdentityNorm()
        module.index_k_norm = _IdentityNorm()
        module.register_buffer(
            "index_compress_query",
            torch.randn(128, device="cuda", dtype=torch.bfloat16),
            persistent=False,
        )
        module.register_buffer(
            "freqs_cis",
            precompute_freqs_cis(64, 32, 16, 10000, 2, 32, 1, device="cuda"),
            persistent=False,
        )
        module.rotary_dim = 64
        module.init_blocks = 1
        module.local_blocks = 8
        return module

    def _metadata(self):
        return M3ProAttentionMetadata(
            query_batch_ids=torch.zeros(2, dtype=torch.int32, device="cuda"),
            query_positions=torch.tensor([0, 1], dtype=torch.int32, device="cuda"),
            sequence_lengths=torch.tensor([2], dtype=torch.int32, device="cuda"),
            main_block_table=torch.tensor([[1]], dtype=torch.int32, device="cuda"),
            index_block_table=torch.tensor([[2]], dtype=torch.int32, device="cuda"),
            main_slots=torch.tensor([16, 17], device="cuda"),
            index_slots=torch.tensor([32, 33], device="cuda"),
            main_cache=torch.zeros(
                3, PAGE_SIZE, MAIN_ENTRY_BYTES, dtype=torch.uint8, device="cuda"
            ),
            index_cache=torch.zeros(
                4, 4, 72, dtype=torch.uint8, device="cuda"
            ),
            index_tail=torch.zeros((2, 8, 128), dtype=torch.bfloat16, device="cuda"),
            tail_block_table=torch.tensor([[1]], dtype=torch.int32, device="cuda"),
            tail_tokens_per_block=16,
            write_positions=torch.tensor([0, 1], dtype=torch.int32, device="cuda"),
            write_requests=torch.zeros(2, dtype=torch.int32, device="cuda"),
            write_starts=torch.zeros(1, dtype=torch.int32, device="cuda"),
            write_row_starts=torch.zeros(1, dtype=torch.int32, device="cuda"),
        )

    def test_main_attention_writes_main_cache_without_index_projection(self):
        module = self._attention()
        meta = self._metadata()
        selected = torch.full((2, 128), -1, dtype=torch.int32, device="cuda")
        selected[:, 0] = 0
        hidden = torch.randn(2, 7168, dtype=torch.bfloat16, device="cuda")

        output = module(hidden, meta, selected)

        self.assertEqual(output.shape, (2, 7168))
        self.assertTrue(bool(torch.isfinite(output).all()))
        self.assertEqual(module.index_q_proj.calls, 0)
        self.assertIsNotNone(module.o_proj.input)
        self.assertEqual(module.o_proj.input.shape, (2, 128 * 192))
        self.assertGreater(float(read_main_k(meta.main_cache, meta.main_slots).abs().sum()), 0)
        self.assertEqual(module.index_k_proj.calls, 0)

    def test_blackwell_msa_prefill_then_decode(self):
        if (
            torch.version.cuda is None
            or not torch.version.cuda.startswith("13.")
            or torch.cuda.get_device_capability() not in ((10, 0), (10, 3))
        ):
            self.skipTest("CUDA 13 on SM100 or SM103 required")

        import fmha_sm100

        meta = self._metadata()
        selected = torch.full((2, 128), -1, dtype=torch.int32, device="cuda")
        selected[:, 0] = 0
        hidden = torch.zeros(2, 7168, dtype=torch.bfloat16, device="cuda")
        prefill_layer = self._attention()
        with patch.object(
            fmha_sm100,
            "sparse_main_prefill_func",
            wraps=fmha_sm100.sparse_main_prefill_func,
        ) as prefill:
            prefill_layer(hidden, meta, selected)
        prefill.assert_called_once()
        prefill_rtp = m3pro_sparse_attention(
            *prefill.call_args.args, **prefill.call_args.kwargs
        )
        torch.testing.assert_close(
            prefill_layer.o_proj.input, prefill_rtp.flatten(1), rtol=0.01, atol=0.01
        )

        decode_meta = replace(
            meta,
            query_batch_ids=meta.query_batch_ids[:1],
            query_positions=meta.query_positions[1:] + 1,
            sequence_lengths=meta.sequence_lengths + 1,
            main_slots=meta.main_slots[1:] + 1,
            index_slots=meta.index_slots[1:] + 1,
            is_decode=True,
        )
        decode_layer = self._attention(tokens=1)
        with patch.object(
            fmha_sm100,
            "sparse_main_decode_func",
            wraps=fmha_sm100.sparse_main_decode_func,
        ) as decode:
            decode_layer(hidden[:1], decode_meta, selected[:1])
            with self.assertRaisesRegex(
                TypeError, "selected_blocks must be int32 or int64"
            ):
                decode_layer(hidden[:1], decode_meta, selected[:1].to(torch.float32))
        decode.assert_called_once()
        decode_rtp = m3pro_sparse_attention(
            *decode.call_args.args, **decode.call_args.kwargs
        )
        torch.testing.assert_close(
            decode_layer.o_proj.input, decode_rtp.flatten(1), rtol=0, atol=0
        )

    def test_blackwell_msa_unsplit_decode_bounds(self):
        if (
            torch.version.cuda is None
            or not torch.version.cuda.startswith("13.")
            or torch.cuda.get_device_capability() not in ((10, 0), (10, 3))
        ):
            self.skipTest("CUDA 13 on SM100 or SM103 required")

        import fmha_sm100

        for tokens in (257, 1024, 1025):
            with self.subTest(tokens=tokens):
                layer = self._attention(tokens)
                slots = torch.arange(tokens, device="cuda", dtype=torch.int32)
                pages = (tokens + PAGE_SIZE - 1) // PAGE_SIZE
                table = torch.arange(pages, device="cuda", dtype=torch.int32)[:, None]
                lengths = torch.full_like(table[:, 0], PAGE_SIZE)
                lengths[-1] = tokens - (pages - 1) * PAGE_SIZE
                meta = M3ProAttentionMetadata(
                    query_batch_ids=slots // PAGE_SIZE,
                    query_positions=slots % PAGE_SIZE,
                    sequence_lengths=lengths,
                    main_block_table=table,
                    index_block_table=table,
                    main_slots=slots,
                    index_slots=slots,
                    main_cache=torch.zeros(
                        pages,
                        PAGE_SIZE,
                        MAIN_ENTRY_BYTES,
                        device="cuda",
                        dtype=torch.uint8,
                    ),
                    index_cache=torch.zeros(
                        pages,
                        PAGE_SIZE,
                                            device="cuda",
                        dtype=torch.uint8,
                    ),
                    is_decode=True,
                )
                selected = torch.full(
                    (tokens, 128), -1, device="cuda", dtype=torch.int32
                )
                selected[:, 0] = 0
                hidden = torch.zeros(tokens, 7168, device="cuda", dtype=torch.bfloat16)
                with patch.object(
                    fmha_sm100,
                    "sparse_main_decode_func",
                    wraps=fmha_sm100.sparse_main_decode_func,
                ) as msa, patch(
                    "rtp_llm.models_py.modules.minimax_m3pro.model_attention.m3pro_sparse_attention",
                    wraps=m3pro_sparse_attention,
                ) as rtp:
                    layer(hidden, meta, selected)
                if tokens <= 1024:
                    msa.assert_called_once()
                    rtp.assert_not_called()
                    expected = m3pro_sparse_attention(
                        *msa.call_args.args, **msa.call_args.kwargs
                    )
                    self.assertTrue(
                        torch.equal(
                            layer.o_proj.input.view(torch.int16),
                            expected.flatten(1).view(torch.int16),
                        )
                    )
                else:
                    msa.assert_not_called()
                    rtp.assert_called_once()

    def test_consumer_uses_the_same_index_input_for_both_projections(self):
        module = self._attention()
        meta = self._metadata()
        index_input = torch.randn(2, 7168, dtype=torch.bfloat16, device="cuda")
        selected = module.select_for_this_layer(
            index_input, meta, module.rope_freqs(meta.query_positions)
        )
        self.assertEqual(module.index_q_proj.calls, 1)
        self.assertEqual(module.index_k_proj.calls, 1)
        self.assertEqual(selected.shape, (2, 128))
        self.assertTrue(bool((selected[:, 0] == 0).all()))
        self.assertTrue(bool((selected[:, 1:] == -1).all()))
        torch.testing.assert_close(meta.index_cache, torch.zeros_like(meta.index_cache))
        self.assertTrue(bool(meta.index_tail[1, :2].any()))

    def test_head_rope_reorders_value_prefix_for_cache(self):
        module = self._attention(tokens=1)
        q = torch.randn(1, 128, 256, dtype=torch.bfloat16, device="cuda")
        k = torch.randn(1, 1, 256, dtype=torch.bfloat16, device="cuda")
        q_before = q.clone()
        k_before = k.clone()
        positions = torch.tensor([7], dtype=torch.int32, device="cuda")
        freqs = module.freqs_cis.index_select(0, positions.long())
        cos = freqs.real[:, None]
        sin = freqs.imag[:, None]

        def llama_rope(values):
            first, second = values[..., :64].float().chunk(2, dim=-1)
            return torch.cat(
                (first * cos - second * sin, second * cos + first * sin), dim=-1
            )

        q_expected = llama_rope(q_before)
        k_expected = llama_rope(k_before)
        module._apply_main_rope_and_reorder(q, k, positions)
        torch.testing.assert_close(q[..., :192], q_before[..., 64:], rtol=0, atol=0)
        torch.testing.assert_close(k[..., :192], k_before[..., 64:], rtol=0, atol=0)
        torch.testing.assert_close(q[..., 192:].float(), q_expected, rtol=2e-3, atol=2e-2)
        torch.testing.assert_close(k[..., 192:].float(), k_expected, rtol=2e-3, atol=2e-2)

    def test_prefix_rope_reorder_rejects_invalid_layout_contracts(self):
        values = torch.zeros(2, 256, dtype=torch.bfloat16, device="cuda")
        freqs = torch.ones(2, 32, dtype=torch.complex64, device="cuda")

        with self.assertRaisesRegex(ValueError, "positive, even"):
            rope_prefix_reorder_inplace(values, freqs, 63)
        with self.assertRaisesRegex(ValueError, "frequency rows"):
            rope_prefix_reorder_inplace(values, freqs[:0], 64)
        with self.assertRaisesRegex(ValueError, "contiguous CUDA"):
            rope_prefix_reorder_inplace(values.t(), freqs, 64)

    def test_shared_rope_helper_default_remains_interleaved(self):
        torch.manual_seed(79)
        values = torch.randn(3, 8, 64, dtype=torch.bfloat16, device="cuda")
        before = values.clone()
        freqs = precompute_freqs_cis(64, 3, 16, 10000, 2, 32, 1, device="cuda")
        expected = torch.view_as_real(
            torch.view_as_complex(before.float().reshape(3, 8, 32, 2))
            * freqs[:, None]
        ).flatten(-2)

        rope_only_inplace(values, freqs)

        torch.testing.assert_close(values.float(), expected, rtol=2e-3, atol=2e-2)


if __name__ == "__main__":
    unittest.main()
