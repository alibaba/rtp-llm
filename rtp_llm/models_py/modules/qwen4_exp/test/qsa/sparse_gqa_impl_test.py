"""GPU tests for the sparse GQA FMHA impl and the factory routing key.

The impl's forward is a thin adapter (split qkv -> reshape -> kernel ->
reshape back); it is validated against the torch reference on the same
split/reshape geometry.  The routing key is pure logic.
"""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from rtp_llm.models_py.kernels.cuda.qsa.sparse_paged_fmha import sparse_paged_gqa_attn
from rtp_llm.models_py.kernels.cuda.qsa.test.reference.sparse_fmha import (
    sparse_prefill_attn_torch_reference,
)
from rtp_llm.models_py.modules.factory.attention.attn_factory import (
    _select_attention_impl_key,
)
from rtp_llm.models_py.modules.qwen4_exp.qsa import sparse_gqa_impl
from rtp_llm.models_py.modules.qwen4_exp.qsa.sparse_gqa_impl import SparseGqaFmhaImpl

_H_Q, _H_KV, _D = 24, 2, 256
_DEV = "cuda"


def _write_packed_kv_to_cache(qkv, cache, block_table, prefixes, input_lengths):
    q_width = _H_Q * _D
    kv_width = _H_KV * _D
    _, packed_k, packed_v = torch.split(qkv, [q_width, kv_width, kv_width], dim=-1)
    offset = 0
    page_size = int(cache.shape[3])
    for request_idx, (prefix, query_len) in enumerate(
        zip(prefixes.tolist(), input_lengths.tolist())
    ):
        for query_idx in range(query_len):
            position = prefix + query_idx
            physical = int(block_table[request_idx, position // page_size].item())
            token_offset = position % page_size
            cache[physical, 0, :, token_offset].copy_(
                packed_k[offset + query_idx].view(_H_KV, _D)
            )
            cache[physical, 1, :, token_offset].copy_(
                packed_v[offset + query_idx].view(_H_KV, _D)
            )
        offset += query_len


def _ragged_paged_reference(qkv, cache, block_table, prefixes, input_lengths, selected):
    q_width = _H_Q * _D
    packed_q = qkv[:, :q_width].view(-1, _H_Q, _D)
    output = torch.zeros_like(packed_q)
    page_size = int(cache.shape[3])
    offset = 0
    for request_idx, (prefix, query_len) in enumerate(
        zip(prefixes.tolist(), input_lengths.tolist())
    ):
        for query_idx in range(query_len):
            visible = prefix + query_idx + 1
            indices = selected[offset + query_idx]
            indices = indices[(indices >= 0) & (indices < visible)]
            for q_head in range(_H_Q):
                kv_head = q_head // (_H_Q // _H_KV)
                keys = []
                values = []
                for token_idx in indices.tolist():
                    physical = int(
                        block_table[request_idx, token_idx // page_size].item()
                    )
                    token_offset = token_idx % page_size
                    keys.append(cache[physical, 0, kv_head, token_offset])
                    values.append(cache[physical, 1, kv_head, token_offset])
                if keys:
                    keys_tensor = torch.stack(keys).float()
                    values_tensor = torch.stack(values).float()
                    scores = (
                        packed_q[offset + query_idx, q_head].float() @ keys_tensor.T
                    ) / _D**0.5
                    output[offset + query_idx, q_head] = (
                        scores.softmax(dim=-1) @ values_tensor
                    ).to(output.dtype)
        offset += query_len
    return output.reshape(-1, q_width)


def _configs(is_sparse=True, use_mla=False, is_prefill=True, opt_in=True):
    """``opt_in`` mirrors the formal sparse-GQA routing config field."""
    attn_configs = SimpleNamespace(
        head_num=_H_Q,
        kv_head_num=_H_KV,
        size_per_head=_D,
        kernel_tokens_per_block=4,
        is_sparse=is_sparse,
        use_mla=use_mla,
        use_sparse_gqa_fmha=opt_in,
    )
    attn_inputs = SimpleNamespace(
        is_prefill=is_prefill,
        input_lengths=torch.tensor([0], dtype=torch.int32),
        sequence_lengths=torch.zeros(1, dtype=torch.int32),
        prefix_lengths=torch.zeros(1, dtype=torch.int32),
        kv_cache_kernel_block_id_device=None,
        is_target_verify=False,
        is_cuda_graph=False,
        is_s_padded=False,
        context_parallel_info=None,
        cache_store_inputs=None,
    )
    return attn_configs, attn_inputs


class SparseGqaRoutingTest(unittest.TestCase):
    def test_graph_prepare_refreshes_captured_page_offsets(self):
        for target_verify in (False, True):
            with self.subTest(target_verify=target_verify):
                impl = SparseGqaFmhaImpl.__new__(SparseGqaFmhaImpl)
                impl.attn_inputs = SimpleNamespace(is_cuda_graph=True)
                impl.is_prefill = target_verify
                impl.is_target_verify = target_verify
                captured = torch.zeros(2, 3, dtype=torch.int32)
                refreshed = torch.arange(6, dtype=torch.int32).reshape(2, 3)
                impl.rope_params = SimpleNamespace(kv_cache_offset=captured)
                impl.rope_kvcache_impl = SimpleNamespace(
                    prepare_kv_cache_offset=lambda _: refreshed,
                    prepare=lambda _, forbid_reallocation: SimpleNamespace(
                        kv_cache_offset=refreshed
                    ),
                )
                impl.prepare_cuda_graph(impl.attn_inputs)
                torch.testing.assert_close(captured, refreshed)

    def test_sparse_qwen4_prefill_routes_to_sparse_gqa(self):
        attn_configs, _ = _configs()
        self.assertEqual(_select_attention_impl_key(attn_configs), "sparse_gqa")

    def test_unwired_model_keeps_the_dense_fallback(self):
        """Indexer on but the sparse impl not opted in -> dense (mha).

        This is the state until the attention module runs the indexer and
        hands over its selection.
        """
        attn_configs, _ = _configs(opt_in=False)
        self.assertEqual(_select_attention_impl_key(attn_configs), "mha")

    def test_dense_model_routes_to_mha(self):
        attn_configs, _ = _configs(is_sparse=False)
        self.assertEqual(_select_attention_impl_key(attn_configs), "mha")

    def test_mla_takes_priority(self):
        attn_configs, _ = _configs(use_mla=True)
        self.assertEqual(_select_attention_impl_key(attn_configs), "mla")

    def test_impl_support_matches_the_key_logic(self):
        attn_configs, attn_inputs = _configs()
        self.assertTrue(SparseGqaFmhaImpl.support(attn_configs, attn_inputs))
        attn_configs, attn_inputs = _configs(is_prefill=False)
        self.assertTrue(SparseGqaFmhaImpl.support(attn_configs, attn_inputs))
        attn_configs, attn_inputs = _configs(is_sparse=False)
        self.assertFalse(SparseGqaFmhaImpl.support(attn_configs, attn_inputs))


class SparseGqaImplForwardTest(unittest.TestCase):
    class _IdentityRopeWriter:
        def __init__(self, attn_configs):
            pass

        def prepare(self, attn_inputs):
            return object()

        def forward(self, qkv, kv_cache, params):
            return qkv

    class _IdentityDecodeWriter:
        def __init__(self, attn_configs):
            self.q_width = attn_configs.head_num * attn_configs.size_per_head

        def prepare(self, attn_inputs):
            return object()

        def forward(self, qkv, kv_cache, params):
            return qkv[:, : self.q_width]

    class _FailingRopeWriter:
        def forward(self, qkv, kv_cache, params):
            raise RuntimeError("injected fused writer failure")

    def _impl(self, batch=1, seq_len=8):
        attn_configs, attn_inputs = _configs()
        attn_inputs.input_lengths = torch.full((batch,), seq_len, dtype=torch.int32)
        attn_inputs.prefix_lengths = torch.zeros(batch, dtype=torch.int32)
        with patch.object(
            sparse_gqa_impl,
            "FusedRopeKVCachePrefillOpQKVOut",
            self._IdentityRopeWriter,
        ):
            return SparseGqaFmhaImpl(attn_configs, attn_inputs)

    def _decode_impl(self, batch=2, graph=False):
        attn_configs, attn_inputs = _configs(is_prefill=False)
        attn_inputs.sequence_lengths = torch.tensor(
            [4 + 2 * index for index in range(batch)], dtype=torch.int32
        )
        if graph:
            attn_inputs.sequence_lengths = attn_inputs.sequence_lengths.pin_memory()
            attn_inputs.sequence_lengths_plus_1_device = (
                attn_inputs.sequence_lengths + 1
            ).to(_DEV)
            attn_inputs.is_cuda_graph = True
            attn_inputs.is_s_padded = True
        attn_inputs.kv_cache_kernel_block_id_device = torch.arange(
            1, batch * 3 + 1, dtype=torch.int32, device=_DEV
        ).reshape(batch, 3)
        with patch.object(
            sparse_gqa_impl,
            "FusedRopeKVCacheDecodeOp",
            self._IdentityDecodeWriter,
        ):
            return SparseGqaFmhaImpl(attn_configs, attn_inputs)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_draft_graph_replays_ragged_lengths_and_main_pages(self):
        for lanes in (1, 2, 3, 4):
            with self.subTest(lanes=lanes):
                self._check_draft_graph_main_pages(lanes)

    def _check_draft_graph_main_pages(self, lanes):
        configs, inputs = _configs()
        inputs.is_cuda_graph = inputs.is_s_padded = True
        inputs.input_lengths_device = torch.tensor(
            [lanes, lanes], device=_DEV, dtype=torch.int32
        )
        inputs.prefix_lengths_device = torch.tensor(
            [5, 7], device=_DEV, dtype=torch.int32
        )
        inputs.cu_seqlens_device = torch.tensor(
            [0, lanes, 2 * lanes], device=_DEV, dtype=torch.int32
        )
        table = torch.tensor([[1, 2, 3], [4, 5, 6]], device=_DEV, dtype=torch.int32)
        inputs.kv_cache_kernel_block_id_device = table
        with patch.object(
            sparse_gqa_impl,
            "FusedRopeKVCachePrefillOpQKVOut",
            self._IdentityRopeWriter,
        ):
            impl = SparseGqaFmhaImpl(configs, inputs)
        impl.set_mtp_draft_mode(True)
        cache = SimpleNamespace(
            kv_cache_base=torch.randn(
                7, 2, _H_KV, 4, _D, device=_DEV, dtype=torch.bfloat16
            )
        )
        qkv = torch.randn(
            2 * lanes, (_H_Q + 2 * _H_KV) * _D, device=_DEV, dtype=torch.bfloat16
        )
        selected = torch.tensor(
            [[0, 2, 4, -1]] * (2 * lanes), device=_DEV, dtype=torch.int32
        )
        with patch.dict(os.environ, {"RTP_LLM_CUDA_GRAPH_WARMUP_FORWARD": "1"}):
            for _ in range(3):
                impl.forward(qkv, cache, selected_indices=selected)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = impl.forward(qkv, cache, selected_indices=selected)
        for lengths, prefixes in (
            ([1, lanes], [7, 5]),
            ([min(3, lanes), min(2, lanes)], [5, 7]),
            ([lanes, 0], [7, 0]),
        ):
            inputs.input_lengths_device.copy_(
                torch.tensor(lengths, device=_DEV, dtype=torch.int32)
            )
            inputs.prefix_lengths_device.copy_(
                torch.tensor(prefixes, device=_DEV, dtype=torch.int32)
            )
            inputs.cu_seqlens_device.copy_(
                torch.tensor(
                    [0, lengths[0], sum(lengths)], device=_DEV, dtype=torch.int32
                )
            )
            table.copy_(table.flip(0))
            qkv.normal_()
            graph.replay()
            expected = _ragged_paged_reference(
                qkv[: sum(lengths)],
                cache.kv_cache_base,
                table,
                torch.tensor(prefixes),
                torch.tensor(lengths),
                selected[: sum(lengths)],
            )
            torch.testing.assert_close(
                output[: sum(lengths)], expected, rtol=0.02, atol=0.03
            )
            self.assertTrue(torch.all(output[sum(lengths) :] == 0).item())

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_decode_graph_replays_updated_lengths_pages_and_selection(self):
        impl = self._decode_impl(batch=1, graph=True)
        self.assertTrue(impl.support_cuda_graph())
        cache = SimpleNamespace(
            kv_cache_base=torch.randn(
                4, 2, _H_KV, 4, _D, dtype=torch.bfloat16, device=_DEV
            )
        )
        qkv = torch.randn(1, (_H_Q + 2 * _H_KV) * _D, dtype=torch.bfloat16, device=_DEV)
        selected = torch.tensor([[[0, 2, 4, -1]]], dtype=torch.int32, device=_DEV)
        with patch.dict(os.environ, {"RTP_LLM_CUDA_GRAPH_WARMUP_FORWARD": "1"}):
            impl.forward(qkv, cache, selected_indices=selected)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            got = impl.forward(qkv, cache, selected_indices=selected)

        qkv.copy_(torch.randn_like(qkv.float()).bfloat16())
        selected.copy_(torch.tensor([[[0, 3, 5, -1]]], device=_DEV))
        impl.attn_inputs.sequence_lengths[0] = 5
        impl.attn_inputs.sequence_lengths_plus_1_device.fill_(6)
        impl.attn_inputs.kv_cache_kernel_block_id_device[0].copy_(
            torch.tensor([3, 2, 1], dtype=torch.int32, device=_DEV)
        )
        graph.replay()
        torch.cuda.synchronize()
        # Keep capture-time CPU lengths stale until the replay has finished.
        impl.attn_inputs.sequence_lengths[0] = 5

        eager = self._decode_impl(batch=1)
        eager.attn_inputs.sequence_lengths = impl.attn_inputs.sequence_lengths
        eager.attn_inputs.kv_cache_kernel_block_id_device = (
            impl.attn_inputs.kv_cache_kernel_block_id_device
        )
        expected = eager.forward(qkv, cache, selected_indices=selected)
        torch.testing.assert_close(got, expected, atol=2e-2, rtol=2e-2)

    def test_decode_graph_accepts_padded_batch(self):
        attn_configs, attn_inputs = _configs(is_prefill=False)
        attn_inputs.is_cuda_graph = True
        attn_inputs.is_s_padded = True
        with patch.object(
            sparse_gqa_impl, "FusedRopeKVCacheDecodeOp", self._IdentityDecodeWriter
        ):
            impl = SparseGqaFmhaImpl(attn_configs, attn_inputs)
        self.assertTrue(impl.support_cuda_graph())

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_decode_graph_masks_stale_selection_in_padding_rows(self):
        impl = self._decode_impl(batch=2, graph=True)
        table = impl.attn_inputs.kv_cache_kernel_block_id_device.clone()
        cache = SimpleNamespace(
            kv_cache_base=torch.randn(
                7, 2, _H_KV, 4, _D, dtype=torch.bfloat16, device=_DEV
            )
        )
        qkv = torch.randn(2, (_H_Q + 2 * _H_KV) * _D, dtype=torch.bfloat16, device=_DEV)
        selected = torch.tensor(
            [[[0, 2, 4, -1]], [[0, 2, 4, -1]]], dtype=torch.int32, device=_DEV
        )
        with patch.dict(os.environ, {"RTP_LLM_CUDA_GRAPH_WARMUP_FORWARD": "1"}):
            impl.forward(qkv, cache, selected_indices=selected)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = impl.forward(qkv, cache, selected_indices=selected)
        for live_batch in (1, 2, 1):
            impl.attn_inputs.sequence_lengths_plus_1_device.fill_(1)
            impl.attn_inputs.sequence_lengths_plus_1_device[:live_batch].fill_(8)
            impl.attn_inputs.kv_cache_kernel_block_id_device.copy_(table)
            impl.attn_inputs.kv_cache_kernel_block_id_device[live_batch:].zero_()
            graph.replay()
            eager = self._decode_impl(batch=live_batch)
            eager.attn_inputs.sequence_lengths.fill_(7)
            eager.attn_inputs.kv_cache_kernel_block_id_device = table[:live_batch]
            expected = eager.forward(
                qkv[:live_batch], cache, selected_indices=selected[:live_batch]
            )
            torch.testing.assert_close(
                actual[:live_batch], expected, rtol=0.02, atol=0.03
            )
            self.assertTrue(bool((actual[live_batch:] == 0).all().item()))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_target_graph_replays_updated_prefix_and_main_pages(self):
        attn_configs, inputs = _configs(is_prefill=True)
        inputs.is_target_verify = True
        inputs.is_cuda_graph = True
        inputs.is_s_padded = True
        inputs.input_lengths = torch.tensor([4], dtype=torch.int32).pin_memory()
        inputs.prefix_lengths = torch.tensor([8], dtype=torch.int32).pin_memory()
        inputs.prefix_lengths_device = inputs.prefix_lengths.to(_DEV)
        inputs.sequence_lengths = torch.empty(0, dtype=torch.int32).pin_memory()
        inputs.kv_cache_kernel_block_id_device = torch.tensor(
            [[1, 2, 3]], dtype=torch.int32, device=_DEV
        )
        with patch.object(
            sparse_gqa_impl, "FusedRopeKVCachePrefillOpQKVOut", self._IdentityRopeWriter
        ):
            impl = SparseGqaFmhaImpl(attn_configs, inputs)
        self.assertTrue(impl.support_cuda_graph())
        cache = SimpleNamespace(
            kv_cache_base=torch.randn(
                4, 2, _H_KV, 4, _D, dtype=torch.bfloat16, device=_DEV
            )
        )
        qkv = torch.randn(4, (_H_Q + 2 * _H_KV) * _D, dtype=torch.bfloat16, device=_DEV)
        selected = torch.tensor(
            [[[0, 4, 8, -1], [0, 4, 8, 9], [0, 4, 8, 10], [0, 4, 8, 11]]],
            dtype=torch.int32,
            device=_DEV,
        )
        runtime = SimpleNamespace(
            main_cache=cache,
            main_inputs=inputs,
            validate_before_projection=lambda **kwargs: None,
        )

        def forward(instance, runtime_context):
            instance.validate_qsa_before_side_write(
                runtime_context,
                object(),
                torch.empty(4, 16, dtype=torch.bfloat16, device=_DEV),
            )
            return instance.forward(qkv, cache, selected_indices=selected)

        with patch.dict(os.environ, {"RTP_LLM_CUDA_GRAPH_WARMUP_FORWARD": "1"}):
            forward(impl, runtime)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            got = forward(impl, runtime)

        qkv.copy_(torch.randn_like(qkv.float()).bfloat16())
        inputs.prefix_lengths[0] = 7
        inputs.prefix_lengths_device.fill_(7)
        inputs.kv_cache_kernel_block_id_device[0].copy_(
            torch.tensor([3, 2, 1], dtype=torch.int32, device=_DEV)
        )
        selected.copy_(
            torch.tensor(
                [[[0, 4, 7, -1], [0, 4, 7, 8], [0, 4, 7, 9], [0, 4, 7, 10]]],
                dtype=torch.int32,
                device=_DEV,
            )
        )
        graph.replay()

        eager_configs, eager_inputs = _configs(is_prefill=True)
        eager_inputs.is_target_verify = True
        eager_inputs.input_lengths = inputs.input_lengths
        eager_inputs.prefix_lengths = inputs.prefix_lengths
        eager_inputs.sequence_lengths = inputs.sequence_lengths
        eager_inputs.kv_cache_kernel_block_id_device = (
            inputs.kv_cache_kernel_block_id_device
        )
        with patch.object(
            sparse_gqa_impl, "FusedRopeKVCachePrefillOpQKVOut", self._IdentityRopeWriter
        ):
            eager = SparseGqaFmhaImpl(eager_configs, eager_inputs)
        eager_runtime = SimpleNamespace(
            main_cache=cache,
            main_inputs=eager_inputs,
            validate_before_projection=lambda **kwargs: None,
        )
        expected = forward(eager, eager_runtime)
        torch.testing.assert_close(got, expected, atol=2e-2, rtol=2e-2)

    def test_main_cache_phase_is_marked_before_fused_writer(self):
        impl = self._impl(batch=1, seq_len=1)
        impl.rope_kvcache_impl = self._FailingRopeWriter()
        impl.begin_qsa_cache_transaction()

        with self.assertRaisesRegex(RuntimeError, "fused writer failure"):
            impl.forward(
                torch.randn(1, (_H_Q + 2 * _H_KV) * _D),
                selected_indices=torch.zeros(1, 1, dtype=torch.int32),
            )

        self.assertTrue(impl.qsa_main_cache_mutation_started())

    def test_forward_matches_the_torch_reference(self):
        torch.manual_seed(0)
        batch, seq_len, k_sel = 1, 8, 16
        impl = self._impl(batch, seq_len)

        tokens = batch * seq_len
        qkv = (torch.randn(tokens, (_H_Q + 2 * _H_KV) * _D, device=_DEV) * 0.3).to(
            torch.bfloat16
        )
        sel = -torch.ones(batch, seq_len, k_sel, dtype=torch.int32, device=_DEV)
        for s in range(seq_len):
            n = min(k_sel, s + 1)
            sel[0, s, :n] = torch.arange(n, device=_DEV, dtype=torch.int32)

        out = impl.forward(qkv, kv_cache=None, layer_idx=0, selected_indices=sel)

        # Independent path: split/reshape here, call the reference directly.
        q_width = _H_Q * _D
        kv_width = _H_KV * _D
        q, k, v = torch.split(qkv, [q_width, kv_width, kv_width], dim=-1)
        q = q.reshape(batch, seq_len, _H_Q, _D).transpose(1, 2).contiguous()
        k = k.reshape(batch, seq_len, _H_KV, _D).transpose(1, 2).contiguous()
        v = v.reshape(batch, seq_len, _H_KV, _D).transpose(1, 2).contiguous()
        ref = sparse_prefill_attn_torch_reference(q, k, v, sel)
        ref = ref.transpose(1, 2).reshape(tokens, q_width)

        torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_sm90_tp2_prefill_reads_packed_views_and_ragged_offsets(self):
        if torch.version.hip is not None or torch.cuda.get_device_capability()[0] != 9:
            self.skipTest("requires SM90")
        from rtp_llm.models_py.kernels.cuda.qsa import sparse_fmha
        from rtp_llm.models_py.kernels.cuda.qsa.sparse_prefill_sm90 import (
            supports_sm90_sparse_prefill,
        )

        heads, kv_heads, dim = 12, 1, 256
        q_width, kv_width = heads * dim, kv_heads * dim
        for lengths in ((129,), (129, 133), (127, 129)):
            with self.subTest(lengths=lengths):
                torch.manual_seed(908)
                configs, inputs = _configs()
                configs.head_num, configs.kv_head_num = heads, kv_heads
                inputs.input_lengths = torch.tensor(lengths, dtype=torch.int32)
                inputs.prefix_lengths = torch.zeros(len(lengths), dtype=torch.int32)
                with patch.object(
                    sparse_gqa_impl,
                    "FusedRopeKVCachePrefillOpQKVOut",
                    self._IdentityRopeWriter,
                ):
                    impl = SparseGqaFmhaImpl(configs, inputs)
                tokens = sum(lengths)
                backing = torch.randn(
                    tokens + 2,
                    q_width + 2 * kv_width,
                    device=_DEV,
                    dtype=torch.bfloat16,
                )
                qkv = backing[1 : tokens + 1]
                self.assertGreater(qkv.storage_offset(), 0)
                selected = torch.full(
                    (tokens, 2051), -1, device=_DEV, dtype=torch.int32
                )
                expected, offset = [], 0
                for length in lengths:
                    for row in range(length):
                        complete = (row + 1) // 4 * 4
                        selected[offset + row, :complete] = torch.arange(
                            complete, device=_DEV, dtype=torch.int32
                        )
                        tail = row + 1 - complete
                        selected[offset + row, 2048 : 2048 + tail] = torch.arange(
                            complete, row + 1, device=_DEV, dtype=torch.int32
                        )
                    q, k, v = torch.split(
                        qkv[offset : offset + length], [q_width, kv_width, kv_width], -1
                    )
                    logical = [
                        value.reshape(1, length, h, dim).transpose(1, 2)
                        for value, h in ((q, heads), (k, kv_heads), (v, kv_heads))
                    ]
                    ref = sparse_prefill_attn_torch_reference(
                        *(t.double() for t in logical),
                        selected[offset : offset + length].unsqueeze(0),
                    )
                    expected.append(ref.transpose(1, 2).reshape(length, q_width))
                    offset += length
                calls = []
                original = sparse_fmha.sparse_prefill_attn

                def record_call(q, k, v, ids, **kwargs):
                    supported = supports_sm90_sparse_prefill(q, k, v, ids)
                    calls.append(
                        (
                            supported,
                            q.data_ptr(),
                            k.data_ptr(),
                            v.data_ptr(),
                            q.is_contiguous(),
                            k.is_contiguous(),
                            v.is_contiguous(),
                        )
                    )
                    return original(q, k, v, ids, **kwargs)

                impl.set_trusted_selected_indices(selected)
                with patch.object(
                    sparse_fmha, "sparse_prefill_attn", side_effect=record_call
                ):
                    actual = impl.forward(qkv)
                torch.testing.assert_close(
                    actual.double(), torch.cat(expected), atol=0.0078125, rtol=0.008
                )
                self.assertEqual(len(calls), len(lengths))
                offset = 0
                for length, call_info in zip(lengths, calls):
                    supported, q_ptr, k_ptr, v_ptr, *contiguous = call_info
                    self.assertEqual(supported, length >= 128)
                    if supported:
                        expected_q_ptr = (
                            qkv.data_ptr() + offset * qkv.stride(0) * qkv.element_size()
                        )
                        self.assertEqual(
                            (q_ptr, k_ptr, v_ptr),
                            (
                                expected_q_ptr,
                                expected_q_ptr + q_width * 2,
                                expected_q_ptr + (q_width + kv_width) * 2,
                            ),
                        )
                        self.assertEqual(contiguous, [False, False, False])
                    else:
                        self.assertEqual(contiguous, [True, True, True])
                    offset += length
                self.assertIsNone(impl._selected_indices)

    def test_missing_selection_is_rejected(self):
        impl = self._impl()
        qkv = torch.zeros(8, (_H_Q + 2 * _H_KV) * _D, device=_DEV).to(torch.bfloat16)
        with self.assertRaisesRegex(ValueError, "selected_indices"):
            impl.forward(qkv, kv_cache=None, layer_idx=0)

    def test_target_verify_must_use_context_style_prefill(self):
        attn_configs, attn_inputs = _configs(is_prefill=False)
        attn_inputs.is_target_verify = True
        attn_inputs.input_lengths = torch.tensor([4], dtype=torch.int32)
        attn_inputs.prefix_lengths = torch.tensor([7], dtype=torch.int32)
        attn_inputs.sequence_lengths = torch.empty(0, dtype=torch.int32)

        with patch.object(
            sparse_gqa_impl, "FusedRopeKVCachePrefillOpQKVOut"
        ) as rope_writer:
            with self.assertRaisesRegex(RuntimeError, "context-style prefill"):
                SparseGqaFmhaImpl(attn_configs, attn_inputs)

        rope_writer.assert_not_called()

    def test_target_verify_writes_main_cache_then_uses_paged_prefix(self):
        batch, query_len, selected_width = 1, 4, 7
        attn_configs, attn_inputs = _configs(is_prefill=True)
        attn_inputs.is_target_verify = True
        attn_inputs.input_lengths = torch.tensor([query_len], dtype=torch.int32)
        attn_inputs.prefix_lengths = torch.tensor([7], dtype=torch.int32)
        attn_inputs.sequence_lengths = torch.empty(0, dtype=torch.int32)
        attn_inputs.kv_cache_kernel_block_id_device = torch.tensor(
            [[1, 2, 3]], dtype=torch.int32, device=_DEV
        )
        events = []

        class _RecordingWriter(self._IdentityRopeWriter):
            def forward(inner_self, qkv, kv_cache, params):
                events.append("main_rope_kv_write")
                return qkv

        observed = {}

        def _paged(q, cache, block_table, kv_lens, indices, **kwargs):
            events.append("paged_read")
            observed.update(
                q_shape=tuple(q.shape),
                kv_lens=kv_lens.cpu(),
                indices_shape=tuple(indices.shape),
            )
            return q

        with (
            patch.object(
                sparse_gqa_impl,
                "FusedRopeKVCachePrefillOpQKVOut",
                _RecordingWriter,
            ),
            patch.object(
                sparse_gqa_impl.common,
                "apply_write_cache_store",
                side_effect=lambda *args: events.append("cache_store"),
            ),
            patch(
                "rtp_llm.models_py.kernels.cuda.qsa.sparse_paged_fmha."
                "sparse_paged_gqa_attn",
                side_effect=_paged,
            ),
        ):
            impl = SparseGqaFmhaImpl(attn_configs, attn_inputs)
            qkv = torch.randn(
                batch * query_len,
                (_H_Q + 2 * _H_KV) * _D,
                dtype=torch.bfloat16,
                device=_DEV,
            )
            selected = torch.zeros(
                batch * query_len,
                selected_width,
                dtype=torch.int32,
                device=_DEV,
            )
            cache = SimpleNamespace(
                kv_cache_base=torch.zeros(
                    4, 2, _H_KV, 4, _D, dtype=torch.bfloat16, device=_DEV
                )
            )
            output = impl.forward(qkv, cache, selected_indices=selected)

        self.assertEqual(output.shape, (batch * query_len, _H_Q * _D))
        self.assertEqual(events, ["main_rope_kv_write", "cache_store", "paged_read"])
        self.assertEqual(observed["q_shape"], (batch, _H_Q, query_len, _D))
        self.assertEqual(observed["indices_shape"], (batch, query_len, selected_width))
        torch.testing.assert_close(
            observed["kv_lens"],
            torch.tensor([[8, 9, 10, 11]], dtype=torch.int32),
        )

    def test_target_verify_rejects_bad_stored_selection_before_main_write(self):
        batch, query_len = 1, 4
        attn_configs, attn_inputs = _configs(is_prefill=True)
        attn_inputs.is_target_verify = True
        attn_inputs.input_lengths = torch.tensor([query_len], dtype=torch.int32)
        attn_inputs.prefix_lengths = torch.tensor([7], dtype=torch.int32)
        attn_inputs.sequence_lengths = torch.empty(0, dtype=torch.int32)
        attn_inputs.kv_cache_kernel_block_id_device = torch.tensor(
            [[1, 2, 3]], dtype=torch.int32, device=_DEV
        )
        events = []

        class _RecordingWriter(self._IdentityRopeWriter):
            def forward(inner_self, qkv, kv_cache, params):
                events.append("main_rope_kv_write")
                return qkv

        with (
            patch.object(
                sparse_gqa_impl,
                "FusedRopeKVCachePrefillOpQKVOut",
                _RecordingWriter,
            ),
            patch.object(
                sparse_gqa_impl.common,
                "apply_write_cache_store",
                side_effect=lambda *args: events.append("cache_store"),
            ),
        ):
            impl = SparseGqaFmhaImpl(attn_configs, attn_inputs)
            qkv = torch.randn(
                batch * query_len,
                (_H_Q + 2 * _H_KV) * _D,
                dtype=torch.bfloat16,
                device=_DEV,
            )
            malformed = torch.zeros(
                batch * query_len - 1, 7, dtype=torch.int32, device=_DEV
            )
            impl.set_selected_indices(malformed)
            cache = SimpleNamespace(
                kv_cache_base=torch.zeros(
                    4, 2, _H_KV, 4, _D, dtype=torch.bfloat16, device=_DEV
                )
            )

            with self.assertRaisesRegex(ValueError, "one row per token"):
                impl.forward(qkv, cache)

        self.assertEqual(events, [])
        self.assertIs(impl._selected_indices, malformed)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_target_verify_prevalidates_packed_and_hnd_main_cache_layouts(self):
        batch, query_len = 1, 4
        attn_configs, attn_inputs = _configs(is_prefill=True)
        attn_inputs.is_target_verify = True
        attn_inputs.input_lengths = torch.tensor([query_len], dtype=torch.int32)
        attn_inputs.prefix_lengths = torch.tensor([7], dtype=torch.int32, device=_DEV)
        attn_inputs.sequence_lengths = torch.empty(0, dtype=torch.int32)
        attn_inputs.kv_cache_kernel_block_id_device = torch.tensor(
            [[1, 2, 3]], dtype=torch.int32, device=_DEV
        )
        with patch.object(
            sparse_gqa_impl,
            "FusedRopeKVCachePrefillOpQKVOut",
            self._IdentityRopeWriter,
        ):
            impl = SparseGqaFmhaImpl(attn_configs, attn_inputs)

        required_width = 2 * _H_KV * 4 * _D
        backing = torch.zeros(4, required_width + 8, dtype=torch.bfloat16, device=_DEV)
        padded_rows = backing[:, :required_width]
        self.assertFalse(padded_rows.is_contiguous())
        events = []
        runtime = SimpleNamespace(
            main_cache=SimpleNamespace(kv_cache_base=padded_rows),
            main_inputs=attn_inputs,
            validate_before_projection=lambda **kwargs: events.append("side"),
        )
        hidden = torch.zeros(batch * query_len, 16, dtype=torch.bfloat16, device=_DEV)

        impl.validate_qsa_before_side_write(runtime, object(), hidden)
        self.assertEqual(events, ["side"])

        malformed_hnd = torch.zeros(
            4, 2, _H_KV, 4, _D, dtype=torch.bfloat16, device=_DEV
        ).transpose(1, 2)
        runtime.main_cache = SimpleNamespace(kv_cache_base=malformed_hnd)
        with self.assertRaisesRegex(RuntimeError, "HND inner layout"):
            impl.validate_qsa_before_side_write(runtime, object(), hidden)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_decode_does_not_skip_main_cache_preflight(self):
        impl = self._decode_impl(batch=1)
        events = []
        runtime = SimpleNamespace(
            main_cache=SimpleNamespace(
                kv_cache_base=torch.zeros(1, dtype=torch.bfloat16, device=_DEV)
            ),
            main_inputs=impl.attn_inputs,
            validate_before_projection=lambda **kwargs: events.append("side"),
        )
        hidden = torch.zeros(1, 16, dtype=torch.bfloat16, device=_DEV)

        with self.assertRaisesRegex(RuntimeError, "packed 2-D or HND 5-D"):
            impl.validate_qsa_before_side_write(runtime, object(), hidden)

        self.assertEqual(events, ["side"])

    def test_ragged_packed_selection_matches_per_request_reference(self):
        impl = self._impl(batch=2, seq_len=4)
        impl.attn_inputs.input_lengths = torch.tensor([3, 5], dtype=torch.int32)
        qkv = torch.randn(8, (_H_Q + 2 * _H_KV) * _D, device=_DEV, dtype=torch.bfloat16)
        selected = torch.full((8, 5), -1, device=_DEV, dtype=torch.int32)
        offset = 0
        for seq_len in (3, 5):
            for row in range(seq_len):
                selected[offset + row, : row + 1] = torch.arange(
                    row + 1, device=_DEV, dtype=torch.int32
                )
            offset += seq_len

        got = impl.forward(qkv, selected_indices=selected)

        q_width = _H_Q * _D
        kv_width = _H_KV * _D
        q, k, v = torch.split(qkv, [q_width, kv_width, kv_width], dim=-1)
        expected = []
        offset = 0
        for seq_len in (3, 5):
            end = offset + seq_len
            seq_q = q[offset:end].reshape(1, seq_len, _H_Q, _D).transpose(1, 2)
            seq_k = k[offset:end].reshape(1, seq_len, _H_KV, _D).transpose(1, 2)
            seq_v = v[offset:end].reshape(1, seq_len, _H_KV, _D).transpose(1, 2)
            seq_out = sparse_prefill_attn_torch_reference(
                seq_q.contiguous(),
                seq_k.contiguous(),
                seq_v.contiguous(),
                selected[offset:end].unsqueeze(0),
            )
            expected.append(seq_out.transpose(1, 2).reshape(seq_len, q_width))
            offset = end
        torch.testing.assert_close(got, torch.cat(expected), atol=1e-2, rtol=1e-2)

    def test_mtp_incremental_ragged_prefill_reads_paged_prefix(self):
        torch.manual_seed(31)
        input_lengths = torch.tensor([3, 2], dtype=torch.int32)
        prefixes = torch.tensor([3, 7], dtype=torch.int32)
        cu_seqlens = torch.tensor([0, 3, 5], dtype=torch.int32, device=_DEV)
        block_table = torch.tensor(
            [[1, 2, 3], [4, 5, 6]], dtype=torch.int32, device=_DEV
        )
        attn_configs, attn_inputs = _configs(is_prefill=True)
        attn_inputs.input_lengths = input_lengths
        attn_inputs.prefix_lengths = prefixes
        attn_inputs.cu_seqlens_device = cu_seqlens
        attn_inputs.kv_cache_kernel_block_id_device = block_table
        with patch.object(
            sparse_gqa_impl,
            "FusedRopeKVCachePrefillOpQKVOut",
            self._IdentityRopeWriter,
        ):
            impl = SparseGqaFmhaImpl(attn_configs, attn_inputs)
        impl.set_mtp_draft_mode(True)

        qkv = torch.randn(
            5,
            (_H_Q + 2 * _H_KV) * _D,
            dtype=torch.bfloat16,
            device=_DEV,
        )
        cache = torch.randn(7, 2, _H_KV, 4, _D, dtype=torch.bfloat16, device=_DEV)
        _write_packed_kv_to_cache(qkv, cache, block_table, prefixes, input_lengths)
        selected = torch.full((5, 6), -1, dtype=torch.int32, device=_DEV)
        selected[0, :4] = torch.tensor([0, 1, 2, 3], device=_DEV)
        selected[1, :5] = torch.tensor([0, 1, 2, 3, 4], device=_DEV)
        selected[2, :5] = torch.tensor([0, 2, 3, 4, 5], device=_DEV)
        selected[3, :5] = torch.tensor([0, 2, 4, 6, 7], device=_DEV)
        selected[4, :5] = torch.tensor([1, 3, 5, 7, 8], device=_DEV)
        expected = _ragged_paged_reference(
            qkv, cache, block_table, prefixes, input_lengths, selected
        )
        # Request 0 reads only its first two columns, including the live tail.
        block_table[0, -1] = 1000
        calls = []

        def _record_paged(q, paged_cache, table, kv_lens, indices, **kwargs):
            calls.append((tuple(q.shape), kv_lens.cpu().tolist(), tuple(indices.shape)))
            return sparse_paged_gqa_attn(
                q, paged_cache, table, kv_lens, indices, **kwargs
            )

        calls.clear()
        with (
            patch(
                "rtp_llm.models_py.kernels.cuda.qsa.sparse_fmha." "sparse_prefill_attn",
                side_effect=AssertionError("local sparse prefill must not run"),
            ),
            patch(
                "rtp_llm.models_py.kernels.cuda.qsa.sparse_paged_fmha."
                "sparse_paged_gqa_attn",
                side_effect=_record_paged,
            ),
        ):
            got = impl.forward(
                qkv,
                kv_cache=SimpleNamespace(kv_cache_base=cache),
                selected_indices=selected,
            )

        torch.testing.assert_close(got, expected, atol=2e-2, rtol=2e-2)
        self.assertEqual(calls, [((2, _H_Q, 3, _D), [[4, 5, 6], [8, 9, 0]], (2, 3, 6))])

    def _incremental_plan_case(self):
        configs, inputs = _configs(is_prefill=True)
        inputs.input_lengths = torch.tensor([3, 2], dtype=torch.int32)
        inputs.prefix_lengths = torch.tensor([3, 7], dtype=torch.int32)
        inputs.cu_seqlens_device = torch.tensor(
            [0, 3, 5], device=_DEV, dtype=torch.int32
        )
        inputs.kv_cache_kernel_block_id_device = torch.tensor(
            [[1, 2, 3], [4, 5, 6]], device=_DEV, dtype=torch.int32
        )
        with patch.object(
            sparse_gqa_impl, "FusedRopeKVCachePrefillOpQKVOut", self._IdentityRopeWriter
        ):
            impl = SparseGqaFmhaImpl(configs, inputs)
        qkv = torch.randn(5, (_H_Q + 2 * _H_KV) * _D, device=_DEV, dtype=torch.bfloat16)
        cache = SimpleNamespace(
            kv_cache_base=torch.randn(
                7, 2, _H_KV, 4, _D, device=_DEV, dtype=torch.bfloat16
            )
        )
        selected = torch.full((5, 6), -1, device=_DEV, dtype=torch.int32)
        selected[:, 0] = 0
        return impl, qkv, cache, selected

    def test_fallback_geometry_has_one_read_and_preserves_wide_lengths(self):
        from rtp_llm.models_py.modules.qwen4_exp.qsa import fmha_validation

        impl, qkv, cache, _ = self._incremental_plan_case()
        prefixes = impl.attn_inputs.prefix_lengths.to(device=_DEV, dtype=torch.int64)
        lengths = impl.attn_inputs.input_lengths.to(device=_DEV, dtype=torch.int64)
        original_item = torch.Tensor.item
        reads = []

        def item(tensor, *args, **kwargs):
            if tensor.is_cuda:
                reads.append(tensor.numel())
            return original_item(tensor, *args, **kwargs)

        def validate():
            return impl._validate_main_paged_geometry(
                cache.kv_cache_base,
                impl.attn_inputs.kv_cache_kernel_block_id_device,
                prefixes,
                lengths,
                qkv.device,
            )

        with patch.object(
            fmha_validation, "_try_validate_main_paged_geometry", return_value=None
        ):
            with patch.object(torch.Tensor, "item", item):
                self.assertEqual(validate(), 4)
            self.assertEqual(reads, [1])
            for invalid in (2**32 + 3, torch.iinfo(torch.int64).max):
                prefixes[0] = invalid
                with self.assertRaisesRegex(RuntimeError, "cover the visible KV"):
                    validate()
            prefixes[0] = -1
            with self.assertRaisesRegex(RuntimeError, "non-negative"):
                validate()

    def test_device_incremental_partition_and_verdict_share_one_read(self):
        impl, qkv, cache, selected = self._incremental_plan_case()
        impl.attn_inputs.input_lengths = impl.attn_inputs.input_lengths.cuda()
        impl.attn_inputs.prefix_lengths = impl.attn_inputs.prefix_lengths.cuda()
        original_item, original_tolist = torch.Tensor.item, torch.Tensor.tolist
        reads = []

        def item(tensor, *args, **kwargs):
            if tensor.is_cuda:
                reads.append("item")
            return original_item(tensor, *args, **kwargs)

        def tolist(tensor, *args, **kwargs):
            if tensor.is_cuda:
                reads.append("tolist")
            return original_tolist(tensor, *args, **kwargs)

        with (
            patch.object(torch.Tensor, "item", item),
            patch.object(torch.Tensor, "tolist", tolist),
        ):
            plan = impl._prepare_incremental_prefill_inputs(qkv, cache, selected)
        self.assertEqual(reads, ["tolist"])
        self.assertEqual([(r.start, r.end) for r in plan.requests], [(0, 3), (3, 5)])
        impl.attn_inputs.cu_seqlens_device[1] = 2
        with self.assertRaisesRegex(ValueError, "cu_seqlens"):
            impl._prepare_incremental_prefill_inputs(qkv, cache, selected)
        impl.attn_inputs.cu_seqlens_device[1] = 3
        selected[3, 0] = 8
        with self.assertRaisesRegex(ValueError, "visible KV"):
            impl._prepare_incremental_prefill_inputs(qkv, cache, selected)
        selected[3, 0] = -2
        with self.assertRaisesRegex(ValueError, "padding"):
            impl._prepare_incremental_prefill_inputs(qkv, cache, selected)
        selected[3, 0] = -1
        impl.attn_inputs.prefix_lengths.zero_()
        with self.assertRaisesRegex(RuntimeError, "explicit prefix"):
            impl._prepare_incremental_prefill_inputs(qkv, cache, selected)

    def test_paged_verdict_ors_repeated_request_error_bits(self):
        from rtp_llm.models_py.kernels.cuda.qsa.paged_validation import (
            geometry_flags,
            validate_geometry,
        )

        table = torch.zeros((2, 2), device=_DEV, dtype=torch.int32)
        lengths = torch.ones(2, device=_DEV, dtype=torch.int32)
        prefixes = torch.zeros_like(lengths)
        flags = geometry_flags(lengths, prefixes, table, 4, 8, False)
        self.assertEqual(flags.shape, torch.Size([]))
        self.assertEqual(flags.item(), 32)
        with self.assertRaisesRegex(RuntimeError, "unallocated"):
            validate_geometry(lengths, prefixes, table, 4, 8, False)
        prefixes.fill_(-1)
        self.assertTrue(
            int(geometry_flags(lengths, prefixes, table, 4, 8, False).item()) & 1
        )

    def test_paged_geometry_rechecks_strided_metadata_and_visible_pages(self):
        for device in ("cpu", _DEV):
            for dtype in (torch.int32, torch.int64):
                with self.subTest(device=device, dtype=dtype):
                    impl, qkv, cache, _ = self._incremental_plan_case()
                    table_storage = torch.full(
                        (2, 9), -1000, device=_DEV, dtype=torch.int32
                    )
                    table = table_storage[:, 1:7:2]
                    table.copy_(impl.attn_inputs.kv_cache_kernel_block_id_device)
                    metadata = torch.full((2, 4), -1000, device=device, dtype=dtype)
                    prefixes, lengths = metadata[:, 0], metadata[:, 2]
                    prefixes.copy_(torch.tensor([3, 7], device=device, dtype=dtype))
                    lengths.copy_(torch.tensor([3, 2], device=device, dtype=dtype))

                    def validate():
                        return impl._validate_main_paged_geometry(
                            cache.kv_cache_base, table, prefixes, lengths, qkv.device
                        )

                    self.assertEqual(validate(), 4)
                    table[0, -1] = 1000
                    self.assertEqual(validate(), 4)
                    table[0, 1] = 1000
                    with self.assertRaisesRegex(RuntimeError, "physical block"):
                        validate()
                    table[0, 1] = 2
                    table[1, 0] = 0
                    with self.assertRaisesRegex(RuntimeError, "visible KV"):
                        validate()
                    impl.attn_inputs.is_s_padded = True
                    table[1].zero_()
                    prefixes[1] = 100000
                    self.assertEqual(validate(), 4)
                    table[1, 0] = 4
                    with self.assertRaisesRegex(RuntimeError, "cover the visible KV"):
                        validate()

    def test_graph_paged_geometry_uses_current_host_values_without_device_readback(
        self,
    ):
        impl, qkv, cache, _ = self._incremental_plan_case()
        inputs = impl.attn_inputs
        original_item = torch.Tensor.item

        def host_item(tensor, *args, **kwargs):
            if tensor.is_cuda:
                raise AssertionError("Graph validation must not read device values")
            return original_item(tensor, *args, **kwargs)

        def validate():
            return impl._validate_main_paged_geometry(
                cache.kv_cache_base,
                inputs.kv_cache_kernel_block_id_device,
                inputs.prefix_lengths,
                inputs.input_lengths,
                qkv.device,
                graph_capture=True,
            )

        tick = torch.zeros(1, device=_DEV)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream), patch.object(torch.Tensor, "item", host_item):
            self.assertEqual(validate(), 4)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                self.assertEqual(validate(), 4)
                tick.add_(1)
        torch.cuda.current_stream().wait_stream(stream)
        graph.replay()
        torch.testing.assert_close(tick, torch.ones_like(tick))
        inputs.prefix_lengths[0] = 12
        with self.assertRaisesRegex(RuntimeError, "cover the visible KV"):
            validate()

    def test_incremental_overflow_is_rejected_before_main_writer(self):
        if torch.cuda.get_device_capability() != (12, 0):
            self.skipTest("SM120 paged geometry overflow validation")
        for device in ("cpu", _DEV):
            for dtype in (torch.int32, torch.int64):
                with self.subTest(device=device, dtype=dtype):
                    impl, qkv, cache, selected = self._incremental_plan_case()
                    impl.attn_inputs.input_lengths = impl.attn_inputs.input_lengths.to(
                        device=device, dtype=dtype
                    )
                    impl.attn_inputs.prefix_lengths = torch.tensor(
                        [2147483647, 7], device=device, dtype=dtype
                    )
                    original = cache.kv_cache_base.clone()
                    with self.assertRaisesRegex(RuntimeError, "cover the visible KV"):
                        impl._validate_main_paged_geometry(
                            cache.kv_cache_base,
                            impl.attn_inputs.kv_cache_kernel_block_id_device,
                            impl.attn_inputs.prefix_lengths,
                            impl.attn_inputs.input_lengths,
                            qkv.device,
                        )
                    with patch.object(
                        impl.rope_kvcache_impl,
                        "forward",
                        side_effect=AssertionError("writer must not run"),
                    ) as writer:
                        with self.assertRaises((ValueError, RuntimeError)):
                            impl.forward(qkv, cache, selected_indices=selected)
                        writer.assert_not_called()
                    self.assertFalse(impl.qsa_main_cache_mutation_started())
                    torch.testing.assert_close(
                        cache.kv_cache_base, original, atol=0, rtol=0
                    )

    def test_incremental_plan_refreshes_host_and_device_metadata(self):
        impl, qkv, cache, selected = self._incremental_plan_case()
        plan = impl._prepare_incremental_prefill_inputs(qkv, cache, selected)
        self.assertEqual(
            [r.kv_lens.tolist() for r in plan.requests], [[[4, 5, 6]], [[8, 9]]]
        )
        self.assertIs(plan.cu_seqlens, impl.attn_inputs.cu_seqlens_device)
        # Reusing storage must not reuse a previously validated partition.
        impl.attn_inputs.cu_seqlens_device[1] = 2
        with self.assertRaisesRegex(ValueError, "cu_seqlens"):
            impl._prepare_incremental_prefill_inputs(qkv, cache, selected)
        impl.attn_inputs.input_lengths.copy_(torch.tensor([2, 3], dtype=torch.int32))
        plan = impl._prepare_incremental_prefill_inputs(qkv, cache, selected)
        self.assertEqual(
            [(r.start, r.end, r.prefix) for r in plan.requests], [(0, 2, 3), (2, 5, 7)]
        )
        self.assertEqual(
            [r.kv_lens.tolist() for r in plan.requests], [[[4, 5]], [[8, 9, 10]]]
        )
        impl.attn_inputs.prefix_lengths[0] = 2
        plan = impl._prepare_incremental_prefill_inputs(qkv, cache, selected)
        self.assertEqual(plan.requests[0].kv_lens.tolist(), [[3, 4]])

    def test_incremental_plan_preserves_host_snapshot_and_request_access(self):
        impl, qkv, cache, selected = self._incremental_plan_case()
        plan = impl._prepare_incremental_prefill_inputs(qkv, cache, selected)
        impl.attn_inputs.input_lengths.copy_(torch.tensor([2, 3], dtype=torch.int32))
        impl.attn_inputs.prefix_lengths.fill_(1)
        self.assertEqual(plan.lengths_host, (3, 2))
        self.assertEqual(plan.prefixes_host, (3, 7))
        self.assertEqual(len(plan.requests), 2)
        first, last = plan.requests[:]
        self.assertIs(plan.requests[-1], last)
        self.assertIs(plan.requests[0], first)
        self.assertEqual(first.kv_lens.tolist(), [[4, 5, 6]])
        self.assertEqual(last.kv_lens.tolist(), [[8, 9]])
        with self.assertRaises(IndexError):
            _ = plan.requests[2]

    def test_incremental_plan_accepts_strided_and_duplicate_selection(self):
        impl, qkv, cache, _ = self._incremental_plan_case()
        storage = torch.full((5, 12), -99, device=_DEV, dtype=torch.int32)
        selected = storage[:, ::2]
        selected.fill_(-1)
        selected[:, :2] = 0
        plan = impl._prepare_incremental_prefill_inputs(qkv, cache, selected)
        for request in plan.requests:
            torch.testing.assert_close(
                request.selected_indices[0],
                selected[request.start : request.end],
                atol=0,
                rtol=0,
            )
        selected[3, -1] = 8
        with self.assertRaisesRegex(ValueError, "visible KV"):
            impl._prepare_incremental_prefill_inputs(qkv, cache, selected)
        selected[3, -1] = -2
        with self.assertRaisesRegex(ValueError, "padding"):
            impl._prepare_incremental_prefill_inputs(qkv, cache, selected)

    def test_incremental_invalid_inputs_fail_before_main_cache_mutation(self):
        for corruption in (
            "cu_start",
            "cu_end",
            "cu_middle",
            "padding",
            "future",
            "page",
            "capacity_overflow",
        ):
            with self.subTest(corruption=corruption):
                impl, qkv, cache, selected = self._incremental_plan_case()
                original = cache.kv_cache_base.clone()
                if corruption == "cu_start":
                    impl.attn_inputs.cu_seqlens_device[0] = 1
                elif corruption == "cu_end":
                    impl.attn_inputs.cu_seqlens_device[-1] = 6
                elif corruption == "cu_middle":
                    impl.attn_inputs.cu_seqlens_device[1] = -2147483648
                elif corruption == "padding":
                    selected[0, 0] = -2
                elif corruption == "future":
                    selected[3, 0] = 8
                elif corruption == "capacity_overflow":
                    impl.attn_inputs.prefix_lengths[0] = 2147483644
                else:
                    impl.attn_inputs.kv_cache_kernel_block_id_device[1, 0] = 0
                with patch.object(
                    impl.rope_kvcache_impl,
                    "forward",
                    side_effect=AssertionError("writer must not run"),
                ) as writer:
                    with self.assertRaises((ValueError, RuntimeError)):
                        impl.forward(qkv, cache, selected_indices=selected)
                    writer.assert_not_called()
                self.assertFalse(impl.qsa_main_cache_mutation_started())
                torch.testing.assert_close(
                    cache.kv_cache_base, original, atol=0, rtol=0
                )

    def test_incremental_padded_rows_and_strided_page_tables(self):
        impl, qkv, cache, selected = self._incremental_plan_case()
        original = impl.attn_inputs.kv_cache_kernel_block_id_device
        storage = torch.full((2, 6), 1000, device=_DEV, dtype=torch.int32)
        table = storage[:, ::2]
        table.copy_(original)
        impl.attn_inputs.kv_cache_kernel_block_id_device = table
        impl.attn_inputs.is_s_padded = True
        table[1] = 0
        selected[3:] = -1
        plan = impl._prepare_incremental_prefill_inputs(qkv, cache, selected)
        self.assertIs(plan.block_table, table)
        table[1, 0] = 4
        with self.assertRaisesRegex(RuntimeError, "visible KV"):
            impl._prepare_incremental_prefill_inputs(qkv, cache, selected)
        table[1].copy_(original[1])
        plan = impl._prepare_incremental_prefill_inputs(qkv, cache, selected)
        self.assertEqual(plan.requests[1].kv_lens.tolist(), [[8, 9]])

    def test_incremental_device_lengths_keep_general_plan_path(self):
        impl, qkv, cache, selected = self._incremental_plan_case()
        expected = impl._prepare_incremental_prefill_inputs(qkv, cache, selected)
        impl.attn_inputs.input_lengths = impl.attn_inputs.input_lengths.to(_DEV)
        impl.attn_inputs.prefix_lengths = impl.attn_inputs.prefix_lengths.to(_DEV)
        with patch(
            "rtp_llm.models_py.kernels.cuda.qsa.prefill_validation.validate_prefill_inputs",
            side_effect=AssertionError("host plan requires host metadata"),
        ):
            actual = impl._prepare_incremental_prefill_inputs(qkv, cache, selected)
        for a, b in zip(actual.requests, expected.requests):
            self.assertIsNone(a.prefix)
            torch.testing.assert_close(a.kv_lens, b.kv_lens, atol=0, rtol=0)

    def test_nonzero_prefix_requires_the_paged_bridge_not_local_prefill(self):
        events = []

        class _RecordingWriter(self._IdentityRopeWriter):
            def forward(inner_self, qkv, kv_cache, params):
                events.append("main_rope_kv_write")
                return qkv

        attn_configs, attn_inputs = _configs(is_prefill=True)
        attn_inputs.input_lengths = torch.tensor([2], dtype=torch.int32)
        attn_inputs.prefix_lengths = torch.tensor([3], dtype=torch.int32)
        with patch.object(
            sparse_gqa_impl,
            "FusedRopeKVCachePrefillOpQKVOut",
            _RecordingWriter,
        ):
            impl = SparseGqaFmhaImpl(attn_configs, attn_inputs)
        qkv = torch.zeros(
            2,
            (_H_Q + 2 * _H_KV) * _D,
            dtype=torch.bfloat16,
            device=_DEV,
        )
        selected = torch.zeros(2, 1, dtype=torch.int32, device=_DEV)

        with (
            patch.object(
                sparse_gqa_impl.common,
                "apply_write_cache_store",
                side_effect=lambda *args: events.append("cache_store"),
            ),
            patch(
                "rtp_llm.models_py.kernels.cuda.qsa.sparse_fmha." "sparse_prefill_attn",
                side_effect=AssertionError("local sparse prefill must not run"),
            ),
        ):
            # The prefix case must route to the ragged paged bridge; without a
            # main KV cache the bridge refuses before any local prefill or
            # cache write can run.
            with self.assertRaisesRegex(RuntimeError, "requires the main KV cache"):
                impl.forward(qkv, selected_indices=selected)

        self.assertEqual(events, [])

    def test_mtp_draft_prefix_free_prefill_keeps_local_path(self):
        impl = self._impl(batch=2, seq_len=2)
        impl.set_mtp_draft_mode(True)
        qkv = torch.zeros(
            4,
            (_H_Q + 2 * _H_KV) * _D,
            dtype=torch.bfloat16,
            device=_DEV,
        )
        selected = torch.tensor(
            [[0, -1], [0, 1], [0, -1], [0, 1]],
            dtype=torch.int32,
            device=_DEV,
        )

        with (
            patch(
                "rtp_llm.models_py.kernels.cuda.qsa.sparse_fmha." "sparse_prefill_attn",
                side_effect=lambda q, k, v, indices: torch.zeros_like(q),
            ) as local_prefill,
            patch(
                "rtp_llm.models_py.kernels.cuda.qsa.sparse_paged_fmha."
                "sparse_paged_gqa_attn",
                side_effect=AssertionError("paged prefill must not run"),
            ),
        ):
            output = impl.forward(qkv, selected_indices=selected)

        self.assertEqual(output.shape, (4, _H_Q * _D))
        self.assertEqual(local_prefill.call_count, 2)

    def test_incremental_prefill_missing_block_has_no_main_write_side_effect(self):
        events = []

        class _RecordingWriter(self._IdentityRopeWriter):
            def forward(inner_self, qkv, kv_cache, params):
                events.append("main_rope_kv_write")
                kv_cache.kv_cache_base.fill_(17)
                return qkv

        attn_configs, attn_inputs = _configs(is_prefill=True)
        attn_inputs.input_lengths = torch.tensor([3, 2], dtype=torch.int32)
        attn_inputs.prefix_lengths = torch.tensor([3, 7], dtype=torch.int32)
        attn_inputs.cu_seqlens_device = torch.tensor(
            [0, 3, 5], dtype=torch.int32, device=_DEV
        )
        attn_inputs.kv_cache_kernel_block_id_device = torch.tensor(
            [[1, 2, 3], [4, 5, 0]], dtype=torch.int32, device=_DEV
        )
        with patch.object(
            sparse_gqa_impl,
            "FusedRopeKVCachePrefillOpQKVOut",
            _RecordingWriter,
        ):
            impl = SparseGqaFmhaImpl(attn_configs, attn_inputs)
        impl.set_mtp_draft_mode(True)
        qkv = torch.zeros(
            5,
            (_H_Q + 2 * _H_KV) * _D,
            dtype=torch.bfloat16,
            device=_DEV,
        )
        selected = torch.zeros(5, 1, dtype=torch.int32, device=_DEV)
        cache = torch.randn(7, 2, _H_KV, 4, _D, dtype=torch.bfloat16, device=_DEV)
        original = cache.clone()

        with patch.object(
            sparse_gqa_impl.common,
            "apply_write_cache_store",
            side_effect=lambda *args: events.append("cache_store"),
        ):
            with self.assertRaisesRegex(RuntimeError, "unallocated"):
                impl.forward(
                    qkv,
                    kv_cache=SimpleNamespace(kv_cache_base=cache),
                    selected_indices=selected,
                )

        self.assertEqual(events, [])
        torch.testing.assert_close(cache, original)

    def test_main_rope_writer_and_cache_store_run_before_sparse_kernel(self):
        events = []

        class _RecordingRopeWriter(self._IdentityRopeWriter):
            def forward(inner_self, qkv, kv_cache, params):
                events.append("rope_kv_write")
                return qkv

        attn_configs, attn_inputs = _configs()
        attn_inputs.input_lengths = torch.tensor([1], dtype=torch.int32)
        attn_inputs.prefix_lengths = torch.zeros(1, dtype=torch.int32)
        qkv = torch.zeros(1, (_H_Q + 2 * _H_KV) * _D, device=_DEV, dtype=torch.bfloat16)
        selected = torch.zeros(1, 1, device=_DEV, dtype=torch.int32)

        def _record_sparse(q, k, v, indices):
            events.append("sparse_attention")
            return torch.zeros_like(q)

        with (
            patch.object(
                sparse_gqa_impl,
                "FusedRopeKVCachePrefillOpQKVOut",
                _RecordingRopeWriter,
            ),
            patch.object(
                sparse_gqa_impl.common,
                "apply_write_cache_store",
                side_effect=lambda *args: events.append("cache_store"),
            ),
            patch(
                "rtp_llm.models_py.kernels.cuda.qsa.sparse_fmha.sparse_prefill_attn",
                side_effect=_record_sparse,
            ),
        ):
            impl = SparseGqaFmhaImpl(attn_configs, attn_inputs)
            impl.forward(qkv, selected_indices=selected)

        self.assertEqual(events, ["rope_kv_write", "cache_store", "sparse_attention"])

    def test_multi_token_decode_uses_paged_sparse_cache(self):
        batch, query_len, selected_width = 2, 3, 5
        impl = self._decode_impl(batch=batch)
        qkv = torch.randn(
            batch * query_len,
            (_H_Q + 2 * _H_KV) * _D,
            device=_DEV,
            dtype=torch.bfloat16,
        )
        selected = torch.zeros(
            batch * query_len,
            selected_width,
            dtype=torch.int32,
            device=_DEV,
        )
        kv_cache = SimpleNamespace(
            kv_cache_base=torch.zeros(
                7, 2, _H_KV, 4, _D, device=_DEV, dtype=torch.bfloat16
            )
        )
        observed = {}

        def _record_paged(
            q,
            cache,
            block_table,
            kv_lens,
            indices,
            *,
            page_size,
            kv_head_num,
            _validated_plan,
            bthd_output=False,
        ):
            from rtp_llm.models_py.modules.qwen4_exp.qsa.fmha_plans import PagedInputs

            self.assertIsInstance(_validated_plan, PagedInputs)
            self.assertIs(_validated_plan.block_table, block_table)
            self.assertIs(_validated_plan.kv_lens, kv_lens)
            self.assertIs(_validated_plan.selected_indices, indices)
            self.assertEqual(_validated_plan.page_size, page_size)
            self.assertEqual(_validated_plan.validated_cache_blocks, cache.shape[0])
            observed.update(
                q_shape=tuple(q.shape),
                cache=cache,
                block_table=block_table,
                kv_lens=kv_lens.cpu(),
                indices_shape=tuple(indices.shape),
                page_size=page_size,
                kv_head_num=kv_head_num,
                bthd_output=bthd_output,
            )
            return q.transpose(1, 2) if bthd_output else q

        with patch(
            "rtp_llm.models_py.kernels.cuda.qsa.sparse_paged_fmha."
            "sparse_paged_gqa_attn",
            side_effect=_record_paged,
        ):
            output = impl.forward(qkv, kv_cache=kv_cache, selected_indices=selected)

        self.assertEqual(output.shape, (batch * query_len, _H_Q * _D))
        self.assertEqual(observed["q_shape"], (batch, _H_Q, query_len, _D))
        self.assertIs(observed["cache"], kv_cache.kv_cache_base)
        self.assertIs(
            observed["block_table"],
            impl.attn_inputs.kv_cache_kernel_block_id_device,
        )
        torch.testing.assert_close(
            observed["kv_lens"],
            torch.tensor([[5, 6, 7], [7, 8, 9]], dtype=torch.int32),
        )
        self.assertEqual(observed["indices_shape"], (batch, query_len, selected_width))
        self.assertEqual(observed["page_size"], 4)
        self.assertEqual(observed["kv_head_num"], _H_KV)


if __name__ == "__main__":
    unittest.main()
