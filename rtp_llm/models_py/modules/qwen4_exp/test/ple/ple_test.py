import math
import unittest

import torch
import torch.nn.functional as F

from rtp_llm.models_py.modules.qwen4_exp.ple.ple import (
    Qwen4ExpNGramEmbedding,
    Qwen4ExpPLELayer,
    _detach_page_snapshots,
)
from rtp_llm.models_py.modules.qwen4_exp.test.reference.ple import (
    _REAL_MULTIPLIERS,
    _ref_hashed_ids,
)

# Real values read out of Qwen/Qwen3.8-Flash-Next; see design doc appendix C.

_NGRAM_SIZE = 3
_HEADS = 4  # 2 orders x 2 heads per order, scaled down from the real 16
_HEAD_DIM = 5
_EOS = 7
_HC = 4
_HIDDEN = 8
_KERNEL = 4
_EPS = 1e-6


class Qwen4ExpNGramEmbeddingTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.vocab_sizes = torch.tensor([11, 13, 17, 19], dtype=torch.long)
        self.offsets = torch.tensor([0, 11, 24, 41], dtype=torch.long)
        self.multipliers = torch.tensor(_REAL_MULTIPLIERS, dtype=torch.long)
        total = int(self.offsets[-1] + self.vocab_sizes[-1])  # 60
        self.shard_rows = 20
        self.shards = [torch.randn(self.shard_rows, _HEAD_DIM) for _ in range(3)]
        self.total = total

    def _build(self):
        return Qwen4ExpNGramEmbedding(
            self.shards,
            self.vocab_sizes,
            self.offsets,
            self.multipliers,
            ngram_size=_NGRAM_SIZE,
            eos_token_id=_EOS,
        )

    def test_hashed_ids_match_reference(self):
        history = torch.tensor([[7, 3, 5, 9, 7, 2], [1, 1, 2, 3, 5, 8]])

        got = self._build().hashed_ids(history, seq_len=4)
        ref = _ref_hashed_ids(
            history,
            4,
            self.vocab_sizes,
            self.offsets,
            self.multipliers,
            _NGRAM_SIZE,
            _EOS,
        )

        self.assertEqual(got.shape, (2, 4, _HEADS))
        torch.testing.assert_close(got, ref)

    def test_hashed_ids_stay_inside_their_head_slice(self):
        history = torch.randint(0, 50, (3, 12))

        ids = self._build().hashed_ids(history, seq_len=10)

        for head in range(_HEADS):
            low = int(self.offsets[head])
            high = low + int(self.vocab_sizes[head])
            self.assertTrue(bool((ids[..., head] >= low).all()))
            self.assertTrue(bool((ids[..., head] < high).all()))

    def test_eos_restarts_the_context(self):
        # Token after an EOS must hash as if it began a fresh segment.
        fresh = torch.tensor([[_EOS, _EOS, 4, 5]])
        after_eos = torch.tensor([[3, _EOS, 4, 5]])

        module = self._build()
        a = module.hashed_ids(fresh, seq_len=2)
        b = module.hashed_ids(after_eos, seq_len=2)

        torch.testing.assert_close(a, b)

    def test_sharded_gather_matches_a_single_concatenated_table(self):
        module = self._build()
        ids = module.hashed_ids(torch.randint(0, 50, (2, 9)), seq_len=7)
        full_table = torch.cat(self.shards, dim=0)

        got = module.gather(ids)
        ref = full_table[ids].flatten(-2)

        self.assertEqual(got.shape, (2, 7, _HEADS * _HEAD_DIM))
        torch.testing.assert_close(got, ref)

    def test_cpu_gather_zeroes_remote_shards(self):
        module = Qwen4ExpNGramEmbedding(
            [self.shards[1]],
            self.vocab_sizes,
            self.offsets,
            self.multipliers,
            ngram_size=_NGRAM_SIZE,
            eos_token_id=_EOS,
            shard_indices=[1],
            total_shards=3,
            distributed_reduce=True,
        )
        ids = torch.tensor([[[0, 19, 20, 21], [39, 40, 59, 20]]])

        got = module._gather_local(ids)

        ref = torch.zeros(*ids.shape, _HEAD_DIM)
        local = (ids >= 20) & (ids < 40)
        ref[local] = self.shards[1][ids[local] - 20]
        torch.testing.assert_close(got, ref, rtol=0, atol=0)

    @unittest.skipUnless(
        torch.cuda.is_available() and torch.version.hip is None,
        "NVIDIA CUDA is required for CPU UVA",
    )
    def test_cpu_uva_gather_matches_host_rows_and_zeroes_remote_shards(self):
        from rtp_llm.models_py.kernels.cuda.qwen4_ple.gather import gather_local

        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                full = torch.arange(51 * 160).reshape(51, 160).to(dtype)
                module = Qwen4ExpNGramEmbedding(
                    [full[:17].clone(), full[34:].clone()],
                    torch.tensor([11, 11, 11, 11], device="cuda"),
                    torch.tensor([0, 11, 22, 33], device="cuda"),
                    torch.tensor([3, 5, 7], device="cuda"),
                    ngram_size=3,
                    eos_token_id=7,
                    shard_indices=[0, 2],
                    total_shards=3,
                    distributed_reduce=True,
                )
                self.assertTrue(module._cpu_uva_enabled)
                self.assertTrue(
                    all(s.device.type == "cpu" and s.is_pinned() for s in module.shards)
                )
                ids = torch.tensor(
                    [0, 16, 17, 33, 34, 50, -1, 51, 1], device="cuda"
                ).reshape(3, 3)
                expected = torch.zeros(3, 3, 160, dtype=dtype)
                host_ids = ids.cpu()
                local = ((host_ids >= 0) & (host_ids < 17)) | (
                    (host_ids >= 34) & (host_ids < 51)
                )
                expected[local] = full[host_ids[local]]
                torch.testing.assert_close(
                    module._gather_local(ids).cpu(), expected, rtol=0, atol=0
                )
                # A reused output is captured; replay reads new ids from CPU tables.
                output = gather_local(
                    ids,
                    module.shards,
                    module.shard_indices,
                    3,
                    module._cpu_uva_pointers,
                )
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    gather_local(
                        ids,
                        module.shards,
                        module.shard_indices,
                        3,
                        module._cpu_uva_pointers,
                        out=output,
                    )
                ids.copy_(
                    torch.tensor(
                        [50, 34, 0, 16, 17, 51, -1, 33, 1], device="cuda"
                    ).reshape(3, 3)
                )
                graph.replay()
                host_ids = ids.cpu()
                local = ((host_ids >= 0) & (host_ids < 17)) | (
                    (host_ids >= 34) & (host_ids < 51)
                )
                expected.zero_()
                expected[local] = full[host_ids[local]]
                torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)

    def test_cpu_gather_rejects_graph_capture_contract(self):
        module = self._build()
        module._graph_gather_required = True

        with self.assertRaisesRegex(
            RuntimeError, "graph lookup requires pinned NVIDIA UVA"
        ):
            module.gather(torch.zeros(1, 1, _HEADS, dtype=torch.int64))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_cpu_table_returns_exact_rows_on_cuda(self):
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                module = Qwen4ExpNGramEmbedding(
                    [shard.to(dtype=dtype) for shard in self.shards],
                    self.vocab_sizes.cuda(),
                    self.offsets.cuda(),
                    self.multipliers.cuda(),
                    ngram_size=_NGRAM_SIZE,
                    eos_token_id=_EOS,
                )
                history = torch.randint(0, 50, (2, 9), device="cuda")
                ids = module.hashed_ids(history, seq_len=7)

                got = module(history, seq_len=7)
                ref = torch.cat(module.shards)[ids.cpu()].flatten(-2).cuda()

                self.assertEqual(got.device, ids.device)
                self.assertEqual(got.dtype, dtype)
                self.assertTrue(
                    all(shard.device.type == "cpu" for shard in module.shards)
                )
                torch.testing.assert_close(got, ref, rtol=0, atol=0)

    def test_rejects_mixed_storage_devices(self):
        with self.assertRaisesRegex(ValueError, "shards must share a device"):
            Qwen4ExpNGramEmbedding(
                [self.shards[0], self.shards[1].to("meta"), self.shards[2]],
                self.vocab_sizes,
                self.offsets,
                self.multipliers,
                ngram_size=_NGRAM_SIZE,
                eos_token_id=_EOS,
            )

    def test_rejects_shards_too_small_for_the_hashed_vocab(self):
        with self.assertRaisesRegex(ValueError, "shards hold .* rows"):
            Qwen4ExpNGramEmbedding(
                [torch.randn(4, _HEAD_DIM)],
                self.vocab_sizes,
                self.offsets,
                self.multipliers,
                ngram_size=_NGRAM_SIZE,
                eos_token_id=_EOS,
            )

    def test_rejects_ragged_shards(self):
        with self.assertRaisesRegex(ValueError, "equal row counts"):
            Qwen4ExpNGramEmbedding(
                [torch.randn(20, _HEAD_DIM), torch.randn(19, _HEAD_DIM)],
                self.vocab_sizes,
                self.offsets,
                self.multipliers,
                ngram_size=_NGRAM_SIZE,
                eos_token_id=_EOS,
            )

    def test_rejects_non_integer_hash_metadata(self):
        with self.assertRaisesRegex(TypeError, "vocab_sizes must stay int64"):
            Qwen4ExpNGramEmbedding(
                self.shards,
                self.vocab_sizes.to(torch.bfloat16),
                self.offsets,
                self.multipliers,
                ngram_size=_NGRAM_SIZE,
                eos_token_id=_EOS,
            )


class Qwen4ExpPLELayerTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.hc_hidden = _HC * _HIDDEN
        self.embed_dim = _HEADS * _HEAD_DIM
        vocab_sizes = torch.tensor([11, 13, 17, 19], dtype=torch.long)
        offsets = torch.tensor([0, 11, 24, 41], dtype=torch.long)
        self.ngram = Qwen4ExpNGramEmbedding(
            [torch.randn(20, _HEAD_DIM) for _ in range(3)],
            vocab_sizes,
            offsets,
            torch.tensor(_REAL_MULTIPLIERS, dtype=torch.long),
            ngram_size=_NGRAM_SIZE,
            eos_token_id=_EOS,
        )
        self.key_proj = torch.randn(self.hc_hidden, self.embed_dim) * 0.05
        self.value_proj = torch.randn(_HIDDEN, self.embed_dim) * 0.05
        self.conv_weight = torch.randn(self.hc_hidden, 1, _KERNEL) * 0.05
        self.norm_key = torch.randn(self.hc_hidden) * 0.1
        self.norm_query = torch.randn(self.hc_hidden) * 0.1
        self.norm_conv = torch.randn(self.hc_hidden) * 0.1

    def _build(self):
        return Qwen4ExpPLELayer(
            self.ngram,
            self.key_proj,
            self.value_proj,
            self.conv_weight,
            self.norm_key,
            self.norm_query,
            self.norm_conv,
            hc_mult=_HC,
            hidden_size=_HIDDEN,
            conv_kernel_size=_KERNEL,
            norm_eps=_EPS,
        )

    def _reference(self, hyper_states, history, padding_mask=None):
        """Independent transcription of Qwen4ExpTextPLELayer.forward."""
        seq_len = hyper_states.shape[1]
        emb = self.ngram(history, seq_len)

        def norm(x, gamma):
            y = x.float().unflatten(-1, (_HC, _HIDDEN))
            y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + _EPS)
            return (y.flatten(-2) * (1.0 + gamma.float())).type_as(x)

        key_normed = norm(F.linear(emb, self.key_proj), self.norm_key).unflatten(
            -1, (_HC, _HIDDEN)
        )
        value = F.linear(emb, self.value_proj)
        query_normed = norm(hyper_states, self.norm_query).unflatten(-1, (_HC, _HIDDEN))
        gate = (key_normed * query_normed).sum(dim=-1, keepdim=True) / math.sqrt(
            _HIDDEN
        )
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gated_value = torch.sigmoid(gate) * value.unsqueeze(-2)
        gated_value_normed = norm(gated_value.flatten(-2), self.norm_conv)
        gated_value = gated_value.flatten(-2)
        if padding_mask is not None:
            keep = padding_mask.unsqueeze(-1).to(gated_value.dtype)
            gated_value = gated_value * keep
            gated_value_normed = gated_value_normed * keep

        dilation = _NGRAM_SIZE
        state_len = (_KERNEL - 1) * dilation
        conv_in = gated_value_normed.transpose(1, 2)
        conv_in = F.pad(conv_in, (state_len, 0))
        conv_in = conv_in[..., -(state_len + seq_len) :]
        conv_out = F.silu(
            F.conv1d(
                conv_in, self.conv_weight, groups=self.hc_hidden, dilation=dilation
            )
        ).transpose(1, 2)
        return gated_value + conv_out

    def test_matches_upstream_reference(self):
        hyper_states = torch.randn(2, 6, self.hc_hidden)
        history = torch.tensor([[7, 3, 5, 9, 7, 2, 4, 6], [1, 1, 2, 3, 5, 8, 9, 0]])

        got = self._build()(hyper_states, history)
        ref = self._reference(hyper_states, history)

        self.assertEqual(got.shape, (2, 6, self.hc_hidden))
        torch.testing.assert_close(got, ref)

    def test_conv_is_causal_under_dilation(self):
        # Changing the last token must not change earlier outputs.
        layer = self._build()
        hyper_states = torch.randn(1, 8, self.hc_hidden)
        history_a = torch.tensor([[1, 2, 3, 4, 5, 6, 8, 9, 10, 11]])
        history_b = history_a.clone()
        history_b[0, -1] = 12

        out_a = layer(hyper_states, history_a)
        out_b = layer(hyper_states, history_b)

        torch.testing.assert_close(out_a[:, :-1], out_b[:, :-1])
        self.assertFalse(torch.allclose(out_a[:, -1], out_b[:, -1]))

    def test_padding_mask_clears_gates_and_preserves_conv_history(self):
        layer = self._build()
        hyper_states = torch.randn(1, 6, self.hc_hidden)
        history = torch.randint(0, 50, (1, 8))
        mask = torch.tensor([[1, 1, 1, 1, 0, 0]])

        out = layer(hyper_states, history, padding_mask=mask)
        unmasked = layer(hyper_states, history)

        gated, normed = layer._gated_values(hyper_states, history, padding_mask=mask)
        for values in (gated, normed):
            torch.testing.assert_close(
                values[:, 4:], torch.zeros_like(values[:, 4:]), rtol=0, atol=0
            )
        torch.testing.assert_close(
            out, self._reference(hyper_states, history, padding_mask=mask)
        )
        torch.testing.assert_close(out[:, :4], unmasked[:, :4])

    def test_rejects_mismatched_key_projection(self):
        with self.assertRaisesRegex(ValueError, "key_proj out width"):
            Qwen4ExpPLELayer(
                self.ngram,
                torch.randn(self.hc_hidden + 1, self.embed_dim),
                self.value_proj,
                self.conv_weight,
                self.norm_key,
                self.norm_query,
                self.norm_conv,
                hc_mult=_HC,
                hidden_size=_HIDDEN,
                conv_kernel_size=_KERNEL,
                norm_eps=_EPS,
            )

    def test_prefill_snapshots_and_states_do_not_pin_full_sequence_storage(self):
        layer = self._build()
        seq_len = 64
        page_size = 16
        hyper_states = torch.randn(1, seq_len, self.hc_hidden)
        history = torch.randint(0, 50, (1, seq_len + _NGRAM_SIZE - 1))

        _, state = layer.prefill(hyper_states, history)
        self.assertEqual(
            state.untyped_storage().nbytes(), state.numel() * state.element_size()
        )

        _, next_state = layer.prefill_with_state(hyper_states, history, state)
        self.assertEqual(
            next_state.untyped_storage().nbytes(),
            next_state.numel() * next_state.element_size(),
        )

        _, snapshots = layer.prefill_page_snapshots(
            hyper_states, history, page_size=page_size, add_residual=True
        )
        self.assertIsNotNone(snapshots)
        self.assertEqual(len(snapshots), seq_len // page_size)
        full_normed_bytes = seq_len * self.hc_hidden * hyper_states.element_size()
        for snap in snapshots:
            self.assertLess(snap.untyped_storage().nbytes(), full_normed_bytes)
            self.assertLessEqual(
                snap.untyped_storage().nbytes(),
                len(snapshots) * snap.numel() * snap.element_size(),
            )

        big_normed = torch.randn(1, 512, self.hc_hidden)
        starts = [128 - 9, 256 - 9, 384 - 9, 512 - 9]
        detached = _detach_page_snapshots(big_normed, starts, 9)
        self.assertEqual(len(detached), len(starts))
        for start, snap in zip(starts, detached):
            torch.testing.assert_close(snap, big_normed[:, start : start + 9])
            self.assertEqual(
                snap.untyped_storage().nbytes(),
                len(starts) * snap.numel() * snap.element_size(),
            )
            self.assertNotEqual(
                snap.untyped_storage().data_ptr(),
                big_normed.untyped_storage().data_ptr(),
            )

    def test_rejects_mismatched_conv_kernel(self):
        with self.assertRaisesRegex(ValueError, "conv weight"):
            Qwen4ExpPLELayer(
                self.ngram,
                self.key_proj,
                self.value_proj,
                torch.randn(self.hc_hidden, 1, _KERNEL + 1),
                self.norm_key,
                self.norm_query,
                self.norm_conv,
                hc_mult=_HC,
                hidden_size=_HIDDEN,
                conv_kernel_size=_KERNEL,
                norm_eps=_EPS,
            )


if __name__ == "__main__":
    unittest.main()
