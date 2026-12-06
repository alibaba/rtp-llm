"""Exact SM90 PLE ring conv, engram hash/gather, and Graph replay contracts."""

import unittest
from unittest.mock import patch

import torch

from rtp_llm.models.qwen4_exp.qwen4_exp_kv_cache import PLE_CONV_RING_SIZE
from rtp_llm.models_py.kernels.cuda.qwen4_ple import conv as ple_conv_triton
from rtp_llm.models_py.kernels.cuda.qwen4_ple import gather as ple_gather_triton
from rtp_llm.models_py.kernels.cuda.qwen4_ple import hash as ple_hash_triton
from rtp_llm.models_py.modules.qwen4_exp.ple import ple_decode_fusion_triton
from rtp_llm.models_py.modules.qwen4_exp.ple.ple import (
    Qwen4ExpNGramEmbedding,
    Qwen4ExpPLELayer,
)


class TailFixture:
    """Inject real-shaped post-gate BF16 tensors into standalone decode_step."""

    def __init__(self, batch):
        kw = {"device": "cuda", "dtype": torch.bfloat16}
        self.gated = torch.randn(batch, 1, 10240, **kw)
        self.normed = torch.randn(batch, 1, 10240, **kw)
        self.initial = torch.randn(batch, 9, 10272, **kw)[..., :10240]
        self.conv_weight = torch.randn(10240, 1, 4, **kw) * 0.1
        self.conv_dilation = 3
        self.hc_hidden_size = 10240
        self.norm_key = self.norm_query = self.norm_conv = None
        self.norm_eps = 1e-6

    def _project_key_value(self, *_args, **_kwargs):
        return None, None

    def _gate_projected_values(self, *_args, **_kwargs):
        return self.gated, self.normed

    def call(self):
        with patch.object(
            ple_decode_fusion_triton, "try_ple_decode_fusion", return_value=None
        ):
            return Qwen4ExpPLELayer.decode_step(self, self.gated, None, self.initial)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class PLEDecodeFusionTest(unittest.TestCase):
    def setUp(self):
        if torch.version.hip or torch.cuda.get_device_capability() != (9, 0):
            self.skipTest("SM90 qualification")
        torch.manual_seed(31914)

    def assert_exact(self, actual, expected):
        self.assertEqual(len(actual), len(expected))
        for a, b in zip(actual, expected):
            self.assertEqual(a.shape, b.shape)
            self.assertEqual(a.dtype, b.dtype)
            self.assertTrue(
                torch.equal(
                    a.contiguous().view(torch.uint8),
                    b.contiguous().view(torch.uint8),
                )
            )

    def _ring_tensors(self, batch, query_len=1, page_size=64, num_pages=3):
        kw = {"device": "cuda", "dtype": torch.bfloat16}
        width, hidden = 10240, 2560
        key = torch.randn(batch, query_len, width, **kw) * 0.5
        value = torch.randn(batch, query_len, hidden, **kw) * 0.5
        hidden_in = torch.randn(batch, query_len, width, **kw) * 0.5
        norm_key = torch.randn(width, **kw) * 0.5 + 1.0
        norm_query = torch.randn(width, **kw) * 0.5 + 1.0
        norm_conv = torch.randn(width, **kw) * 0.5 + 1.0
        weight = torch.randn(width, 1, 4, **kw) * 0.1
        pool_rows = batch * num_pages + 2
        state_pool = torch.randn(pool_rows, PLE_CONV_RING_SIZE, width, **kw) * 0.25
        storage = torch.zeros((batch, num_pages * 2), device="cuda", dtype=torch.int32)
        table = storage[:, :num_pages]
        table.copy_(
            torch.arange(
                1, batch * num_pages + 1, device="cuda", dtype=torch.int32
            ).view(batch, num_pages)
        )
        return (
            key,
            value,
            hidden_in,
            norm_key,
            norm_query,
            norm_conv,
            weight,
            state_pool,
            table,
        )

    def _ref_ring_step(
        self,
        key,
        value,
        hidden_in,
        norm_key,
        norm_query,
        norm_conv,
        weight,
        state_pool,
        table,
        positions,
        page_size,
        *,
        add_residual=True,
    ):
        from rtp_llm.models_py.kernels.cuda.qwen4_ple.gate import try_ple_gate

        gated, normed = try_ple_gate(
            key, value, hidden_in, norm_key, norm_query, norm_conv, 1e-6
        )
        batch, query_len, width = hidden_in.shape
        pool = state_pool.clone()
        out = torch.empty_like(hidden_in)
        w = weight.squeeze(1).float()
        for b in range(batch):
            p = int(positions[b])
            if p <= 0:
                out[b] = hidden_in[b] if add_residual else 0
                continue
            for j in range(query_len):
                acc = torch.zeros(width, device="cuda", dtype=torch.float32)
                for k in range(3):
                    local_j = j - (3 - k) * 3
                    if local_j >= 0:
                        v = normed[b, local_j].float()
                    else:
                        t_tap = p + local_j
                        if t_tap >= 0:
                            pg = t_tap // page_size
                            blk = int(table[b, pg]) if pg < table.shape[1] else 0
                            if 0 < blk < pool.shape[0]:
                                v = pool[blk, t_tap & 15].float()
                            else:
                                v = torch.zeros_like(acc)
                        else:
                            v = torch.zeros_like(acc)
                    acc = acc + v * w[:, k]
                acc = acc + normed[b, j].float() * w[:, 3]
                conv_bf16 = acc.to(torch.bfloat16).float()
                act = (conv_bf16 * torch.sigmoid(conv_bf16)).to(torch.bfloat16)
                y = (gated[b, j].float() + act.float()).to(torch.bfloat16)
                if add_residual:
                    y = (y.float() + hidden_in[b, j].float()).to(torch.bfloat16)
                out[b, j] = y
            for j in range(query_len):
                pos = p + j
                pg = pos // page_size
                if pg < table.shape[1]:
                    blk = int(table[b, pg])
                    if 0 < blk < pool.shape[0]:
                        pool[blk, pos & 15].copy_(normed[b, j])
        return out, pool

    def test_tail_output_and_all_nine_state_rows(self):
        for batch in (1, 16, 32, 64, 65, 128, 256):
            with self.subTest(batch=batch):
                fixture = TailFixture(batch)
                before = fixture.initial.clone()
                with patch.object(ple_conv_triton, "try_ple_conv", return_value=None):
                    expected = fixture.call()
                with patch.object(
                    ple_conv_triton, "try_ple_conv", wraps=ple_conv_triton.try_ple_conv
                ) as launch:
                    actual = fixture.call()
                    self.assertEqual(launch.call_count, 1)
                direct = ple_conv_triton.try_ple_conv(
                    fixture.gated,
                    fixture.normed,
                    fixture.initial,
                    fixture.conv_weight,
                    3,
                    roll_state=True,
                )
                self.assertIsNotNone(direct)
                self.assert_exact(actual, expected)
                self.assert_exact(direct, expected)
                self.assert_exact((fixture.initial,), (before,))

    def test_tail_graph_reads_new_values(self):
        fixture = TailFixture(3)
        fixture.call()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = fixture.call()
        for _ in range(2):
            fixture.initial.normal_()
            fixture.normed.normal_()
            fixture.gated.normal_()
            with patch.object(ple_conv_triton, "try_ple_conv", return_value=None):
                expected = fixture.call()
            graph.replay()
            self.assert_exact(actual, expected)

    def test_decode_ring_fusion_matches_reference_across_batches_and_boundaries(self):
        for batch in (1, 8, 32, 64):
            for pos_offset in (0, -1):
                with self.subTest(batch=batch, pos_offset=pos_offset):
                    (
                        key,
                        value,
                        hidden_in,
                        nk,
                        nq,
                        nc,
                        weight,
                        pool,
                        table,
                    ) = self._ring_tensors(batch, query_len=1, page_size=64)
                    raw_pos = [
                        0 if (batch > 1 and b == batch - 1) else (62 + (b % 9))
                        for b in range(batch)
                    ]
                    if batch > 1:
                        table[-1].zero_()
                    seq_arg = torch.tensor(
                        [p - pos_offset for p in raw_pos],
                        device="cuda",
                        dtype=torch.int32,
                    )
                    expected_out, expected_pool = self._ref_ring_step(
                        key,
                        value,
                        hidden_in,
                        nk,
                        nq,
                        nc,
                        weight,
                        pool,
                        table,
                        raw_pos,
                        64,
                        add_residual=True,
                    )
                    actual_out = ple_decode_fusion_triton.try_ple_decode_ring_fusion(
                        key,
                        value,
                        hidden_in,
                        nk,
                        nq,
                        nc,
                        pool,
                        table,
                        seq_arg,
                        weight,
                        1e-6,
                        3,
                        64,
                        pos_offset=pos_offset,
                        add_residual=True,
                    )
                    self.assertIsNotNone(actual_out)
                    torch.testing.assert_close(
                        actual_out, expected_out, atol=2e-2, rtol=1e-2
                    )
                    self.assert_exact((pool,), (expected_pool,))

    def test_target_verify_ring_fusion_matches_reference_and_graph_replays(self):
        for batch in (1, 8, 32):
            with self.subTest(batch=batch):
                (
                    key,
                    value,
                    hidden_in,
                    nk,
                    nq,
                    nc,
                    weight,
                    pool,
                    table,
                ) = self._ring_tensors(batch, query_len=4, page_size=64)
                raw_prefixes = [
                    0 if (batch > 1 and b == batch - 1) else (61 + (b % 7))
                    for b in range(batch)
                ]
                if batch > 1:
                    table[-1].zero_()
                prefixes = torch.tensor(raw_prefixes, device="cuda", dtype=torch.int32)
                expected_out, expected_pool = self._ref_ring_step(
                    key,
                    value,
                    hidden_in,
                    nk,
                    nq,
                    nc,
                    weight,
                    pool,
                    table,
                    raw_prefixes,
                    64,
                    add_residual=True,
                )
                actual_out = ple_decode_fusion_triton.try_ple_target_verify_ring_fusion(
                    key,
                    value,
                    hidden_in,
                    nk,
                    nq,
                    nc,
                    pool,
                    table,
                    prefixes,
                    weight,
                    1e-6,
                    3,
                    64,
                    add_residual=True,
                )
                self.assertIsNotNone(actual_out)
                torch.testing.assert_close(
                    actual_out, expected_out, atol=2e-2, rtol=1e-2
                )
                self.assert_exact((pool,), (expected_pool,))

        (
            key,
            value,
            hidden_in,
            nk,
            nq,
            nc,
            weight,
            pool,
            table,
        ) = self._ring_tensors(4, query_len=4, page_size=64)
        prefixes = torch.tensor([62, 63, 64, 0], device="cuda", dtype=torch.int32)
        table[3].zero_()
        saved_pool = pool.clone()
        ple_decode_fusion_triton.try_ple_target_verify_ring_fusion(
            key,
            value,
            hidden_in,
            nk,
            nq,
            nc,
            pool,
            table,
            prefixes,
            weight,
            1e-6,
            3,
            64,
            add_residual=True,
        )
        pool.copy_(saved_pool)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = ple_decode_fusion_triton.try_ple_target_verify_ring_fusion(
                key,
                value,
                hidden_in,
                nk,
                nq,
                nc,
                pool,
                table,
                prefixes,
                weight,
                1e-6,
                3,
                64,
                add_residual=True,
            )
        for new_prefixes in ([62, 63, 64, 0], [65, 126, 0, 61]):
            pool.copy_(saved_pool)
            key.normal_()
            value.normal_()
            hidden_in.normal_()
            prefixes.copy_(torch.tensor(new_prefixes, device="cuda", dtype=torch.int32))
            expected_out, expected_pool = self._ref_ring_step(
                key,
                value,
                hidden_in,
                nk,
                nq,
                nc,
                weight,
                pool,
                table,
                new_prefixes,
                64,
                add_residual=True,
            )
            graph.replay()
            torch.testing.assert_close(actual, expected_out, atol=2e-2, rtol=1e-2)
            self.assert_exact((pool,), (expected_pool,))

    def test_engram_window_hash_and_fused_uva_gather_match_reference(self):
        eos = 151645
        vocab = torch.tensor(
            [101, 103, 107, 109, 113, 127, 131, 137] * 2,
            device="cuda",
            dtype=torch.int64,
        )
        offsets = torch.cumsum(vocab, dim=0) - vocab
        total_vocab = int(vocab.sum().item())
        multipliers = torch.tensor(
            [1315423911, 2654435761, 2246822519], device="cuda", dtype=torch.int64
        )
        shard = torch.randn(total_vocab, 160, dtype=torch.bfloat16).pin_memory()
        embedding = Qwen4ExpNGramEmbedding(
            [shard], vocab, offsets, multipliers, ngram_size=3, eos_token_id=eos
        )
        windows = torch.tensor(
            [
                [10, -1, -1, -1],
                [20, 10, -1, -1],
                [30, 20, 10, -1],
                [40, eos, 20, 10],
                [50, 40, eos, 20],
                [-1, 50, 40, eos],
                [60, -1, 50, 40],
                [70, 60, -1, 50],
            ],
            device="cuda",
            dtype=torch.int32,
        )
        fused_ids = ple_hash_triton.try_hashed_engram_windows(
            windows,
            vocab,
            offsets,
            multipliers,
            ngram_size=3,
            heads_per_ngram=8,
            eos_token_id=eos,
        )
        self.assertIsNotNone(fused_ids)
        w_ref = torch.where(windows[:, :3].long() < 0, eos, windows[:, :3].long())
        ref_ids = embedding.hashed_ids(w_ref.flip(1), 1).squeeze(1)
        self.assert_exact((fused_ids,), (ref_ids,))

        fused_rows = ple_gather_triton.try_gather_hashed_engram_windows(
            windows,
            vocab,
            offsets,
            multipliers,
            embedding.shards,
            embedding._cpu_uva_pointers,
            embedding.total_shards,
            eos,
            scale=embedding.weight_scale,
        )
        self.assertIsNotNone(fused_rows)
        ref_rows = embedding._gather_torch(ref_ids.cpu()).to("cuda")
        self.assert_exact((fused_rows,), (ref_rows,))


if __name__ == "__main__":
    main()
