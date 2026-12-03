"""Bitwise operator coverage for Qwen3.8-Flash-Next's SM100/SM103 text path."""

import unittest
from types import SimpleNamespace

import torch

from rtp_llm.models_py.determinism.batch_invariant import paged_attention
from rtp_llm.models_py.modules.qwen4_exp.ple.ple import Qwen4ExpPLELayer
from rtp_llm.test.batch_invariant.m11_gdn_test import bit_mismatches

HIDDEN = 2560
WIDTH = 4 * HIDDEN


class Qwen38BatchInvariantOpsTest(unittest.TestCase):
    def setUp(self):
        self.assertIn(torch.cuda.get_device_capability(), ((10, 0), (10, 3)))
        self.generator = torch.Generator(device="cuda").manual_seed(1215)

    def bf16(self, *shape):
        return torch.randn(
            shape, device="cuda", dtype=torch.bfloat16, generator=self.generator
        )

    def assert_bits(self, expected, actual, label):
        diffs = bit_mismatches(expected, actual)
        print(f"{label} {diffs} unequal elements", flush=True)
        self.assertEqual(diffs, 0, label)

    def test_paged_qsa_alone_and_in_batch(self):
        # 24 query and 2 KV heads per rank at TP1, one to four query rows.
        for query_len in (1, 4):
            q = self.bf16(8, 24, query_len, 256)
            cache = self.bf16(17, 2, 2, 128, 256)
            pages = torch.arange(1, 17, device="cuda", dtype=torch.int32).repeat(8, 1)
            lengths = torch.full((8, query_len), 2048, device="cuda", dtype=torch.int32)
            indices = torch.full(
                (8, query_len, 2051), -1, device="cuda", dtype=torch.int32
            )
            indices[..., :2048] = torch.arange(2048, device="cuda", dtype=torch.int32)

            def attend(rows):
                return paged_attention(
                    q[rows],
                    cache,
                    pages[rows],
                    lengths[rows],
                    indices[rows],
                    page_size=128,
                )

            batch = attend(slice(None))
            for row in (0, 7):
                self.assert_bits(
                    attend(slice(row, row + 1)),
                    batch[row : row + 1],
                    f"paged QSA query_len={query_len} row {row}",
                )

    @torch.inference_mode()
    def test_ple_page_boundary_and_decode_rows(self):
        ple = Qwen4ExpPLELayer(
            SimpleNamespace(ngram_size=3, context_len=2),
            self.bf16(WIDTH, HIDDEN) * 0.01,
            self.bf16(HIDDEN, HIDDEN) * 0.01,
            self.bf16(WIDTH, 1, 4) * 0.01,
            self.bf16(WIDTH) * 0.01,
            self.bf16(WIDTH) * 0.01,
            self.bf16(WIDTH) * 0.01,
            hc_mult=4,
            hidden_size=HIDDEN,
            conv_kernel_size=4,
            norm_eps=1e-6,
            batch_invariant=True,
        )
        hidden, embeddings = self.bf16(1, 257, WIDTH), self.bf16(1, 257, HIDDEN)
        history = torch.zeros((1, 259), device="cuda", dtype=torch.int64)
        reference, snapshots = ple.prefill_page_snapshots(
            hidden, history, 128, embeddings=embeddings, add_residual=True
        )
        for length in (127, 128, 256):
            output, _ = ple.prefill_page_snapshots(
                hidden[:, :length],
                history[:, : length + 2],
                128,
                embeddings=embeddings[:, :length],
                add_residual=True,
            )
            self.assert_bits(reference[:, :length], output, f"PLE first {length}")
        _, states = ple.prefill_page_snapshots(
            hidden[:, :256],
            history[:, :258],
            128,
            embeddings=embeddings[:, :256],
            add_residual=True,
        )
        tail, updated = ple.prefill_page_snapshots(
            hidden[:, 256:],
            history[:, 256:],
            128,
            states[-1],
            embeddings=embeddings[:, 256:],
            add_residual=True,
        )
        self.assert_bits(reference[:, 256:], tail, "PLE page continuation")
        self.assert_bits(snapshots[-1], updated[-1], "PLE continuation state")
        for batch in (1, 5, 64):
            output, state = ple.decode_step(
                hidden[:, 256:].expand(batch, -1, -1).contiguous(),
                history[:, 256:].expand(batch, -1).contiguous(),
                states[-1].expand(batch, -1, -1).contiguous(),
                embeddings=embeddings[:, 256:].expand(batch, -1, -1),
                add_residual=True,
            )
            self.assert_bits(tail, output[-1:], f"PLE decode rows {batch}")
            self.assert_bits(updated[-1], state[-1:], f"PLE decode state rows {batch}")


if __name__ == "__main__":
    unittest.main()
