"""CPU tests for CP context geometry and retained host mirrors.

Imports ``rtp_llm.models_py.modules.dsv4.cp`` directly. The first-position
assertions read ``ctx.global_positions[0]`` through ordinary tensor access and
compare it against an independent zigzag coordinate: no host-side
first-position helper is involved.
"""

from __future__ import annotations

import types
import unittest

import torch

from rtp_llm.models_py.modules.dsv4 import cp


def _fake_cp_info(real_lengths, chunk_lengths, cp_size, *, full_mask=False):
    chunk_length = sum(chunk_lengths)
    padded = cp_size * chunk_length
    if full_mask:
        mask = torch.ones(padded, dtype=torch.int32)
    else:
        mask = torch.zeros(padded, dtype=torch.int32)
        mask[: int(sum(real_lengths))] = 1
    restore = torch.randperm(padded, dtype=torch.int64)
    return types.SimpleNamespace(
        prefill_qkv_padding_mask=mask,
        prefill_qkv_restore_indice=restore,
        prefill_actual_input_lengths_cpu=torch.tensor(real_lengths, dtype=torch.int32),
        prefill_cp_chunk_lengths=torch.tensor(chunk_lengths, dtype=torch.int64),
    )


class HostMirrorDerivation(unittest.TestCase):
    """``int(ctx.global_positions[0])`` is the authoritative first position."""

    def _check(self, cp_rank, prefix, real_lengths, chunk_lengths):
        cp_size = 4
        cp_info = _fake_cp_info(real_lengths, chunk_lengths, cp_size)
        device = torch.device("cpu")
        prefix_t = (
            torch.tensor([prefix] * len(real_lengths), dtype=torch.int64)
            if prefix
            else None
        )
        ctx = cp.build_cp_context_for_forward(
            cp_info,
            cp_size,
            cp_rank,
            sum(chunk_lengths),
            device,
            prefix_lengths=prefix_t,
        )
        # The authoritative read: ordinary tensor access on the derived
        # global positions (no first-position helper involved).
        first = int(ctx.global_positions[0])
        # Closed-form zigzag coordinate for request 0's first rank-local
        # token: front slice offset rank*(chunk//2), clamped to the real
        # length, shifted by the request prefix.
        pair0 = chunk_lengths[0] // 2
        expect_local = min(cp_rank * pair0, max(int(real_lengths[0]) - 1, 0))
        self.assertEqual(first, prefix + expect_local)
        # Retained framework host mirrors: the per-request real lengths from
        # ``prefill_actual_input_lengths_cpu`` and the prefix lengths derived
        # from the position-offset source.
        self.assertEqual(
            tuple(ctx.input_lengths_global_host),
            tuple(int(x) for x in real_lengths),
        )
        if prefix:
            self.assertEqual(
                tuple(ctx.prefix_lengths_host),
                tuple([prefix] * len(real_lengths)),
            )
        else:
            self.assertEqual(
                tuple(ctx.prefix_lengths_host),
                tuple([0] * len(real_lengths)),
            )
        return ctx

    def test_matrix_all_ranks_prefix_and_padding(self):
        for cp_rank in range(4):
            for prefix in (0, 100, 4096):
                self._check(cp_rank, prefix, [4096], [1024])  # full chunk
                self._check(cp_rank, prefix, [3000], [1024])  # padded chunk
                self._check(cp_rank, prefix, [97], [1024])  # clamp binds

    def test_two_request_chunks(self):
        for cp_rank in range(4):
            self._check(cp_rank, 0, [2000, 1500], [512, 512])
            self._check(cp_rank, 64, [2000, 1500], [512, 512])

    def test_missing_actual_lengths_uses_padding_mask_bound(self):
        for rank in range(4):
            for length in (1, 97, 3000):
                with self.subTest(rank=rank, length=length):
                    cp_info = _fake_cp_info([length], [1024], 4)
                    cp_info.prefill_actual_input_lengths_cpu = None
                    ctx = cp.build_cp_context(
                        cp_info, 4, rank, 1024, torch.device("cpu"), position_offset=100
                    )
                    self.assertEqual(
                        int(ctx.global_positions[0]), 100 + min(rank * 512, length - 1)
                    )
                    # Without actual lengths the mirrors decline and the
                    # real-token bound falls back to the padding-mask count.
                    self.assertIsNone(ctx.input_lengths_global_host)
                    self.assertEqual(
                        int(ctx.seq_len_full),
                        int((cp_info.prefill_qkv_padding_mask == 1).sum().item()),
                    )


if __name__ == "__main__":
    unittest.main(verbosity=2)
