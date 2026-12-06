"""CPU-runnable unit tests for cp.build_cp_context."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from dsv4_test_utils import (
    eq,
    i32,
    i64,
    load_cp_module,
    padding_mask_multi,
    zigzag_restore_indices,
)

_CP = load_cp_module()
build_cp_context = _CP.build_cp_context
build_cp_full_prefill_positions = _CP.build_cp_full_prefill_positions
cp_gather_last_by_request = _CP.cp_gather_last_by_request
CPU = torch.device("cpu")


def _info(pad, res, actual=None, chunks=None):
    return SimpleNamespace(
        prefill_qkv_padding_mask=pad,
        prefill_qkv_restore_indice=res,
        prefill_actual_input_lengths_cpu=(
            torch.empty(0, dtype=torch.int32) if actual is None else actual
        ),
        prefill_cp_chunk_lengths=chunks,
        prefill_shuffle_indices=None,
    )


class CpContextBuildTest(unittest.TestCase):
    def test_cp2_zigzag_layout_and_union(self) -> None:
        seq_full, cp_size = 16, 2
        chunk, pair = 8, 4
        info = _info(
            torch.ones(seq_full, dtype=torch.int32),
            zigzag_restore_indices([chunk], cp_size),
        )
        rpos = []
        for r in range(cp_size):
            ctx = build_cp_context(info, cp_size, r, chunk, CPU)
            exp = torch.cat(
                [
                    torch.arange(r * pair, (r + 1) * pair),
                    torch.arange(seq_full - (r + 1) * pair, seq_full - r * pair),
                ]
            )
            self.assertEqual((ctx.chunk_length, ctx.seq_len_full), (chunk, seq_full))
            self.assertTrue(ctx.local_is_real.all() and eq(ctx.relative_positions, exp))
            rpos.append(ctx.relative_positions)
        self.assertTrue(eq(torch.cat(rpos).sort().values, torch.arange(seq_full)))

    def test_cp2_gather_last_by_request_handles_split_owners(self) -> None:
        cp_size, actual, chunks = 2, [5, 7], [4, 4]
        info = _info(
            padding_mask_multi(chunks, actual, cp_size),
            zigzag_restore_indices(chunks, cp_size),
            i32(actual),
            i32(chunks),
        )
        ctx0, ctx1 = build_cp_context(info, cp_size, 0, 8, CPU), build_cp_context(
            info, cp_size, 1, 8, CPU
        )
        l0, l1 = torch.arange(16, dtype=torch.float32).reshape(8, 2), (
            100 + torch.arange(16, dtype=torch.float32)
        ).reshape(8, 2)
        r0_last, r1_last = torch.zeros(2, 2), torch.zeros(2, 2)
        r0_last[1], r1_last[0] = l0[6], l1[2]
        exp = torch.stack([l1[2], l0[6]])
        for loc, ctx, ag in (
            (l0, ctx0, lambda t, group=None: torch.cat([t, r1_last], dim=0)),
            (l1, ctx1, lambda t, group=None: torch.cat([r0_last, t], dim=0)),
        ):
            with patch.object(_CP, "all_gather", side_effect=ag):
                self.assertTrue(eq(cp_gather_last_by_request(loc, ctx), exp))

    def test_global_write_view_and_multi_request_positions(self) -> None:
        a1 = i32([16])
        i1 = _info(
            torch.ones(16, dtype=torch.int32), zigzag_restore_indices([8], 2), a1
        )
        for r in range(2):
            c = build_cp_context(i1, 2, r, 8, CPU)
            self.assertTrue(
                eq(c.input_lengths_global, a1) and eq(c.cu_seqlens_global, i32([0, 16]))
            )

        ch3, a3 = [6, 4, 10], i32([12, 8, 20])
        c3 = build_cp_context(
            _info(
                padding_mask_multi(ch3, [12, 8, 20], 2),
                zigzag_restore_indices(ch3, 2),
                a3,
                i32(ch3),
            ),
            2,
            0,
            20,
            CPU,
        )
        self.assertTrue(
            eq(c3.input_lengths_global, a3)
            and eq(c3.cu_seqlens_global, i32([0, 12, 20, 40]))
        )

        ch4, a4 = [2, 4, 8, 2], i32([8, 16, 32, 8])
        c4 = build_cp_context(
            _info(
                padding_mask_multi(ch4, [8, 16, 32, 8], 4),
                zigzag_restore_indices(ch4, 4),
                a4,
                i32(ch4),
            ),
            4,
            0,
            16,
            CPU,
        )
        self.assertTrue(
            eq(
                c4.relative_positions,
                i64([0, 7, 8, 9, 22, 23, 24, 25, 26, 27, 52, 53, 54, 55, 56, 63]),
            )
        )
        self.assertTrue(
            eq(
                c4.req_id_per_token,
                i32([0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3]),
            )
        )

        ch2, a2, p2 = [2, 4], i32([8, 14]), i64([10, 100])
        c2 = build_cp_context(
            _info(
                padding_mask_multi(ch2, [8, 14], 4),
                zigzag_restore_indices(ch2, 4),
                a2,
                i32(ch2),
            ),
            4,
            0,
            6,
            CPU,
            position_offset=p2,
        )
        self.assertTrue(eq(c2.global_positions, i64([10, 17, 100, 101, 113, 113])))
        pos, b_idx, seq_start, cu_seq = build_cp_full_prefill_positions(c2, CPU)
        cached = build_cp_full_prefill_positions(c2, CPU)
        self.assertTrue(
            all(
                a.data_ptr() == b.data_ptr()
                for a, b in zip(cached, (pos, b_idx, seq_start, cu_seq))
            )
        )
        self.assertTrue(
            eq(pos, torch.cat([torch.arange(10, 18), torch.arange(100, 114)]))
            and eq(
                b_idx,
                torch.cat(
                    [torch.zeros(8, dtype=torch.long), torch.ones(14, dtype=torch.long)]
                ),
            )
            and eq(seq_start, p2)
            and eq(cu_seq, i64([0, 8, 22]))
        )


if __name__ == "__main__":
    unittest.main()
