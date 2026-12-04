"""Stage 5b-2 — CP-aware slot_mapping builder UT (CPU)."""

import unittest

import torch
from dsv4_test_utils import eq, i64, load_dsv4_module

M = load_dsv4_module("fp8/_cp_slot_mapping.py", "_dsv4_cp_slot_for_test_5b2")


def _bt_local(per_req, tpb, cp_sz, base=1):
    vb = tpb * cp_sz
    loc = [(t + vb - 1) // vb for t in per_req]
    bt, pid = torch.zeros((len(per_req), max(loc, default=0)), dtype=torch.int64), base
    for b, n in enumerate(loc):
        for blk in range(n):
            bt[b, blk] = pid
            pid += 1
    return bt


class CpSlotMappingTest(unittest.TestCase):
    def test_kv_slot_mapping_ranks_physical_owner_and_multi_req(self) -> None:
        for cs, rk, hits in ((2, 0, (3, 7)), (2, 1, (11, 15)), (1, 0, (3, 7))):
            n = 16 if cs > 1 else 8
            bt = _bt_local([n], 8, cs)
            slot = M.cp_kv_slot_mapping(
                torch.arange(n), bt, torch.zeros(n, dtype=torch.int64), 8, 2, 4, cs, rk
            )
            exp = torch.full((n,), -1, dtype=torch.int64)
            for idx, p in enumerate(hits):
                exp[p] = int(bt[0, 0]) * 2 + idx
            self.assertTrue(eq(slot, exp))

        for rk, btr, hits in (
            (0, [10, 11], ((63, 20), (127, 21), (191, 22), (255, 23))),
            (1, [20, 21], ((319, 40), (383, 41), (447, 42), (511, 43))),
        ):
            slot = M.cp_kv_slot_mapping(
                torch.arange(512),
                i64([btr]),
                torch.zeros(512, dtype=torch.int64),
                128,
                2,
                64,
                2,
                rk,
                owner_tokens_per_block=256,
            )
            exp = torch.full((512,), -1, dtype=torch.int64)
            for p, v in hits:
                exp[p] = v
            self.assertTrue(eq(slot, exp))

        bt_m = _bt_local([8, 4], 4, 2)
        pos_m, b_m = torch.cat([torch.arange(8), torch.arange(4)]), torch.cat(
            [torch.zeros(8, dtype=torch.int64), torch.ones(4, dtype=torch.int64)]
        )
        exp_m = torch.full((12,), -1, dtype=torch.int64)
        exp_m[1], exp_m[3], exp_m[9], exp_m[11] = (
            int(bt_m[0, 0]) * 2,
            int(bt_m[0, 0]) * 2 + 1,
            int(bt_m[1, 0]) * 2,
            int(bt_m[1, 0]) * 2 + 1,
        )
        self.assertTrue(
            eq(M.cp_kv_slot_mapping(pos_m, bt_m, b_m, 4, 2, 2, 2, 0), exp_m)
        )

    def test_state_slot_mapping_and_zero_guards(self) -> None:
        bt, p16, b16, se = (
            i64([[5, 6]]),
            torch.arange(16),
            torch.zeros(16, dtype=torch.int64),
            i64([16]),
        )
        for rk, sl in ((0, slice(8, 12)), (1, slice(12, 16))):
            exp = torch.full((16,), -1, dtype=torch.int64)
            exp[sl] = 5 * 4 + torch.arange(4)
            self.assertTrue(
                eq(M.cp_state_slot_mapping(p16, bt, b16, 4, 16, 2, rk, se), exp)
            )

        self.assertTrue(
            eq(
                M.cp_kv_slot_mapping(
                    torch.arange(8),
                    torch.zeros((1, 1), dtype=torch.int64),
                    torch.zeros(8, dtype=torch.int64),
                    8,
                    2,
                    4,
                    2,
                    0,
                ),
                torch.full((8,), -1, dtype=torch.int64),
            )
        )
        p4, bt1, b4, neg4 = (
            torch.arange(4),
            torch.ones((1, 1), dtype=torch.int64),
            torch.zeros(4, dtype=torch.int64),
            torch.full((4,), -1, dtype=torch.int64),
        )
        for got in (
            M.cp_kv_slot_mapping(p4, bt1, b4, 4, 0, 4, 2, 0),
            M.cp_kv_slot_mapping(p4, bt1, b4, 4, 1, 0, 2, 0),
            M.cp_state_slot_mapping(p4, bt1, b4, 0, 4, 2, 0),
        ):
            self.assertTrue(eq(got, neg4))


if __name__ == "__main__":
    unittest.main()
