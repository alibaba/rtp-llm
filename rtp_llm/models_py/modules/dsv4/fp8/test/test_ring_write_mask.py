"""UT for prefill ring write mask in state slot mapping."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import torch

from rtp_llm.models_py.modules.dsv4.fp8._compressor_vllm_triton import (
    run_save_partial_states,
)
from rtp_llm.models_py.modules.dsv4.fp8.compressor import CompressorFP8
from rtp_llm.models_py.modules.dsv4.fp8.test import fp8_test_utils as fu


def _ring_size(ratio: int, overlap: int, gen_num: int) -> int:
    return ((1 + overlap) * ratio + max(0, gen_num) + 1) & ~1


def _make_stub(
    dev: torch.device,
    *,
    ratio: int,
    overlap: int,
    gen_num: int,
    n_reqs: int = 1,
    bpr: int = 8,
    tpb: int = 256,
) -> CompressorFP8:
    cmp = CompressorFP8.__new__(CompressorFP8)
    torch.nn.Module.__init__(cmp)
    eb = _ring_size(ratio, overlap, gen_num)
    sbt = torch.arange(1, n_reqs * bpr + 1, dtype=torch.int32, device=dev).view(
        n_reqs, bpr
    )
    cmp.compress_ratio, cmp._state_block_table = ratio, sbt
    cmp._state_eb, cmp._state_tokens_per_block = eb, tpb
    cmp._kv_block_table, cmp._kv_eb = sbt + 1000, tpb // ratio
    cmp._kv_tokens_per_block, cmp._kv_owner_tokens_per_block = tpb, tpb
    cmp._kv_cache_sharded, cmp._cp_ctx, cmp._kv_pool_view = False, None, None
    cmp._state_pool_3d = None
    return cmp


class RingWriteMaskTest(unittest.TestCase):
    def setUp(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        self.device = torch.device("cuda")

    def test_hca_chunk_tail_cp_and_unfinished_interval(self) -> None:
        dev = self.device
        for cp_size in (1, 2, 4):
            for rank in range(cp_size):
                for pf, ln, tpb in (
                    (0, 256, 128),
                    (0, 512, 256),
                    (512, 768, 256),
                    (1280, 513, 256),
                ):
                    with self.subTest(cp=cp_size, rank=rank, pf=pf):
                        stub = _make_stub(dev, ratio=128, overlap=0, gen_num=4, tpb=tpb)
                        full_eb = stub._state_eb
                        stub._state_eb //= cp_size
                        stub._state_block_table.fill_(-1)
                        tail = (pf + ln - 1) // tpb
                        stub._state_block_table[0, tail] = 7
                        stub._kv_cache_sharded = cp_size > 1
                        stub._cp_ctx = SimpleNamespace(
                            cp_size=cp_size,
                            cp_rank=rank,
                            prefix_lengths_host=None,
                            prefix_lengths=None,
                            prefix_length=0,
                            input_lengths_global_host=None,
                        )
                        pos = torch.arange(pf, pf + ln, device=dev, dtype=torch.int64)
                        meta = stub.prepare_metadata(
                            pos,
                            torch.zeros_like(pos),
                            has_prefix=pf > 0,
                            is_batched=True,
                            seq_start_per_req=fu.t32([pf], dev),
                            cu_seq_per_req=fu.t32([0, ln], dev),
                            host_input_lengths=(ln,),
                            prefix_lengths_host=(pf,),
                        )
                        exp = (
                            (pos // tpb == tail)
                            & (pos >= pf + ln - full_eb)
                            & ((pos % full_eb) // stub._state_eb == rank)
                        )
                        fu.eq(meta.state_slots >= 0, exp)
                        live = meta.state_slots[exp]
                        self.assertEqual(live.numel(), live.unique().numel())
                        fu.eq(
                            meta.state_slots,
                            torch.where(
                                exp, 7 * stub._state_eb + (pos % stub._state_eb), -1
                            ),
                        )

        stub2 = _make_stub(dev, ratio=128, overlap=0, gen_num=4)
        state = torch.full((8, stub2._state_eb, 32), -9.0, device=dev)
        exp_blk, ape = state[7].clone(), torch.zeros((128, 16), device=dev)
        for pf, ln in ((0, 512), (512, 768), (1280, 513)):
            tail = (pf + ln - 1) // 256
            stub2._state_block_table.fill_(-1)
            stub2._state_block_table[0, tail] = 7
            pos = torch.arange(pf, pf + ln, dtype=torch.int64, device=dev)
            m = stub2.prepare_metadata(
                pos,
                torch.zeros_like(pos),
                has_prefix=pf > 0,
                is_batched=True,
                seq_start_per_req=fu.t32([pf], dev),
                cu_seq_per_req=fu.t32([0, ln], dev),
                host_input_lengths=(ln,),
                prefix_lengths_host=(pf,),
            )
            kv = pos.float().unsqueeze(1).expand(-1, 16).contiguous()
            run_save_partial_states(
                kv, kv + 0.5, ape, pos, state, m.state_slots, compress_ratio=128
            )
            live = (pos // 256 == tail) & (pos >= pf + ln - stub2._state_eb)
            exp_blk[pos[live] % stub2._state_eb, :16] = kv[live]
            exp_blk[pos[live] % stub2._state_eb, 16:] = kv[live] + 0.5
            torch.testing.assert_close(state[7], exp_blk)
            self.assertTrue(torch.all(state[:7] == -9.0))
            pend = torch.arange((pf + ln) - (pf + ln) % 128, pf + ln, device=dev)
            torch.testing.assert_close(
                state[7, pend % stub2._state_eb, :16],
                pend.float().unsqueeze(1).expand(-1, 16),
            )


if __name__ == "__main__":
    unittest.main()
