"""UT: CompressorFP8.prepare_metadata under batched (positions, b_idx) and decode int64 metadata."""

from __future__ import annotations

import sys
import unittest
from types import SimpleNamespace
from typing import Optional
from unittest import mock

import torch

from rtp_llm.models_py.modules.dsv4.fp8 import _compressor_vllm_triton as cvt
from rtp_llm.models_py.modules.dsv4.fp8 import compressor as cmp_m
from rtp_llm.models_py.modules.dsv4.fp8.test import fp8_test_utils as fu

t32, t64, eq = fu.t32, fu.t64, fu.eq


def _make_stub(
    dev: torch.device,
    *,
    ratio: int = 4,
    state_eb: int = 256,
    kv_eb: int = 64,
    n_reqs: int = 2,
    blocks_per_req: int = 4,
) -> cmp_m.CompressorFP8:
    sbt = torch.arange(
        1, n_reqs * blocks_per_req + 1, dtype=torch.int32, device=dev
    ).view(n_reqs, blocks_per_req)
    stub = cmp_m.CompressorFP8.__new__(cmp_m.CompressorFP8)
    torch.nn.Module.__init__(stub)
    (
        stub.compress_ratio,
        stub._state_block_table,
        stub._state_eb,
        stub._state_tokens_per_block,
    ) = (ratio, sbt, state_eb, state_eb)
    (
        stub._kv_block_table,
        stub._kv_eb,
        stub._kv_tokens_per_block,
        stub._kv_owner_tokens_per_block,
    ) = (
        sbt + 1000,
        kv_eb,
        kv_eb * ratio,
        kv_eb * ratio,
    )
    stub._kv_cache_sharded, stub._cp_ctx, stub._kv_pool_view = False, None, None
    return stub


class CompressorPrepareMetadataVarlenTest(unittest.TestCase):
    def setUp(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        self.device, self.ratio = torch.device("cuda"), 4

    def _prepare(
        self,
        stub: cmp_m.CompressorFP8,
        pos: torch.Tensor,
        b_idx: torch.Tensor,
        pf: Optional[list[int]] = None,
        il: Optional[list[int]] = None,
    ):
        if pf is None:
            nr = int(b_idx.max().item()) + 1
            pf, il = [0] * nr, [int((b_idx == b).sum().item()) for b in range(nr)]
        assert il is not None
        cu = torch.zeros(len(il) + 1, dtype=torch.int64, device=self.device)
        cu[1:] = torch.cumsum(t64(il, self.device), 0)
        return stub.prepare_metadata(
            pos,
            b_idx,
            has_prefix=any(v > 0 for v in pf),
            seq_start_per_req=t64(pf, self.device),
            cu_seq_per_req=cu,
        )

    def test_decode_q_len_gt1_uses_int64_seq_metadata(self) -> None:
        fake = cmp_m.CompressorFP8.__new__(cmp_m.CompressorFP8)
        torch.nn.Module.__init__(fake)
        (
            fake.overlap,
            fake.head_dim,
            fake._state_pool_3d,
            fake._kv_pool_view,
            fake._kv_eb,
        ) = (True, 4, object(), object(), 1)
        fake._wkv_wgate_fused, meta_args = (
            torch.empty((16, 8), dtype=torch.bfloat16),
            {},
        )
        fake.prepare_metadata = lambda *a, **kw: (
            meta_args.update(kw),
            SimpleNamespace(
                is_batched=kw["is_batched"] if "is_batched" in kw else False
            ),
        )[1]
        fake._launch = lambda *a, **kw: None

        bsz, ql, base = 2, 3, 2**31 + 17
        x, sp = torch.zeros((bsz, ql, 8), dtype=torch.bfloat16), torch.tensor(
            [base, base + 100], dtype=torch.int64
        )
        pids = torch.stack(
            [
                torch.arange(base, base + ql, dtype=torch.int64),
                torch.arange(base + 100, base + 100 + ql, dtype=torch.int64),
            ]
        )
        with mock.patch.object(
            sys.modules[cmp_m.CompressorFP8.__module__],
            "_linear_bf16_bf16_fp32",
            side_effect=lambda inp, w: torch.zeros(
                (*inp.shape[:-1], 16), dtype=torch.bfloat16
            ),
        ):
            cmp_m.CompressorFP8.forward_decode_vectorized(
                fake, x, sp, position_ids=pids
            )
        self.assertEqual(
            (meta_args["seq_start_per_req"].dtype, meta_args["cu_seq_per_req"].dtype),
            (torch.int64, torch.int64),
        )
        eq(meta_args["seq_start_per_req"], pids[:, 0].contiguous())
        eq(meta_args["cu_seq_per_req"], torch.tensor([0, 3, 6], dtype=torch.int64))

    def test_state_sparse_valid_blocks_are_all_written(self) -> None:
        dev, stub = self.device, _make_stub(self.device, n_reqs=1, blocks_per_req=5)
        stub._state_block_table = t64([[11, -1, 13, -1, 15]], dev)
        positions = t64([0, 255, 256, 511, 512, 767, 768, 1023, 1024, 1279], dev)
        meta = self._prepare(
            stub, positions, torch.zeros_like(positions), [0], [int(positions.numel())]
        )
        exp_sl = [
            11 * 256,
            11 * 256 + 255,
            -1,
            -1,
            13 * 256,
            13 * 256 + 255,
            -1,
            -1,
            15 * 256,
            15 * 256 + 255,
        ]
        eq(meta.state_slots, t64(exp_sl, dev))

        hs, sentinel = 8, -123.0
        kv = torch.arange(positions.numel() * hs, dtype=torch.float32, device=dev).view(
            positions.numel(), hs
        )
        sc = torch.full((16, 256, 2 * hs), sentinel, dtype=torch.float32, device=dev)
        cvt.run_save_partial_states(
            kv,
            torch.zeros_like(kv),
            torch.zeros((self.ratio, hs), dtype=torch.float32, device=dev),
            positions,
            sc,
            meta.state_slots,
            compress_ratio=self.ratio,
        )
        torch.cuda.synchronize()
        for blk, k0, k1 in ((11, 0, 1), (13, 4, 5), (15, 8, 9)):
            eq(sc[blk, 0, :hs], kv[k0])
            eq(sc[blk, 255, :hs], kv[k1])
        self.assertTrue(torch.all(sc[12] == sentinel) and torch.all(sc[14] == sentinel))


if __name__ == "__main__":
    unittest.main()
