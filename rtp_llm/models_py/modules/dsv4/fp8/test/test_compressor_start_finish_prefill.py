"""UT: CompressorFP8 start/finish prefill parity, direct CP gather, and CP merge."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from rtp_llm.models_py.modules.dsv4 import cp as cp_m
from rtp_llm.models_py.modules.dsv4.fp8 import _compressor_consts as cc
from rtp_llm.models_py.modules.dsv4.fp8 import compressor as cmp_m
from rtp_llm.models_py.modules.dsv4.fp8.test import fp8_test_utils as fu
from rtp_llm.models_py.modules.dsv4.prefill_workspace import PrefillWorkspace

_WS = PrefillWorkspace(
    torch.device("cpu"), q_rows=1, q_dim=1, reserve_cp=False, align_bytes=1
)


def _cp_ctx(dev, *, seq_full: int = 3, chunk: int = 2, unpad=None) -> cp_m.CPContext:
    return cp_m.CPContext(
        cp_size=2,
        cp_rank=0,
        chunk_length=chunk,
        padded_seq_len=2 * chunk,
        seq_len_full=seq_full,
        relative_positions=torch.arange(chunk, dtype=torch.long, device=dev),
        prefix_length=0,
        global_positions=torch.arange(chunk, dtype=torch.long, device=dev),
        local_is_real=torch.ones(chunk, dtype=torch.bool, device=dev),
        unpad_restore=fu.t64(unpad or [0, 2, 3], dev),
        seq_len_total=seq_full,
        cp_info=object(),
        input_lengths_global=fu.t32([seq_full], dev),
        cu_seqlens_global=fu.t32([0, seq_full], dev),
        unpad_restore_is_prefix=False,
    )


def _meta(cp_ctx: cp_m.CPContext, dev) -> cmp_m.CompressorMeta:
    n = cp_ctx.seq_len_full
    z64 = torch.zeros(n, dtype=torch.long, device=dev)
    return cmp_m.CompressorMeta(
        positions=torch.arange(n, dtype=torch.long, device=dev),
        b_idx=z64,
        state_slots=z64,
        kv_slots=z64,
        token_to_req=torch.zeros(n, dtype=torch.int32, device=dev),
        has_prefix=False,
        is_batched=True,
        seq_start_per_req=fu.t32([0], dev),
        cu_seq_per_req=fu.t32([0, n], dev),
    )


@unittest.skipUnless(torch.cuda.is_available(), "CompressorFP8 requires CUDA gemm")
class CompressorFP8StartFinishPrefillTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        self.dev = torch.device("cuda")
        self.dim, self.hd, self.ratio, self.coff = 8, cc.INDEXER_HEAD_DIM, 4, 2
        self.out_dim = self.coff * self.hd
        self.cp_ctx = _cp_ctx(self.dev)
        self.meta = _meta(self.cp_ctx, self.dev)
        self.x = torch.randn(2, self.dim, dtype=torch.bfloat16, device=self.dev)
        self.gathered = torch.arange(
            3 * 2 * self.out_dim, dtype=torch.bfloat16, device=self.dev
        ).reshape(3, 2 * self.out_dim)

    def _build(self, *, bind: bool = True, seed: int = 0) -> cmp_m.CompressorFP8:
        if bind:
            return fu.make_compressor_with_pools(
                dim=self.dim,
                head_dim=self.hd,
                rope_head_dim=0,
                compress_ratio=self.ratio,
                max_seq_total=8,
                device=self.dev,
                seed=seed,
                zero_ape=True,
            )[0]
        return fu.build_test_compressor(
            dim=self.dim,
            head_dim=self.hd,
            rope_head_dim=0,
            compress_ratio=self.ratio,
            device=self.dev,
            seed=seed,
            zero_ape=True,
        )

    def test_direct_raw_gather_skips_cp_restore_and_is_bit_equal(self) -> None:
        cd, cr = self._build(seed=17), self._build(seed=17)
        freqs = torch.ones(64, 1, dtype=torch.complex64, device=self.dev)
        cd.init_rope_cache(freqs)
        cr.init_rope_cache(freqs)
        ctx = _cp_ctx(self.dev, seq_full=8, chunk=4, unpad=[0, 4, 1, 5, 2, 6, 3, 7])
        cd.set_cp_ctx(ctx)
        cr.set_cp_ctx(ctx)
        pm = dict(
            has_prefix=False,
            is_batched=True,
            seq_start_per_req=fu.t64([0], self.dev),
            cu_seq_per_req=fu.t64([0, 8], self.dev),
        )
        p8 = torch.arange(8, dtype=torch.long, device=self.dev)
        b8 = torch.zeros(8, dtype=torch.long, device=self.dev)
        md, mr = cd.prepare_metadata(p8, b8, **pm), cr.prepare_metadata(p8, b8, **pm)
        raw = torch.randn(8, 2 * self.out_dim, dtype=torch.float32, device=self.dev)
        ws = PrefillWorkspace(
            self.dev,
            q_rows=8,
            q_dim=2 * self.out_dim,
            reserve_cp=True,
            cp_rows=8,
            idx_w=2 * self.out_dim,
            align_bytes=256,
        )
        st = torch.cuda.current_stream(self.dev)

        def _h():
            ev = torch.cuda.Event()
            ev.record(st)
            return cp_m.CPCudaAsyncGatherHandle(
                cp_ctx=ctx,
                gathered=raw,
                work=SimpleNamespace(wait=lambda: None),
                stream=st,
                completion_event=ev,
                local_2d=torch.empty(4, 2 * self.out_dim, device=self.dev),
                profile_name="test.cp",
                workspace=ws,
                cp_role=cp_m._CP_ROLE_INDEXER,
            )

        with (
            patch.object(cmp_m, "cp_all_gather_full_async", lambda *a, **k: _h()),
            patch.object(
                cp_m,
                "_cp_restore_gathered_full_2d",
                side_effect=AssertionError("cp_restore should be skipped"),
            ),
        ):
            xl = torch.randn(4, self.dim, dtype=torch.bfloat16, device=self.dev)
            cd.finish_prefill(cd.start_prefill(xl, 0, meta=md, workspace=ws))

        ref = cp_m.cp_wait_gather_full(_h())
        cr._launch(ref[:, : self.out_dim], ref[:, self.out_dim :], mr, seq_start=None)
        torch.cuda.synchronize()
        fu.eq(cd._state_pool_3d, cr._state_pool_3d)
        fu.eq(cd._kv_pool_view, cr._kv_pool_view)


class CompressorFP8CPMergedGatherTest(unittest.TestCase):
    def test_cp_prefill_gathers_fused_projection_once_and_launches_flat(self) -> None:
        torch.manual_seed(0)
        dim, out_dim = 8, 2 * cc.INDEXER_HEAD_DIM
        cmp, *_ = fu.make_compressor_with_pools(
            dim=dim,
            head_dim=cc.INDEXER_HEAD_DIM,
            rope_head_dim=0,
            compress_ratio=4,
            max_seq_total=4,
            device=torch.device("cpu"),
            zero_ape=True,
        )
        ctx = _cp_ctx(torch.device("cpu"))
        cmp.set_cp_ctx(ctx)
        meta = _meta(ctx, torch.device("cpu"))
        fused = torch.arange(3 * 2 * out_dim, dtype=torch.bfloat16).reshape(
            3, 2 * out_dim
        )
        ins, handle, la = [], object(), {}

        def _f_start(l2d, c, stream=None, **_kw):
            ins.append((l2d, c))
            return handle

        with (
            patch.object(
                cmp_m,
                "_linear_bf16_bf16_fp32",
                lambda l2d, w: torch.zeros(
                    l2d.shape[0], 2 * out_dim, dtype=torch.bfloat16
                ),
            ),
            patch.object(cmp_m, "cp_all_gather_full_async", side_effect=_f_start),
            patch.object(
                cmp_m,
                "cp_wait_gather_full",
                side_effect=lambda h: self.assertIs(h, handle) or fused,
            ),
            patch.object(
                cmp,
                "_launch",
                side_effect=lambda kv, sc, m, seq_start=None: la.update(
                    kv=kv, sc=sc, meta=m, ss=seq_start
                ),
            ),
        ):
            cmp.forward(
                torch.randn(2, dim, dtype=torch.bfloat16), 0, meta=meta, workspace=_WS
            )

        self.assertEqual((len(ins), tuple(ins[0][0].shape)), (1, (2, 2 * out_dim)))
        self.assertTrue(ins[0][1] is ctx and la["meta"] is meta and la["ss"] is None)
        fu.eq(la["kv"], fused[:, :out_dim])
        fu.eq(la["sc"], fused[:, out_dim:])


if __name__ == "__main__":
    unittest.main()
