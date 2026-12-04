"""UT: CSA / HCA workspace, compressor, and prefill metadata varlen builders."""

from __future__ import annotations

import sys
import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest import mock

import torch

from rtp_llm.models_py.modules.dsv4.fp8._swa_cp_byte_sliced import (
    build_cp_byte_sliced_slot_compaction,
)
from rtp_llm.models_py.modules.dsv4.fp8._swa_kv_insert_triton import (
    quantize_and_insert_k_cache,
    quantize_and_insert_k_cache_cp_byte_sliced,
)
from rtp_llm.models_py.modules.dsv4.fp8.test import fp8_test_utils as fu
from rtp_llm.models_py.modules.dsv4.kv_cache_utils import CSA_KV, HCA_KV, SWA_KV

_FP8 = "rtp_llm.models_py.modules.dsv4.fp8"
t32, t64, eq = fu.t32, fu.t64, fu.eq


def _varlen_kw(pf: list[int], inp: list[int], dev):
    v = fu.build_varlen_inputs(pf, inp, dev)
    return {
        **v,
        "seqlen": int(v["position_ids"].numel()),
        "sp_int": pf[0],
        "device": dev,
        "use_varlen": True,
        "batch_size": len(inp),
        "sp_per_req": v["prefix_lengths"].long(),
        "max_seqlen_q": int(v["input_lengths"].max()),
    }


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class RaggedWorkspaceEndToEndTest(unittest.TestCase):
    def setUp(self) -> None:
        self.device = torch.device("cuda")
        torch.manual_seed(11)

    def _mk(self, ratio: int, eb: int, bt, cpp, swp, cp_ctx=None, raw=None):
        return fu.make_bare_attn(
            1,
            ratio,
            dim=16,
            _cp_ctx=cp_ctx,
            _kv_cache=fu.StubKvCache(eb, tags=[SWA_KV, CSA_KV, HCA_KV]),
            _block_tables_by_type={SWA_KV: bt, (CSA_KV if ratio == 4 else HCA_KV): bt},
            _pool_entries_per_block=lambda _t: eb,
            _swa_entries_per_block=lambda: eb,
            _swa_cp_byte_sliced=lambda: raw is not None,
            _pool_raw_u8=lambda t: raw if t == SWA_KV else None,
            _pool_view_3d_fp8=lambda t: swp if t == SWA_KV else cpp,
            _should_async_workspace_reads_for_prefill=lambda _c: False,
        )

    def _marks(self, cnt: int, off: float) -> torch.Tensor:
        r = torch.arange(1, cnt + 1, dtype=torch.bfloat16, device=self.device) + off
        return r[:, None].expand(cnt, 512).contiguous()

    def _slots(self, bt, b: int, cnt: int, eb: int) -> torch.Tensor:
        return t64(
            [int(bt[b, i // eb]) * eb + (i % eb) for i in range(cnt)], self.device
        )

    def _meta_qkv(self, sl: int, slf: int, cp_ctx, pfl, ilf, ill, pos, req, cu, kvf):
        dev, pl = self.device, t32(pfl, self.device)
        m = fu.make_prefill_meta(
            sl,
            slf,
            dev,
            cp_ctx=cp_ctx,
            any_cont=True,
            row_seqlens_full=t64(ilf, dev),
            use_varlen=True,
            sp_per_req=pl.long(),
            cu_seqlens=cu,
            batch_size=len(pfl),
            input_lengths=t32(ill, dev),
            prefix_lengths=pl,
            position_ids=pos,
            req_id_per_token=req,
            max_seqlen_q=max(ill),
        )
        return m, fu.make_prefill_qkv(sl, dev=dev, kv_full=kvf)

    def _seed_pools(
        self, ratio: int, pfl, ill, eb: int, c_off: float, s_off: float, bt=None
    ):
        dev = self.device
        if bt is None:
            mb = max((p + s + eb - 1) // eb for p, s in zip(pfl, ill)) + 1
            bt = fu.make_block_table(len(pfl), mb, dev, dtype=torch.int32)
        nb = int(bt.max()) + 1
        mkp = lambda: torch.zeros(
            (nb, eb, fu.SWA_FP8_ENTRY_BYTES), dtype=torch.uint8, device=dev
        )
        cpp, swp, cm, sm_, sss, svs = mkp(), mkp(), [], [], [], []
        for b, (sp, S) in enumerate(zip(pfl, ill)):
            cm.append(self._marks((sp + S) // ratio, b * c_off))
            if cm[-1].shape[0] > 0:
                quantize_and_insert_k_cache(
                    cm[-1], cpp, self._slots(bt, b, cm[-1].shape[0], eb)
                )
            ss = self._slots(bt, b, sp, eb)
            sm_.append(
                self._marks(sp, b * s_off + (500.0 if c_off == 100.0 else 100.0))
            )
            if sp > 0:
                quantize_and_insert_k_cache(sm_[-1], swp, ss)
            sss.append(ss)
            svs.append(sm_[-1])
        return bt, cpp, swp, cm, sm_, sss, svs

    @staticmethod
    def _hook_fwd(lay, cap):
        def _fake_sparse(
            *,
            q,
            kv,
            indices,
            topk_length,
            freqs_cis,
            prefill_workspace,
            profile_name,
            out,
        ):
            cap["kv"] = kv.clone()
            return out

        lay._flash_mla_sparse_fwd_chunked_projected = _fake_sparse

    def test_cp_host_lengths_zero_sync_and_mixed_reuse_e2e(self) -> None:
        from rtp_llm.models_py.distributed import collective_torch
        from rtp_llm.models_py.modules.dsv4.fp8._pool_reader import (
            CPShardConfig,
            CPShardedPoolReader,
        )

        dev, pl = self.device, t32([0, 32, 4], self.device)
        stub = fu.make_bare_attn(
            0,
            4,
            window_size=8,
            _kv_cache=fu.StubKvCache(256),
            _block_tables_by_type={
                SWA_KV: fu.make_block_table(3, 4, dev),
                CSA_KV: fu.make_block_table(3, 4, dev),
            },
            _pool_entries_per_block=lambda t: 256 if t == SWA_KV else 64,
            _swa_cp_byte_sliced=lambda: False,
        )
        stub._cp_ctx = SimpleNamespace(
            cp_size=2,
            cp_rank=0,
            kv_cache_sharded=False,
            input_lengths_global=t32([4, 2, 6], dev),
            input_lengths_global_host=(4, 2, 6),
            prefix_lengths=pl,
            prefix_lengths_host=(0, 32, 4),
            chunk_lengths_per_req=None,
            cu_seqlens_global=t32([0, 4, 6, 12], dev),
            seq_len_full=12,
            prefix_length=0,
        )
        with mock.patch.object(
            torch.Tensor, "tolist", side_effect=AssertionError("D2H sync")
        ):
            wm0 = stub._build_workspace_meta(
                with_dense_cmp_topk=True, **_varlen_kw([0, 32, 4], [2, 1, 3], dev)
            )
        self.assertEqual((wm0.total_ws_rows, wm0.cu_swa_offsets_cpu), (34, (1, 13, 24)))

        disp = f"{_FP8}.attention.dispose_tensor"
        ac = lambda a, b: torch.testing.assert_close(
            a.float(), b.float(), rtol=0.1, atol=1.0
        )
        for ratio, pfl, ill in (
            (4, [0, 32, 8], [6, 4, 12]),
            (128, [0, 256, 128], [64, 128, 32]),
        ):
            bt, cpp, swp, cm, sm_, _, _ = self._seed_pools(
                ratio, pfl, ill, 8, 100.0, 1000.0
            )
            lay, T, cap = self._mk(ratio, 8, bt, cpp, swp), sum(ill), {}
            pos, req, cu = fu.flat_positions(pfl, ill, dev)
            wm = lay._build_workspace_meta(
                with_dense_cmp_topk=(ratio == 128), **_varlen_kw(pfl, ill, dev)
            )
            self._hook_fwd(lay, cap)
            kv_f = self._marks(T, 2000.0)
            cmn, qkv = self._meta_qkv(T, T, None, pfl, ill, ill, pos, req, cu, kv_f)
            rt = (
                torch.zeros((T, 2), dtype=torch.int32, device=dev)
                if ratio == 4
                else None
            )
            with mock.patch(disp, lambda _t: None):
                lay._attn_via_workspace(qkv, cmn, wm, rt)
            kv, cuc, cus, off = (
                cap["kv"],
                wm.cu_cmp_offsets.tolist(),
                wm.cu_swa_offsets.tolist(),
                0,
            )
            for b, (sp, S) in enumerate(zip(pfl, ill)):
                n_c, pb = (sp + S) // ratio, min(sp, 7)
                if n_c > 0:
                    ac(kv[cuc[b] : cuc[b] + n_c, 0], cm[b])
                if pb > 0:
                    ac(kv[cus[b] : cus[b] + pb, 0], sm_[b][-pb:])
                eq(kv[cus[b] + pb : cus[b] + pb + S, 0], kv_f[off : off + S])
                off += S

        eb, cpsz, pfl, ill = 8, 2, [4, 20], [4, 4]
        lp, lr = t64([4, 5, 20, 21], dev), t32([0, 0, 1, 1], dev)
        bt = fu.make_block_table(2, 4, dev, dtype=torch.int32)
        nbb = int(bt.max()) + 1
        _, cpp, sp3, _, _, sss, svs = self._seed_pools(
            4, pfl, ill, eb, 50.0, 200.0, bt=bt
        )
        sraw = [
            torch.zeros(
                (nbb, (eb * fu.SWA_FP8_ENTRY_BYTES + 256) // cpsz),
                dtype=torch.uint8,
                device=dev,
            )
            for _ in range(cpsz)
        ]
        wc = build_cp_byte_sliced_slot_compaction(
            torch.cat(sss),
            full_entries_per_block=eb,
            num_blocks=nbb,
            validation_site="test.cp.w",
            negative_mode="skip_minus_one",
        )
        for r in range(cpsz):
            quantize_and_insert_k_cache_cp_byte_sliced(
                torch.cat(svs),
                sraw[r],
                torch.cat(sss),
                full_entries_per_block=eb,
                cp_rank=r,
                cp_size=cpsz,
                compaction=wc,
            )
        cp_ctx = SimpleNamespace(
            cp_size=cpsz,
            cp_rank=0,
            kv_cache_sharded=False,
            input_lengths_global=t32(ill, dev),
            input_lengths_global_host=tuple(ill),
            prefix_lengths=t32(pfl, dev),
            prefix_lengths_host=tuple(pfl),
            chunk_lengths_per_req=None,
            cu_seqlens_global=t32([0, 4, 8], dev),
            seq_len_full=8,
            prefix_length=0,
            global_positions=lp,
            req_id_per_token=lr,
            local_token_indices=t64([0, 1, 4, 5], dev),
            gather_restore_indices=torch.arange(8, dtype=torch.int64, device=dev),
        )
        lcp, lcu = self._mk(4, eb, bt, cpp, None, cp_ctx, sraw[0]), t32([0, 2, 4], dev)
        kw_cp = {
            **_varlen_kw(pfl, [2, 2], dev),
            "sp_int": 0,
            "position_ids": lp,
            "req_id_per_token": lr,
        }
        wm_cp = lcp._build_workspace_meta(with_dense_cmp_topk=True, **kw_cp)
        prc = wm_cp.cmp_seq_lens.long()
        shr = CPShardedPoolReader(
            CPShardConfig(
                cp_ctx=cp_ctx,
                per_req_total_kv_lens=prc,
                restore_indices=torch.arange(int(prc.sum()), device=dev),
                block_size=eb,
                total_local_kv=int(prc.sum()) // cpsz,
                seq_lens_total=int(prc.sum()),
            )
        )
        wm_cp, kv_f4, cap_cp = wm_cp._replace(cmp_reader=shr), self._marks(8, 900.0), {}
        self._hook_fwd(lcp, cap_cp)
        com_cp, qkv_cp = self._meta_qkv(
            4, 8, cp_ctx, pfl, ill, [2, 2], lp, lr, lcu, kv_f4
        )
        rbuf = torch.zeros(
            (int(prc.sum()), fu.SWA_FP8_ENTRY_BYTES), dtype=torch.uint8, device=dev
        )
        c_ag = "rtp_llm.models_py.distributed.collective_torch.all_gather"
        ag_sw = lambda _t, group=None: torch.cat(
            [
                raw.index_select(0, wm_cp.swa_cache_compaction.unique_blocks)
                for raw in sraw
            ]
        )
        with (
            mock.patch(
                f"{_FP8}._pool_reader.all_gather",
                side_effect=lambda _t, group=None: rbuf,
            ),
            mock.patch.object(
                shr,
                "_build_local_flat",
                return_value=torch.empty(0, dtype=torch.uint8, device=dev),
            ),
            mock.patch(c_ag, side_effect=ag_sw),
            mock.patch(disp, lambda _t: None),
        ):
            lcp._attn_via_workspace(qkv_cp, com_cp, wm_cp, None)
        eq(
            cap_cp["kv"][wm_cp.cu_swa_offsets[0] + 4 : wm_cp.cu_swa_offsets[0] + 8, 0],
            kv_f4[:4],
        )
        eq(
            cap_cp["kv"][wm_cp.cu_swa_offsets[1] + 7 : wm_cp.cu_swa_offsets[1] + 11, 0],
            kv_f4[4:],
        )

        rcap: dict[str, torch.Tensor] = {}

        def _ff(*, q, kv, indices, sm_scale, attn_sink, topk_length):
            rcap.update(
                kv=kv.clone(), indices=indices.clone(), topk_length=topk_length.clone()
            )
            return (
                torch.zeros((q.shape[0], 1, 512), dtype=torch.bfloat16, device=dev),
                None,
                torch.zeros((q.shape[0], 1), dtype=torch.float32, device=dev),
            )

        with ExitStack() as st:
            st.enter_context(
                mock.patch.dict(
                    sys.modules,
                    {"flash_mla": SimpleNamespace(flash_mla_sparse_fwd=_ff)},
                )
            )
            st.enter_context(
                mock.patch(
                    f"{_FP8}.attention.cp_all_gather_full_varlen",
                    side_effect=lambda t, _c: torch.zeros(
                        (8, t.shape[1], t.shape[2]), dtype=t.dtype, device=t.device
                    ),
                )
            )
            st.enter_context(
                mock.patch.object(
                    collective_torch,
                    "all_gather",
                    side_effect=lambda t, group=None: t.repeat(
                        cpsz, *([1] * (t.dim() - 1))
                    ),
                )
            )
            st.enter_context(
                mock.patch.object(
                    lcp,
                    "_cp_local_full_row_indices",
                    return_value=t64([0, 1, 4, 5], dev),
                )
            )
            _, qkv2 = self._meta_qkv(4, 8, cp_ctx, pfl, ill, [2, 2], lp, lr, lcu, kv_f4)
            out_r = lcp._attn_via_workspace_cp_raw_q_merge(
                qkv=qkv2,
                common=com_cp,
                workspace_meta=wm_cp,
                cmp_topk_runtime=None,
                cmp_pool_3d=cpp,
                swa_pool_3d=sp3,
            )
        self.assertEqual(
            (tuple(out_r.shape), tuple(rcap["kv"].shape)),
            ((1, 4, 1, 512), (27, 1, 512)),
        )


if __name__ == "__main__":
    unittest.main()
