"""Mixed cache reuse tests across IndexerFP8, CompressorFP8, PrefillWorkspace, SWA."""

from __future__ import annotations

import unittest
from unittest.mock import patch

import torch

from rtp_llm.models_py.modules.dsv4.fp8 import _compressor_consts as cc
from rtp_llm.models_py.modules.dsv4.fp8 import _compressor_vllm_triton as cvt
from rtp_llm.models_py.modules.dsv4.fp8 import _indexer_score as sc_m
from rtp_llm.models_py.modules.dsv4.fp8 import _swa_dequant_triton as sdt
from rtp_llm.models_py.modules.dsv4.fp8 import _swa_kv_insert_triton as ski
from rtp_llm.models_py.modules.dsv4.fp8 import compressor as cmp_m
from rtp_llm.models_py.modules.dsv4.fp8 import indexer as idx_m
from rtp_llm.models_py.modules.dsv4.fp8.test import fp8_test_utils as fu
from rtp_llm.models_py.modules.dsv4.prefill_workspace import PrefillWorkspace
from rtp_llm.ops.compute_ops import rtp_llm_ops

_FP8 = "rtp_llm.models_py.modules.dsv4.fp8"
t32, t64, eq = fu.t32, fu.t64, fu.eq


def _rand_fp8(M: int, T: int, dev: torch.device):
    qf = (torch.randn(M, 64, 128, dtype=torch.bfloat16, device=dev) * 0.25).to(
        torch.float8_e4m3fn
    )
    wf = torch.randn(M, 64, dtype=torch.float32, device=dev) * 0.1
    kq = (torch.randn(T, 128, dtype=torch.bfloat16, device=dev) * 0.25).to(
        torch.float8_e4m3fn
    )
    return qf, wf, kq, torch.rand(T, dtype=torch.float32, device=dev) + 0.25


def _idx_stub(dev: torch.device, topk: int, bsz: int, tt: int):
    s = idx_m.IndexerFP8.__new__(idx_m.IndexerFP8)
    s.compress_ratio, s.n_heads, s.head_dim, s.index_topk = 4, 64, 128, topk
    s.freqs_cis = torch.ones(8192, 32, dtype=torch.complex64, device=dev)
    s._kv_block_table = torch.ones(bsz, 1, dtype=torch.int32, device=dev)
    s._kv_eb, s._kv_cache_t, s._state_eb, s._cp_ctx = 16, tt, 0, None
    s._kv_pool_view = s._state_block_table = None
    return s


class IndexerMixedCacheReuseTest(unittest.TestCase):
    def setUp(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        self.device = torch.device("cuda")

    def test_mixed_reuse_score_topk_and_unaligned_slices(self) -> None:
        if rtp_llm_ops is None or not idx_m.has_fp8_mqa_logits():
            self.skipTest("rtp_llm_ops and fp8_mqa_logits required")
        dev = self.device
        torch.manual_seed(11)
        pf, inp = [4096, 2048, 0, 0], [256, 256, 512, 512]
        v = fu.build_varlen_inputs(pf, inp, dev)
        tt, M = sum((s + ln) // 4 for s, ln in zip(pf, inp)), int(
            v["position_ids"].numel()
        )
        stub = _idx_stub(dev, 256, len(inp), tt)
        meta = idx_m.IndexerFP8.prepare(
            stub,
            4,
            M,
            pf[0],
            dev,
            kv_block_table=stub._kv_block_table,
            kv_eb=stub._kv_eb,
            use_varlen=True,
            batch_size=len(inp),
            has_prefix=True,
            **v,
        )
        qf, wf, kq, kst = _rand_fp8(M, tt, dev)
        got = stub._score_and_topk_prefill(qf, wf, kq, kst, meta, (M, 256))
        fl = sc_m.fp8_mqa_indexer_score(
            qf, wf, kq, kst, meta.ks, meta.ke, clean_logits=False
        )
        ref = torch.empty((M, 256), dtype=torch.int32, device=dev)
        rtp_llm_ops.dsv4_top_k_per_row_prefill(
            fl, meta.ks, meta.ke, ref, M, fl.stride(0), fl.stride(1), 256, True
        )
        for r in range(M):
            vc, ksr = min(256, int(meta.ke[r] - meta.ks[r])), int(meta.ks[r])
            gs, rs = got[r, :vc].sort().values, ref[r, :vc].sort().values
            self.assertTrue(
                (got[r, :vc] >= 0).all() and (vc == 256 or (got[r, vc:] == -1).all())
            )
            if not torch.equal(gs, rs):
                eq(
                    fl[r].index_select(0, ksr + gs.long()).sort().values,
                    fl[r].index_select(0, ksr + rs.long()).sort().values,
                )

        ks = t32([0, 0, 0, 5, 5, 5, 5, 5, 5, 5], dev)
        ke = t32([1, 3, 5, 6, 7, 8, 10, 11, 13, 14], dev)
        with patch(f"{_FP8}.indexer._fp8_prefill_score_chunk_rows", return_value=3):
            ch = idx_m._build_score_chunks(
                ks,
                ke,
                M=10,
                T=14,
                ratio=4,
                topk=256,
                use_varlen=True,
                sp_int=0,
                cu_q_host=[0, 3, 10],
                cu_k_host=[0, 5, 14],
                T_per_req_host=[5, 9],
            )
        qu, wu, kqu, ksu = _rand_fp8(10, 14, dev)
        ok_al = all(
            c.k_lo % 4 == 0
            and ksu[c.k_lo : c.k_hi].data_ptr() % 16 == 0
            and c.ks_chunk.data_ptr() % 16 == 0
            for c in ch
        )
        self.assertTrue(len(ch) >= 2 and ok_al)
        lu = sc_m.fp8_mqa_indexer_score(
            qu[1:6], wu[1:6], kqu[1:12], ksu[1:12], ks[3:8], ke[3:8], clean_logits=False
        )
        lr = sc_m.fp8_mqa_indexer_score(
            qu[1:6].clone(),
            wu[1:6].clone(),
            kqu[1:12].clone(),
            ksu[1:12].clone(),
            ks[3:8],
            ke[3:8],
            clean_logits=False,
        )
        for i, (s, e) in enumerate(zip(ks[3:8].tolist(), ke[3:8].tolist())):
            eq(lu[i, s:e], lr[i, s:e])


class CompressorMixedCacheReuseTest(unittest.TestCase):
    def setUp(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        self.device = torch.device("cuda")

    def _mk(self, bsz: int, hd: int, ratio: int, max_seq: int, seed: int):
        c, st, kv, _ = fu.make_compressor_with_pools(
            dim=64,
            head_dim=hd,
            rope_head_dim=64,
            compress_ratio=ratio,
            max_seq_total=max_seq,
            bsz=bsz,
            max_seq_len=max_seq + 16,
            device=self.device,
            seed=seed,
        )
        return c, st, kv

    def _prep(self, c, pos, bidx, hp, bat, sp, cu, pfh=None):
        kw = {"prefix_lengths_host": pfh} if pfh is not None else {}
        return c.prepare_metadata(
            pos,
            bidx,
            has_prefix=hp,
            is_batched=bat,
            seq_start_per_req=sp,
            cu_seq_per_req=cu,
            **kw,
        )

    def _prepv(self, c, v, pfh=None):
        return self._prep(
            c,
            v["position_ids"],
            v["req_id_per_token"].long(),
            True,
            True,
            v["prefix_lengths"].long(),
            v["cu_seqlens"].long(),
            pfh,
        )

    def test_hca_may_use_cache_and_csa_mixed_reuse(self) -> None:
        dev, pf, inp = self.device, [4096, 2048, 0, 1280], [512, 256, 1024, 512]
        torch.manual_seed(99)
        xf = torch.randn(sum(inp), 64, dtype=torch.bfloat16, device=dev)
        v = fu.build_varlen_inputs(pf, inp, dev)
        spr, cur = v["prefix_lengths"].long(), v["cu_seqlens"].long()
        co, sto, kvo = self._mk(4, cc.KV_HEAD_DIM, 128, 4608, 7)
        sto.fill_(float("nan"))
        mo = self._prepv(co, v, pfh=tuple(pf))
        self.assertTrue(
            mo.can_skip_state_cache_read and mo.cached_boundary_indices.numel() == 0
        )
        ws0 = PrefillWorkspace(
            dev, q_rows=sum(inp), q_dim=512, reserve_cp=False, align_bytes=1
        )
        co.forward(xf, pf[0], meta=mo, workspace=ws0)
        fused = cmp_m._linear_bf16_bf16_fp32(xf, co._wkv_wgate_fused)
        cr, str_, kvr = self._mk(4, cc.KV_HEAD_DIM, 128, 4608, 7)
        mr = self._prepv(cr, v)
        cvt.run_fused_compress_kv_write(
            str_,
            mr.token_to_req,
            mr.positions,
            mr.state_slots,
            cr._state_block_table,
            cr.norm.weight,
            cr.norm_eps,
            cr._cos_sin_cache,
            kvr,
            mr.kv_slots,
            fused[:, : cc.KV_HEAD_DIM].contiguous(),
            fused[:, cc.KV_HEAD_DIM :].contiguous(),
            cr.ape,
            0,
            disable_raw_path=False,
            head_dim=cc.KV_HEAD_DIM,
            rope_head_dim=64,
            compress_ratio=128,
            overlap=False,
            seq_start_per_req=spr,
            cu_seq_per_req=cur,
            state_tokens_per_block=cr._state_tokens_per_block,
            may_use_cache=True,
        )
        eq(kvo, kvr)

        hd, pf2, inp2 = cc.KV_HEAD_DIM, [4096, 2048, 0, 0], [512, 256, 512, 1024]
        cb, stb, kvb = self._mk(4, hd, 4, 4608, 19)
        ws = PrefillWorkspace(
            dev, q_rows=sum(inp2), q_dim=512, reserve_cp=False, align_bytes=1
        )
        seb, kbpr, sbpr = (
            cb._state_eb,
            int(cb._kv_block_table.shape[1]),
            int(cb._state_block_table.shape[1]),
        )
        refs = []
        xc = [torch.randn(ln, 64, dtype=torch.bfloat16, device=dev) for ln in inp2]
        z4 = torch.zeros(4, dtype=torch.long, device=dev)
        fwd = lambda c, x, ps, p, bi, hp, bat, sp, cu: c.forward(
            x, ps, meta=self._prep(c, p, bi, hp, bat, sp, cu), workspace=ws
        )
        for r, (sp, ln) in enumerate(zip(pf2, inp2)):
            c1, st1, kv1 = self._mk(1, hd, 4, sp + ln, 19)
            if sp > 0:
                xp = torch.randn(sp, 64, dtype=torch.bfloat16, device=dev)
                pp = torch.arange(0, sp, device=dev, dtype=torch.long)
                cu_b = t64([0] * (r + 1) + [sp] * (4 - r), dev)
                fwd(
                    c1,
                    xp,
                    0,
                    pp,
                    torch.zeros(sp, device=dev, dtype=torch.long),
                    False,
                    False,
                    t64([0], dev),
                    t64([0, sp], dev),
                )
                fwd(
                    cb,
                    xp,
                    0,
                    pp,
                    torch.full((sp,), r, device=dev, dtype=torch.long),
                    False,
                    True,
                    z4,
                    cu_b,
                )
            pc = torch.arange(sp, sp + ln, device=dev, dtype=torch.long)
            fwd(
                c1,
                xc[r],
                sp,
                pc,
                torch.zeros(ln, device=dev, dtype=torch.long),
                sp > 0,
                False,
                t64([sp], dev),
                t64([0, ln], dev),
            )
            st1_v = st1.view(-1, seb, st1.shape[-1])
            refs.append(
                (
                    kv1[1 : 1 + int(c1._kv_block_table.shape[1])].clone(),
                    st1_v[1 : 1 + int(c1._state_block_table.shape[1])].clone(),
                )
            )

        vb = fu.build_varlen_inputs(pf2, inp2, dev)
        mb = self._prepv(cb, vb, pfh=tuple(pf2))
        self.assertFalse(mb.can_skip_state_cache_read)
        cb.forward(torch.cat(xc, 0), pf2[0], meta=mb, workspace=ws)
        bv = stb.view(-1, seb, stb.shape[-1])
        for r, (rkv, rst) in enumerate(refs):
            eq(kvb[1 + r * kbpr : 1 + r * kbpr + rkv.shape[0]], rkv)
            eq(bv[1 + r * sbpr : 1 + r * sbpr + rst.shape[0]], rst)

        sb, ss, nt = (
            torch.zeros_like(stb),
            torch.zeros_like(stb),
            int(vb["position_ids"].numel()),
        )
        krs, srs = torch.randn(nt, 2 * hd, device=dev), torch.randn(
            nt, 2 * hd, device=dev
        )
        sv = lambda b, p, sl, act=None: cvt.run_save_partial_states(
            krs[b],
            srs[b],
            cb.ape,
            p,
            (ss if act is None else sb).view(-1, seb, ss.shape[-1]),
            sl,
            4,
            active_indices=act,
        )
        sv(slice(None), vb["position_ids"], mb.state_slots, mb.active_state_indices)
        for r in range(4):
            lo, hi = int(vb["cu_seqlens"][r]), int(vb["cu_seqlens"][r + 1])
            sv(slice(lo, hi), vb["position_ids"][lo:hi], mb.state_slots[lo:hi])
        eq(sb, ss)


class SwaMixedCacheReuseOpsTest(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_row_scatter_and_skewed_swa_dequant(self) -> None:
        dev, bf = torch.device("cuda"), torch.bfloat16
        win, pf = 512, [4096, 2048, 0, 1280]
        torch.manual_seed(77)
        dst = torch.full((64, 512), -7.0, dtype=bf, device=dev)
        src = torch.randn((16, 512), dtype=bf, device=dev)
        sl = torch.randperm(64, dtype=torch.int64, device=dev)[:16]
        sl[:8] = -1
        ref = dst.clone()
        ref.index_copy_(0, sl[sl >= 0], src[sl >= 0])
        ski.row_scatter(dst, sl, src, mask_negative=True)
        eq(dst, ref)

        g_l = [min(p, win - 1) for p in pf]
        mg, off, bpr, eb = max(g_l), 32, max(1, (max(pf) + 63) // 64), sdt.ENTRY_BYTES
        kc = torch.zeros((1 + 4 * bpr, 64, eb), dtype=torch.uint8, device=dev)
        bt = t32([[1 + b * bpr + j for j in range(bpr)] for b in range(4)], dev)
        sm = torch.full((4, mg), -1, dtype=torch.int64, device=dev)
        for b, (sp, gl_b) in enumerate(zip(pf, g_l)):
            for i in range(gl_b):
                j = sp - gl_b + i
                sm[b, i] = int(bt[b, j // 64]) * 64 + (j % 64)
            if gl_b > 7:
                sm[b, 3] = -1
        m_v = sm >= 0
        ski.quantize_and_insert_k_cache(
            torch.randn(int(m_v.sum()), sdt.HEAD_DIM, dtype=bf, device=dev), kc, sm[m_v]
        )
        cth, tot = sdt.build_dequant_cu_tiles_from_host(g_l, device=dev)
        ctd = sdt.build_dequant_cu_tiles_device(t32(g_l, dev))
        eq(cth, ctd)
        o2 = torch.full((4, off + mg + 16, sdt.HEAD_DIM), -3.0, dtype=bf, device=dev)
        o1, glt = o2.clone(), t32(g_l, dev)
        dkw = dict(k_cache=kc, slot_mapping=sm, gather_lens=glt, offset=off)
        sdt.dequantize_and_gather_k_cache_slots(out=o2, **dkw)
        sdt.dequantize_and_gather_k_cache_slots(
            out=o1, **dkw, cu_tiles=cth, total_tiles=tot
        )
        eq(o1, o2)
        ows = torch.full_like(o2, -3.0)
        if sdt.try_dequantize_and_gather_k_cache_slots_to_workspace(
            out=ows, **dkw, cu_tiles=ctd, total_tiles=tot
        ):
            eq(ows, o2)


if __name__ == "__main__":
    unittest.main()
