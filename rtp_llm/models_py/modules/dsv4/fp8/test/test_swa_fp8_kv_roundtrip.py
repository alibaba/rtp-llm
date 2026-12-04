"""UT: SWA FP8 KV cache quantize-and-insert <-> dequantize-and-gather round-trip."""

from __future__ import annotations

import math
import unittest
from unittest import mock

import torch

from rtp_llm.models_py.modules.dsv4.fp8 import _swa_cp_byte_sliced as scbs
from rtp_llm.models_py.modules.dsv4.fp8 import _swa_dequant_triton as sd
from rtp_llm.models_py.modules.dsv4.fp8 import _swa_kv_insert_triton as si
from rtp_llm.models_py.modules.dsv4.fp8.test import fp8_test_utils as fu

HB, HD = fu.KV_ENTRY_BYTES, fu.KV_HEAD_DIM
t32, t64, eq = fu.t32, fu.t64, fu.eq


def _assert_rt(t: unittest.TestCase, orig: torch.Tensor, recv: torch.Tensor) -> None:
    t.assertEqual((recv[:, 448:] - orig[:, 448:]).abs().max().item(), 0.0)
    diff = (recv[:, :448].float() - orig[:, :448].float()).abs()
    for i in range(orig.shape[0]):
        s_i = [
            max(orig[i, j * 64 : (j + 1) * 64].float().abs().max().item(), 1e-4) / 448.0
            for j in range(7)
        ]
        t.assertLessEqual(
            diff[i].max().item(),
            16.0 * max(2.0 ** math.ceil(math.log2(v)) for v in s_i),
        )


def _ag_patch(ranks: list[torch.Tensor], comp):
    fn = lambda _t, group=None: torch.cat(
        [r.index_select(0, comp.unique_blocks) for r in ranks]
    )
    return mock.patch(
        "rtp_llm.models_py.distributed.collective_torch.all_gather", side_effect=fn
    )


def _comp(sl, eb: int, nb: int, site: str, neg: str, gl=None):
    return scbs.build_cp_byte_sliced_slot_compaction(
        sl,
        full_entries_per_block=eb,
        num_blocks=nb,
        validation_site=site,
        negative_mode=neg,
        gather_lens=gl,
    )


def _dq_cp(out, raw, sl, gl, off: int, eb: int, rk: int, cs: int, comp, **kw):
    return sd.dequantize_and_gather_k_cache_slots_cp_byte_sliced(
        out=out,
        k_cache_raw=raw,
        slot_mapping=sl,
        gather_lens=gl,
        offset=off,
        full_entries_per_block=eb,
        cp_rank=rk,
        cp_size=cs,
        compaction=comp,
        **kw,
    )


def _cp_setup(kv, ws, eb: int, nb: int, cpsz: int, rsl, gl, pad: int = 0):
    ranks = [
        torch.zeros(nb, (eb * HB + pad) // cpsz, dtype=torch.uint8, device=kv.device)
        for _ in range(cpsz)
    ]
    wc = _comp(ws, eb, nb, "test.w", "skip_minus_one")
    for r, raw in enumerate(ranks):
        si.quantize_and_insert_k_cache_cp_byte_sliced(
            kv,
            raw,
            ws,
            full_entries_per_block=eb,
            cp_rank=r,
            cp_size=cpsz,
            compaction=wc,
        )
    return ranks, _comp(rsl, eb, nb, "test.r", "skip_any", gl)


class SwaFp8KvRoundtripTest(unittest.TestCase):
    def setUp(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        self.device = torch.device("cuda")
        torch.manual_seed(0)

    def test_cp_byte_sliced_roundtrip_direct_scatter_and_guards(self) -> None:
        dev, cpsz, eb, nb = self.device, 2, 16, 4
        ws = t64([16, 17, 18, 19, 32, 33, 34, 35, 48, 49], dev)
        kv = torch.randn(ws.numel(), HD, dtype=torch.bfloat16, device=dev)
        rsl, gl = t64([[16, 17, -1, 32, 33, 34], [35, 48, 49, -1, -1, -1]], dev), t32(
            [6, 3], dev
        )
        ranks, rc = _cp_setup(kv, ws, eb, nb, cpsz, rsl, gl)
        out = torch.full((2, 6, HD), -7, dtype=torch.bfloat16, device=dev)
        with _ag_patch(ranks, rc):
            _dq_cp(out, ranks[0], rsl, gl, 0, eb, 0, cpsz, rc)
        smap = {int(s): kv[i] for i, s in enumerate(ws.tolist())}
        for b in range(2):
            for j in range(int(gl[b])):
                sl = int(rsl[b, j])
                (
                    _assert_rt(self, smap[sl][None], out[b, j][None])
                    if sl >= 0
                    else self.assertTrue(torch.all(out[b, j] == 0))
                )
        self.assertTrue(torch.all(out[1, 3:] == -7))

        btt, epb, lens, width, nb2 = (
            t64([1, 3, 6, 8, 11], dev),
            64,
            [1, 22, 37, 5],
            37,
            12,
        )
        ws2 = (
            btt[:, None] * epb + torch.arange(epb, dtype=torch.int64, device=dev)[None]
        ).reshape(-1)
        lin = torch.arange(len(lens) * width, device=dev).view(len(lens), width)
        rs2, glt = (btt[lin % 5] * epb + (lin * 17 + 3) % epb).long().contiguous(), t32(
            lens, dev
        )
        for bi, g in enumerate(lens):
            rs2[bi, g // 2] = -1
        rks, rc2 = _cp_setup(
            torch.randn(ws2.numel(), HD, dtype=torch.bfloat16, device=dev),
            ws2,
            epb,
            nb2,
            4,
            rs2,
            glt,
            pad=128,
        )

        def _run(en: bool):
            buf = torch.full((4, width + 6, HD), -29, dtype=torch.bfloat16, device=dev)
            with (
                mock.patch.object(
                    sd, "cp_swa_direct_dequant_scatter_enabled", return_value=en
                ),
                _ag_patch(rks, rc2),
                mock.patch.object(
                    sd, "dequantize_slots_to_bf16", wraps=sd.dequantize_slots_to_bf16
                ) as fb,
            ):
                _dq_cp(buf, rks[0], rs2, glt, 3, epb, 0, 4, rc2)
            return buf, fb.call_count

        fbb, fbc = _run(False)
        drb, drc = _run(True)
        self.assertEqual((fbc, drc), (1, 0))
        eq(drb.view(torch.int16), fbb.view(torch.int16))
        with self.assertRaisesRegex(AssertionError, "metadata-precomputed compaction"):
            si.quantize_and_insert_k_cache_cp_byte_sliced(
                kv[:2],
                ranks[0],
                t64([16, 17], dev),
                full_entries_per_block=eb,
                cp_rank=0,
                cp_size=cpsz,
                compaction=None,
            )


class Ragged2DAndRowScatterAndPartialContTest(unittest.TestCase):
    def setUp(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        self.device = torch.device("cuda")
        torch.manual_seed(42)

    def test_ragged_2d_and_row_scatter_parity(self) -> None:
        dev = self.device
        pool = torch.zeros((12, 8, HB), dtype=torch.uint8, device=dev)
        seql, gl, bt = (
            t32([11, 0, 5], dev),
            t32([7, 0, 5], dev),
            t32([[2, 5, 0], [0, 0, 0], [7, 0, 0]], dev),
        )
        slots = torch.cat(
            [
                torch.arange(16, 24, device=dev),
                torch.arange(40, 43, device=dev),
                torch.arange(56, 61, device=dev),
            ]
        )
        si.quantize_and_insert_k_cache(
            torch.randn(16, HD, dtype=torch.bfloat16, device=dev), pool, slots
        )
        o3, cud = torch.full((3, 12, HD), -5.0, dtype=torch.bfloat16, device=dev), t32(
            [1, 10, 12], dev
        )
        sd.dequantize_and_gather_k_cache(o3, pool, seql, gl, bt, 8, 2)
        ct, o2 = sd.build_dequant_cu_tiles_device(gl), torch.full(
            (20, HD), -5.0, dtype=torch.bfloat16, device=dev
        )
        sd.dequantize_and_gather_k_cache(
            o2,
            pool,
            seql,
            gl,
            bt,
            8,
            2,
            cu_tiles=ct,
            total_tiles=int(ct[-1]),
            cu_dst_offsets=cud,
            max_tokens_hint=7,
        )
        torch.cuda.synchronize()
        eq(o2[3:10].view(torch.int16), o3[0, 2:9].view(torch.int16))
        eq(o2[14:19].view(torch.int16), o3[2, 2:7].view(torch.int16))

        cpsz, eb, nb = 2, 16, 6
        vals = torch.randn(3 * eb, HD, dtype=torch.bfloat16, device=dev)
        ws = torch.arange(eb, 4 * eb, dtype=torch.int64, device=dev)
        rsl = t64([[16, 17, -1, 18, 19, 20], [-1] * 6, [35, -1, 48, 49, 50, 51]], dev)
        rgl = t32([5, 0, 4], dev)
        ranks, comp = _cp_setup(vals, ws, eb, nb, cpsz, rsl, rgl, pad=256)
        p3 = torch.zeros((nb, eb, HB), dtype=torch.uint8, device=dev)
        si.quantize_and_insert_k_cache(vals, p3, ws)
        cud2, cucpu, tot = t32([2, 8, 9], dev), (2, 8, 9), 15
        s2d = torch.full((tot, HD), -3.0, dtype=torch.bfloat16, device=dev)
        stry, out_cp, ct2 = (
            s2d.clone(),
            s2d.clone(),
            sd.build_dequant_cu_tiles_device(rgl),
        )
        sd.dequantize_and_gather_k_cache_slots(
            s2d,
            p3,
            rsl,
            rgl,
            1,
            cu_tiles=ct2,
            total_tiles=int(ct2[-1]),
            cu_dst_offsets=cud2,
        )
        self.assertTrue(
            sd.try_dequantize_and_gather_k_cache_slots_to_workspace(
                stry, p3, rsl, rgl, 1, cu_dst_offsets=cud2
            )
        )
        eq(stry.view(torch.int16), s2d.view(torch.int16))
        with _ag_patch(ranks, comp):
            _dq_cp(
                out_cp,
                ranks[0],
                rsl,
                rgl,
                1,
                eb,
                0,
                cpsz,
                comp,
                cu_dst_offsets=cud2,
                cu_dst_offsets_cpu=cucpu,
            )
        eq(out_cp.view(torch.int16), s2d.view(torch.int16))

        si._row_scatter_kernel.device_caches.clear()
        clist = []
        for nbb, nr, lb in ((10, 3, 4672), (25, 7, 4704)):
            src_u = torch.randint(0, 255, (nr, lb * 2), dtype=torch.uint8, device=dev)[
                :, lb:
            ]
            si.row_scatter(
                torch.zeros((nbb, lb), dtype=torch.uint8, device=dev),
                torch.arange(nr, dtype=torch.int64, device=dev),
                src_u,
            )
            torch.cuda.synchronize()
            clist.append(fu.triton_cache_size(si._row_scatter_kernel))
        self.assertEqual(clist[0], clist[1])

        lcpu, csl_cpu = 8 * HB // 2, t64([13, 14, 15], "cpu")
        rc = torch.stack(
            [
                ((torch.arange(lcpu, dtype=torch.int64) + 17 * (b + 1)) % 251).to(
                    torch.uint8
                )
                for b in range(3)
            ]
        )
        bef, cc = [rc[b].clone() for b in range(3)], _comp(
            csl_cpu, 8, 3, "test.cpu.dsv4", "skip_minus_one"
        )

        def _fq(_k, fv, _sl):
            fl = torch.as_strided(
                fv, size=(int(fv.shape[0]), 2 * lcpu), stride=(int(fv.stride(0)), 1)
            )
            eq(fl[0, lcpu:], bef[1])
            fl[0, lcpu + 256 :] = 0xEE

        with (
            mock.patch.object(si, "quantize_and_insert_k_cache", side_effect=_fq),
            mock.patch.object(
                si,
                "row_scatter",
                side_effect=lambda d, s, sc: d.index_copy_(
                    0, s.long(), sc.contiguous()
                ),
            ),
        ):
            si.quantize_and_insert_k_cache_cp_byte_sliced(
                torch.ones((3, HD), dtype=torch.bfloat16),
                rc,
                csl_cpu,
                full_entries_per_block=8,
                cp_rank=1,
                cp_size=2,
                compaction=cc,
            )
        eq(rc[1, :256], bef[1][:256])
        self.assertTrue(torch.all(rc[1, 256:] == 0xEE) and torch.equal(rc[0], bef[0]))


if __name__ == "__main__":
    unittest.main()
