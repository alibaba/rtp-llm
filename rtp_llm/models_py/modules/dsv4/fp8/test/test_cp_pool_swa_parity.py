"""Parity suite for prefill CP, pool reader, and SWA Triton kernels."""

from __future__ import annotations

import itertools
import unittest
from types import SimpleNamespace
from typing import Callable, Dict
from unittest import mock

import torch
from torch.profiler import ProfilerActivity

from rtp_llm.models_py.modules.dsv4 import cp as cp_mod
from rtp_llm.models_py.modules.dsv4.fp8 import _cp_attention_shard as cas
from rtp_llm.models_py.modules.dsv4.fp8 import _indexer_cp_assembler as ica
from rtp_llm.models_py.modules.dsv4.fp8 import _pool_reader as pr
from rtp_llm.models_py.modules.dsv4.fp8 import _swa_dequant_triton as sd
from rtp_llm.models_py.modules.dsv4.fp8 import _swa_kv_insert_triton as si
from rtp_llm.models_py.modules.dsv4.fp8._swa_cp_byte_sliced import (
    CPByteSlicedSlotCompaction,
)
from rtp_llm.models_py.modules.dsv4.fp8.test import fp8_test_utils as fu

t32, t64, eq = fu.t32, fu.t64, fu.eq


def _build_cp_ctx(
    input_lens: list[int],
    prefix_lens: list[int],
    cp_size: int,
    cp_rank: int,
    dev,
):
    al = 2 * cp_size
    clens = [((x + al - 1) // al) * 2 for x in input_lens]
    clen, rest, gp, rq, rl, poff = sum(clens), [], [], [], [], 0
    for r, (c, rlen, pf) in enumerate(zip(clens, input_lens, prefix_lens)):
        gt, hf = c * cp_size, c // 2
        segs = (
            *range(cp_rank * hf, (cp_rank + 1) * hf),
            *range(gt - (cp_rank + 1) * hf, gt - cp_rank * hf),
        )
        for lp in segs:
            ok = lp < rlen
            rl.append(ok)
            rq.append(r)
            gp.append(pf + (lp if ok else max(rlen - 1, 0)))
        rest.extend(range(poff, poff + rlen))
        poff += gt
    cu = [0] + list(torch.tensor(input_lens).cumsum(0).tolist())
    info = SimpleNamespace(
        prefill_cp_chunk_lengths=t32(clens, "cpu"),
        prefill_actual_input_lengths_cpu=t32(input_lens, "cpu"),
    )
    return cp_mod.CPContext(
        cp_size,
        cp_rank,
        clen,
        cp_size * clen,
        sum(input_lens),
        torch.arange(clen, dtype=torch.int64, device=dev),
        prefix_lens[0] if len(input_lens) == 1 else 0,
        t64(gp, dev),
        torch.tensor(rl, dtype=torch.bool, device=dev),
        t64(rest, dev),
        sum(p + s for p, s in zip(prefix_lens, input_lens)),
        info,
        t32(rq, dev),
        t64(prefix_lens, dev),
        t32(input_lens, dev),
        t32(cu, dev),
        chunk_lengths_per_req=tuple(clens),
        kv_cache_sharded=True,
        input_lengths_global_host=tuple(input_lens),
        prefix_lengths_host=tuple(prefix_lens),
    )


def _profile_counts(fn: Callable[[], object], *, warmup: int = 2) -> Dict[str, float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=False
    ) as prof:
        fn()
        torch.cuda.synchronize()
    evs, ops = prof.events(), ("cudaStreamSynchronize", "cudaEventSynchronize")
    cuda_ty = torch.autograd.DeviceType.CUDA
    return {
        "kernels": float(sum(1 for e in evs if e.device_type == cuda_ty)),
        "d2h_sync": float(
            sum(
                1
                for e in evs
                if e.name in ops or ("Memcpy" in e.name and "DtoH" in e.name)
            )
        ),
    }


def _ref_remap(topk, per_req, cp_sz: int, cp_rk: int, bs: int, req_id, cu_cmp):
    req, idx = req_id.to(torch.int64), topk.to(torch.int64)
    base = cu_cmp.to(torch.int64).index_select(0, req).unsqueeze(1)
    safe = torch.where(idx >= 0, idx, 0)
    blk, tok = safe // bs, safe % bs
    owned = (
        (idx >= 0)
        & ((blk % cp_sz) == cp_rk)
        & (safe < per_req.to(torch.int64).index_select(0, req).unsqueeze(1))
    )
    return torch.where(owned, base + (blk // cp_sz) * bs + tok, -1).to(torch.int32)


def _ref_swa_local(
    gp,
    *,
    prefix_lengths,
    cp_size: int,
    cp_rank: int,
    window_size: int,
    M: int,
    N: int,
    req_id_per_token,
    owner_chunk_size: int,
    cu_swa_offsets,
):
    dev, T = gp.device, int(gp.numel())
    req, gp64 = req_id_per_token.to(torch.int64), gp.to(torch.int64)
    pf = prefix_lengths.to(torch.int64).index_select(0, req)
    gs = pf - torch.clamp(pf, max=window_size - 1)
    swa_len = torch.clamp(gp64 + 1, max=window_size)
    col = torch.arange(window_size, device=dev, dtype=torch.int64).unsqueeze(0)
    kpos = (gp64 - swa_len + 1).unsqueeze(1) + col
    owned = (((kpos // owner_chunk_size) % cp_size) == cp_rank) & (
        col < swa_len.unsqueeze(1)
    )
    base = (
        cu_swa_offsets.to(torch.int64).index_select(0, req).unsqueeze(1)
        if cu_swa_offsets is not None
        else req.unsqueeze(1) * M + N
    )
    flat_m = owned.reshape(-1)
    idxs = torch.full((T, window_size), -1, dtype=torch.int32, device=dev)
    if flat_m.any():
        fr = (
            torch.arange(T, device=dev, dtype=torch.int64)
            .unsqueeze(1)
            .expand(-1, window_size)
            .reshape(-1)
            .masked_select(flat_m)
        )
        fc = (owned.cumsum(1) - 1).reshape(-1).masked_select(flat_m)
        vals = (base + kpos - gs.unsqueeze(1)).reshape(-1).masked_select(flat_m)
        idxs.index_put_((fr, fc), vals.to(torch.int32))
    return idxs, owned.sum(1).to(torch.int32)


class CpPoolSwaParityTest(unittest.TestCase):
    def setUp(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA is required")
        self.device = torch.device("cuda:0")
        torch.manual_seed(42)

    def _check_remap_and_swa_indices(self):
        dev, B, T, K = self.device, 4, 256, 256
        per_req = t32([311, 64, 513, 129], dev)
        cu_cmp = t32([0, 96, 128, 288, 352], dev)
        req_id = torch.repeat_interleave(
            torch.arange(B, dtype=torch.int32, device=dev), T // B
        )
        topk = torch.randint(-8, 600, (T, K), dtype=torch.int32, device=dev)
        for cp_sz, bs, cu_arg in itertools.product((2, 4), (64, 256), (None, cu_cmp)):
            cu_eff = (
                cu_cmp[:B]
                if cu_arg is not None
                else torch.cat(
                    [
                        t64([0], dev),
                        cp_mod.cp_padded_local_kv_lens(per_req, cp_sz, bs).cumsum(0)[
                            :-1
                        ],
                    ]
                )
            )
            for cp_rk in range(cp_sz):
                got_rm = cas.remap_topk_to_cp_local(
                    topk,
                    per_req_total_kv_lens=per_req,
                    cp_size=cp_sz,
                    cp_rank=cp_rk,
                    block_size=bs,
                    req_id_per_token=req_id,
                    cu_cmp_offsets=cu_arg,
                )
                eq(got_rm, _ref_remap(topk, per_req, cp_sz, cp_rk, bs, req_id, cu_eff))

        pf_lens = t64([0, 320, 700], dev)
        gp, req_swa, _ = fu.flat_positions([0, 320, 700], [64, 150, 90], dev)
        cu_swa = t32([0, 128, 800, 1400], dev)
        for win, csz, cu_arg, cp_rk in itertools.product(
            (128, 512), (1, 64), (None, cu_swa), (0, 3)
        ):
            kw = dict(
                prefix_lengths=pf_lens,
                cp_size=4,
                cp_rank=cp_rk,
                window_size=win,
                M=800,
                N=200,
                req_id_per_token=req_swa,
                owner_chunk_size=csz,
                cu_swa_offsets=cu_arg,
            )
            ri, rl = _ref_swa_local(gp, **kw)
            gi, gl = cas.build_swa_cp_local_indices(gp, **kw)
            eq(gl, rl)
            eq(gi, ri)
        return topk, per_req, req_id, cu_cmp, gp, pf_lens, req_swa, cu_swa

    def _check_swa_insert_and_dequant(self) -> None:
        dev, eb, cp_sz = self.device, 256, 4
        full_stride = ((eb * sd.ENTRY_BYTES + 575) // 576) * 576
        loc_slice = full_stride // cp_sz
        k_in = torch.randn((310, 512), dtype=torch.bfloat16, device=dev) * 3.5
        ub, cslots = t64([2, 0], dev), torch.arange(310, dtype=torch.int64, device=dev)
        cslots[17] = -1
        comp = CPByteSlicedSlotCompaction(
            unique_blocks=ub,
            compact_slots=cslots,
            gather_lens_cpu=(),
            contiguous_block_start=-1,
            gather_lens=torch.empty(0, dtype=torch.int32, device=dev),
        )
        full_p = torch.full((4, full_stride), 0x5A, dtype=torch.uint8, device=dev)
        fslots = torch.where(
            cslots >= 0,
            ub[cslots.clamp_min(0) // eb] * eb + (cslots.clamp_min(0) % eb),
            cslots,
        )
        si.quantize_and_insert_k_cache(
            k_in,
            full_p.as_strided(
                (4, eb, sd.ENTRY_BYTES), (full_stride, sd.ENTRY_BYTES, 1)
            ),
            fslots,
        )
        for cp_rk in range(cp_sz):
            raw_p = torch.full((4, loc_slice), 0x5A, dtype=torch.uint8, device=dev)
            si.quantize_and_insert_k_cache_cp_byte_sliced(
                k_in,
                raw_p,
                fslots,
                full_entries_per_block=eb,
                cp_rank=cp_rk,
                cp_size=cp_sz,
                compaction=comp,
            )
            s0 = cp_rk * loc_slice
            eq(
                raw_p.index_select(0, ub),
                full_p.index_select(0, ub)[:, s0 : s0 + loc_slice],
            )

        bt = t32([[0, 1, 2], [3, 0, 1], [2, 3, 0]], dev)
        kp = torch.zeros((4, eb, sd.ENTRY_BYTES), dtype=torch.uint8, device=dev)
        si.quantize_and_insert_k_cache(
            torch.randn((4 * eb, 512), dtype=torch.bfloat16, device=dev) * 2.0,
            kp,
            torch.arange(4 * eb, dtype=torch.int64, device=dev),
        )
        if not sd.direct_triton_fast_path_supported(dev):
            return
        ptot = t64([600, 310, 512], dev)
        pad_l = cp_mod.cp_padded_local_kv_lens(ptot, 4, eb).to(torch.int32)
        act_l = cp_mod.cp_actual_owned_kv_lens(ptot, 4, eb, 0).to(torch.int32)
        total_pad = int(pad_l.sum().item())
        flat = torch.empty((total_pad, sd.ENTRY_BYTES), dtype=torch.uint8, device=dev)
        self.assertTrue(
            sd.try_gather_k_cache_packed_to_flat(
                flat, kp, bt, pad_l, act_l, block_size=eb, has_actual_tokens=True
            )
        )
        deq = torch.empty((total_pad, sd.HEAD_DIM), dtype=torch.bfloat16, device=dev)
        sd.dequantize_packed_k_cache_flat(deq, flat)
        cud = t32([0, 300, 700, 1200], dev)
        ws_out = torch.empty((1600, sd.HEAD_DIM), dtype=torch.bfloat16, device=dev)
        self.assertTrue(
            sd.try_restore_dequantize_scatter_packed_k_cache_flat(
                ws_out,
                flat,
                torch.arange(total_pad, dtype=torch.int64, device=dev),
                pad_l,
                offset=5,
                seq_lens_total=total_pad,
                cu_dst_offsets=cud,
            )
        )
        off = 0
        for r, ln in enumerate(pad_l.tolist()):
            eq(ws_out[int(cud[r]) + 5 : int(cud[r]) + 5 + ln], deq[off : off + ln])
            off += ln

    def _check_indexer_and_pool_scatter(self):
        dev = self.device
        cp_ctx = _build_cp_ctx([64, 96], [0, 0], cp_size=4, cp_rank=1, dev=dev)
        plan = ica.build_indexer_cp_chunk_plan(
            cp_ctx, t64([310, 140], dev), block_size=64, device=dev
        )
        aq = torch.randint(
            0, 255, (plan.total_actual_local_T, 128), dtype=torch.uint8, device=dev
        )
        as_ = torch.randint(
            0, 255, (plan.total_actual_local_T, 4), dtype=torch.uint8, device=dev
        )
        pq = torch.zeros((plan.total_local_T, 128), dtype=torch.uint8, device=dev)
        ps = torch.zeros((plan.total_local_T, 4), dtype=torch.uint8, device=dev)
        ica.copy_actual_indexer_k_to_padded(
            plan=plan,
            actual_k_quant=aq,
            actual_k_scale=as_,
            padded_k_quant=pq,
            padded_k_scale=ps,
        )
        packed, qc, sc = ica._pack_indexer_k_payload(pq, ps)
        gp_b, rn = packed.repeat(4, 1), int(plan.restore_indices.numel())
        oq = torch.empty((rn, qc), dtype=torch.uint8, device=dev)
        os_ = torch.empty((rn, sc), dtype=torch.uint8, device=dev)
        ica._restore_indexer_k_packed(
            plan=plan,
            gathered_packed=gp_b,
            q_cols=qc,
            s_cols=sc,
            out_k_quant=oq,
            out_k_scale=os_,
        )
        gref = gp_b.index_select(0, plan.restore_indices)
        eq(oq, gref[:, :qc])
        eq(os_, gref[:, qc : qc + sc])

        lp = t32([11, 0, 29, 7], dev)
        tp = int(lp.sum().item())
        p3 = torch.randint(
            0, 255, (4, 32, sd.ENTRY_BYTES), dtype=torch.uint8, device=dev
        )
        eq(
            pr._pack_padded_to_flat(p3, lp, tp, sd.ENTRY_BYTES),
            torch.cat([p3[r, : int(lp[r])] for r in range(4)]),
        )
        sb = torch.randn((tp, sd.HEAD_DIM), dtype=torch.bfloat16, device=dev)
        w3g = torch.zeros((4, 40, sd.HEAD_DIM), dtype=torch.bfloat16, device=dev)
        w3r = torch.zeros_like(w3g)
        pr._scatter_flat_to_workspace(sb, w3g, lp, 3)
        cdp = t32([0, 20, 25, 60], dev)
        w2g = torch.zeros((100, sd.HEAD_DIM), dtype=torch.bfloat16, device=dev)
        w2r = torch.zeros_like(w2g)
        pr._scatter_flat_to_workspace(sb, w2g, lp, 2, cu_dst_offsets=cdp)
        poff = 0
        for r, ln in enumerate(lp.tolist()):
            if ln > 0:
                w3r[r, 3 : 3 + ln] = sb[poff : poff + ln]
                w2r[int(cdp[r]) + 2 : int(cdp[r]) + 2 + ln] = sb[poff : poff + ln]
            poff += ln
        eq(w3g, w3r)
        eq(w2g, w2r)
        return plan, aq, as_, pq, ps, sb, w2g, lp, cdp

    def _check_cp_last_and_profiles(self, remap_fix, idx_fix) -> None:
        dev = self.device
        topk, per_req, req_id, cu_cmp, gp, pf_lens, req_swa, cu_swa = remap_fix
        plan, aq, as_, pq, ps, sb, w2g, lp, cdp = idx_fix

        cpl = _build_cp_ctx(
            [13, 21, 8, 17], [4, 0, 9, 2], cp_size=1, cp_rank=0, dev=dev
        )
        loc_l = torch.randn((cpl.chunk_length, 7168), dtype=torch.bfloat16, device=dev)
        with cp_mod.override_direct_collective(False), mock.patch(
            "rtp_llm.models_py.modules.dsv4.cp.all_gather",
            side_effect=lambda t, group=None: t,
        ):
            got_l = cp_mod.cp_gather_last_by_request(loc_l, cpl)
        c0, c1, c2, _ = cpl.chunk_lengths_per_req
        for i, idx in enumerate((12, c0 + 20, c0 + c1 + 7, c0 + c1 + c2 + 16)):
            eq(got_l[i], loc_l[idx])

        pr_cpu = t64([512, 1024, 256, 768], "cpu")
        cp4 = _build_cp_ctx(
            [256, 256, 256, 256], [512, 1024, 256, 768], cp_size=4, cp_rank=0, dev=dev
        )

        def mk_reader():
            return pr.make_compressed_k_pool_reader(cp4, True, pr_cpu, block_size=256)

        self.assertEqual(_profile_counts(mk_reader, warmup=1)["d2h_sync"], 0.0)
        self.assertEqual(mk_reader().cfg.seq_lens_total, 2560)
        m_rm = _profile_counts(
            lambda: cas.remap_topk_to_cp_local(
                topk,
                per_req_total_kv_lens=per_req,
                cp_size=4,
                cp_rank=1,
                block_size=64,
                req_id_per_token=req_id,
                cu_cmp_offsets=cu_cmp,
            )
        )
        m_sw = _profile_counts(
            lambda: cas.build_swa_cp_local_indices(
                gp,
                prefix_lengths=pf_lens,
                cp_size=4,
                cp_rank=1,
                window_size=512,
                req_id_per_token=req_swa,
                owner_chunk_size=1,
                cu_swa_offsets=cu_swa,
            )
        )
        self.assertEqual(
            (m_rm["kernels"], m_rm["d2h_sync"], m_sw["kernels"], m_sw["d2h_sync"]),
            (1.0, 0.0, 1.0, 0.0),
        )
        self.assertEqual(
            _profile_counts(
                lambda: ica.copy_actual_indexer_k_to_padded(
                    plan=plan,
                    actual_k_quant=aq,
                    actual_k_scale=as_,
                    padded_k_quant=pq,
                    padded_k_scale=ps,
                )
            )["kernels"],
            1.0,
        )
        self.assertEqual(
            _profile_counts(
                lambda: pr._scatter_flat_to_workspace(
                    sb, w2g, lp, 2, cu_dst_offsets=cdp
                )
            )["kernels"],
            1.0,
        )

    def test_parity_cp_pool_swa_ops(self) -> None:
        remap_fix = self._check_remap_and_swa_indices()
        self._check_swa_insert_and_dequant()
        idx_fix = self._check_indexer_and_pool_scatter()
        self._check_cp_last_and_profiles(remap_fix, idx_fix)


if __name__ == "__main__":
    unittest.main()
