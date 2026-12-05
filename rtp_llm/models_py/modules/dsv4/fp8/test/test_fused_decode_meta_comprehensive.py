"""Comprehensive UT + perf test for fused decode metadata Triton kernels."""

from __future__ import annotations

import sys
import time
from types import SimpleNamespace
from typing import Dict, Tuple

import torch

from rtp_llm.models_py.modules.dsv4 import kv_cache_utils as ku
from rtp_llm.models_py.modules.dsv4.fp8.test import fp8_test_utils as fu

_fm = fu.load_fp8_submodule(
    "rtp_llm.models_py.modules.dsv4.fp8.decode._fused_prepare_meta_triton",
    "decode/_fused_prepare_meta_triton.py",
)
_WINDOW, _INDEX_TOPK = 128, 512


def _alloc_mock(
    bs: int, ql: int, max_seq: int, dev, ratios: Tuple[int, ...] = (4, 128)
):
    T, f32 = bs * ql, lambda *sh, v=-1: torch.full(sh, v, dtype=torch.int32, device=dev)
    dims, sl, cl, clpt, tk = {}, {}, {}, {}, {}
    for r, w in (
        (4, _WINDOW + _INDEX_TOPK),
        (128, _WINDOW + ((max_seq // 128 + 63) // 64) * 64),
    ):
        if r in ratios:
            dims[r], sl[r], cl[r], clpt[r], tk[r] = (
                max_seq // r,
                f32(T),
                f32(bs, v=0),
                f32(bs, ql, v=0),
                f32(bs, ql, w),
            )
    return SimpleNamespace(
        q_len_per_req=ql,
        window_size=_WINDOW,
        max_seq_len=max_seq,
        compressed_buffer_t_dim_per_ratio=dims,
        start_pos=f32(bs),
        slot_mapping_swa=f32(T),
        slot_mapping_compressed=sl,
        compressed_lens=cl,
        compressed_lens_per_token=clpt,
        topk_window_idxs=f32(bs, ql, _WINDOW),
        topk_buffer_compressed=f32(bs, ql, _INDEX_TOPK),
        topk_total_by_ratio=tk,
        swa_abs_idx=f32(bs, ql, _WINDOW),
        pool_block_tables={},
        pool_write_slot_mappings={},
        paged_pool_tokens_per_block={},
        hca_front_position_ids_16=None,
        hca_front_state_rows_16=None,
    )


def _alloc_phase2b(meta, bs: int, dev, seqlen: int = 0) -> None:
    T, mb, nn = (
        bs * meta.q_len_per_req,
        max(64, (seqlen + 127) // 128 + 2),
        max(1, (seqlen + 255) // 256),
    )
    rows = torch.arange(bs, device=dev, dtype=torch.int32)[:, None] * (mb + 4)
    cols = torch.arange(nn, device=dev, dtype=torch.int32)[None, :] + 1
    pls = (ku.SWA_KV, ku.CSA_KV, ku.HCA_KV, ku.INDEXER_KV)
    for i, at in enumerate(pls):
        bt = torch.zeros(bs, mb, dtype=torch.int32, device=dev)
        bt[:, :nn] = (i + 1) * 10000 + rows + cols
        meta.pool_block_tables[at] = bt
        meta.pool_write_slot_mappings[at] = torch.full(
            (T,), -1, dtype=torch.int64, device=dev
        )
    meta.paged_pool_tokens_per_block = {at: 256 for at in pls}


def ref_update_pure(meta, sp: torch.Tensor) -> None:
    bs, ql, w, dev = int(sp.shape[0]), meta.q_len_per_req, meta.window_size, sp.device
    pos = sp[:bs, None] + torch.arange(ql, device=dev, dtype=torch.int32)[None, :]
    meta.start_pos[:bs].copy_(sp)
    req = torch.arange(bs, device=dev, dtype=torch.int32).view(bs, 1)
    meta.slot_mapping_swa[: bs * ql].copy_((req * w + pos % w).reshape(-1))
    ab, spr, k = (
        pos.unsqueeze(-1),
        (pos % w).unsqueeze(-1),
        torch.arange(w, device=dev, dtype=torch.int32).view(1, 1, w),
    )
    wi = torch.where(ab >= w - 1, (spr + 1 + k) % w, torch.where(k <= ab, k, -1)).int()
    meta.topk_window_idxs[:bs].copy_(wi)
    cand = (ab - w + 1).clamp(min=0) + k
    meta.swa_abs_idx[:bs].copy_(torch.where(cand <= ab, cand, -1))
    for r, st in meta.slot_mapping_compressed.items():
        ap1 = pos + 1
        clpt = (ap1 // r).int()
        fl = (req * meta.compressed_buffer_t_dim_per_ratio[r] + ap1 // r - 1).reshape(
            -1
        )
        st[: bs * ql].copy_(torch.where(((ap1 % r) == 0).reshape(-1), fl, -1))
        meta.compressed_lens_per_token[r][:bs].copy_(clpt)
        meta.compressed_lens[r][:bs].copy_(clpt[:, -1])
        tot = meta.topk_total_by_ratio[r]
        tot[:bs, :, :w].copy_(wi)
        if r != 4:
            kd = tot.shape[-1] - w
            di = (
                torch.arange(kd, device=dev, dtype=torch.int32)
                .view(1, 1, kd)
                .expand(bs, ql, kd)
            )
            tot[:bs, :, w:].copy_(torch.where(di < clpt.view(bs, ql, 1), di, -1))
        else:
            tot[:bs, :, w:].fill_(-1)


def ref_phase2b(
    meta, sp: torch.Tensor, bs: int, epb: Dict[str, int], tpb: Dict[str, int]
) -> None:
    ql, dev, T = meta.q_len_per_req, sp.device, bs * meta.q_len_per_req
    pos = sp[:bs, None] + torch.arange(ql, device=dev, dtype=torch.int32)[None, :]
    req = (
        torch.arange(bs, device=dev, dtype=torch.long)[:, None]
        .expand(-1, ql)
        .reshape(-1)
    )

    def _map(bt, idx_1d, skip, e: int, rt: int):
        sf = torch.where(skip, 0, idx_1d) if skip is not None else idx_1d
        bid = bt.long()[req, (sf // rt).clamp(0, bt.shape[1] - 1).long()]
        ok = (bid > 0) if skip is None else ((~skip) & (bid > 0))
        return torch.where(ok, bid * e + (sf % e).long(), -1)

    meta.pool_write_slot_mappings[ku.SWA_KV][:T].copy_(
        _map(
            meta.pool_block_tables[ku.SWA_KV][:bs],
            pos.reshape(-1),
            None,
            epb[ku.SWA_KV],
            int(tpb[ku.SWA_KV]),
        )
    )
    for r, pls in ((4, (ku.CSA_KV, ku.INDEXER_KV)), (128, (ku.HCA_KV,))):
        cx = torch.where(((pos + 1) % r) == 0, (pos + 1) // r - 1, -1).reshape(-1)
        for at in pls:
            meta.pool_write_slot_mappings[at][:T].copy_(
                _map(
                    meta.pool_block_tables[at][:bs],
                    cx,
                    cx < 0,
                    epb[at],
                    int(tpb[at]) // r,
                )
            )


def _cmp(rm, fm, bs: int, ql: int) -> int:
    T = bs * ql
    ps = [
        (rm.start_pos[:bs], fm.start_pos[:bs]),
        (rm.slot_mapping_swa[:T], fm.slot_mapping_swa[:T]),
        (rm.topk_window_idxs[:bs], fm.topk_window_idxs[:bs]),
        (rm.swa_abs_idx[:bs], fm.swa_abs_idx[:bs]),
    ]
    for r in sorted(set(rm.slot_mapping_compressed) & set(fm.slot_mapping_compressed)):
        ps += [
            (rm.slot_mapping_compressed[r][:T], fm.slot_mapping_compressed[r][:T]),
            (rm.compressed_lens[r][:bs], fm.compressed_lens[r][:bs]),
            (
                rm.compressed_lens_per_token[r][:bs],
                fm.compressed_lens_per_token[r][:bs],
            ),
            (rm.topk_total_by_ratio[r][:bs], fm.topk_total_by_ratio[r][:bs]),
        ]
    return sum(not torch.equal(a, b) for a, b in ps)


def run_correctness_tests() -> int:
    dev, fail = "cuda", 0
    sweeps = (
        ((4, 128), [1, 8, 64, 256], [1], [2**i for i in range(0, 21, 2)], 256, 128),
        (
            (4, 128),
            [1, 16, 128],
            [2, 4, 6],
            [2, 3, 7, 15, 127, 128, 129, 255, 256, 257, 4096, 65536],
            256,
            128,
        ),
        ((), [1, 32], [1, 4], [1, 127, 128, 4096, 131072], 64, 1),
        ((4,), [1, 32], [1, 4], [1, 127, 128, 4096, 131072], 64, 1),
        ((128,), [1, 32], [1, 4], [1, 127, 128, 4096, 131072], 64, 64),
    )
    for ratios, bs_l, ql_l, seq_l, mms, al in sweeps:
        for bs in bs_l:
            for ql in ql_l:
                for sq in seq_l:
                    ms = ((max(sq + max(ql, 6) + 1, mms) + al - 1) // al) * al
                    sp = torch.full(
                        (bs,), min(sq, ms - ql - 1), dtype=torch.int32, device=dev
                    )
                    rm, fm = _alloc_mock(bs, ql, ms, dev, ratios), _alloc_mock(
                        bs, ql, ms, dev, ratios
                    )
                    ref_update_pure(rm, sp)
                    _fm.fused_update_decode_meta_pure(fm, sp, ms)
                    fail += _cmp(rm, fm, bs, ql) > 0

    het = fu.t32([0, 3, 4, 7, 125, 127, 128, 129, 255, 257, 511, 4096, 8191], dev)
    for bs, ql in ((4, 1), (16, 4), (64, 6)):
        sp = het.repeat((bs + het.numel() - 1) // het.numel())[:bs].clone()
        ms = max((((int(sp.max()) + ql + 16) + 127) // 128) * 128, 256)
        rm, fm = _alloc_mock(bs, ql, ms, dev), _alloc_mock(bs, ql, ms, dev)
        ref_update_pure(rm, sp)
        _fm.fused_update_decode_meta_pure(fm, sp, ms)
        fail += _cmp(rm, fm, bs, ql) > 0

    m0 = _alloc_mock(8, 4, 96, dev, ratios=(128,))
    assert m0.topk_total_by_ratio[128].shape[-1] == _WINDOW
    _fm.fused_update_decode_meta_pure(
        m0, torch.full((8,), 90, dtype=torch.int32, device=dev), 96
    )
    fail += (
        int(m0.compressed_lens[128].max()) != 0
        or int(m0.slot_mapping_compressed[128].max()) != -1
    )

    epb = {ku.SWA_KV: 256, ku.CSA_KV: 64, ku.INDEXER_KV: 64, ku.HCA_KV: 2}
    tpb = {at: 256 for at in epb}
    for bs, ql, sq in ((1, 1, 16), (4, 2, 1024), (32, 4, 8192), (128, 6, 65536)):
        ms = ((max(sq + ql + 1, 256) + 127) // 128) * 128
        sp = torch.full((bs,), min(sq, ms - ql - 1), dtype=torch.int32, device=dev)
        rm, fm = _alloc_mock(bs, ql, ms, dev), _alloc_mock(bs, ql, ms, dev)
        _alloc_phase2b(rm, bs, dev, seqlen=ms)
        for at in epb:
            fm.pool_block_tables[at] = rm.pool_block_tables[at].clone()
            fm.pool_write_slot_mappings[at] = torch.full_like(
                rm.pool_write_slot_mappings[at], -1
            )
        ref_phase2b(rm, sp, bs, epb, tpb)
        _fm.fused_phase2b_pool_slot_mapping(fm, sp, bs, epb, tpb)
        fail += any(
            not torch.equal(
                rm.pool_write_slot_mappings[at], fm.pool_write_slot_mappings[at]
            )
            for at in epb
        )
    return fail


def run_extended_correctness_tests() -> int:
    dev, fail = "cuda", 0
    het = fu.t32([0, 3, 4, 127, 128, 129, 255, 511, 2047, 4096], dev)
    all_p = (
        ku.SWA_KV,
        ku.CSA_KV,
        ku.INDEXER_KV,
        ku.HCA_KV,
        ku.CSA_STATE,
        ku.INDEXER_STATE,
        ku.HCA_STATE,
    )
    epb = dict(zip(all_p, (132, 32, 32, 1, 4, 8, 2)))
    tpb = dict(zip(all_p, (16384, 128, 128, 128, 64, 64, 128)))
    for bs, ql in ((1, 1), (4, 2), (10, 4), (32, 4)):
        sp, T = het.repeat((bs + het.numel() - 1) // het.numel())[:bs].clone(), bs * ql
        ms = ((max(int(sp.max()) + ql + 128, 256) + 127) // 128) * 128
        m = _alloc_mock(bs, ql, ms, dev)
        m.position_ids = torch.empty((T,), dtype=torch.int32, device=dev)
        m.position_ids_long = torch.empty((T,), dtype=torch.int64, device=dev)
        m.decode_seq_start_per_req = torch.empty((bs,), dtype=torch.int64, device=dev)
        m.topk_buffer_compressed = torch.full(
            (bs, ql, _INDEX_TOPK), 123, dtype=torch.int32, device=dev
        )
        m.swa_topk_length = torch.empty((bs,), dtype=torch.int32, device=dev)
        m.compressed_topk_length_by_ratio = {
            r: torch.empty((bs,), dtype=torch.int32, device=dev) for r in (4, 128)
        }
        _fm.fused_update_decode_meta_pure(
            m, sp, ms, update_extra_fields=True, update_topk_lengths=True
        )
        epos = (
            sp[:, None] + torch.arange(ql, dtype=torch.int32, device=dev)[None, :]
        ).reshape(-1)
        checks = (
            (m.position_ids[:T], epos),
            (m.position_ids_long[:T], epos.long()),
            (m.decode_seq_start_per_req[:bs], sp.long()),
            (
                m.topk_buffer_compressed[:bs],
                torch.full_like(m.topk_buffer_compressed[:bs], -1),
            ),
            (m.swa_topk_length[:bs], (sp + ql).clamp(0, _WINDOW).int()),
            (
                m.compressed_topk_length_by_ratio[4][:bs],
                torch.clamp((sp + ql) // 4, max=_INDEX_TOPK).int(),
            ),
            (
                m.compressed_topk_length_by_ratio[128][:bs],
                torch.clamp((sp + ql) // 128, max=ms // 128).int(),
            ),
        )
        fail += sum(not torch.equal(a, b) for a, b in checks)
        m.swa_topk_length.fill_(999)
        _fm.fused_update_decode_meta_pure(
            m, sp, ms, update_extra_fields=True, update_topk_lengths=False
        )
        fail += int(m.swa_topk_length.min()) != 999
        _alloc_phase2b(m, bs, dev, seqlen=ms)
        m.compressor_state_slot_mappings = {}
        sts = (ku.CSA_STATE, ku.INDEXER_STATE, ku.HCA_STATE)
        for i, st in enumerate(sts):
            rows = []
            for r in range(bs):
                row = torch.arange(
                    (i + 1) * 50 + r * 10,
                    (i + 1) * 50 + r * 10 + 6,
                    dtype=torch.int32,
                    device=dev,
                )
                if r % 3 == 0:
                    row[0] = 0
                if r % 4 == 1:
                    row[1] = -1
                rows.append(row)
            m.pool_block_tables[st] = torch.stack(rows)
            m.compressor_state_slot_mappings[st] = torch.full(
                (T,), -9, dtype=torch.int64, device=dev
            )
        _fm.fused_phase2b_pool_slot_mapping(
            m, sp, bs, epb, tpb, update_state_slots=True
        )
        req = (
            torch.arange(bs, dtype=torch.int64, device=dev)[:, None]
            .expand(bs, ql)
            .reshape(-1)
        )
        for st in sts:
            bid = m.pool_block_tables[st][req, (epos.long() // tpb[st]) % 6].long()
            fail += not torch.equal(
                m.compressor_state_slot_mappings[st][:T],
                torch.where(bid > 0, bid * epb[st] + (epos.long() % epb[st]), -1),
            )
    return fail


def run_benchmarks():
    for bs, ql, sq in ((1, 1, 1024), (64, 1, 65536), (128, 6, 65536)):
        ms = ((sq + 127) // 128) * 128
        sp = torch.full(
            (bs,), min(sq - 1, ms - ql - 1), dtype=torch.int32, device="cuda"
        )
        m = _alloc_mock(bs, ql, ms, "cuda")
        for fn in (
            lambda: ref_update_pure(m, sp),
            lambda: _fm.fused_update_decode_meta_pure(m, sp, ms),
        ):
            for _ in range(10):
                fn()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(100):
                fn()
            torch.cuda.synchronize()
            print(f"bs={bs} q={ql} seq={sq}: {(time.perf_counter() - t0) * 10:.3f}ms")


def test_fused_decode_metadata_correctness():
    assert run_correctness_tests() == 0 and run_extended_correctness_tests() == 0


if __name__ == "__main__":
    sys.exit(
        0
        if not (run_correctness_tests() + run_extended_correctness_tests())
        and not run_benchmarks()
        else 1
    )
