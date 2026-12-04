"""UT for the fused CompressorFP8.prepare_metadata slot builder."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import torch

from rtp_llm.models_py.modules.dsv4.fp8 import _fused_compressor_meta_triton as fmt
from rtp_llm.models_py.modules.dsv4.fp8.compressor import CompressorFP8
from rtp_llm.models_py.modules.dsv4.fp8.test import fp8_test_utils as fu

DEV, STATE_EB = "cuda", 256
t32, eq = fu.t32, fu.eq
requires_cuda = unittest.skipUnless(
    torch.cuda.is_available() and fmt._TRITON_AVAILABLE, "CUDA/Triton unavailable"
)


def _shell(
    ratio: int,
    state_bt,
    kv_bt,
    kv_eb: int,
    pool_rows: int = 0,
    *,
    st_eb: int = STATE_EB,
    st_tpb: int = STATE_EB,
    kv_tpb: int = 0,
    kv_otpb: int = 0,
    cp_sz: int = 1,
    cp_rk: int = 0,
) -> CompressorFP8:
    cmp = CompressorFP8.__new__(CompressorFP8)
    torch.nn.Module.__init__(cmp)
    kt = kv_tpb or (kv_eb * ratio if kv_eb > 0 else 0)
    cmp.compress_ratio, cmp._state_block_table = ratio, state_bt
    cmp._state_eb, cmp._state_tokens_per_block = st_eb, st_tpb
    cmp._kv_block_table, cmp._kv_eb, cmp._kv_tokens_per_block = kv_bt, kv_eb, kt
    cmp._kv_owner_tokens_per_block = kv_otpb or kt
    cmp._kv_cache_sharded = cp_sz > 1
    cmp._cp_ctx = (
        None
        if cp_sz <= 1
        else SimpleNamespace(
            cp_size=cp_sz,
            cp_rank=cp_rk,
            prefix_lengths_host=None,
            prefix_lengths=None,
            prefix_length=0,
            input_lengths_global_host=None,
            kv_cache_sharded=True,
        )
    )
    cmp._state_pool_3d = None
    cmp._kv_pool_view = (
        torch.empty((pool_rows // kv_eb, kv_eb, 1), dtype=torch.uint8, device=DEV)
        if (pool_rows > 0 and kv_eb > 0)
        else None
    )
    return cmp


def _ref_slots(cmp: CompressorFP8, pos: torch.Tensor, b_idx: torch.Tensor, ss, cu):
    cp = cmp._cp_ctx is not None and cmp._kv_cache_sharded
    cp_sz = int(cmp._cp_ctx.cp_size) if cp else 1
    cp_rk = int(cmp._cp_ctx.cp_rank) if cp else 0
    seb, stpb, sbt = cmp._state_eb, cmp._state_tokens_per_block, cmp._state_block_table
    sb_raw, feb = pos // stpb, (seb * cp_sz if cp else seb)
    own = ((pos % feb) // seb) if cp else torch.zeros_like(pos)
    ibs = ((pos % feb) - own * seb) if cp else (pos % seb)
    sbid = sbt[b_idx, sb_raw % sbt.shape[1]].long()
    se = ss.long() + (cu[1:].long() - cu[:-1].long())
    sv = (sbid > 0) & ((not cp) | (own == cp_rk))
    sv = sv & ((pos + feb) >= torch.minimum((sb_raw + 1) * stpb, se[b_idx]))
    st_sl = torch.where(sv, sbid * seb + ibs, -1)

    if cmp._kv_block_table is None or cmp._kv_eb <= 0:
        return st_sl, torch.full_like(pos, -1)
    kbt, keb, ratio = cmp._kv_block_table, cmp._kv_eb, cmp.compress_ratio
    tpb, otpb, kmb = (
        cmp._kv_tokens_per_block,
        cmp._kv_owner_tokens_per_block,
        kbt.shape[1],
    )
    bnd = ((pos + 1) % ratio) == 0
    if cp:
        ob = pos // otpb
        kb_raw, owned = (ob // cp_sz) * (otpb // tpb) + (pos % otpb) // tpb, (
            ob % cp_sz
        ) == cp_rk
    else:
        kb_raw, owned = pos // tpb, torch.ones_like(bnd)
    kbid = kbt[b_idx, kb_raw.clamp(0, kmb - 1)].long()
    ksl = kbid * keb + (pos % tpb) // ratio
    kok = bnd & owned & (kb_raw < kmb) & ((kbid > 0) if cp else (kbid >= 0))
    if cmp._kv_pool_view is not None:
        kok = kok & (ksl < cmp._kv_pool_view.shape[0] * cmp._kv_pool_view.shape[1])
    return st_sl, torch.where(kok, ksl, -1)


@requires_cuda
def test_cp_sharded_slot_mapping_and_no_recompile():
    starts, il = fu.t64([3, 253, 767], DEV), [13, 10, 20]
    pos, req, _ = fu.flat_positions(starts.tolist(), il, DEV)
    b_idx, cu = req.long(), fu.t64([0, 13, 23, 43], DEV)
    sbt = t32([[1, 2, 3, 4], [5, 6, 0, 8], [9, 10, 11, 12]], DEV)
    kbt = t32([[13, 14, 15, 16], [17, 0, 19, 20], [21, 22, 23, 24]], DEV)
    for ratio, seb, keb, ktpb in ((4, 3, 16, 64), (128, 65, 1, 128)):
        for rk in range(4):
            cmp = _shell(
                ratio,
                sbt,
                kbt,
                keb,
                st_eb=seb,
                st_tpb=256,
                kv_tpb=ktpb,
                kv_otpb=256,
                cp_sz=4,
                cp_rk=rk,
            )
            got = cmp.prepare_metadata(
                pos,
                b_idx,
                has_prefix=True,
                is_batched=True,
                seq_start_per_req=starts,
                cu_seq_per_req=cu,
                host_input_lengths=tuple(il),
                prefix_lengths_host=tuple(starts.tolist()),
            )
            rst, rkv = _ref_slots(cmp, pos, b_idx, starts, cu)
            eq(got.state_slots, rst)
            eq(got.kv_slots, rkv)
            eq(got.token_to_req, b_idx.to(torch.int32))

    kern = fmt._compressor_slot_mapping_kernel
    kern.device_caches.clear()
    sbt4, kbt4 = torch.ones((4, 8), dtype=torch.int32, device=DEV), torch.ones(
        (4, 8), dtype=torch.int32, device=DEV
    )
    for bs, n, ratio, rk in ((1, 7, 4, 0), (4, 43, 128, 3)):
        pl = torch.arange(n, dtype=torch.long, device=DEV)
        bl = torch.arange(n, device=DEV, dtype=torch.long) % bs
        cul = torch.cat(
            [
                torch.zeros(1, device=DEV, dtype=torch.int64),
                torch.bincount(bl, minlength=bs).long().cumsum(0),
            ]
        )
        seb, keb, ktpb = (3, 16, 64) if ratio == 4 else (65, 1, 128)
        fmt.fused_compressor_slot_mapping(
            pl,
            bl,
            sbt4[:bs],
            seb,
            kbt4[:bs],
            keb,
            ratio,
            torch.arange(bs, device=DEV, dtype=torch.int64) * 257,
            cul,
            256,
            pool_rows=4096,
            kv_tokens_per_block=ktpb,
            cp_size=4,
            cp_rank=rk,
            kv_owner_tokens_per_block=256,
        )
        torch.cuda.synchronize()
        if (bs, n) == (1, 7):
            c0 = fu.triton_cache_size(kern)
            assert c0 > 0
        else:
            assert fu.triton_cache_size(kern) == c0


if __name__ == "__main__":
    test_cp_sharded_slot_mapping_and_no_recompile()
