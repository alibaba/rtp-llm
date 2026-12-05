"""Gather contiguous (k_quant, k_scale) for DSv4 indexer prefill from the grouped FP8 cache."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from rtp_llm.models_py.modules.dsv4.fp8._indexer_quant_triton import (
    INDEXER_ENTRY_BYTES,
    INDEXER_HEAD_DIM,
    _trap_invalid_kv_access,
)


@triton.jit(do_not_specialize=["bs", "tl_tok", "bts", "mb", "cbs", "csb", "ncb"])
def _cp_gather_indexer_k_to_padded_kernel(
    c_ptr,
    bt_ptr,
    pl_ptr,
    al_ptr,
    ok_ptr,
    os_ptr,
    bs,
    tl_tok,
    bts,
    mb,
    cbs,
    csb,
    ncb,
    D: tl.constexpr,
    SB: tl.constexpr,
    BB: tl.constexpr,
):
    tid = tl.program_id(0).to(tl.int64)
    if tid >= tl_tok:
        return
    bo = tl.arange(0, BB)
    bm = bo < bs
    pl = tl.load(pl_ptr + bo, mask=bm, other=0).to(tl.int64)
    pe = tl.cumsum(pl, axis=0)
    bi = tl.sum((tid >= pe).to(tl.int32), axis=0)
    tir = tid - tl.sum(tl.where(bo == bi, pe - pl, 0), axis=0)
    al_v = tl.load(al_ptr + bo, mask=bm, other=0).to(tl.int64)
    al = tl.sum(tl.where(bo == bi, al_v, 0), axis=0)
    lbi = tir // cbs
    vl = (tir < al) & (lbi < mb)
    cbi = tl.load(bt_ptr + bi.to(tl.int64) * bts + lbi, mask=vl, other=-1).to(tl.int64)
    vb = vl & (cbi > 0) & (cbi < ncb)
    if vl & ~vb:
        _trap_invalid_kv_access(True)
    boff, doff = tir % cbs, tl.arange(0, D)
    cb = c_ptr + cbi * csb
    kb = tl.load((cb + boff * D + doff).to(tl.pointer_type(tl.uint8)), mask=vb, other=0)
    tl.store((ok_ptr + tid * D + doff).to(tl.pointer_type(tl.uint8)), kb)
    sc = tl.load(
        (cb + cbs * D + boff * SB).to(tl.pointer_type(tl.float32)), mask=vb, other=0.0
    )
    tl.store((os_ptr + tid * SB).to(tl.pointer_type(tl.float32)), sc)


def try_gather_indexer_k_to_padded(
    kv_cache_packed: torch.Tensor,
    block_table: torch.Tensor,
    per_req_padded_lens: torch.Tensor,
    per_req_actual_lens: torch.Tensor,
    out_k_quant: torch.Tensor,
    out_k_scale: torch.Tensor,
    *,
    total_actual_tokens: int,
) -> bool:
    """Fuse paged-cache gather, CP padding, and output scatters; returns False if unsupported."""
    kc, bt, pl, al = (
        kv_cache_packed,
        block_table,
        per_req_padded_lens,
        per_req_actual_lens,
    )
    oq, os_ = out_k_quant, out_k_scale
    bs, ta, dev = int(pl.numel()), int(total_actual_tokens), oq.device
    tl_tok = int(oq.shape[0]) if oq.dim() == 2 else -1
    if not (
        0 < bs <= 64
        and 0 <= ta <= tl_tok
        and all(t.is_cuda and t.device == dev for t in (kc, bt, pl, al, oq, os_))
    ):
        return False
    kc_ok = (
        kc.dim() == 3
        and kc.dtype == torch.uint8
        and int(kc.shape[-1]) == INDEXER_ENTRY_BYTES
    )
    kc_ok = (
        kc_ok and int(kc.stride(1)) == INDEXER_ENTRY_BYTES and int(kc.stride(2)) == 1
    )
    bt_ok = (
        bt.dim() == 2
        and bt.dtype == torch.int32
        and int(bt.shape[0]) >= bs
        and int(bt.stride(1)) == 1
    )
    ln_ok = int(al.numel()) == bs and all(
        t.dim() == 1 and t.dtype == torch.int64 and t.is_contiguous() for t in (pl, al)
    )
    out_ok = (
        oq.dtype == torch.float8_e4m3fn
        and int(oq.shape[1]) == INDEXER_HEAD_DIM
        and oq.is_contiguous()
    )
    out_ok = (
        out_ok
        and os_.dtype == torch.uint8
        and tuple(os_.shape) == (tl_tok, 4)
        and os_.is_contiguous()
    )
    if not (kc_ok and bt_ok and ln_ok and out_ok):
        return False
    if tl_tok == 0:
        return True
    if (
        int(kc.shape[0]) <= 0
        or int(kc.shape[1]) <= 0
        or (ta > 0 and int(bt.shape[1]) <= 0)
    ):
        return False
    p1 = (kc, bt, pl, al, oq, os_, bs, tl_tok, int(bt.stride(0)), int(bt.shape[1]))
    p2 = (
        int(kc.shape[1]),
        int(kc.stride(0)),
        int(kc.shape[0]),
        INDEXER_HEAD_DIM,
        4,
        triton.next_power_of_2(bs),
    )
    _cp_gather_indexer_k_to_padded_kernel[(tl_tok,)](*p1, *p2, num_warps=4)
    return True
