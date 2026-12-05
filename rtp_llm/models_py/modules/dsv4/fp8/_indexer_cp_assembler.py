"""CP-sharded indexer K assembler (all_gather owned local K and restore order)."""

from __future__ import annotations

import threading
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Optional

import torch

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except Exception:  # pragma: no cover
    triton = tl = None
    _TRITON_AVAILABLE = False

from rtp_llm.models_py.distributed.collective_torch import Group, all_gather
from rtp_llm.models_py.modules.dsv4 import cp as _cp
from rtp_llm.models_py.modules.dsv4._profiler import record_function_range
from rtp_llm.models_py.modules.dsv4.fp8._swa_cp_prefetch import (
    _acquire_cp_buffer,
    _cp_tp_all_gather,
)

_T = torch.Tensor
_OptT = Optional[_T]


class _CoalesceTLS(threading.local):
    def __init__(self) -> None:
        self.stack: list["CSAKVCoalesceJob"] = []


_CSA_KV_COALESCE_TLS = _CoalesceTLS()


@dataclass
class CSAKVCoalesceJob:
    cmp_local_flat: _OptT = None
    swa_local_slices: _OptT = None
    gathered_cmp: _OptT = None
    gathered_swa: _OptT = None
    ready_event: Optional[Any] = None
    ready_stream: Optional[Any] = None
    producer_stream: Optional[Any] = None
    active_gather_used: bool = False


def get_active_csa_kv_coalesce_job() -> Optional[CSAKVCoalesceJob]:
    st = _CSA_KV_COALESCE_TLS.stack
    return st[-1] if st else None


@contextmanager
def csa_kv_coalesce_scope(job: Optional[CSAKVCoalesceJob]):
    if job is None:
        yield None
        return
    st = _CSA_KV_COALESCE_TLS.stack
    st.append(job)
    try:
        yield job
    finally:
        if st and st[-1] is job:
            st.pop()
        elif job in st:
            st.remove(job)


@dataclass(frozen=True)
class IndexerCPChunkPlan:
    cp_ctx: _cp.CPContext
    per_req_total_kv_lens: _T
    per_req_local_kv_lens: _T
    per_req_actual_local_kv_lens: _T
    total_local_T: int
    total_actual_local_T: int
    restore_indices: _T
    block_size: int
    owner_block_size: int = 0


@dataclass
class IndexerKCPGatherHandle:
    plan: IndexerCPChunkPlan
    gathered_q: _OptT
    work_q: Optional[Any]
    completion_event: torch.cuda.Event
    stream: torch.cuda.Stream
    producer_stream: torch.cuda.Stream
    local_k_quant: _T
    local_k_scale: _T
    out_k_quant: _T
    out_k_scale: _T
    done_event: Optional[torch.cuda.Event] = None
    work_waited: bool = False
    packed_q_cols: Optional[int] = None
    local_packed: _OptT = None
    coalesced_handle: Optional[_cp.CoalescedCPGatherHandle] = None
    coalesced_job: Optional[CSAKVCoalesceJob] = None
    cmp_item_idx: int = -1
    swa_item_idx: int = -1


def build_indexer_cp_chunk_plan(
    cp_ctx,
    per_req_total_kv_lens,
    block_size: int,
    device,
    owner_block_size=None,
    total_kv_len=None,
    per_req_total_kv_lens_host=None,
) -> IndexerCPChunkPlan:
    obs = int(owner_block_size or block_size)
    cp_sz, cp_rk = cp_ctx.cp_size, cp_ctx.cp_rank
    if cp_sz <= 0 or block_size <= 0 or obs <= 0:
        raise ValueError("cp_size, block_size, owner_block_size must be > 0")
    raw, i64 = per_req_total_kv_lens, torch.int64
    if per_req_total_kv_lens_host is not None:
        # Same-forward CPU lengths: derive every host scalar without a D2H sync
        # and upload the stacked metadata with a single H2D copy.
        host = per_req_total_kv_lens_host
        if host.device.type != "cpu" or host.shape != raw.shape:
            raise ValueError("expected same-forward CPU lengths for every request")
        host = host.to(i64)
        ls = _cp.cp_padded_local_kv_lens(host, cp_sz, obs)
        as_ = _cp.cp_actual_owned_kv_lens(host, cp_sz, obs, cp_rk)
        tl, ta = int(ls.sum()), int(as_.sum())
        total_kv_len = int(host.sum())
        meta = torch.stack((host, ls, as_))
        if torch.device(device).type == "cuda":
            meta = meta.pin_memory().to(device, non_blocking=True)
        else:
            meta = meta.to(device)
        pr, ll, al = meta.unbind()
        kw = {"total_kv_len": total_kv_len, "total_local_kv": tl}
        ri = _cp.build_kv_allgather_restore_indices(pr, cp_sz, obs, device, **kw)
        return IndexerCPChunkPlan(cp_ctx, pr, ll, al, tl, ta, ri, block_size, obs)
    on_cpu = raw.device.type == "cpu"
    nb = on_cpu and device.type == "cuda"
    src = (raw.to(dtype=i64) if on_cpu else raw.to(device, i64)).contiguous()
    if int(src.numel()) == 1 and total_kv_len is not None:
        tl = _cp.cp_padded_local_kv_len(int(total_kv_len), cp_sz, obs)
        ta = _cp.cp_actual_owned_kv_len(int(total_kv_len), cp_sz, obs, cp_rk)
        ll = torch.full((1,), tl, dtype=i64, device=device)
        al = torch.full((1,), ta, dtype=i64, device=device)
    else:
        ls = _cp.cp_padded_local_kv_lens(src, cp_sz, obs).contiguous()
        as_ = _cp.cp_actual_owned_kv_lens(src, cp_sz, obs, cp_rk).contiguous()
        if on_cpu:
            tl, ta = int(ls.sum().item()), int(as_.sum().item())
            ll = ls.to(device=device, non_blocking=nb)
            al = as_.to(device=device, non_blocking=nb)
        else:
            tl, ta = map(int, torch.stack([ls.sum(), as_.sum()]).tolist())
            ll, al = ls, as_
    pr = src.to(device=device, non_blocking=nb) if on_cpu else src
    kw = {"total_kv_len": total_kv_len, "total_local_kv": tl}
    ri = _cp.build_kv_allgather_restore_indices(pr, cp_sz, obs, device, **kw)
    return IndexerCPChunkPlan(cp_ctx, pr, ll, al, tl, ta, ri, block_size, obs)


def build_actual_local_cu_kv_seqlens(plan: IndexerCPChunkPlan) -> _T:
    lens = plan.per_req_actual_local_kv_lens
    cu = torch.empty(int(lens.numel()) + 1, dtype=torch.int32, device=lens.device)
    cu[0] = 0
    if int(lens.numel()) > 0:
        torch.cumsum(lens, dim=0, dtype=torch.int32, out=cu[1:])
    return cu


def _np2(n: int) -> int:
    return max(1, 1 << (max(n, 1) - 1).bit_length())


if _TRITON_AVAILABLE:

    @triton.jit
    def _copy_rows_2d(sp, dp, sr, dr, rm, ss, ds, so, do, nc, BC: tl.constexpr):
        c, z = tl.arange(0, BC), tl.zeros((), dtype=tl.int64)
        m = rm[:, None] & (c[None, :] < nc)
        sp_m = sp + sr[:, None] * (ss + z) + (so + z) + c[None, :]
        dp_m = dp + dr[:, None] * (ds + z) + (do + z) + c[None, :]
        tl.store(dp_m, tl.load(sp_m, mask=m, other=0), mask=m)

    @triton.jit(do_not_specialize=["nr", "qs", "ss", "ps"])
    def _pack_indexer_k_kernel(
        lq, ls, pk, nr, qs, ss, ps, BK: tl.constexpr, BS: tl.constexpr
    ):
        rids = tl.program_id(0).to(tl.int64) * 16 + tl.arange(0, 16)
        rm = rids < nr
        _copy_rows_2d(lq, pk, rids, rids, rm, qs, ps, 0, 0, qs, BK)
        _copy_rows_2d(ls, pk, rids, rids, rm, ss, ps, 0, qs, ss, BS)

    @triton.jit(do_not_specialize=["nr", "ps", "kc", "sc"])
    def _restore_packed_k_kernel(
        gp, ok, os_, idx, ps, kc, sc, nr, BK: tl.constexpr, BS: tl.constexpr
    ):
        rids = tl.program_id(0).to(tl.int64) * 16 + tl.arange(0, 16)
        rm = rids < nr
        sr = tl.load(idx + rids, mask=rm, other=0).to(tl.int64)
        _copy_rows_2d(gp, ok, sr, rids, rm, ps, kc, 0, 0, kc, BK)
        _copy_rows_2d(gp, os_, sr, rids, rm, ps, sc, kc, 0, sc, BS)

    @triton.jit(do_not_specialize=["ta", "bsz", "qc", "sc", "aqs", "ass", "pqs", "pss"])
    def _copy_actual_indexer_k_to_padded_kernel(
        aq_p,
        as_p,
        pq_p,
        ps_p,
        al_p,
        pl_p,
        ta,
        bsz,
        qc,
        sc,
        aqs,
        ass,
        pqs,
        pss,
        BK: tl.constexpr,
        BS: tl.constexpr,
        BB: tl.constexpr,
    ):
        rids = tl.program_id(0).to(tl.int64) * 16 + tl.arange(0, 16)
        rm, bo = rids < ta, tl.arange(0, BB)
        bm = bo < bsz
        al = tl.load(al_p + bo, mask=bm, other=0).to(tl.int64)
        pl = tl.load(pl_p + bo, mask=bm, other=0).to(tl.int64)
        ae = tl.cumsum(al, axis=0)
        ast, pst = ae - al, tl.cumsum(pl, axis=0) - pl
        bi = tl.sum((rids[:, None] >= ae[None, :]).to(tl.int32), axis=1)
        eq = bi[:, None] == bo[None, :]
        dst = tl.sum(tl.where(eq, pst[None, :], 0), axis=1) + (
            rids - tl.sum(tl.where(eq, ast[None, :], 0), axis=1)
        )
        _copy_rows_2d(aq_p, pq_p, rids, dst, rm, aqs, pqs, 0, 0, qc, BK)
        _copy_rows_2d(as_p, ps_p, rids, dst, rm, ass, pss, 0, 0, sc, BS)


def copy_actual_indexer_k_to_padded(
    *, plan, actual_k_quant, actual_k_scale, padded_k_quant, padded_k_scale
) -> None:
    akq, aks, pkq, pks = actual_k_quant, actual_k_scale, padded_k_quant, padded_k_scale
    ta, dev = plan.total_actual_local_T, pkq.device
    assert akq.shape[0] == ta == aks.shape[0]
    assert pkq.shape[0] == plan.total_local_T == pks.shape[0]
    if ta == 0:
        return
    al, pl = plan.per_req_actual_local_kv_lens, plan.per_req_local_kv_lens
    B = int(al.numel())
    if B == 1:
        pkq[:ta].copy_(akq)
        pks[:ta].copy_(aks)
        return
    ts = (akq, aks, pkq, pks)
    ok_2d = _TRITON_AVAILABLE and B <= 256
    for t in ts:
        ok_2d = ok_2d and t.is_cuda and t.dim() == 2 and t.is_contiguous()
    if ok_2d:
        aqb, asb = akq.view(torch.uint8), aks.view(torch.uint8)
        pqb, psb = pkq.view(torch.uint8), pks.view(torch.uint8)
        qc, sc = int(aqb.shape[1]), int(asb.shape[1])
        if int(pqb.shape[1]) == qc and int(psb.shape[1]) == sc and qc > 0 and sc > 0:
            a1 = (aqb, asb, pqb, psb, al.to(device=dev), pl.to(device=dev))
            a2 = (ta, B, qc, sc, int(aqb.stride(0)), int(asb.stride(0)))
            a3 = (int(pqb.stride(0)), int(psb.stride(0)), _np2(qc), _np2(sc), _np2(B))
            g = (triton.cdiv(ta, 16),)
            _copy_actual_indexer_k_to_padded_kernel[g](*a1, *a2, *a3, num_warps=4)
            return
    i64 = torch.int64
    all_, pll = [t.to(device=dev, dtype=i64) for t in (al, pl)]
    b_rg = torch.arange(B, device=dev, dtype=i64)
    rids = torch.repeat_interleave(b_rg, all_, output_size=ta)
    acu, pcu = [torch.zeros(B, dtype=i64, device=dev) for _ in (0, 1)]
    acu[1:], pcu[1:] = torch.cumsum(all_[:-1], 0), torch.cumsum(pll[:-1], 0)
    tok = torch.arange(ta, device=dev, dtype=i64) - acu.index_select(0, rids)
    dst = pcu.index_select(0, rids) + tok
    pkq.view(torch.uint8).index_copy_(0, dst, akq.view(torch.uint8))
    pks.index_copy_(0, dst, aks)


def _pack_indexer_k_payload(lq: _T, ls: _T, *, slot_key=None) -> tuple[_T, int, int]:
    assert lq.dim() == 2 == ls.dim() and lq.device == ls.device
    assert lq.shape[0] == ls.shape[0] and lq.element_size() == 1 == ls.element_size()
    qb, sb = lq.contiguous().view(torch.uint8), ls.contiguous().view(torch.uint8)
    rows, qc, sc = int(qb.shape[0]), int(qb.shape[1]), int(sb.shape[1])
    sh, dev = (rows, qc + sc), lq.device
    if slot_key is not None:
        pk = _acquire_cp_buffer(
            dev, slot_key, sh, allow_grow=_cp.direct_collective_enabled()
        )
    else:
        pk = torch.empty(sh, dtype=torch.uint8, device=dev)
    if rows > 0:
        if _TRITON_AVAILABLE and pk.is_cuda:
            cfg = (rows, qc, sc, qc + sc, _np2(qc), _np2(sc))
            g = (triton.cdiv(rows, 16),)
            _pack_indexer_k_kernel[g](qb, sb, pk, *cfg, num_warps=4)
        else:
            pk[:, :qc].copy_(qb)
            pk[:, qc:].copy_(sb)
    return pk, qc, sc


def _validate_assemble_args(
    plan: IndexerCPChunkPlan, lq: _T, ls: _T, oq: _T, os_: _T
) -> int:
    if lq.shape[0] != plan.total_local_T or ls.shape[0] != plan.total_local_T:
        msg = f"local rows ({lq.shape[0]}, {ls.shape[0]}) != {plan.total_local_T}"
        raise ValueError(msg)
    cT = int(plan.restore_indices.numel())
    if oq.shape[0] != cT or os_.shape[0] != cT:
        raise ValueError(f"out rows ({oq.shape[0]}, {os_.shape[0]}) != {cT}")
    return cT


def assemble_indexer_k(
    *, plan, local_k_quant, local_k_scale, out_k_quant, out_k_scale
) -> None:
    lq, ls, oq, os_ = local_k_quant, local_k_scale, out_k_quant, out_k_scale
    if _validate_assemble_args(plan, lq, ls, oq, os_) == 0:
        return
    with record_function_range("dsv4.cp.all_gather.indexer_k.packed.pack"):
        lp, qc, sc = _pack_indexer_k_payload(
            lq, ls, slot_key="indexer_asm.sync.local_packed"
        )
    gp = _cp_tp_all_gather(
        lp,
        lp.device,
        plan.cp_ctx.cp_size,
        qc + sc,
        "indexer_asm.sync.gathered_packed",
        "dsv4.cp.all_gather.indexer_k.packed",
        ag_fn=all_gather,
        allow_into=_cp.direct_collective_enabled(),
        err_pfx="Indexer K CP gather",
    )
    _restore_indexer_k_packed(plan, gp, qc, sc, oq, os_)


def _record_event(stream, on_err) -> torch.cuda.Event:
    try:
        ev = torch.cuda.Event()
        ev.record(stream)
        return ev
    except Exception:
        on_err()
        raise


def start_assemble_indexer_k_async(
    *, plan, local_k_quant, local_k_scale, out_k_quant, out_k_scale, stream
) -> Optional[IndexerKCPGatherHandle]:
    lq, ls, oq, os_ = local_k_quant, local_k_scale, out_k_quant, out_k_scale
    cT = _validate_assemble_args(plan, lq, ls, oq, os_)
    ok_cuda = cT > 0 and stream is not None and lq.is_cuda
    ok_cuda = ok_cuda and torch.distributed.is_initialized()
    if not ok_cuda or torch.cuda.is_current_stream_capturing():
        return None
    get_group = _cp.get_collective_group()
    if get_group is None:
        return None
    pg = get_group(Group.TP)
    ws = torch.distributed.get_world_size(pg)
    if ws != plan.cp_ctx.cp_size:
        raise RuntimeError(f"world_size({ws}) != cp_size({plan.cp_ctx.cp_size})")
    dev, cur_s = lq.device, torch.cuda.current_stream(lq.device)
    job = get_active_csa_kv_coalesce_job()
    cs = (job.cmp_local_flat, job.swa_local_slices) if job else ()
    coal = bool(job) and not job.active_gather_used and _cp.direct_collective_enabled()
    coal = coal and any(x is not None for x in cs)
    skey = "indexer_asm." + ("coalesced" if coal else "async") + ".local_packed"
    lp, qc, sc = _pack_indexer_k_payload(lq, ls, slot_key=skey)
    gq = wq = ch = cj = None
    c_idx = s_idx = -1
    if coal:
        assert job is not None
        ts = [lp] + [t for t in cs if t is not None]
        c_idx = 1 if job.cmp_local_flat is not None else -1
        s_idx = (len(ts) - 1) if job.swa_local_slices is not None else -1
        ckw = {"group": Group.TP, "async_op": True, "stream": stream}
        ckw["allow_col2d"], ckw["slot_key"] = False, "cp.coalesced.g2"
        ckw["profile_name"] = "dsv4.cp.all_gather.indexer_k.coalesced"
        ch = _cp.start_cp_all_gather_coalesced(ts, **ckw)
        job.active_gather_used, cj, ev = True, job, ch.completion_event
        assert ev is not None
    else:
        gq, wq, ev, cur_s = _cp_tp_all_gather(
            lp,
            dev,
            plan.cp_ctx.cp_size,
            qc + sc,
            "indexer_asm.async.gathered_packed",
            "dsv4.cp.all_gather.indexer_k.packed",
            stream=stream,
            allow_into=_cp.direct_collective_enabled(),
            err_pfx="Indexer K CP gather",
        )
    h = IndexerKCPGatherHandle(plan, gq, wq, ev, stream, cur_s, lq, ls, oq, os_)
    h.packed_q_cols, h.local_packed, h.coalesced_handle = qc, lp, ch
    h.coalesced_job, h.cmp_item_idx, h.swa_item_idx = cj, c_idx, s_idx
    return h


def prepare_assemble_indexer_k_async(handle: IndexerKCPGatherHandle, *, stream) -> None:
    if handle.done_event is not None:
        return
    if stream is None:
        raise ValueError("prepare_assemble_indexer_k_async requires an explicit stream")
    ch = handle.coalesced_handle
    is_coal = ch is not None
    if is_coal:
        outs = _cp.prepare_cp_all_gather_coalesced(ch, stream=stream)
        handle.work_waited, handle.gathered_q = True, outs[0]
        cj = handle.coalesced_job
        if cj is not None:
            if handle.cmp_item_idx >= 0:
                cj.gathered_cmp = outs[handle.cmp_item_idx]
            if handle.swa_item_idx >= 0:
                cj.gathered_swa = outs[handle.swa_item_idx]
            cj.ready_stream = stream
    stream.wait_stream(torch.cuda.current_stream(handle.out_k_quant.device))
    with torch.cuda.stream(stream):
        if not is_coal:
            stream.wait_event(handle.completion_event)
            with record_function_range("dsv4.cp.all_gather.indexer_k.wait_host"):
                _wait_indexer_k_work_once(handle)
        try:
            assert handle.gathered_q is not None
            oq, os_ = handle.out_k_quant, handle.out_k_scale
            qc = handle.packed_q_cols
            qc = int(oq.shape[1]) if qc is None else qc
            args = (handle.plan, handle.gathered_q, qc, int(os_.shape[1]), oq, os_)
            _restore_indexer_k_packed(*args)
        finally:
            handle.done_event = _record_event(stream, stream.synchronize)
            if is_coal and handle.coalesced_job is not None:
                handle.coalesced_job.ready_event = handle.done_event


def _sync_streams_on_event(h: IndexerKCPGatherHandle, ev, sync_w: bool) -> None:
    cs = torch.cuda.current_stream(h.out_k_quant.device)
    for st in (cs, h.producer_stream) if h.producer_stream != cs else (cs,):
        st.wait_event(ev)
    if sync_w:
        h.stream.wait_event(ev)


def wait_assemble_indexer_k_async(handle: IndexerKCPGatherHandle) -> None:
    if handle.coalesced_handle is not None:
        if handle.done_event is not None:
            _sync_streams_on_event(handle, handle.done_event, True)
        else:
            _cp.wait_cp_all_gather_coalesced(handle.coalesced_handle)
        return
    ev = handle.done_event or handle.completion_event
    _sync_streams_on_event(handle, ev, handle.done_event is not None)
    _wait_indexer_k_work_once(handle)


def discard_assemble_indexer_k_async(handle: IndexerKCPGatherHandle) -> None:
    if handle.coalesced_handle is not None:
        _cp.discard_cp_all_gather_coalesced(handle.coalesced_handle)
        if handle.done_event is not None:
            _sync_streams_on_event(handle, handle.done_event, True)
        return
    wait_assemble_indexer_k_async(handle)


def _wait_indexer_k_work_once(h: IndexerKCPGatherHandle) -> None:
    if not h.work_waited:
        if h.work_q is not None:
            h.work_q.wait()
        h.work_waited = True


def _restore_indexer_k_packed(
    plan, gathered_packed, q_cols: int, s_cols: int, out_k_quant, out_k_scale
) -> None:
    with record_function_range("dsv4.cp.all_gather.indexer_k.restore"):
        cT = int(plan.restore_indices.numel())
        if cT == 0:
            return
        gp, oq, os_ = gathered_packed, out_k_quant, out_k_scale
        idx = plan.restore_indices.to(device=gp.device)
        kc, sc = int(q_cols), int(s_cols)
        ok_d = _TRITON_AVAILABLE and int(oq.shape[1]) == kc and int(os_.shape[1]) == sc
        for t in (gp, oq, os_):
            ok_d = ok_d and t.is_cuda and t.dim() == 2 and t.is_contiguous()
        if ok_d:
            ptrs = (gp.view(torch.uint8), oq.view(torch.uint8), os_.view(torch.uint8))
            cfg = (kc + sc, kc, sc, cT, _np2(kc), _np2(sc))
            g = (triton.cdiv(cT, 16),)
            _restore_packed_k_kernel[g](*ptrs, idx, *cfg, num_warps=4)
            return
        oq.view(torch.uint8).copy_(gp[idx, :kc])
        os_.view(torch.uint8).copy_(gp[idx, kc : kc + sc])
