"""Coalesced all_gather handle, layout planner, and async lifecycle for CP."""

import math
from contextlib import nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, List, Optional, Sequence, Tuple

import torch
import torch.distributed as dist

from rtp_llm.models_py.distributed import collective_torch
from rtp_llm.models_py.distributed.collective_torch import Group
from rtp_llm.models_py.modules.dsv4._profiler import record_function_range

if TYPE_CHECKING:
    from rtp_llm.models_py.modules.dsv4.cp import CPContext


@dataclass
class CoalescedCPGatherHandle:
    layout: str
    world_size: int
    device: torch.device
    send_buf: torch.Tensor
    recv_buf: torch.Tensor
    work: Any = None
    stream: Any = None
    producer_stream: Any = None
    completion_event: Optional[Any] = None
    slot_key: str = "cp.coalesced"
    outputs: Optional[Tuple[torch.Tensor, ...]] = None
    unpack_pairs: Tuple[Tuple[torch.Tensor, torch.Tensor], ...] = ()
    done_event: Optional[Any] = None
    work_waited: bool = False
    unpacked: bool = False
    is_passthrough: bool = False


@dataclass
class _CoalescedPlan:
    layout: str
    send_buf: torch.Tensor
    recv_buf: torch.Tensor
    send_pairs: Tuple[Tuple[int, torch.Tensor, bool], ...]
    unpack_pairs: Tuple[Tuple[torch.Tensor, torch.Tensor], ...]
    outputs: Tuple[torch.Tensor, ...]
    meta: tuple

    def match(self, ts: Sequence[torch.Tensor], dev: torch.device, ep: int) -> bool:
        ep0, _, _, sig, sh, sg, rh, rg, uh, ug = self.meta
        ok = ep0 == ep and sh is not None and rh is not None and len(sig) == len(ts)
        ok = ok and sh[1] == sg and rh[1] == rg and (uh is None or uh[1] == ug)
        return ok and all(
            t.shape == s and t.dtype == d and t.device == dev
            for t, (s, d) in zip(ts, sig)
        )


class _CoalescedPlanCache:
    def __init__(self, max_entries: int = 256) -> None:
        self.max_entries, self.by_slot, self.plans, self.epoch = max_entries, {}, {}, -1

    def clear(self) -> None:
        self.by_slot.clear()
        self.plans.clear()

    def sync_epoch(self) -> int:
        ep = int(collective_torch._GROW_ONLY_CLEAR_EPOCH)
        if ep != self.epoch:
            self.clear()
            self.epoch = ep
        return ep

    def put(self, sk: tuple, sig: tuple, p: _CoalescedPlan) -> None:
        if len(self.plans) >= self.max_entries:
            self.clear()
        self.by_slot[sk] = self.plans[sk + (sig,)] = p


_COALESCED_CACHE = _CoalescedPlanCache()


def _val_ts(ts: Sequence[torch.Tensor], dev: torch.device) -> None:
    for i, t in enumerate(ts):
        if t.device != dev or t.dim() < 1:
            raise ValueError(f"bad coalesced tensor[{i}]: {t.device} {tuple(t.shape)}")


def _build_layout(ts: Sequence[torch.Tensor], col2d: bool) -> tuple:
    if not ts:
        return "flat1d", (), 0, 0
    r0, off, specs = int(ts[0].shape[0]), 0, []
    can2d = col2d and r0 > 0
    for t in ts:
        r, tr, eb = int(t.shape[0]), tuple(t.shape[1:]), t.element_size()
        rb = math.prod(tr) * eb
        can2d &= t.dim() >= 2 and not t.is_complex() and r == r0 and rb % 16 == 0
    for t in ts:
        r, tr, eb = int(t.shape[0]), tuple(t.shape[1:]), t.element_size()
        rb, nb = math.prod(tr) * eb, r * math.prod(tr) * eb
        specs.append((t.dtype, r, tr, eb, rb, off, nb))
        off += rb if can2d else ((nb + 15) & ~15)
    return ("col2d" if can2d else "flat1d"), tuple(specs), (r0 if can2d else 0), off


def _slice_view(u8: torch.Tensor, ro: int, sp: tuple, lay: str, *, rcx: bool = False):
    dt, _, tr, eb, rb, _, nb = sp
    if lay == "col2d":
        v = u8.view(dt)
        return v if len(tr) == 1 else (v.reshape(ro) if not tr else v.view((ro,) + tr))
    os_, s = (ro,) + tr, (u8[:0] if nb == 0 else u8)
    if dt.is_complex:
        v = (s if nb == 0 else s.view(ro, rb)).view(
            torch.float32 if eb == 8 else torch.float64
        )
        return v.view(os_ + (2,)) if rcx else torch.view_as_complex(v.view(os_ + (2,)))
    return s.view(dt).view(os_)


def _acq_u8_fn():
    fn = collective_torch.acquire_grow_only_u8_holder
    return fn if callable(fn) else None


def _build_coalesced_plan(
    ts, *, device, group, allow_col2d, slot_key, plan_cache=_COALESCED_CACHE
) -> Optional[_CoalescedPlan]:
    d, sk, pc = device, slot_key, plan_cache
    _val_ts(ts, d)
    pg = _cp.get_collective_group(group)
    ws = dist.get_world_size(pg)
    lay, specs, crows, tot = _build_layout(ts, allow_col2d)
    acq = _acq_u8_fn()
    if tot == 0 or acq is None:
        return None
    sig = tuple(((s[1],) + s[2], s[0]) for s in specs)
    ep, is2d, uh, ug, ups = pc.sync_epoch(), (lay == "col2d"), None, 0, ()
    snb = crows * tot if is2d else tot
    su8, sh, sg = acq(d, f"{sk}.send", snb, check_capture=False)
    ru8, rh, rg = acq(d, f"{sk}.recv", ws * snb, check_capture=False)
    sb = su8.view(crows, tot) if is2d else su8
    rb = ru8.view(ws * crows, tot) if is2d else ru8.view(ws, tot)
    sp = []
    for i, spc in enumerate(specs):
        dt, r, _, _, rbx, off, nb = spc
        if is2d or nb > 0:
            sl = sb[:, off : off + rbx] if is2d else sb[off : off + nb]
            vw = _slice_view(sl, r, spc, lay, rcx=not is2d)
            sp.append((i, vw, not is2d and dt.is_complex))
    if is2d:
        sl2 = lambda s: rb[:, s[5] : s[5] + s[4]]
        outs = tuple(_slice_view(sl2(s), ws * s[1], s, lay) for s in specs)
    elif len(specs) == 1 and specs[0][6] == tot:
        outs = (_slice_view(ru8, ws * specs[0][1], specs[0], lay),)
    else:
        tb, offs, pairs, olist = 0, [], [], []
        for s in specs:
            ib = ws * s[6]
            offs.append(tb if ib > 0 else -1)
            tb += ((ib + 15) & ~15) if ib > 0 else 0
        uu8, uh, ug = acq(d, f"{sk}.out", tb, check_capture=False)
        for s, o in zip(specs, offs):
            nb = s[6]
            sl = uu8[:0] if o < 0 else uu8[o : o + ws * nb]
            olist.append(_slice_view(sl, ws * s[1], s, lay))
            if o >= 0:
                pairs.append((sl.view(ws, nb), rb[:, s[5] : s[5] + nb]))
        ups, outs = tuple(pairs), tuple(olist)
    meta = (ep, pg, ws, sig, sh, sg, rh, rg, uh, ug)
    p = _CoalescedPlan(lay, sb, rb, tuple(sp), ups, outs, meta)
    out_ok = is2d or (len(specs) == 1 and specs[0][6] == tot) or uh is not None
    if sh is not None and rh is not None and out_ok:
        pc.put((sk, (d.type, d.index), allow_col2d, group), sig, p)
    return p


def _get_or_build_coalesced_plan(
    ts, *, device, group, allow_col2d, slot_key, plan_cache=_COALESCED_CACHE
) -> Optional[_CoalescedPlan]:
    pc, d = plan_cache, device
    ep, sk = pc.sync_epoch(), (slot_key, (d.type, d.index), allow_col2d, group)
    p = pc.by_slot[sk] if sk in pc.by_slot else None
    if p is not None and p.match(ts, d, ep):
        return p
    ks = sk + (tuple((tuple(t.shape), t.dtype) for t in ts),)
    fp = pc.plans[ks] if ks in pc.plans else None
    if fp is not None and fp.match(ts, d, ep):
        pc.by_slot[sk] = fp
        return fp
    pc.by_slot.pop(sk, None)
    pc.plans.pop(ks, None)
    kw = dict(device=d, group=group, allow_col2d=allow_col2d, slot_key=slot_key)
    return _build_coalesced_plan(ts, plan_cache=pc, **kw)


def _empty_coalesced_handle(
    dev, sk, lay="passthrough", ws=1, outs=None, st=None, ps=None
) -> CoalescedCPGatherHandle:
    eb = torch.empty((0,), dtype=torch.uint8, device=dev)
    h = CoalescedCPGatherHandle(lay, ws, dev, eb, eb)
    h.slot_key, h.outputs, h.stream, h.producer_stream = sk, outs, st, ps
    h.work_waited = h.unpacked = h.is_passthrough = True
    return h


def start_cp_all_gather_coalesced(
    tensors: Sequence[torch.Tensor],
    group: Group = Group.TP,
    *,
    async_op: bool = True,
    stream: Optional[Any] = None,
    allow_col2d: bool = True,
    slot_key: str = "cp.coalesced",
    profile_name: Optional[str] = None,
) -> CoalescedCPGatherHandle:
    ts = tensors if type(tensors) in (tuple, list) else tuple(tensors)
    if not ts:
        raise ValueError("requires at least one tensor")
    dev, sk = ts[0].device, slot_key
    is_cu, pon = dev.type == "cuda", (_cp._PROF_EN is not None and _cp._PROF_EN())
    kw = dict(device=dev, group=group, allow_col2d=allow_col2d, slot_key=sk)
    if not _cp._grow_ok(dev) or _acq_u8_fn() is None:
        _val_ts(ts, dev)
        return _empty_coalesced_handle(
            dev, sk, outs=tuple(_cp.all_gather(t.contiguous(), group=group) for t in ts)
        )
    if (plan := _get_or_build_coalesced_plan(ts, **kw)) is None:
        _val_ts(ts, dev)
        ws = dist.get_world_size(_cp.get_collective_group(group))
        lay, specs, _, tot = _build_layout(ts, allow_col2d)
        assert tot == 0
        outs = tuple(
            torch.empty((ws * s[1],) + s[2], dtype=s[0], device=dev) for s in specs
        )
        ps = torch.cuda.current_stream(dev) if is_cu else None
        return _empty_coalesced_handle(dev, sk, lay, ws, outs, stream, ps)
    pn = profile_name or (f"{_cp._PROF}.coalesced" if pon else "")
    with record_function_range(f"{pn}.pack") if pon else nullcontext():
        for idx, dst, is_cx in plan.send_pairs:
            dst.copy_(torch.view_as_real(ts[idx]) if is_cx else ts[idx])
    pg, ws = plan.meta[1], plan.meta[2]
    h = CoalescedCPGatherHandle(plan.layout, ws, dev, plan.send_buf, plan.recv_buf)
    h.slot_key, h.outputs, h.unpack_pairs = sk, plan.outputs, plan.unpack_pairs
    h.work_waited = h.unpacked = True
    if not async_op or not is_cu:
        with record_function_range(f"{pn}.launch") if pon else nullcontext():
            dist.all_gather_into_tensor(
                plan.recv_buf, plan.send_buf, group=pg, async_op=False
            )
        for d2, s2 in plan.unpack_pairs:
            d2.copy_(s2)
        return h
    res = _cp._launch_ag(plan.recv_buf, plan.send_buf, pg, dev, stream, pn, prof=pon)
    h.work, h.stream, h.producer_stream, h.completion_event = res
    h.work_waited, h.unpacked = False, (len(plan.unpack_pairs) == 0)
    return h


def allocate_coalesced_unpack_buffers(handle: CoalescedCPGatherHandle):
    return handle.outputs


def _fence_wait(h: CoalescedCPGatherHandle, ev: Any, gs: Any) -> None:
    if ev is not None and h.device.type == "cuda":
        cur = torch.cuda.current_stream(h.device)
        seen: List[Any] = []
        for st in (cur, h.producer_stream, gs):
            if st is not None and all(st != s for s in seen):
                st.wait_event(ev)
                seen.append(st)
    if not h.work_waited:
        if h.work is not None:
            h.work.wait()
        h.work_waited = True


def _finish_coalesced(
    h: CoalescedCPGatherHandle, *, stream: Optional[Any] = None, rec: bool = False
) -> Tuple[torch.Tensor, ...]:
    assert h.outputs is not None
    if h.is_passthrough:
        return h.outputs
    is_cu = h.device.type == "cuda"
    if not rec and is_cu and h.done_event is not None:
        _fence_wait(h, h.done_event, h.stream)
        return h.outputs
    if not h.work_waited or not h.unpacked:
        if is_cu and h.completion_event is not None:
            tgt = stream or torch.cuda.current_stream(h.device)
            if h.stream != tgt:
                tgt.wait_event(h.completion_event)
        _fence_wait(h, None, None)
        if not h.unpacked:
            for d2, s2 in h.unpack_pairs:
                d2.copy_(s2)
            h.unpacked = True
    if rec and stream is not None and is_cu and h.done_event is None:
        h.done_event = torch.cuda.Event()
        h.done_event.record(stream)
    return h.outputs


def prepare_cp_all_gather_coalesced(
    handle: CoalescedCPGatherHandle, *, stream: Any
) -> Tuple[torch.Tensor, ...]:
    h = handle
    assert h.outputs is not None
    if h.done_event is not None:
        return h.outputs
    if h.is_passthrough or h.device.type != "cuda":
        return _finish_coalesced(h)
    cur = torch.cuda.current_stream(h.device)
    if stream != cur:
        stream.wait_stream(cur)
    with torch.cuda.stream(stream):
        try:
            return _finish_coalesced(h, stream=stream, rec=True)
        except Exception:
            stream.synchronize()
            raise


def wait_cp_all_gather_coalesced(handle: CoalescedCPGatherHandle):
    return _finish_coalesced(handle)


def discard_cp_all_gather_coalesced(handle: Optional[CoalescedCPGatherHandle]) -> None:
    if handle is not None and not handle.is_passthrough:
        gs = handle.stream if handle.done_event is not None else None
        _fence_wait(handle, handle.done_event or handle.completion_event, gs)


def cp_all_gather_coalesced(
    tensors: Sequence[torch.Tensor],
    group: Group = Group.TP,
    *,
    allow_col2d: bool = True,
    slot_key: str = "cp.coalesced",
    profile_name: Optional[str] = None,
) -> Tuple[torch.Tensor, ...]:
    kw = dict(allow_col2d=allow_col2d, slot_key=slot_key, profile_name=profile_name)
    h = start_cp_all_gather_coalesced(tensors, group=group, async_op=False, **kw)
    return wait_cp_all_gather_coalesced(h)


def cp_restore_from_coalesced(
    gathered: torch.Tensor,
    cp_ctx: "CPContext",
    trailing: Tuple[int, ...],
    *,
    own_prefix_view: bool = False,
) -> torch.Tensor:
    g2d, sf = gathered.reshape(gathered.size(0), -1), cp_ctx.seq_len_full
    if cp_ctx.unpad_restore_is_prefix:
        out = g2d[:sf].clone() if own_prefix_view else g2d[:sf]
    else:
        out = _cp._triton_gather_rows_2d(g2d, cp_ctx.unpad_restore)
    return out.view((sf,) + trailing)


from rtp_llm.models_py.modules.dsv4 import cp as _cp  # noqa: E402
