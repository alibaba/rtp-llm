"""Context-Parallel (CP) helpers for DeepSeek-V4 (zigzag prefill & sharded KV)."""

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Optional, Tuple, Union

import torch
import torch.distributed as dist

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except ImportError:
    triton = tl = None  # type: ignore[assignment]
    _TRITON_AVAILABLE = False

from rtp_llm.models_py.distributed import collective_torch
from rtp_llm.models_py.distributed.collective_torch import Group, all_gather
from rtp_llm.models_py.modules.dsv4._profiler import record_function_range

try:
    from rtp_llm.models_py.modules.dsv4 import _cp_metadata_triton as _cmt
except (ImportError, ModuleNotFoundError):
    _cmt = None  # type: ignore[assignment]

try:
    from torch.autograd import _profiler_enabled as _PROF_EN
except ImportError:
    _PROF_EN = None

if TYPE_CHECKING:
    from rtp_llm.models_py.modules.dsv4.prefill_workspace import PrefillWorkspace

_PROF, _CP_ROLE_MAIN, _CP_ROLE_INDEXER = "dsv4.cp.all_gather", "main", "indexer"
_I64, _I32, _OptT = torch.int64, torch.int32, Optional[torch.Tensor]
_DIRECT_COLLECTIVE_STATE = [True]


def direct_collective_enabled() -> bool:
    return _DIRECT_COLLECTIVE_STATE[0] and all_gather is collective_torch.all_gather


def set_direct_collective_for_test(enabled: bool) -> bool:
    prev, _DIRECT_COLLECTIVE_STATE[0] = _DIRECT_COLLECTIVE_STATE[0], bool(enabled)
    return prev


@contextmanager
def override_direct_collective(enabled: bool):
    prev = set_direct_collective_for_test(enabled)
    try:
        yield
    finally:
        set_direct_collective_for_test(prev)


def get_collective_acquire_buffer():
    return collective_torch.acquire_grow_only_buffer


def get_collective_all_gather_into():
    return collective_torch.all_gather_into


def get_collective_group(group: Optional[Group] = None):
    fn = collective_torch._get_group
    return fn if group is None else (None if fn is None else fn(group))


def _ar(n: int, dev: torch.device) -> torch.Tensor:
    return torch.arange(n, dtype=_I64, device=dev)


def _to_dev(t: torch.Tensor, dev: torch.device, dt: Optional[torch.dtype] = None):
    nb = torch.device(dev).type == "cuda" and t.device.type == "cpu"
    return t.to(device=dev, dtype=dt, non_blocking=nb).contiguous()


def _grow_ok(dev: torch.device) -> bool:
    cap = dev.type == "cuda" and torch.cuda.is_current_stream_capturing()
    return direct_collective_enabled() and dist.is_initialized() and not cap


def _acq(dev: torch.device, key: str, shape: Tuple[int, ...], dt=torch.uint8):
    acq = get_collective_acquire_buffer() if _grow_ok(dev) else None
    if acq is not None:
        return acq(dev, key, shape, dtype=dt, check_capture=False)
    return torch.empty(shape, device=dev, dtype=dt)


if _TRITON_AVAILABLE:

    @triton.jit(do_not_specialize=["M", "K", "s0", "o0"])
    def _triton_gather_rows_kernel(
        sp,
        op,
        ip,
        M,
        K,
        s0,
        o0,
        si,
        BM: tl.constexpr,
        BK: tl.constexpr,
        SU: tl.constexpr,
    ):
        pm, pk = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
        rm = pm * BM + tl.arange(0, BM)
        mm = rm < M
        sr = tl.load(ip + rm * si, mask=mm, other=0).to(tl.int64)
        ss, so = s0.to(tl.int64) * SU, o0.to(tl.int64) * SU
        ck = pk * BK + tl.arange(0, BK)
        if SU > 1:
            ck = tl.max_contiguous(tl.multiple_of(ck, [SU]), [BK])
        soff, ooff = sr[:, None] * ss + ck[None, :], rm[:, None] * so + ck[None, :]
        if SU > 1:
            soff = tl.max_contiguous(tl.multiple_of(soff, [1, SU]), [1, BK])
            ooff = tl.max_contiguous(tl.multiple_of(ooff, [1, SU]), [1, BK])
        mask = mm[:, None] & (ck < K)[None, :]
        tl.store(op + ooff, tl.load(sp + soff, mask=mask, other=0), mask=mask)

    @triton.jit(do_not_specialize=["Tl", "H", "si"])
    def _cp_gather_last_by_request_kernel(
        lp, si, op, rp, gp, pp, ilp, lrp, Tl, H, BH: tl.constexpr
    ):
        t = tl.program_id(0).to(tl.int64)
        if t >= Tl or tl.load(lrp + t) == 0:
            return
        rid = tl.load(rp + t).to(tl.int64)
        tgt = tl.load(pp + rid).to(tl.int64) + tl.load(ilp + rid).to(tl.int64) - 1
        if tl.load(gp + t).to(tl.int64) != tgt:
            return
        cols = tl.program_id(1).to(tl.int64) * BH + tl.arange(0, BH)
        m = cols < H
        val = tl.load(lp + t * si.to(tl.int64) + cols, mask=m)
        tl.store(op + rid * H + cols, val, mask=m)


def _as_2d_view(t: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
    if not t.is_complex():
        return t.view(dt)
    shp, strd = (int(t.shape[0]), int(t.shape[1]) * 2), (int(t.stride(0)) * 2, 1)
    return torch.as_strided(torch.view_as_real(t), shp, strd).view(dt)


def _triton_gather_rows_2d(
    src: torch.Tensor, idx: torch.Tensor, *, out: Optional[torch.Tensor] = None
) -> torch.Tensor:
    M, H = int(idx.shape[0]), int(src.shape[1])
    if out is None:
        out = torch.empty((M, H), dtype=src.dtype, device=src.device)
    if M == 0 or H == 0:
        return out
    cant = not _TRITON_AVAILABLE or not src.is_cuda or not idx.is_cuda
    if cant or src.stride(1) != 1 or out.stride(1) != 1:
        return torch.index_select(src, 0, idx.to(src.device, _I64), out=out)
    eb = src.element_size()
    hb, s0b, o0b = H * eb, int(src.stride(0)) * eb, int(out.stride(0)) * eb
    so, oo = src.storage_offset() * eb, out.storage_offset() * eb
    chk = (hb, s0b, o0b, src.data_ptr(), out.data_ptr(), so, oo)
    tbl = ((16, _I64, 8, 16, 2), (8, _I64, 8, 8, 1), (4, _I32, 4, 4, 1))
    vdt, cd, sd, su = torch.uint8, 1, 1, 1
    for a, dt, c, s, u in tbl:
        if all(v % a == 0 for v in chk):
            vdt, cd, sd, su = dt, c, s, u
            break
    K = hb // cd
    bm, bk = (16, 64) if K <= 64 else ((8, 128) if K <= 128 else (4, 256))
    sv, ov, st0 = _as_2d_view(src, vdt), _as_2d_view(out, vdt), int(idx.stride(0))
    grid = (triton.cdiv(M, bm), triton.cdiv(K, bk))
    ka = (sv, ov, idx, M, K, s0b // sd, o0b // sd, st0, bm, bk, su)
    _triton_gather_rows_kernel[grid](*ka, num_warps=4)
    return out


@dataclass
class CPContext:
    cp_size: int
    cp_rank: int
    chunk_length: int
    padded_seq_len: int
    seq_len_full: int
    relative_positions: torch.Tensor
    prefix_length: int
    global_positions: torch.Tensor
    local_is_real: torch.Tensor
    unpad_restore: torch.Tensor
    seq_len_total: int
    cp_info: object
    req_id_per_token: Optional[torch.Tensor] = None
    prefix_lengths: Optional[torch.Tensor] = None
    input_lengths_global: Optional[torch.Tensor] = None
    cu_seqlens_global: Optional[torch.Tensor] = None
    unpad_restore_is_prefix: bool = False
    chunk_lengths_per_req: Optional[Tuple[int, ...]] = None
    kv_cache_sharded: bool = False
    input_lengths_global_host: Optional[Tuple[int, ...]] = None
    prefix_lengths_host: Optional[Tuple[int, ...]] = None
    _full_prefill_positions_cache: Optional[tuple] = field(
        default=None, init=False, repr=False, compare=False
    )


@dataclass
class CPCudaAsyncGatherHandle:
    cp_ctx: CPContext
    gathered: torch.Tensor
    work: Any
    stream: Any
    completion_event: Any
    local_2d: torch.Tensor
    profile_name: str = _PROF
    workspace: Optional["PrefillWorkspace"] = None
    cp_role: str = _CP_ROLE_MAIN


def _launch_ag(
    recv, send, pg, dev, stream, pn, *, prof: bool = True, fail_s: bool = False
) -> tuple:
    cs = torch.cuda.current_stream(dev)
    gs = stream or cs
    if gs != cs:
        gs.wait_stream(cs)
    work = None
    try:
        with torch.cuda.stream(gs):
            cm = record_function_range(f"{pn}.launch") if prof else nullcontext()
            with cm:
                work = dist.all_gather_into_tensor(recv, send, group=pg, async_op=True)
            ev = torch.cuda.Event()
            ev.record(gs)
        return work, gs, cs, ev
    except Exception:
        if work is not None:
            try:
                cm2 = torch.cuda.stream(gs) if fail_s else nullcontext()
                with cm2:
                    work.wait()
            finally:
                if gs != cs:
                    cs.wait_stream(gs)
        raise


def cp_all_gather_full_async(
    local_2d: torch.Tensor,
    cp_ctx: CPContext,
    stream: Optional[Any] = None,
    *,
    profile_name: Optional[str] = None,
    workspace: Optional["PrefillWorkspace"] = None,
    cp_role: str = _CP_ROLE_MAIN,
) -> CPCudaAsyncGatherHandle:
    c, w, r = cp_ctx, workspace, cp_role
    assert w is not None and r in (_CP_ROLE_MAIN, _CP_ROLE_INDEXER)
    cl, ch = c.chunk_length, local_2d.size(1) if local_2d.dim() == 2 else 0
    if local_2d.dim() != 2 or local_2d.size(0) != cl or ch <= 0:
        raise ValueError(f"bad local_2d {tuple(local_2d.shape)} vs {cl}")
    pn, l2 = (profile_name or f"{_PROF}.async"), local_2d.contiguous()
    if not l2.is_cuda or not dist.is_initialized():
        raise RuntimeError("cp_all_gather_full_async needs CUDA & distributed")
    pg = get_collective_group(Group.TP)
    ws = dist.get_world_size(pg)
    if ws != c.cp_size:
        raise RuntimeError(f"CP world_size({ws}) != {c.cp_size}")
    with record_function_range(f"{pn}.alloc"):
        fn = w.cp_gather_main if r == _CP_ROLE_MAIN else w.cp_gather_idx
        g = fn(ws * l2.size(0), ch, l2.dtype)
    try:
        work, gs, _, ev = _launch_ag(g, l2, pg, l2.device, stream, pn, fail_s=True)
    except Exception as exc:
        raise RuntimeError("failed CUDA CP all_gather_into_tensor") from exc
    return CPCudaAsyncGatherHandle(c, g, work, gs, ev, l2, pn, w, r)


def cp_wait_gather_raw(handle: Any) -> torch.Tensor:
    if type(handle) is not CPCudaAsyncGatherHandle:
        raise TypeError(f"expected CPCudaAsyncGatherHandle, got {type(handle)!r}")
    cs = torch.cuda.current_stream(handle.gathered.device)
    with record_function_range(f"{handle.profile_name}.wait_host"):
        if handle.stream != cs:
            cs.wait_event(handle.completion_event)
        handle.work.wait()
    return handle.gathered


def cp_wait_gather_full(handle: Any) -> torch.Tensor:
    g, ob, c, w = cp_wait_gather_raw(handle), None, handle.cp_ctx, handle.workspace
    if not c.unpad_restore_is_prefix:
        assert w is not None
        alloc = (
            w.cp_restore_main if handle.cp_role == _CP_ROLE_MAIN else w.cp_restore_idx
        )
        ob = alloc(c.seq_len_full, g.size(1), g.dtype)
    with record_function_range(f"{handle.profile_name}.restore"):
        return _cp_restore_gathered_full_2d(g, c, out=ob)


def build_cp_context_for_forward(
    cp_info,
    cp_size: int,
    cp_rank: int,
    num_tokens: int,
    device: torch.device,
    prefix_lengths: _OptT = None,
    prefix_lengths_host: _OptT = None,
    chunk_lengths_device: _OptT = None,
    chunk_lengths_host: _OptT = None,
    kv_cache_sharded: bool = False,
) -> CPContext:
    p0 = prefix_lengths
    po = p0 if p0 is not None and p0.numel() > 0 else 0
    return build_cp_context(
        cp_info,
        cp_size,
        cp_rank,
        num_tokens,
        device,
        po,
        prefix_lengths_host,
        chunk_lengths_device,
        chunk_lengths_host,
        kv_cache_sharded,
    )


def _host_int_tuple(v: torch.Tensor) -> Tuple[int, ...]:
    if v.dim() != 1:
        raise ValueError(f"expected 1-D metadata, got {tuple(v.shape)}")
    return tuple(int(x) for x in (v if v.device.type == "cpu" else v.cpu()).tolist())


def _cu_sum(t: torch.Tensor, dev: torch.device) -> torch.Tensor:
    out = torch.zeros(int(t.numel()) + 1, dtype=_I64, device=dev)
    if int(t.numel()) > 0:
        out[1:] = torch.cumsum(t, dim=0)
    return out


def _req_starts_ids(lens: torch.Tensor, total: int, dev: torch.device) -> tuple:
    r = torch.repeat_interleave(_ar(int(lens.numel()), dev), lens, output_size=total)
    return r, _cu_sum(lens, dev)[:-1]


def _zigzag_fallback(cs, cr, dev, chunks, ilg, ilh, pm, ri, pf) -> tuple:
    pf = pf.to(device=dev, dtype=_I64).contiguous()
    cug = _cu_sum(ilg, dev).to(_I32) if ilg is not None else None
    ppos, lpos, rids, off = [], [], [], 0
    for rid, pc in enumerate(chunks):
        pair, plen = pc // 2, pc * cs
        ar = _ar(pair, dev)
        ev, od = off + cr * pair + ar, off + plen - (cr + 1) * pair + ar
        mx = max((ilh[rid] if ilh is not None else plen) - 1, 0)
        lpos.append(torch.cat([ev - off, od - off]).clamp_max(mx))
        ppos.append(torch.cat([ev, od]))
        rids.append(torch.full((pc,), rid, dtype=_I32, device=dev))
        off += plen
    rp, lp, rids_t = torch.cat(ppos), torch.cat(lpos), torch.cat(rids)
    lr, up_pfx = (pm[rp] == 1), False
    if ilh is not None and len(chunks) == len(ilh):
        sf = sum(ilh)
        if len(ilh) == 1 and ri.device.type == "cpu":
            up_pfx = bool(torch.equal(ri[:sf].cpu(), torch.arange(sf, dtype=ri.dtype)))
        offs, po = [], 0
        for pc, rl in zip(chunks, ilh):
            if rl > 0:
                offs.append(torch.arange(po, po + rl, dtype=_I64, device=dev))
            po += pc * cs
        ridx = torch.cat(offs) if offs else torch.empty(0, dtype=_I64, device=dev)
        ur, sf = ri.index_select(0, ridx).to(_I64), int(ridx.numel())
    else:
        ur = ri[pm == 1].to(_I64)
        sf = int(ur.shape[0])
    gp = (pf.index_select(0, rids_t.to(_I64)) + lp).contiguous()
    return rp, gp, rids_t, lr, ur, cug, sf, up_pfx, pf


def _init_pfx(pos_off: Any, poh: _OptT, B: int, dev: torch.device):
    if torch.is_tensor(pos_off):
        src_h = poh if poh is not None and int(poh.numel()) > 0 else pos_off
        ph = list(_host_int_tuple(src_h))
        ph = ph * B if len(ph) == 1 and B > 1 else ph
        pfx = _to_dev(pos_off, dev)
        pfx = pfx.expand(B).contiguous() if pfx.numel() == 1 and B > 1 else pfx
    else:
        ph, pfx = [int(pos_off)] * B, torch.full(
            (B,), int(pos_off), dtype=_I64, device=dev
        )
    assert pfx.numel() >= B
    return pfx[:B].contiguous(), tuple(ph[:B])


def build_cp_context(
    cp_info,
    cp_size: int,
    cp_rank: int,
    chunk_length: int,
    device: torch.device,
    position_offset: Union[int, torch.Tensor] = 0,
    position_offset_host: _OptT = None,
    chunk_lengths_device: _OptT = None,
    chunk_lengths_host: _OptT = None,
    kv_cache_sharded: bool = False,
) -> CPContext:
    d, cl, cs, cr = device, chunk_length, cp_size, cp_rank
    pm = cp_info.prefill_qkv_padding_mask.to(d)
    ri = cp_info.prefill_qkv_restore_indice.to(d)
    psl = int(pm.shape[0])
    if cs * cl != psl:
        raise ValueError(f"cp_size({cs})*chunk_length({cl}) != {psl}")
    fus = (
        torch.device(d).type == "cuda"
        and _cmt is not None
        and _cmt.cp_metadata_fusion_supported()
    )
    acpu = cp_info.prefill_actual_input_lengths_cpu
    co = cp_info.prefill_cp_chunk_lengths
    ilh = _host_int_tuple(acpu) if acpu is not None and acpu.numel() > 0 else None
    ch = chunk_lengths_host
    if ch is not None and ch.device.type == "cpu" and int(ch.numel()) > 0:
        chunks = list(_host_int_tuple(ch))
    elif ilh is not None and (
        fus or co is None or co.numel() == 0 or co.device.type != "cpu"
    ):
        a = 2 * int(cs)
        chunks = [((n + a - 1) // a) * 2 for n in ilh]
    elif co is not None and co.numel() > 0:
        chunks = list(_host_int_tuple(co.detach()))
    else:
        chunks = [cl]
    B = len(ilh) if ilh is not None else len(chunks)
    assert sum(chunks) == cl and all(n % 2 == 0 for n in chunks) and B == len(chunks)
    pfx, pht = _init_pfx(position_offset, position_offset_host, B, d)
    ilg = _to_dev(acpu, d, _I32) if ilh is not None else None
    sfh = sum(ilh) if ilh else None
    shuf, fused = cp_info.prefill_shuffle_indices, None
    if fus and None not in (ilg, sfh, co, shuf) and _cmt is not None:
        cd = _to_dev(co if chunk_lengths_device is None else chunk_lengths_device, d)
        kcfg = dict(cp_size=cs, cp_rank=cr, chunk_length=cl, seq_len_full=sfh)
        sf_t = _to_dev(shuf, d)
        fused = _cmt.try_build_cp_forward_metadata(ilg, cd, pfx, pm, ri, sf_t, **kcfg)
    if fused is not None:
        rp, gp, rids, lr, ur, cug, pfx = fused
        assert sfh is not None
        sf, up_pfx = sfh, False
    else:
        rp, gp, rids, lr, ur, cug, sf, up_pfx, pfx = _zigzag_fallback(
            cs, cr, d, chunks, ilg, ilh, pm, ri, pfx
        )
    pl = pht[0] if pht else 0
    st = max((p + l for p, l in zip(pht, ilh)), default=0) if ilh else pl + sf
    a = (int(cs), int(cr), int(cl), psl, sf, rp, pl, gp, lr, ur)
    b = (st, cp_info, rids, pfx, ilg, cug, up_pfx, tuple(chunks))
    return CPContext(*a, *b, bool(kv_cache_sharded), ilh, pht)


def _cp_restore_gathered_full_2d(
    gathered: torch.Tensor, cp_ctx: CPContext, *, out: _OptT = None
) -> torch.Tensor:
    g, c = gathered, cp_ctx
    er, sf = c.cp_size * c.chunk_length, c.seq_len_full
    if g.dim() != 2 or g.size(0) != er:
        raise ValueError(f"expected [{er}, H], got {tuple(g.shape)}")
    if c.unpad_restore_is_prefix:
        full = g[:sf]
    else:
        if out is not None and (
            tuple(out.shape) != (sf, g.size(1))
            or out.dtype != g.dtype
            or out.device != g.device
        ):
            raise ValueError(
                f"out mismatch: {tuple(out.shape)} {out.dtype} {out.device}"
            )
        full = _triton_gather_rows_2d(g, c.unpad_restore, out=out)
    if full.size(0) != sf:
        raise ValueError(f"restored {full.size(0)} != {sf}")
    return full


def _ag_empty(t: torch.Tensor, group: Group, *, slot_key: Optional[str] = None):
    if not _grow_ok(t.device):
        return all_gather(t, group=group)
    pg, sk = get_collective_group(group), slot_key
    os_ = (dist.get_world_size(pg) * int(t.shape[0]),) + tuple(t.shape[1:])
    g = (
        _acq(t.device, sk, os_, t.dtype)
        if sk
        else torch.empty(os_, device=t.device, dtype=t.dtype)
    )
    if g.numel() > 0:
        dist.all_gather_into_tensor(g, t, group=pg)
    return g


def cp_all_gather_full_varlen(
    local_flat: torch.Tensor, cp_ctx: CPContext, *, profile_name: Optional[str] = None
) -> torch.Tensor:
    pn, lf, c = profile_name or f"{_PROF}.varlen", local_flat, cp_ctx
    assert lf.dim() >= 1 and lf.size(0) == c.chunk_length
    sk = None if c.unpad_restore_is_prefix else "cp.varlen.gathered"
    with record_function_range(f"{pn}.launch"):
        x = lf.reshape(c.chunk_length, -1).contiguous()
        g = _ag_empty(x, Group.TP, slot_key=sk)
    with record_function_range(f"{pn}.restore"):
        return _cp_restore_gathered_full_2d(g, c).view((c.seq_len_full,) + lf.shape[1:])


def cp_gather_last_by_request(local_2d: torch.Tensor, cp_ctx: CPContext):
    l2, c = local_2d, cp_ctx
    assert l2.dim() == 2 and l2.size(0) == c.chunk_length
    ilg, pf, rt0 = c.input_lengths_global, c.prefix_lengths, c.req_id_per_token
    assert ilg is not None and pf is not None and rt0 is not None
    dev, H, Tl, B = l2.device, int(l2.size(1)), int(l2.size(0)), int(ilg.numel())
    ll = _acq(dev, "cp.gather_last.local", (B, H), dt=l2.dtype)
    ll.zero_()
    if Tl > 0 and B > 0 and H > 0:
        if l2.is_cuda and _TRITON_AVAILABLE:
            gp = c.global_positions.reshape(-1)
            ts = (rt0.reshape(-1), gp, pf.reshape(-1)[:B], ilg.reshape(-1)[:B])
            args = tuple(_to_dev(t, dev, _I64) for t in ts)
            ru8 = _to_dev(c.local_is_real.reshape(-1), dev, torch.uint8)
            ka, gr = (l2, int(l2.stride(0)), ll, *args, ru8, Tl, H, 1024), (
                Tl,
                triton.cdiv(H, 1024),
            )
            _cp_gather_last_by_request_kernel[gr](*ka, num_warps=4)
        else:
            rids = rt0.to(dev, _I64).reshape(-1)
            pl, l_ = pf.to(dev, _I64).reshape(-1)[:B], ilg.to(dev, _I64).reshape(-1)[:B]
            tgt = (pl + l_ - 1).index_select(0, rids)
            own = c.local_is_real.to(dev) & (c.global_positions.to(dev, _I64) == tgt)
            ext = l2.new_zeros((B + 1, H))
            ext.index_copy_(0, torch.where(own, rids, B), l2)
            ll = ext[:B]
    with record_function_range("dsv4.cp.all_gather.last_hidden_by_request.launch"):
        g = _ag_empty(ll.contiguous(), Group.TP, slot_key="cp.gather_last.gathered")
    return g.view(c.cp_size, B, H).sum(dim=0).contiguous()


def cp_freqs_cis_local(freqs_cis: torch.Tensor, cp_ctx: CPContext) -> torch.Tensor:
    pos = cp_ctx.global_positions.to(freqs_cis.device).clamp_max(freqs_cis.size(0) - 1)
    if freqs_cis.dim() == 2:
        return _triton_gather_rows_2d(freqs_cis, pos)
    return freqs_cis.index_select(0, pos)


def build_cp_full_prefill_positions(
    cp_ctx: CPContext, device: torch.device
) -> "tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]":
    cx, d = cp_ctx, device
    c, td = cx._full_prefill_positions_cache, torch.device(d)
    if c is not None and c[0].device.type == td.type:
        if td.index is None or c[0].device.index == td.index:
            return c
    assert cx.input_lengths_global is not None
    lens, tot = cx.input_lengths_global.to(d, _I64), int(cx.seq_len_full)
    B, pf_t, pl0 = int(lens.numel()), cx.prefix_lengths, int(cx.prefix_length)
    prefs = (
        pf_t.to(d, _I64)
        if pf_t is not None
        else torch.full((B,), pl0, dtype=_I64, device=d)
    )
    fused = None
    if lens.is_cuda and B >= 1 and _cmt is not None:
        fused = _cmt.try_build_cp_full_prefill_positions(lens, prefs, total_tokens=tot)
    if fused is not None:
        pos, req = fused
    elif B == 1:
        ph = cx.prefix_lengths_host
        st = int(ph[0]) if ph is not None and len(ph) == 1 else pl0
        pos, req = torch.arange(st, st + tot, dtype=_I64, device=d), torch.zeros(
            tot, dtype=_I64, device=d
        )
    elif B > 1:
        req, starts = _req_starts_ids(lens, tot, d)
        if cx.cu_seqlens_global is not None:
            starts = cx.cu_seqlens_global[:-1].to(d, _I64)
        pos = (_ar(tot, d) - starts[req] + prefs[req]).contiguous()
    else:
        pos = req = torch.empty((0,), dtype=_I64, device=d)
    cug = cx.cu_seqlens_global
    cu = cug.to(d, _I64).contiguous() if cug is not None else _cu_sum(lens, d)
    res = cx._full_prefill_positions_cache = (pos, req, prefs.contiguous(), cu)
    return res


def _val_kv(
    cs: int, bs: int, cr: Optional[int] = None, tot: Optional[int] = None
) -> int:
    if cs <= 0 or bs <= 0:
        raise ValueError(f"cp_size({cs}) and block_size({bs}) must be positive")
    if cr is not None and not (0 <= cr < cs):
        raise ValueError(f"cp_rank({cr}) out of [0, {cs})")
    if tot is not None and int(tot) < 0:
        raise ValueError(f"total_kv_len={int(tot)} < 0")
    return 0 if tot is None else int(tot)


def build_kv_allgather_restore_indices(
    per_req_total_kv_lens: torch.Tensor,
    cp_size: int,
    block_size: int,
    device: torch.device,
    *,
    total_kv_len: Optional[int] = None,
    total_local_kv: Optional[int] = None,
) -> torch.Tensor:
    v, cs, bs, d = per_req_total_kv_lens, cp_size, block_size, device
    tk, tlk = total_kv_len, total_local_kv
    _val_kv(cs, bs)
    if v.dim() != 1:
        raise ValueError(f"expected 1D kv lens, got {tuple(v.shape)}")
    B = int(v.numel())
    if B == 0:
        return torch.empty(0, dtype=_I64, device=d)
    is_cpu, src, lpr = v.device.type == "cpu", v.to(_I64), None
    if tk is None and tlk is None and not is_cpu and B > 1:
        lpr = cp_padded_local_kv_lens(src.to(d), cs, bs)
        tr, tl_ = (int(x) for x in torch.stack([src.sum().to(d), lpr.sum()]).tolist())
    else:
        tr = int(tk) if tk is not None else int(src.sum().item())
        if tr > 0:
            if tlk is not None:
                tl_ = int(tlk)
            elif B == 1:
                tl_ = cp_padded_local_kv_len(tr, cs, bs)
            else:
                lc = cp_padded_local_kv_lens(src, cs, bs)
                lpr, tl_ = (None if is_cpu else lc.to(d)), int(lc.sum().item())
    if _val_kv(cs, bs, tot=tr) == 0:
        return torch.empty(0, dtype=_I64, device=d)
    ld = _to_dev(src, d)
    if ld.is_cuda and _cmt is not None:
        rkw = dict(cp_size=cs, owner_block_size=bs, total_tokens=tr, total_local_kv=tl_)
        if (fused := _cmt.try_build_cp_restore_indices(ld, **rkw)) is not None:
            return fused
    pos, cu_off = _ar(tr, d), None
    if B > 1:
        lpr = cp_padded_local_kv_lens(ld, cs, bs) if lpr is None else lpr
        rids, csum = _req_starts_ids(ld, tr, d)
        pos, cu_off = pos - csum[rids], _cu_sum(lpr, d)[rids]
    gb = pos // bs
    res = (gb % cs) * tl_ + (gb // cs) * bs + (pos % bs)
    return (res + cu_off if cu_off is not None else res).contiguous()


def cp_padded_local_kv_len(total_kv_len: int, cp_size: int, block_size: int) -> int:
    t, vb = _val_kv(cp_size, block_size, tot=total_kv_len), block_size * cp_size
    return ((t + vb - 1) // vb) * block_size


def cp_actual_owned_kv_len(
    total_kv_len: int, cp_size: int, block_size: int, cp_rank: int
) -> int:
    t = _val_kv(cp_size, block_size, cp_rank, total_kv_len)
    fb, tail = divmod(t, block_size)
    owned = (fb - 1 - cp_rank) // cp_size + 1 if fb > cp_rank else 0
    return owned * block_size + (tail if tail > 0 and fb % cp_size == cp_rank else 0)


def cp_padded_local_kv_lens(
    per_req_total_kv_lens: torch.Tensor, cp_size: int, block_size: int
) -> torch.Tensor:
    _val_kv(cp_size, block_size)
    vb = block_size * cp_size
    return ((per_req_total_kv_lens.to(_I64) + vb - 1) // vb) * block_size


def cp_actual_owned_kv_lens(
    per_req_total_kv_lens: torch.Tensor, cp_size: int, block_size: int, cp_rank: int
) -> torch.Tensor:
    cs, bs, cr = cp_size, block_size, cp_rank
    _val_kv(cs, bs, cr)
    T = per_req_total_kv_lens.to(_I64)
    raw = (T + bs - 1) // bs - cr
    no = torch.where(raw > 0, (raw + cs - 1) // cs, 0)
    lb = (no - 1).clamp_min(0) * cs + cr
    tail = torch.minimum(torch.full_like(T, bs), (T - lb * bs).clamp_min(0))
    return torch.where(no > 0, (no - 1) * bs + tail, 0)


def cp_should_gather(cp_ctx: Optional[CPContext], start_pos: int) -> bool:
    del start_pos
    return cp_ctx is not None and cp_ctx.cp_size > 1


from rtp_llm.models_py.modules.dsv4._cp_coalesced import (  # noqa: E402, F401
    _COALESCED_CACHE,
    CoalescedCPGatherHandle,
    _build_coalesced_plan,
    _get_or_build_coalesced_plan,
    allocate_coalesced_unpack_buffers,
    cp_all_gather_coalesced,
    cp_restore_from_coalesced,
    discard_cp_all_gather_coalesced,
    prepare_cp_all_gather_coalesced,
    start_cp_all_gather_coalesced,
    wait_cp_all_gather_coalesced,
)
