"""CP byte-sliced SWA prefix gather, extraction, and scatter pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from rtp_llm.models_py.modules.dsv4 import cp as _cp
from rtp_llm.models_py.modules.dsv4._profiler import record_function_range
from rtp_llm.models_py.modules.dsv4.fp8._swa_cp_byte_sliced import (
    CPByteSlicedSlotCompaction,
)

HEAD_DIM = 512


def _sd():
    from rtp_llm.models_py.modules.dsv4.fp8 import _swa_dequant_triton as sd

    return sd


def _acquire_cp_buffer(dev, key, shape, dtype=torch.uint8, *, allow_grow: bool = True):
    ok = dev.type != "cuda" or not torch.cuda.is_current_stream_capturing()
    if allow_grow and torch.distributed.is_initialized() and ok:
        acq = _cp.get_collective_acquire_buffer()
        if acq is not None:
            return acq(dev, key, shape, dtype=dtype)
    return torch.empty(shape, dtype=dtype, device=dev)


def _cp_tp_all_gather(
    lt,
    dev,
    cp_sz,
    rw,
    key,
    prof,
    *,
    stream=None,
    ag_fn=None,
    allow_into=True,
    err_pfx="CP byte-sliced SWA gather",
):
    from rtp_llm.models_py.distributed.collective_torch import Group, all_gather

    ag = all_gather if ag_fn is None else ag_fn
    ok = dev.type != "cuda" or not torch.cuda.is_current_stream_capturing()
    if stream is not None:
        get_group = _cp.get_collective_group()
        if get_group is None:
            raise RuntimeError(f"{err_pfx} requires collective group helper")
        pg = get_group(Group.TP)
        ws = torch.distributed.get_world_size(pg)
        if ws != cp_sz:
            raise RuntimeError(f"{err_pfx} world_size({ws}) != cp_size({cp_sz})")
        shp, cur = (ws * int(lt.shape[0]), rw), torch.cuda.current_stream(dev)
        gat = _acquire_cp_buffer(dev, key, shp, dtype=lt.dtype, allow_grow=allow_into)
        stream.wait_stream(cur)
        with torch.cuda.stream(stream):
            with record_function_range(f"{prof}.launch"):
                ag_a = torch.distributed.all_gather_into_tensor
                work = ag_a(gat, lt, group=pg, async_op=True)
            try:
                ev = torch.cuda.Event()
                ev.record(stream)
            except Exception:
                work.wait()
                cur.wait_stream(stream)
                raise
        return gat, work, ev, cur
    with record_function_range(f"{prof}.launch"):
        if allow_into and torch.distributed.is_initialized() and ok:
            get_group, agi = (
                _cp.get_collective_group(),
                _cp.get_collective_all_gather_into(),
            )
            if agi is not None:
                ws = (
                    torch.distributed.get_world_size(get_group(Group.TP))
                    if get_group is not None
                    else cp_sz
                )
                shp = (ws * int(lt.shape[0]), rw)
                gat = _acquire_cp_buffer(dev, key, shp, dtype=lt.dtype)
                agi(gat, lt, group=Group.TP)
                return gat
        return ag(lt, group=Group.TP)


@dataclass
class CPByteSlicedSwaPrefixPending:
    """In-flight async CP gather state for byte-sliced SWA prefix."""

    cp_size: int
    B: int
    W: int
    offset: int
    full_entries_per_block: int
    gathered: torch.Tensor
    unique_blocks: torch.Tensor
    compact_slots: torch.Tensor
    gather_lens: torch.Tensor
    gather_lens_cpu: tuple[int, ...]
    work: Any
    stream: Any
    producer_stream: Any
    completion_event: Any
    local_slices: torch.Tensor
    out: torch.Tensor | None = None
    out_stream: Any = None
    ready_event: Any = None
    work_waited: bool = False
    cu_tiles: torch.Tensor | None = None
    total_tiles: int | None = None
    cu_dst_offsets: torch.Tensor | None = None
    cu_dst_offsets_cpu: tuple[int, ...] | None = None


def _validate_runtime_gather_lens(
    gather_lens: torch.Tensor | None,
    compaction: CPByteSlicedSlotCompaction,
    *,
    batch_size: int,
    max_gather_len: int,
) -> torch.Tensor | None:
    exp = tuple(int(v) for v in compaction.gather_lens_cpu)
    saved = compaction.gather_lens
    if gather_lens is None:
        if exp or saved is not None:
            raise ValueError(
                "runtime gather_lens is None but CP SWA compaction captured lengths"
            )
        return None
    if saved is None or not exp:
        raise ValueError(
            "runtime gather_lens was provided but CP SWA compaction has no lengths"
        )
    bad = gather_lens.dim() != 1 or int(gather_lens.numel()) != batch_size
    if bad or len(exp) != batch_size or int(saved.numel()) != batch_size:
        raise ValueError(
            f"runtime gather_lens shape does not match batch_size ({tuple(gather_lens.shape)} vs {batch_size})"
        )
    if any(v < 0 or v > max_gather_len for v in exp):
        raise ValueError(
            f"CP SWA compaction gather_lens outside width: {exp} max={max_gather_len}"
        )
    return saved


def _fill_out_slices(out, off, B, W, has_l, l_cpu, cud, cud_cpu, src=None):
    if B == 0 or W == 0:
        return
    if cud is None:
        if src is None:
            out[:, off : off + W, :].zero_()
        elif not has_l:
            out[:, off : off + W, :].copy_(src)
        else:
            for b, gl in enumerate(l_cpu):
                if gl > 0:
                    out[b, off : off + gl, :].copy_(src[b, :gl, :])
        return
    offs = cud_cpu if (cud_cpu is not None and len(cud_cpu) >= B) else cud[:B].tolist()
    for b in range(B):
        if (gl := int(l_cpu[b]) if (has_l and len(l_cpu) == B) else W) > 0:
            dst = out[int(offs[b]) + off : int(offs[b]) + off + gl, :]
            dst.zero_() if src is None else dst.copy_(src[b, :gl, :])


def _scatter_cp_swa(
    out,
    gat,
    src_obj,
    cp_sz,
    off,
    feb,
    gl_i32,
    has_gl,
    tiles,
    strict_cpu=False,
    raw_shp=None,
):
    sd = _sd()
    cs, gl_cpu = src_obj.compact_slots, src_obj.gather_lens_cpu
    ub_cnt = int(src_obj.unique_blocks.numel())
    cu_t, tt, cu_d, cu_d_cpu = tiles
    B, W = int(cs.shape[0]), int(cs.shape[1])
    fast = (
        sd.cp_swa_direct_dequant_scatter_enabled()
        and sd.direct_triton_fast_path_supported(out.device)
    )
    if gat is None:
        if not (cu_d is not None and cu_d_cpu is None and fast):
            _fill_out_slices(out, off, B, W, has_gl, gl_cpu, cu_d, cu_d_cpu)
            return
        gat, ub_cnt = out.new_empty(raw_shp, dtype=torch.uint8), 1
    elif (
        fast
        and (cu_t is None or tt is None)
        and len(gl_cpu) == B
        and (out.device.type != "cuda" or not torch.cuda.is_current_stream_capturing())
    ):
        cu_t, tt = sd.build_dequant_cu_tiles_from_host(gl_cpu, device=out.device)
    if fast:
        fn = sd._launch_dequantize_and_gather_k_slots_cp_rank_major_unchecked
        k1 = {"full_entries_per_block": feb, "num_unique_blocks": ub_cnt}
        k2 = {"cu_tiles": cu_t, "total_tiles": tt, "cu_dst_offsets": cu_d}
        fn(out, gat, cs, gl_i32, off, **k1, **k2)
        return
    lb = int(gat.shape[1])
    full = gat.view(cp_sz, ub_cnt, lb).permute(1, 0, 2).reshape(ub_cnt, cp_sz * lb)
    p3 = full.contiguous().as_strided(
        (ub_cnt, feb, sd.ENTRY_BYTES), (cp_sz * lb, sd.ENTRY_BYTES, 1)
    )
    res = sd.dequantize_slots_to_bf16(p3, cs.reshape(-1)).view(B, W, HEAD_DIM)
    if strict_cpu and has_gl:
        assert len(gl_cpu) == B
    _fill_out_slices(out, off, B, W, has_gl, gl_cpu, cu_d, cu_d_cpu, res)


def _prep_extract(kc, sm, gl, cfg, comp, tiles, key):
    sd = _sd()
    feb, cpr, cps = cfg
    cu_t, tt, cud = tiles
    assert sm.dim() == 2 and feb > 0 and cps > 1 and 0 <= cpr < cps and comp is not None
    B, W = int(sm.shape[0]), int(sm.shape[1])
    if B == 0 or W == 0:
        return None, None
    if cud is not None:
        emp = torch.empty((0, HEAD_DIM), dtype=torch.bfloat16, device=kc.device)
        sd._ok_out(emp, B, cud, strict=True)
    saved = _validate_runtime_gather_lens(gl, comp, batch_size=B, max_gather_len=W)
    ub, dev = comp.unique_blocks, kc.device
    gl_i32 = (
        torch.full((B,), W, dtype=torch.int32, device=dev)
        if saved is None
        else saved.to(device=dev, dtype=torch.int32).contiguous()
    )
    if int(ub.numel()) == 0:
        return gl_i32, None
    if (cu_t is None or tt is None) and len(comp.gather_lens_cpu) == B:
        if dev.type != "cuda" or not torch.cuda.is_current_stream_capturing():
            cu_t, tt = sd.build_dequant_cu_tiles_from_host(
                comp.gather_lens_cpu, device=dev
            )
    if comp.contiguous_block_start >= 0 and kc.is_contiguous():
        ls = kc.narrow(0, comp.contiguous_block_start, int(ub.numel()))
    else:
        ls = _acquire_cp_buffer(
            dev, key, (int(ub.numel()), int(kc.shape[1])), dtype=kc.dtype
        )
        torch.index_select(kc, 0, ub.to(device=dev), out=ls)
    return gl_i32, (ls, gl_i32, cu_t, tt, B, W, comp)


def extract_swa_local_slices(
    *,
    k_cache_raw: torch.Tensor,
    slot_mapping: torch.Tensor,
    gather_lens: torch.Tensor | None,
    offset: int,
    full_entries_per_block: int,
    cp_rank: int,
    cp_size: int,
    compaction: CPByteSlicedSlotCompaction,
    cu_tiles=None,
    total_tiles=None,
    cu_dst_offsets=None,
    cu_dst_offsets_cpu=None,
    slot_key: str = "swa_cp.local_slices",
):
    del offset, cu_dst_offsets_cpu
    cfg = (int(full_entries_per_block), int(cp_rank), int(cp_size))
    return _prep_extract(
        k_cache_raw,
        slot_mapping,
        gather_lens,
        cfg,
        compaction,
        (cu_tiles, total_tiles, cu_dst_offsets),
        slot_key,
    )[1]


def build_pre_gathered_swa_pending(
    *,
    gathered,
    local_slices,
    compaction,
    gather_lens_i32,
    B,
    W,
    offset,
    full_entries_per_block,
    cp_size,
    producer_stream,
    completion_event=None,
    cu_tiles=None,
    total_tiles=None,
    cu_dst_offsets=None,
    cu_dst_offsets_cpu=None,
    work=None,
    stream=None,
    work_waited=True,
) -> CPByteSlicedSwaPrefixPending:
    st, c = (producer_stream if stream is None else stream), compaction
    a1 = (
        int(cp_size),
        int(B),
        int(W),
        int(offset),
        int(full_entries_per_block),
        gathered,
        c.unique_blocks,
    )
    a2 = (
        c.compact_slots,
        gather_lens_i32,
        c.gather_lens_cpu,
        work,
        st,
        producer_stream,
        completion_event,
        local_slices,
    )
    return CPByteSlicedSwaPrefixPending(
        *a1,
        *a2,
        work_waited=work_waited,
        cu_tiles=cu_tiles,
        total_tiles=total_tiles,
        cu_dst_offsets=cu_dst_offsets,
        cu_dst_offsets_cpu=cu_dst_offsets_cpu,
    )


def start_dequantize_and_gather_k_cache_slots_cp_byte_sliced(
    *,
    k_cache_raw: torch.Tensor,
    slot_mapping: torch.Tensor,
    gather_lens: torch.Tensor | None,
    offset: int,
    full_entries_per_block: int,
    cp_rank: int,
    cp_size: int,
    compaction: CPByteSlicedSlotCompaction,
    stream: Any = None,
    profile_name: str = "dsv4.cp.all_gather.swa_prefix",
    cu_tiles=None,
    total_tiles=None,
    cu_dst_offsets=None,
    cu_dst_offsets_cpu=None,
) -> CPByteSlicedSwaPrefixPending | None:
    kc = k_cache_raw
    cfg = (int(full_entries_per_block), int(cp_rank), int(cp_size))
    ext = _prep_extract(
        kc,
        slot_mapping,
        gather_lens,
        cfg,
        compaction,
        (cu_tiles, total_tiles, cu_dst_offsets),
        "swa_cp.async.local_slices",
    )[1]
    if ext is None or not torch.distributed.is_initialized():
        return None
    assert kc.is_cuda
    if stream is None:
        raise ValueError("CP byte-sliced SWA async gather requires a stream")
    ls, gl_i32, cu_t, tt, B, W, c = ext
    gat, work, ev, cur = _sd()._cp_tp_all_gather(
        ls,
        kc.device,
        cfg[2],
        int(kc.shape[1]),
        "swa_cp.async.gathered",
        profile_name,
        stream=stream,
    )
    a1 = (cfg[2], B, W, int(offset), cfg[0], gat, c.unique_blocks, c.compact_slots)
    a2 = (gl_i32, c.gather_lens_cpu, work, stream, cur, ev, ls)
    return CPByteSlicedSwaPrefixPending(
        *a1,
        *a2,
        cu_tiles=cu_t,
        total_tiles=tt,
        cu_dst_offsets=cu_dst_offsets,
        cu_dst_offsets_cpu=cu_dst_offsets_cpu,
    )


def prepare_dequantize_and_gather_k_cache_slots_cp_byte_sliced(
    pending: CPByteSlicedSwaPrefixPending,
    *,
    out: torch.Tensor,
    stream: Any = None,
    cu_dst_offsets: torch.Tensor | None = None,
    cu_dst_offsets_cpu: tuple[int, ...] | None = None,
) -> None:
    if pending.ready_event is not None:
        return
    p = pending
    cu_eff = p.cu_dst_offsets if cu_dst_offsets is None else cu_dst_offsets
    cu_cpu = p.cu_dst_offsets_cpu if cu_dst_offsets_cpu is None else cu_dst_offsets_cpu
    _sd()._ok_out(out, p.B, cu_eff, strict=True)
    if stream is None:
        raise ValueError("CP byte-sliced SWA async prepare requires a stream")
    cur = torch.cuda.current_stream(out.device)
    stream.wait_stream(cur)
    p.out, p.out_stream = out, cur
    with torch.cuda.stream(stream):
        if p.completion_event is not None:
            stream.wait_event(p.completion_event)
        with record_function_range("dsv4.cp.all_gather.swa_prefix.wait_host"):
            if not p.work_waited:
                if p.work is not None:
                    p.work.wait()
                p.work_waited = True
        try:
            tl_ = (p.cu_tiles, p.total_tiles, cu_eff, cu_cpu)
            _scatter_cp_swa(
                out,
                p.gathered,
                p,
                p.cp_size,
                p.offset,
                p.full_entries_per_block,
                p.gather_lens,
                bool(p.gather_lens_cpu),
                tl_,
            )
        finally:
            try:
                ev = torch.cuda.Event()
                ev.record(stream)
                p.ready_event = ev
            except Exception:
                stream.synchronize()
                raise


def _sync_p(p: CPByteSlicedSwaPrefixPending, ev: Any) -> None:
    cur = torch.cuda.current_stream(p.gathered.device)
    if ev is not None:
        cur.wait_event(ev)
        for st in (p.producer_stream, p.out_stream):
            if st is not None and st != cur:
                st.wait_event(ev)
    if p.ready_event is not None and p.stream is not None:
        p.stream.wait_event(p.ready_event)
    if not p.work_waited:
        if p.work is not None:
            p.work.wait()
        p.work_waited = True


def wait_dequantize_and_gather_k_cache_slots_cp_byte_sliced(
    pending: CPByteSlicedSwaPrefixPending,
) -> None:
    if pending.ready_event is None:
        raise RuntimeError("CP byte-sliced SWA prefix pending was not prepared")
    _sync_p(pending, pending.ready_event)


def dequantize_and_gather_k_cache_slots_cp_byte_sliced(
    out: torch.Tensor,
    k_cache_raw: torch.Tensor,
    slot_mapping: torch.Tensor,
    gather_lens: torch.Tensor | None,
    offset: int,
    full_entries_per_block: int,
    cp_rank: int,
    cp_size: int,
    compaction: CPByteSlicedSlotCompaction,
    *,
    cu_tiles=None,
    total_tiles=None,
    cu_dst_offsets=None,
    cu_dst_offsets_cpu=None,
) -> None:
    kc, sm, gl, cud = k_cache_raw, slot_mapping, gather_lens, cu_dst_offsets
    _sd()._ok_out(out, int(sm.shape[0]) if sm.dim() == 2 else 0, cud, strict=True)
    feb, cpr, cps = int(full_entries_per_block), int(cp_rank), int(cp_size)
    gl_i32, ext = _prep_extract(
        kc,
        sm,
        gl,
        (feb, cpr, cps),
        compaction,
        (cu_tiles, total_tiles, cud),
        "swa_cp.sync.local_slices",
    )
    if gl_i32 is None:
        return
    if ext is None:
        gat, cu_t, tt, src_o, raw_shp = (
            None,
            cu_tiles,
            total_tiles,
            compaction,
            (cps, int(kc.shape[1])),
        )
    else:
        ls, gl_i32, cu_t, tt, _, _, src_o = ext
        gat = _sd()._cp_tp_all_gather(
            ls,
            kc.device,
            cps,
            int(kc.shape[1]),
            "swa_cp.sync.gathered",
            "dsv4.cp.all_gather.swa_prefix.sync",
        )
        raw_shp = None
    _scatter_cp_swa(
        out,
        gat,
        src_o,
        cps,
        offset,
        feb,
        gl_i32,
        gl is not None,
        (cu_t, tt, cud, cu_dst_offsets_cpu),
        strict_cpu=(ext is not None),
        raw_shp=raw_shp,
    )
